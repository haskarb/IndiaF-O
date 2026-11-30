"""Tests for KitePortfolioService and safety-gated KiteOrderStager."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from fno_advisor.kite.instruments import InstrumentDirectory
from fno_advisor.kite.orders import (
    KITE_PUBLISHER_BASKET_URL,
    KiteOrderStager,
    OrderSafetyError,
    StagedOrder,
    build_kite_publisher_form_html,
    build_kite_publisher_payload,
    stage_orders_fallback,
)
from fno_advisor.kite.portfolio import KitePortfolioService
from fno_advisor.models import OptionLeg, OptionStrategy, StockMeta, TradePlan


def _directory() -> InstrumentDirectory:
    exp_pos = date.today() + timedelta(days=24)
    nse = [{"instrument_token": 738561, "tradingsymbol": "RELIANCE", "name": "RELIANCE", "segment": "NSE"}]
    nfo = [
        {
            "instrument_token": 990002,
            "tradingsymbol": "RELIANCE26DECFUT",
            "name": "RELIANCE",
            "expiry": exp_pos,
            "strike": 0.0,
            "lot_size": 500,
            "instrument_type": "FUT",
        },
        {
            "instrument_token": 991001,
            "tradingsymbol": "RELIANCE26DEC2900CE",
            "name": "RELIANCE",
            "expiry": exp_pos,
            "strike": 2900.0,
            "lot_size": 500,
            "instrument_type": "CE",
        },
        {
            "instrument_token": 991002,
            "tradingsymbol": "RELIANCE26DEC2940CE",
            "name": "RELIANCE",
            "expiry": exp_pos,
            "strike": 2940.0,
            "lot_size": 500,
            "instrument_type": "CE",
        },
    ]
    return InstrumentDirectory(nse, nfo)


class _FakeTradingKite:
    def __init__(self) -> None:
        self.placed_orders: list[dict] = []

    def margins(self, segment: str = "equity") -> dict:
        return {
            "available": {"live_balance": 350_000.0, "cash": 250_000.0, "collateral": 100_000.0},
            "utilised": {"debits": 45_000.0},
            "net": 350_000.0,
        }

    def positions(self) -> dict:
        return {
            "net": [
                {
                    "tradingsymbol": "RELIANCE26DEC2900CE",
                    "exchange": "NFO",
                    "product": "NRML",
                    "quantity": 500,
                    "average_price": 62.0,
                    "last_price": 68.0,
                    "pnl": 3000.0,
                    "m2m": 3000.0,
                },
                {
                    "tradingsymbol": "OLDCLOSED",
                    "exchange": "NFO",
                    "product": "NRML",
                    "quantity": 0,
                    "average_price": 0.0,
                    "last_price": 0.0,
                    "pnl": 500.0,
                    "m2m": 500.0,
                },
            ]
        }

    def holdings(self) -> list[dict]:
        return [{"tradingsymbol": "INFY", "quantity": 25, "average_price": 1700.0, "last_price": 1760.0, "pnl": 1500.0}]

    def basket_order_margins(self, params: list[dict]) -> dict:
        return {"final": {"total": 42_500.0}}

    def place_order(self, **kwargs) -> str:
        self.placed_orders.append(kwargs)
        return f"ORD_{len(self.placed_orders)}"


def test_kite_portfolio_service_parses_margins_positions_and_holdings() -> None:
    kite = _FakeTradingKite()
    snap = KitePortfolioService(kite).fetch_account_snapshot()
    assert snap.available_margin == 350_000.0
    assert snap.available_cash == 250_000.0
    assert snap.used_margin == 45_000.0
    assert len(snap.open_positions) == 1
    assert snap.open_positions[0].tradingsymbol == "RELIANCE26DEC2900CE"
    assert snap.total_m2m_pnl == 3500.0
    assert len(snap.holdings) == 1


def test_kite_order_stager_orders_buy_first_and_enforces_safety_gates() -> None:
    kite = _FakeTradingKite()
    directory = _directory()
    exp_pos = directory.positional_expiry("RELIANCE", min_dte=7)
    assert exp_pos is not None
    stager = KiteOrderStager(kite, directory)

    # Deliberately pass SELL leg first — stager MUST reorder BUY legs before SELL legs
    strat = OptionStrategy(
        name="Bull Call Spread",
        bias="Bullish",
        rationale="Test spread",
        legs=[
            OptionLeg("SELL", "CE", 2940.0, exp_pos, 32.0, 1, 500, 0.24, 0.35, 0.002, -1.0, 1.5),
            OptionLeg("BUY", "CE", 2900.0, exp_pos, 60.0, 1, 500, 0.24, 0.55, 0.002, -1.2, 1.8),
        ],
        net_debit_credit_per_share=28.0,
        net_cashflow_inr=-14000.0,
        max_profit_inr=6000.0,
        max_loss_inr=14000.0,
        breakevens=[2928.0],
        pop_pct=46.0,
        risk_reward=0.43,
        net_delta=0.2,
        net_theta_inr=-100.0,
        net_vega_inr=150.0,
        est_margin_inr=14700.0,
    )

    staged = stager.stage_option_strategy("RELIANCE", strat)
    assert [s.transaction_type for s in staged] == ["BUY", "SELL"]
    assert [s.tradingsymbol for s in staged] == [
        "RELIANCE26DEC2900CE",
        "RELIANCE26DEC2940CE",
    ]
    assert [s.quantity for s in staged] == [500, 500]

    # Basket margin check
    assert stager.estimate_basket_margin(staged) == 42_500.0

    # Dry run NEVER calls kite.place_order
    dry_receipts = stager.execute_staged_orders(staged, dry_run=True, confirmed=False, live_armed=False)
    assert len(dry_receipts) == 2
    assert all(r.status == "DRY_RUN" for r in dry_receipts)
    assert kite.placed_orders == []

    # Live run without both safety gates MUST raise OrderSafetyError
    with pytest.raises(OrderSafetyError):
        stager.execute_staged_orders(staged, dry_run=False, confirmed=True, live_armed=False)
    with pytest.raises(OrderSafetyError):
        stager.execute_staged_orders(staged, dry_run=False, confirmed=False, live_armed=True)
    assert kite.placed_orders == []

    # Live run with both safety gates executes BUY before SELL
    live_receipts = stager.execute_staged_orders(staged, dry_run=False, confirmed=True, live_armed=True)
    assert [r.order_id for r in live_receipts] == ["ORD_1", "ORD_2"]
    assert [o["transaction_type"] for o in kite.placed_orders] == ["BUY", "SELL"]
    assert [o["tradingsymbol"] for o in kite.placed_orders] == [
        "RELIANCE26DEC2900CE",
        "RELIANCE26DEC2940CE",
    ]


def test_kite_order_stager_stages_futures_trade_plan() -> None:
    kite = _FakeTradingKite()
    directory = _directory()
    stager = KiteOrderStager(kite, directory)
    meta = StockMeta("RELIANCE", "RELIANCE.NS", "Reliance", "Energy", 500, 20.0)
    plan = TradePlan("LONG", 2890.0, 2905.0, 2840.0, 2990.0, 3050.0, 1.8, 500, 1_450_000.0, 319_000.0, 2, 20_000.0)

    fut_orders = stager.stage_futures_plan(meta, plan)
    assert len(fut_orders) == 1
    assert fut_orders[0].tradingsymbol == "RELIANCE26DECFUT"
    assert fut_orders[0].transaction_type == "BUY"
    assert fut_orders[0].quantity == 1000


def test_kite_order_stager_matches_holiday_shifted_and_synthetic_expiries() -> None:
    kite = _FakeTradingKite()
    directory = _directory()
    exp_pos = directory.positional_expiry("RELIANCE", min_dte=7)
    assert exp_pos is not None
    stager = KiteOrderStager(kite, directory)

    # Synthetic / holiday-shifted expiry differs by 2 days from Kite's actual NFO expiry
    shifted_exp = exp_pos - timedelta(days=2)
    strat = OptionStrategy(
        name="Bull Call Spread",
        bias="Bullish",
        rationale="Holiday-shifted or synthetic expiry resolution test",
        legs=[
            OptionLeg("SELL", "CE", 2940.0, shifted_exp, 32.0, 1, 500, 0.24, 0.35, 0.002, -1.0, 1.5),
            OptionLeg("BUY", "CE", 2900.0, shifted_exp, 60.0, 1, 500, 0.24, 0.55, 0.002, -1.2, 1.8),
        ],
        net_debit_credit_per_share=28.0,
        net_cashflow_inr=-14000.0,
        max_profit_inr=6000.0,
        max_loss_inr=14000.0,
        breakevens=[2928.0],
        pop_pct=46.0,
        risk_reward=0.43,
        net_delta=0.2,
        net_theta_inr=-100.0,
        net_vega_inr=150.0,
        est_margin_inr=14700.0,
    )

    staged = stager.stage_option_strategy("RELIANCE", strat)
    assert [s.transaction_type for s in staged] == ["BUY", "SELL"]
    assert [s.tradingsymbol for s in staged] == [
        "RELIANCE26DEC2900CE",
        "RELIANCE26DEC2940CE",
    ]


def test_kite_publisher_payload_orders_buy_first_and_builds_valid_post_form_html() -> None:
    orders = [
        StagedOrder("RELIANCE26DEC2940CE", "NFO", "SELL", 500, "LIMIT", 32.0, "NRML"),
        StagedOrder("RELIANCE26DEC2900CE", "NFO", "BUY", 500, "LIMIT", 60.0, "NRML"),
    ]
    payload = build_kite_publisher_payload(orders)
    assert [p["transaction_type"] for p in payload] == ["BUY", "SELL"]
    assert payload[0]["tradingsymbol"] == "RELIANCE26DEC2900CE"
    assert payload[0]["variety"] == "regular"
    assert payload[0]["exchange"] == "NFO"
    assert payload[0]["product"] == "NRML"
    assert payload[0]["readonly"] is False
    assert payload[0]["price"] == 60.0

    # Enforce 10-order Kite Publisher limit
    many = [
        StagedOrder(f"SYM{i}", "NFO", "BUY", 100, "MARKET", 0.0, "NRML") for i in range(15)
    ]
    assert len(build_kite_publisher_payload(many)) == 10

    page = build_kite_publisher_form_html("my_api_key", orders, "Open in Kite ↗")
    assert f"action='{KITE_PUBLISHER_BASKET_URL}'" in page
    assert "method='post'" in page
    assert "target='_blank'" in page
    assert "name='api_key' value='my_api_key'" in page
    assert "&quot;tradingsymbol&quot;: &quot;RELIANCE26DEC2900CE&quot;" in page


def test_stage_orders_fallback_formats_nse_nfo_symbols() -> None:
    exp = date(2026, 12, 29)
    strat = OptionStrategy(
        name="Covered Call",
        bias="Neutral to Bullish",
        rationale="Fallback symbol formatting",
        legs=[
            OptionLeg("SELL", "CE", 2940.0, exp, 32.0, 1, 500, 0.24, 0.35, 0.002, -1.0, 1.5),
            OptionLeg("BUY", "EQ", 2900.0, exp, 2900.0, 1, 500, 0.0, 1.0, 0.0, 0.0, 0.0),
        ],
        net_debit_credit_per_share=0.0,
        net_cashflow_inr=0.0,
        max_profit_inr=None,
        max_loss_inr=None,
        breakevens=[],
        pop_pct=65.0,
        risk_reward=None,
        net_delta=0.65,
        net_theta_inr=50.0,
        net_vega_inr=-10.0,
        est_margin_inr=100_000.0,
    )
    fallback = stage_orders_fallback("RELIANCE", strat)
    assert [o.transaction_type for o in fallback] == ["BUY", "SELL"]
    assert fallback[0].exchange == "NSE"
    assert fallback[0].product == "CNC"
    assert fallback[0].tradingsymbol == "RELIANCE"
    assert fallback[1].exchange == "NFO"
    assert fallback[1].tradingsymbol == "RELIANCE26DEC2940CE"

    meta = StockMeta("RELIANCE", "RELIANCE.NS", "Reliance", "Energy", 500, 20.0)
    plan = TradePlan("LONG", 2890.0, 2905.0, 2840.0, 2990.0, 3050.0, 1.8, 500, 1_450_000.0, 319_000.0, 2, 20_000.0)
    fut_fallback = stage_orders_fallback("RELIANCE", None, meta=meta, plan=plan)
    assert len(fut_fallback) == 1
    assert fut_fallback[0].tradingsymbol.endswith("FUT")
    assert fut_fallback[0].transaction_type == "BUY"
    assert fut_fallback[0].quantity == 1000
