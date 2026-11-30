"""Tests for the full 18-strategy Indian F&O catalog, payoff math, and Kite staging."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from fno_advisor.analytics.black_scholes import (
    DEFAULT_RISK_FREE_RATE,
    bs_price_and_greeks,
)
from fno_advisor.analytics.strategies import (
    build_strategy_catalog,
    evaluate_custom_strategy,
)
from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.universe import resolve_custom_symbols
from fno_advisor.kite.instruments import InstrumentDirectory
from fno_advisor.kite.orders import KiteOrderStager
from fno_advisor.models import OptionLeg
from fno_advisor.scanner import ScanConfig, scan_universe
from fno_advisor.ui.charts import payoff_chart


def _leg(
    action: str,
    opt_type: str,
    strike: float,
    premium: float,
    expiry: date | None = None,
    delta: float = 0.0,
) -> OptionLeg:
    return OptionLeg(
        action=action,  # type: ignore[arg-type]
        option_type=opt_type,  # type: ignore[arg-type]
        strike=strike,
        expiry=expiry or date(2026, 12, 29),
        premium=premium,
        lots=1,
        lot_size=100,
        iv=0.22,
        delta=delta,
        gamma=0.0,
        theta=0.0,
        vega=0.0,
    )


def test_hand_worked_linear_and_equity_hedge_strategies() -> None:
    # 1. Long Futures @ 1000
    lf = evaluate_custom_strategy(
        "Long Futures",
        "Bullish",
        [_leg("BUY", "FUT", 1000.0, 1000.0, delta=1.0)],
        spot=995.0,
        dte=20,
    )
    assert lf.max_profit_inr is None
    assert lf.max_loss_inr == 100_000.0
    assert lf.breakevens == [1000.0]
    assert lf.net_delta == 1.0
    assert 40.0 <= lf.pop_pct <= 60.0

    # 2. Short Futures @ 1000 -> bounded max profit at S=0 (1000*100 = 100,000), unlimited upside loss
    sf = evaluate_custom_strategy(
        "Short Futures",
        "Bearish",
        [_leg("SELL", "FUT", 1000.0, 1000.0, delta=1.0)],
        spot=1005.0,
        dte=20,
    )
    assert sf.max_profit_inr == 100_000.0
    assert sf.max_loss_inr is None
    assert sf.breakevens == [1000.0]
    assert sf.net_delta == -1.0

    # 3. Covered Call: Buy EQ @ 1000, Sell 1050 CE @ 20
    # BE = 1000 - 20 = 980; Max Profit = (1050 - 1000 + 20) * 100 = 7000
    cc = evaluate_custom_strategy(
        "Covered Call",
        "Bullish",
        [_leg("BUY", "EQ", 1000.0, 1000.0, delta=1.0), _leg("SELL", "CE", 1050.0, 20.0, delta=0.35)],
        spot=1000.0,
        dte=20,
    )
    assert cc.breakevens == [980.0]
    assert cc.max_profit_inr == 7000.0
    assert cc.max_loss_inr is not None and cc.max_loss_inr > 0

    # 4. Protective Put: Buy EQ @ 1000, Buy 960 PE @ 15
    # BE = 1000 + 15 = 1015; Max Loss = (1000 - 960 + 15) * 100 = 5500; Max Profit = Unlimited
    pp = evaluate_custom_strategy(
        "Protective Put",
        "Bullish",
        [_leg("BUY", "EQ", 1000.0, 1000.0, delta=1.0), _leg("BUY", "PE", 960.0, 15.0, delta=-0.30)],
        spot=1000.0,
        dte=20,
    )
    assert pp.breakevens == [1015.0]
    assert pp.max_loss_inr == 5500.0
    assert pp.max_profit_inr is None


def test_hand_worked_straddles_strangles_and_iron_fly() -> None:
    # Long Straddle: Buy 1000 CE @ 35 + Buy 1000 PE @ 30 -> cost 65/sh = 6500, BEs = [935, 1065]
    ls = evaluate_custom_strategy(
        "Long Straddle",
        "Neutral",
        [_leg("BUY", "CE", 1000.0, 35.0, delta=0.5), _leg("BUY", "PE", 1000.0, 30.0, delta=-0.5)],
        spot=1000.0,
        dte=20,
    )
    assert ls.max_loss_inr == 6500.0
    assert ls.max_profit_inr is None
    assert ls.breakevens == [935.0, 1065.0]

    # Short Straddle: Sell 1000 CE @ 35 + Sell 1000 PE @ 30 -> Max profit = 6500, Max loss = Unlimited
    ss = evaluate_custom_strategy(
        "Short Straddle",
        "Neutral",
        [_leg("SELL", "CE", 1000.0, 35.0, delta=0.5), _leg("SELL", "PE", 1000.0, 30.0, delta=-0.5)],
        spot=1000.0,
        dte=20,
    )
    assert ss.max_profit_inr == 6500.0
    assert ss.max_loss_inr is None
    assert ss.breakevens == [935.0, 1065.0]

    # Short Strangle: Sell 1050 CE @ 18 + Sell 950 PE @ 16 -> credit 34/sh = 3400, BEs = [916, 1084]
    sst = evaluate_custom_strategy(
        "Short Strangle",
        "Neutral",
        [_leg("SELL", "CE", 1050.0, 18.0), _leg("SELL", "PE", 950.0, 16.0)],
        spot=1000.0,
        dte=20,
    )
    assert sst.max_profit_inr == 3400.0
    assert sst.max_loss_inr is None
    assert sst.breakevens == [916.0, 1084.0]

    # Iron Fly: Buy 900 PE @ 5, Sell 1000 PE @ 30, Sell 1000 CE @ 35, Buy 1100 CE @ 6
    # Credit = (30 + 35 - 5 - 6) = 54/sh = 5400; Wing width = 100 -> Max Loss = 4600; BEs = [946, 1054]
    ifly = evaluate_custom_strategy(
        "Iron Fly (Butterfly)",
        "Neutral",
        [
            _leg("BUY", "PE", 900.0, 5.0),
            _leg("SELL", "PE", 1000.0, 30.0),
            _leg("SELL", "CE", 1000.0, 35.0),
            _leg("BUY", "CE", 1100.0, 6.0),
        ],
        spot=1000.0,
        dte=20,
    )
    assert ifly.max_profit_inr == 5400.0
    assert ifly.max_loss_inr == 4600.0
    assert ifly.breakevens == [946.0, 1054.0]


def test_calendar_spread_evaluation_and_payoff_curve() -> None:
    near_exp = date(2026, 12, 29)
    far_exp = date(2027, 1, 26)
    spot = 1000.0
    near_px = bs_price_and_greeks(spot, 1000.0, 20 / 365, DEFAULT_RISK_FREE_RATE, 0.22, "CE").price
    far_px = bs_price_and_greeks(spot, 1000.0, 48 / 365, DEFAULT_RISK_FREE_RATE, 0.22, "CE").price

    cal = evaluate_custom_strategy(
        "Calendar Spread",
        "Neutral",
        [
            _leg("SELL", "CE", 1000.0, round(near_px, 2), expiry=near_exp, delta=0.52),
            _leg("BUY", "CE", 1000.0, round(far_px, 2), expiry=far_exp, delta=0.55),
        ],
        spot=spot,
        dte=20,
    )
    assert cal.eval_expiry == near_exp
    assert cal.max_profit_inr is not None and cal.max_profit_inr > 0
    assert cal.max_loss_inr is not None and cal.max_loss_inr > 0
    assert len(cal.breakevens) == 2
    fig = payoff_chart(cal, spot, 20, atm_iv=0.22)
    assert len(fig.data) >= 4


def test_build_strategy_catalog_produces_all_18_strategies_with_metadata_and_charts() -> None:
    rel_meta = resolve_custom_symbols("RELIANCE")[0]
    res = scan_universe(DemoProvider(), [rel_meta], ScanConfig())
    rec = res.recommendations[0]

    catalog = build_strategy_catalog(
        rec.meta,
        rec.option_chain,
        rec.derivatives,
        max_risk_inr=rec.trade_plan.max_risk_inr,
    )
    names = {s.name for s in catalog}
    expected_names = {
        "Long Futures",
        "Short Futures",
        "Long Call (OTM)",
        "Long Put (OTM)",
        "Covered Call",
        "Protective Put",
        "Bull Call Spread (Debit)",
        "Bear Put Spread (Debit)",
        "Bull Put Spread (Credit)",
        "Bear Call Spread (Credit)",
        "Long Straddle",
        "Long Strangle",
        "Short Straddle",
        "Short Strangle",
        "Iron Condor",
        "Iron Fly (Butterfly)",
        "Calendar Spread",
        "Expiry-Day Option Selling / Scalping",
    }
    assert expected_names.issubset(names)
    assert len(catalog) == 18

    by_name = {s.name: s for s in catalog}
    assert any("unlimited" in w.lower() for w in by_name["Short Straddle"].warnings)
    assert any("sebi" in w.lower() or "gamma" in w.lower() for w in by_name["Expiry-Day Option Selling / Scalping"].warnings)

    for strat in catalog:
        assert strat.market_view
        assert strat.how_it_works
        assert strat.typical_pop
        assert strat.risk_reward_shape
        fig = payoff_chart(strat, rec.option_chain.spot, rec.option_chain.dte, atm_iv=rec.derivatives.atm_iv)
        assert len(fig.data) >= 3


def test_kite_order_stager_supports_covered_call_and_futures_from_catalog() -> None:
    exp_pos = date.today() + timedelta(days=24)
    nse = [{"instrument_token": 738561, "tradingsymbol": "RELIANCE", "name": "RELIANCE", "segment": "NSE"}]
    nfo = [
        {"instrument_token": 990002, "tradingsymbol": "RELIANCE26DECFUT", "name": "RELIANCE", "expiry": exp_pos, "strike": 0.0, "lot_size": 500, "instrument_type": "FUT"},
        {"instrument_token": 991002, "tradingsymbol": "RELIANCE26DEC2940CE", "name": "RELIANCE", "expiry": exp_pos, "strike": 2940.0, "lot_size": 500, "instrument_type": "CE"},
    ]
    directory = InstrumentDirectory(nse, nfo)
    stager = KiteOrderStager(kite_client=None, directory=directory)

    cc = evaluate_custom_strategy(
        "Covered Call",
        "Bullish",
        [
            OptionLeg("BUY", "EQ", 2900.0, exp_pos, 2900.0, 1, 500, 0.22, 1.0, 0.0, 0.0, 0.0),
            OptionLeg("SELL", "CE", 2940.0, exp_pos, 32.0, 1, 500, 0.22, 0.35, 0.002, -1.0, 1.5),
        ],
        spot=2900.0,
        dte=24,
    )
    staged_cc = stager.stage_option_strategy("RELIANCE", cc)
    assert [(o.exchange, o.tradingsymbol, o.transaction_type, o.product) for o in staged_cc] == [
        ("NSE", "RELIANCE", "BUY", "CNC"),
        ("NFO", "RELIANCE26DEC2940CE", "SELL", "NRML"),
    ]

    lf = evaluate_custom_strategy(
        "Long Futures",
        "Bullish",
        [OptionLeg("BUY", "FUT", 2912.0, exp_pos, 2912.0, 1, 500, 0.22, 1.0, 0.0, 0.0, 0.0)],
        spot=2900.0,
        dte=24,
    )
    staged_lf = stager.stage_option_strategy("RELIANCE", lf)
    assert [(o.exchange, o.tradingsymbol, o.transaction_type, o.product) for o in staged_lf] == [
        ("NFO", "RELIANCE26DECFUT", "BUY", "NRML"),
    ]


def test_strategy_fit_score_ranks_aligned_strategies_above_opposite_and_expiry_scalping() -> None:
    rel_meta = resolve_custom_symbols("RELIANCE")[0]
    res = scan_universe(DemoProvider(), [rel_meta], ScanConfig(capital_inr=1_000_000.0))
    rec = res.recommendations[0]
    rec.derivatives.iv_regime = "Normal"

    catalog = build_strategy_catalog(
        rec.meta,
        rec.option_chain,
        rec.derivatives,
        max_risk_inr=rec.trade_plan.max_risk_inr,
        stock_bias="Bullish",
        conviction_score=80.0,
        adx14=28.0,
        capital_inr=1_000_000.0,
    )
    scores = [s.fit_score for s in catalog]
    assert all(0.0 <= sc <= 100.0 for sc in scores)
    assert scores == sorted(scores, reverse=True)

    by_name = {s.name: s for s in catalog}
    assert by_name["Bull Call Spread (Debit)"].fit_score > by_name["Bear Put Spread (Debit)"].fit_score
    assert by_name["Long Futures"].fit_score > by_name["Short Futures"].fit_score
    assert by_name["Bull Put Spread (Credit)"].fit_score > by_name["Expiry-Day Option Selling / Scalping"].fit_score
