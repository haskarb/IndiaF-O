"""Tests for the Exit / Hold quantitative position manager."""

from __future__ import annotations

from datetime import date, timedelta

from fno_advisor.analytics.position_manager import (
    evaluate_kite_positions,
    evaluate_manual_position,
    evaluate_paper_trades,
    parse_nfo_tradingsymbol,
)
from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.universe import get_preset_metas
from fno_advisor.kite.portfolio import KiteHolding, KitePosition
from fno_advisor.models import NewsItem, NewsSnapshot, StockRecommendation
from fno_advisor.scanner import ScanConfig, scan_universe
from fno_advisor.storage.trade_log import TradeEntry


def _demo_rec_map() -> dict[str, StockRecommendation]:
    metas = get_preset_metas("Top 15 Liquid F&O")
    res = scan_universe(DemoProvider(), metas, ScanConfig())
    return {r.meta.symbol: r for r in res.recommendations}


def test_parse_nfo_tradingsymbol_handles_monthly_futures_options_weekly_and_equity() -> None:
    sym, itype, strike, exp = parse_nfo_tradingsymbol("RELIANCE26DECFUT", "NFO")
    assert (sym, itype, strike) == ("RELIANCE", "FUT", 0.0)
    assert exp == date(2026, 12, 29)

    sym2, itype2, strike2, exp2 = parse_nfo_tradingsymbol("RELIANCE26DEC2900CE", "NFO")
    assert (sym2, itype2, strike2) == ("RELIANCE", "CE", 2900.0)
    assert exp2 == date(2026, 12, 29)

    sym3, itype3, strike3, exp3 = parse_nfo_tradingsymbol("NIFTY26D0824500PE", "NFO")
    assert (sym3, itype3, strike3) == ("NIFTY", "PE", 24500.0)
    assert exp3 == date(2026, 12, 8)

    sym4, itype4, strike4, exp4 = parse_nfo_tradingsymbol("INFY", "NSE")
    assert (sym4, itype4, strike4, exp4) == ("INFY", "EQ", 0.0, None)


def test_evaluate_kite_positions_groups_bull_call_spread_books_profit_and_orders_buy_to_close_first() -> None:
    rec_map = _demo_rec_map()
    bull_sym = next(
        (s for s, r in rec_map.items() if r.signal in ("BUY", "STRONG BUY")),
        next(iter(rec_map.keys())),
    )
    rec = rec_map[bull_sym]
    exp = date.today() + timedelta(days=20)
    ym = exp.strftime("%y%b").upper()

    # Bull Call Spread entered at net debit 40 (60 - 20), now up to 68 (108 - 40 -> +70% gain)
    positions = [
        KitePosition(
            tradingsymbol=f"{bull_sym}{ym}{int(rec.technicals.spot)}CE",
            exchange="NFO",
            product="NRML",
            quantity=500,
            average_price=60.0,
            last_price=108.0,
            pnl=24_000.0,
            m2m=24_000.0,
        ),
        KitePosition(
            tradingsymbol=f"{bull_sym}{ym}{int(rec.technicals.spot + 100)}CE",
            exchange="NFO",
            product="NRML",
            quantity=-500,
            average_price=20.0,
            last_price=40.0,
            pnl=-10_000.0,
            m2m=-10_000.0,
        ),
    ]
    advices = evaluate_kite_positions(positions, holdings=[], rec_by_symbol=rec_map)
    assert len(advices) == 1
    adv = advices[0]
    assert adv.strategy_name == "Bull Call Spread"
    assert adv.structure_type == "Debit"
    assert adv.action == "BOOK PROFIT"
    # BUY-to-close short CE leg MUST come before SELL-to-close long CE leg
    assert [o.transaction_type for o in adv.exit_orders] == ["BUY", "SELL"]


def test_evaluate_kite_positions_flags_exit_now_on_expiry_week_short_or_thesis_reversal() -> None:
    rec_map = _demo_rec_map()
    bear_rec = next(
        (r for r in rec_map.values() if r.signal in ("SELL / SHORT", "STRONG SHORT")),
        next(iter(rec_map.values())),
    )
    bear_rec.signal = "STRONG SHORT"
    sym = bear_rec.meta.symbol
    exp_near = date(2026, 12, 29)

    positions = [
        KitePosition(
            tradingsymbol=f"{sym}26DECFUT",
            exchange="NFO",
            product="NRML",
            quantity=500,  # Long Futures while live signal is STRONG SHORT
            average_price=bear_rec.technicals.spot * 1.04,
            last_price=bear_rec.technicals.spot,
            pnl=-25_000.0,
            m2m=-25_000.0,
        )
    ]
    # Test with ref_date 1 day before expiry as well
    advices = evaluate_kite_positions(
        positions, holdings=[], rec_by_symbol={sym: bear_rec}, ref_date=exp_near - timedelta(days=1)
    )
    assert advices[0].strategy_name == "Long Futures"
    assert advices[0].action == "EXIT NOW"
    assert advices[0].thesis_status == "Invalidated"


def test_evaluate_kite_positions_recognizes_iron_condor_and_covered_call() -> None:
    rec_map = _demo_rec_map()
    sym = "RELIANCE"
    rec = rec_map[sym]
    rec.technicals.adx14 = 17.5
    spot = rec.technicals.spot

    ic_positions = [
        KitePosition(f"{sym}26DEC{int(spot - 120)}PE", "NFO", "NRML", 500, 12.0, 4.0, 4000.0, 4000.0),
        KitePosition(f"{sym}26DEC{int(spot - 60)}PE", "NFO", "NRML", -500, 28.0, 10.0, 9000.0, 9000.0),
        KitePosition(f"{sym}26DEC{int(spot + 60)}CE", "NFO", "NRML", -500, 26.0, 12.0, 7000.0, 7000.0),
        KitePosition(f"{sym}26DEC{int(spot + 120)}CE", "NFO", "NRML", 500, 10.0, 5.0, 2500.0, 2500.0),
    ]
    ic_adv = evaluate_kite_positions(ic_positions, holdings=[], rec_by_symbol=rec_map, ref_date=date(2026, 12, 10))
    assert ic_adv[0].strategy_name == "Iron Condor"
    assert ic_adv[0].action == "BOOK PROFIT"
    assert [o.transaction_type for o in ic_adv[0].exit_orders][:2] == ["BUY", "BUY"]

    # Covered call pairs CNC holding + short OTM call; exit_orders closes only the F&O leg
    cc_positions = [
        KitePosition(f"{sym}26DEC{int(spot + 80)}CE", "NFO", "NRML", -500, 24.0, 22.0, 1000.0, 1000.0),
    ]
    cc_holdings = [KiteHolding(sym, 500, spot * 0.99, spot, 5000.0)]
    cc_adv = evaluate_kite_positions(cc_positions, holdings=cc_holdings, rec_by_symbol=rec_map, ref_date=date(2026, 12, 10))
    assert cc_adv[0].strategy_name == "Covered Call"
    assert len(cc_adv[0].exit_orders) == 1
    assert cc_adv[0].exit_orders[0].transaction_type == "BUY"


def test_evaluate_paper_trades_triggers_exit_on_stop_loss_and_book_profit_on_target() -> None:
    rec_map = _demo_rec_map()
    sym = "INFY"
    rec = rec_map[sym]
    spot = rec.technicals.spot

    stop_trade = TradeEntry.create(
        symbol=sym,
        trade_type="Stock/Futures",
        bias="Bullish",
        summary="LONG 1 lot(s)",
        entry_ref=f"₹{spot * 1.05:,.1f} – ₹{spot * 1.06:,.1f}",
        stop_loss=spot * 1.02,  # Spot is below stop-loss -> EXIT NOW
        target=spot * 1.15,
        status="Paper Open",
    )
    tgt_trade = TradeEntry.create(
        symbol=sym,
        trade_type="Stock/Futures",
        bias="Bullish",
        summary="LONG 1 lot(s)",
        entry_ref=f"₹{spot * 0.90:,.1f} – ₹{spot * 0.92:,.1f}",
        stop_loss=spot * 0.85,
        target=spot * 0.99,  # Spot exceeded target -> BOOK PROFIT
        status="Paper Open",
    )
    advices = evaluate_paper_trades([stop_trade, tgt_trade], rec_by_symbol=rec_map)
    assert len(advices) == 2
    assert advices[0].action == "EXIT NOW"
    assert advices[1].action == "BOOK PROFIT"


def test_evaluate_manual_position_flags_earnings_risk_and_recommends_hold_when_intact() -> None:
    rec_map = _demo_rec_map()
    sym = next(iter(rec_map.keys()))
    rec = rec_map[sym]
    rec.signal = "BUY"
    rec.score.total_score = 76.0
    rec.technicals.trend_state = "Uptrend"
    rec.news = NewsSnapshot(
        symbol=sym,
        items=[],
        sentiment_score=0.2,
        sentiment_label="Positive",
        upcoming_earnings_date=date.today() + timedelta(days=20),
        days_to_earnings=20,
        source="live",
    )

    hold_adv = evaluate_manual_position(
        underlying=sym,
        strategy_name="Bull Call Spread",
        entry_price=50.0,
        current_price=56.0,
        quantity=500,
        dte=18,
        rec=rec,
    )
    assert hold_adv.action == "HOLD"
    assert hold_adv.thesis_status == "Intact"

    # Imminent earnings (2 days) on a Credit spread flags BOOK PROFIT / EXIT NOW
    rec.news.days_to_earnings = 2
    earn_adv = evaluate_manual_position(
        underlying=sym,
        strategy_name="Bull Put Spread",
        entry_price=30.0,
        current_price=24.0,
        quantity=500,
        dte=18,
        rec=rec,
    )
    assert earn_adv.action == "BOOK PROFIT"
    assert any("earnings" in w.lower() for w in earn_adv.warnings)
