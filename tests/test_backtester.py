"""Tests for CHOP/ER regime detection, TradingView-inspired triggers, and backtester."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from fno_advisor.analytics.backtester import buy_and_hold_curve, run_strategy_backtest_suite
from fno_advisor.analytics.strategies import build_strategy_catalog
from fno_advisor.analytics.technicals import compute_technicals
from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.universe import resolve_custom_symbols
from fno_advisor.scanner import ScanConfig, scan_universe
from fno_advisor.ui.charts import backtest_equity_chart


def _trending_ohlcv(bars: int = 160) -> pd.DataFrame:
    dates = pd.bdate_range(end=date.today(), periods=bars)
    close = np.linspace(1000.0, 1450.0, bars) + np.sin(np.arange(bars) * 0.15) * 3.0
    high = close + 8.0
    low = close - 7.0
    op = np.roll(close, 1)
    op[0] = close[0] - 2.0
    # Final bar: wide-range bullish Impulse Breakout above prior 20d high
    low[-1] = close[-2] - 2.0
    close[-1] = float(high[-22:-1].max()) + 30.0
    high[-1] = close[-1] + 4.0
    vol = np.full(bars, 1_000_000.0)
    vol[-1] = 2_200_000.0
    return pd.DataFrame({"Open": op, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def _choppy_ohlcv(bars: int = 160) -> pd.DataFrame:
    dates = pd.bdate_range(end=date.today(), periods=bars)
    close = 1000.0 + np.sin(np.arange(bars) * 1.1) * 28.0
    high = close + 18.0
    low = close - 18.0
    op = np.roll(close, 1)
    op[0] = close[0]
    vol = np.full(bars, 800_000.0)
    return pd.DataFrame({"Open": op, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def test_chop_er_and_impulse_breakout_trigger_separate_trend_from_chop() -> None:
    trend_tech = compute_technicals(_trending_ohlcv())
    chop_tech = compute_technicals(_choppy_ohlcv())

    assert trend_tech.chop14 < 42.0
    assert trend_tech.efficiency_ratio > 0.50
    assert trend_tech.entry_trigger == "Impulse Breakout"
    assert trend_tech.ut_bot_trend == "Bullish"

    assert chop_tech.chop14 > 58.0
    assert chop_tech.efficiency_ratio < 0.20
    assert chop_tech.entry_trigger == "Choppy / Range"


def test_strategy_fit_score_adapts_to_chop_vs_clean_trend_regime() -> None:
    rel_meta = resolve_custom_symbols("RELIANCE")[0]
    rec = scan_universe(DemoProvider(), [rel_meta], ScanConfig(capital_inr=1_000_000.0)).recommendations[0]
    rec.derivatives.iv_regime = "Normal"

    clean_cat = {
        s.name: s.fit_score
        for s in build_strategy_catalog(
            rec.meta,
            rec.option_chain,
            rec.derivatives,
            stock_bias="Bullish",
            conviction_score=80.0,
            adx14=32.0,
            capital_inr=1_000_000.0,
            chop14=34.0,
            efficiency_ratio=0.45,
            entry_trigger="Impulse Breakout",
        )
    }
    chop_cat = {
        s.name: s.fit_score
        for s in build_strategy_catalog(
            rec.meta,
            rec.option_chain,
            rec.derivatives,
            stock_bias="Neutral",
            conviction_score=55.0,
            adx14=15.0,
            capital_inr=1_000_000.0,
            chop14=66.0,
            efficiency_ratio=0.12,
            entry_trigger="Choppy / Range",
        )
    }
    assert clean_cat["Long Futures"] > chop_cat["Long Futures"]
    assert chop_cat["Iron Condor"] > clean_cat["Iron Condor"]


def test_run_strategy_backtest_suite_and_chart_build_valid_metrics() -> None:
    rel_meta = resolve_custom_symbols("RELIANCE")[0]
    ohlcv = DemoProvider().fetch_ohlcv_batch([rel_meta])["RELIANCE"]

    results = run_strategy_backtest_suite("RELIANCE", ohlcv, initial_capital=500_000.0, risk_pct=2.0)
    assert len(results) == 4
    names = {r.strategy_name for r in results}
    assert {
        "Upgraded F&O Swing (EMA + CHOP/ER)",
        "Tide Rider (HA Pullback + Trail)",
        "Impulse Breakout (TradeIQ)",
        "UT Bot + CHOP Filter (MKB)",
    } == names

    for res in results:
        assert res.max_drawdown_pct >= 0.0
        assert 0.0 <= res.win_rate_pct <= 100.0
        assert res.profit_factor >= 0.0
        assert len(res.equity_curve) > 20
        assert np.isfinite(res.equity_curve).all()

    bh = buy_and_hold_curve(ohlcv, initial_capital=500_000.0)
    fig = backtest_equity_chart(results, benchmark=bh)
    assert len(fig.data) == 5
