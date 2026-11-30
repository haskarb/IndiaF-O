"""Tests for upgraded Plotly visualization builders across all chart modes."""

from __future__ import annotations

from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.universe import get_preset_metas
from fno_advisor.scanner import ScanConfig, scan_universe
from fno_advisor.ui.charts import (
    candlestick_chart,
    oi_buildup_scatter,
    oi_profile_chart,
    payoff_chart,
    score_breakdown_chart,
    sector_rotation_chart,
)


def test_all_plotly_visualizers_build_clean_figures() -> None:
    metas = get_preset_metas("Top 15 Liquid F&O")
    result = scan_universe(DemoProvider(), metas, ScanConfig())
    recs = result.recommendations
    sample = recs[0]

    assert len(result.regime.nifty_sparkline) == 30

    c_fig = candlestick_chart(sample, lookback_bars=60)
    assert len(c_fig.data) >= 7  # Donchian hi/lo, candlestick, 3 EMAs, volume, RSI

    for mode in ("total_oi", "change_oi", "iv_smile"):
        oi_fig = oi_profile_chart(sample, mode=mode)  # type: ignore[arg-type]
        assert len(oi_fig.data) == 2

    strat = sample.strategies[0]
    p_fig = payoff_chart(strat, sample.option_chain.spot, sample.option_chain.dte, atm_iv=sample.derivatives.atm_iv)
    assert len(p_fig.data) >= 4

    sc_fig = oi_buildup_scatter(recs)
    assert len(sc_fig.data) >= 1

    sb_fig = score_breakdown_chart(sample.score)
    assert len(sb_fig.data) == 2

    sec_fig = sector_rotation_chart(recs)
    assert len(sec_fig.data) == 1
