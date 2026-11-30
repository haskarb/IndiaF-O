"""Tests for institutional Quant Lab: stat-arb pairs, Hurst, factors, correlation, and Monte Carlo."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from fno_advisor.analytics.quant import (
    compute_correlation_matrix,
    compute_hurst_exponent,
    compute_quant_factors,
    scan_stat_arb_pairs,
    simulate_strategy_monte_carlo,
)
from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.universe import get_preset_metas, resolve_custom_symbols
from fno_advisor.scanner import ScanConfig, scan_universe
from fno_advisor.ui.charts import (
    correlation_heatmap_chart,
    monte_carlo_pnl_chart,
    pair_spread_zscore_chart,
)


def _demo_recs():
    metas = get_preset_metas("Top 15 Liquid F&O")[:8]
    return scan_universe(DemoProvider(), metas, ScanConfig()).recommendations


def test_hurst_exponent_distinguishes_trending_from_mean_reverting_series() -> None:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range(end=date.today(), periods=200)
    # Persistent random walk with strong drift -> H > 0.55
    trend = pd.Series(1000.0 * np.exp(np.cumsum(0.004 + 0.005 * rng.standard_normal(200))), index=idx)
    # Tightly mean-reverting series around 1000 -> H < 0.45
    mr = pd.Series(1000.0 + np.sin(np.arange(200) * 1.3) * 20.0 + rng.normal(0, 2.0, 200), index=idx)

    assert compute_hurst_exponent(trend) > 0.55
    assert compute_hurst_exponent(mr) < 0.45


def test_scan_stat_arb_pairs_detects_diverged_cointegrated_pair_and_builds_chart() -> None:
    recs = _demo_recs()[:2]
    rec_a, rec_b = recs[0], recs[1]
    rec_a.meta = resolve_custom_symbols("HDFCBANK")[0]
    rec_b.meta = resolve_custom_symbols("ICICIBANK")[0]

    rng = np.random.default_rng(11)
    idx = rec_a.ohlcv.index
    n = len(idx)
    base_b = 1000.0 * np.exp(np.cumsum(0.0005 + 0.012 * rng.standard_normal(n)))
    # Cointegrated spread that pulls down sharply on the last bar -> LONG A / SHORT B
    spread_noise = rng.normal(0.0, 0.012, n)
    for t in range(1, n):
        spread_noise[t] = 0.55 * spread_noise[t - 1] + spread_noise[t]
    spread_noise[-1] -= 0.055  # -3 sigma dislocation
    price_a = base_b * 1.2 * np.exp(spread_noise)

    rec_a.ohlcv = rec_a.ohlcv.copy()
    rec_b.ohlcv = rec_b.ohlcv.copy()
    rec_a.ohlcv["Close"] = price_a
    rec_b.ohlcv["Close"] = base_b

    pairs = scan_stat_arb_pairs([rec_a, rec_b], window=60)
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.correlation_60d > 0.45
    assert pair.adf_tstat < -2.0
    assert pair.z_score <= -1.8
    assert pair.signal == "LONG A / SHORT B"
    fig = pair_spread_zscore_chart(pair)
    assert len(fig.data) >= 1


def test_quant_factors_correlation_and_monte_carlo_outputs_and_charts() -> None:
    recs = _demo_recs()
    profiles = compute_quant_factors(recs, capital_inr=500_000.0)
    assert len(profiles) == len(recs)
    assert [p.quant_alpha_score for p in profiles] == sorted(
        [p.quant_alpha_score for p in profiles], reverse=True
    )
    assert all(0.15 <= p.hurst <= 0.85 for p in profiles)

    corr = compute_correlation_matrix(recs, window=60)
    assert corr.shape == (len(recs), len(recs))
    assert np.isclose(np.diag(corr.values), 1.0).all()
    corr_fig = correlation_heatmap_chart(corr)
    assert len(corr_fig.data) == 1

    rec = recs[0]
    strat = rec.strategies[0]
    mc = simulate_strategy_monte_carlo(
        rec.meta.symbol,
        strat,
        spot=rec.option_chain.spot,
        dte=rec.option_chain.dte,
        vol=rec.technicals.hv20,
        paths=2000,
        capital_inr=500_000.0,
    )
    assert mc.paths_count == 2000
    assert 0.0 <= mc.sim_pop_pct <= 100.0
    assert mc.cvar_95_inr >= mc.var_95_inr
    assert 0.0 <= mc.half_kelly_pct <= 25.0
    mc_fig = monte_carlo_pnl_chart(mc)
    assert len(mc_fig.data) >= 1
