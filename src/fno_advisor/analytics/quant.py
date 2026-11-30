"""Quantitative trading analytics: Stat-Arb pairs, Hurst/Factor alpha, Monte Carlo, and correlation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd

from fno_advisor.analytics.black_scholes import leg_value_at_date
from fno_advisor.analytics.technicals import compute_hurst_exponent
from fno_advisor.models import OptionStrategy, StockRecommendation

PairSignal = Literal["LONG A / SHORT B", "SHORT A / LONG B", "WATCH", "NEUTRAL"]
HurstRegime = Literal["Trending", "Mean-Reverting", "Random Walk"]
VolEdge = Literal["Sell Vol", "Buy Vol", "Neutral"]


@dataclass
class PairStatArbResult:
    """Statistical-arbitrage pair diagnostic (OLS hedge ratio, ADF, half-life, Z-score)."""

    symbol_a: str
    symbol_b: str
    sector: str
    correlation_60d: float
    hedge_ratio: float
    z_score: float
    adf_tstat: float
    half_life_days: float
    signal: PairSignal
    lot_ratio_label: str
    spread_z_series: pd.Series
    rationale: str


@dataclass
class QuantFactorProfile:
    """Cross-sectional factor, VRP, Hurst regime, and vol-targeted sizing profile."""

    symbol: str
    sector: str
    momentum_60_5_pct: float
    vrp_pct: float
    vrp_edge: VolEdge
    zscore_20d: float
    hurst: float
    regime: HurstRegime
    quant_alpha_score: float
    vol_target_lots: int


@dataclass
class MonteCarloResult:
    """Terminal P&L distribution, tail-risk (VaR/CVaR), and Half-Kelly sizing."""

    symbol: str
    strategy_name: str
    paths_count: int
    vol_used_pct: float
    expected_value_inr: float
    median_pnl_inr: float
    sim_pop_pct: float
    var_95_inr: float
    cvar_95_inr: float
    best_5pct_inr: float
    half_kelly_pct: float
    kelly_suggested_lots: int
    pnl_samples: np.ndarray


def _adf_and_half_life(spread: pd.Series) -> tuple[float, float]:
    """OLS stationarity t-stat and Ornstein-Uhlenbeck mean-reversion half-life (days)."""
    s = spread.astype(float).dropna().to_numpy()
    if len(s) < 25:
        return 0.0, 999.0
    s_lag = s[:-1]
    ds = np.diff(s)
    n = len(ds)
    x = np.column_stack([s_lag, np.ones(n)])
    beta, _, _, _ = np.linalg.lstsq(x, ds, rcond=None)
    gamma = float(beta[0])
    resid = ds - x @ beta
    dof = max(n - 2, 1)
    sigma2 = float(np.dot(resid, resid)) / dof
    xtx_inv = np.linalg.pinv(x.T @ x)
    se_gamma = math.sqrt(max(sigma2 * float(xtx_inv[0, 0]), 1e-12))
    t_stat = gamma / se_gamma

    if -0.999 < gamma < -1e-6:
        half_life = -math.log(2.0) / math.log(1.0 + gamma)
    else:
        half_life = 999.0
    return round(float(t_stat), 2), round(float(min(half_life, 999.0)), 1)


def _format_lot_ratio(rec_a: StockRecommendation, rec_b: StockRecommendation, beta: float) -> str:
    notional_a = max(rec_a.technicals.spot * rec_a.meta.lot_size, 1.0)
    notional_b = max(rec_b.technicals.spot * rec_b.meta.lot_size, 1.0)
    raw_b = max(abs(beta) * notional_a / notional_b, 0.25)
    # Find small integer pair ratio (1..3 lots of A vs balanced lots of B)
    best_a, best_b = 1, max(1, round(raw_b))
    best_err = abs(best_b / best_a - raw_b)
    for lots_a in (1, 2, 3):
        lots_b = max(1, round(lots_a * raw_b))
        err = abs((lots_b / lots_a) - raw_b)
        if err < best_err:
            best_err = err
            best_a, best_b = lots_a, lots_b
    return f"{best_a}L {rec_a.meta.symbol} : {best_b}L {rec_b.meta.symbol}"


def _evaluate_pair(
    rec_a: StockRecommendation,
    rec_b: StockRecommendation,
    window: int = 60,
) -> PairStatArbResult | None:
    s_a = rec_a.ohlcv["Close"].astype(float)
    s_b = rec_b.ohlcv["Close"].astype(float)
    joined = pd.concat({"a": s_a, "b": s_b}, axis=1).dropna()
    if len(joined) < max(window, 60):
        return None

    tail_df = joined.tail(max(window * 2, 90))
    log_a = np.log(np.maximum(tail_df["a"].to_numpy(), 1e-6))
    log_b = np.log(np.maximum(tail_df["b"].to_numpy(), 1e-6))

    # OLS log-price hedge ratio: log(A) = beta * log(B) + alpha + eps
    x = np.column_stack([log_b, np.ones(len(log_b))])
    coef, _, _, _ = np.linalg.lstsq(x, log_a, rcond=None)
    beta = float(coef[0])
    alpha = float(coef[1])
    if beta <= 0.15 or beta >= 4.5:
        return None

    spread = pd.Series(log_a - (beta * log_b + alpha), index=tail_df.index, name="spread")
    roll_mean = spread.rolling(window, min_periods=min(window, 30)).mean()
    roll_std = spread.rolling(window, min_periods=min(window, 30)).std().replace(0.0, np.nan)
    z_series = ((spread - roll_mean) / roll_std).dropna()
    if z_series.empty:
        return None

    z_now = float(z_series.iloc[-1])
    ret_df = tail_df.pct_change().dropna().tail(window)
    corr_60 = float(ret_df["a"].corr(ret_df["b"])) if len(ret_df) >= 20 else 0.0
    if math.isnan(corr_60):
        corr_60 = 0.0

    adf_t, half_life = _adf_and_half_life(spread.tail(max(window, 90)))
    cointegrated = adf_t <= -2.0 and 0.5 <= half_life <= 40.0 and corr_60 >= 0.45

    if cointegrated and z_now <= -1.8:
        signal: PairSignal = "LONG A / SHORT B"
        rationale = (
            f"Spread compressed ({z_now:+.2f}σ) with stationary mean-reversion (ADF {adf_t:.2f}, half-life {half_life:.1f}d)."
        )
    elif cointegrated and z_now >= 1.8:
        signal = "SHORT A / LONG B"
        rationale = (
            f"Spread stretched ({z_now:+.2f}σ) with stationary mean-reversion (ADF {adf_t:.2f}, half-life {half_life:.1f}d)."
        )
    elif abs(z_now) >= 1.25 and corr_60 >= 0.45:
        signal = "WATCH"
        rationale = (
            f"Divergence building ({z_now:+.2f}σ, corr {corr_60:.2f}); monitor near ±2.0σ or stronger ADF ({adf_t:.2f})."
        )
    else:
        signal = "NEUTRAL"
        rationale = f"Spread inside normal equilibrium band ({z_now:+.2f}σ, corr {corr_60:.2f})."

    sector = rec_a.meta.sector if rec_a.meta.sector == rec_b.meta.sector else f"{rec_a.meta.sector} / {rec_b.meta.sector}"
    return PairStatArbResult(
        symbol_a=rec_a.meta.symbol,
        symbol_b=rec_b.meta.symbol,
        sector=sector,
        correlation_60d=round(corr_60, 2),
        hedge_ratio=round(beta, 2),
        z_score=round(z_now, 2),
        adf_tstat=adf_t,
        half_life_days=half_life,
        signal=signal,
        lot_ratio_label=_format_lot_ratio(rec_a, rec_b, beta),
        spread_z_series=z_series,
        rationale=rationale,
    )


def scan_stat_arb_pairs(
    recs: list[StockRecommendation], window: int = 60
) -> list[PairStatArbResult]:
    """Scan NSE F&O universe for same-sector (and top correlated) statistical-arbitrage pairs."""
    if len(recs) < 2:
        return []

    by_sector: dict[str, list[StockRecommendation]] = {}
    for r in recs:
        by_sector.setdefault(r.meta.sector, []).append(r)

    candidate_pairs: list[tuple[StockRecommendation, StockRecommendation]] = []
    seen: set[tuple[str, str]] = set()
    for sector_recs in by_sector.values():
        if len(sector_recs) < 2:
            continue
        for a, b in combinations(sector_recs, 2):
            key = (min(a.meta.symbol, b.meta.symbol), max(a.meta.symbol, b.meta.symbol))
            if key not in seen:
                seen.add(key)
                candidate_pairs.append((a, b))

    # Add cross-sector pairs if fewer than 6 same-sector pairs exist
    if len(candidate_pairs) < 6:
        for a, b in combinations(recs[:10], 2):
            key = (min(a.meta.symbol, b.meta.symbol), max(a.meta.symbol, b.meta.symbol))
            if key not in seen:
                seen.add(key)
                candidate_pairs.append((a, b))

    results: list[PairStatArbResult] = []
    for a, b in candidate_pairs:
        res = _evaluate_pair(a, b, window=window)
        if res is not None:
            results.append(res)

    rank_order = {"LONG A / SHORT B": 3, "SHORT A / LONG B": 3, "WATCH": 2, "NEUTRAL": 1}
    results.sort(
        key=lambda p: (rank_order[p.signal], abs(p.z_score), -abs(p.adf_tstat)),
        reverse=True,
    )
    return results


def _cross_sectional_z(values: list[float]) -> list[float]:
    arr = np.array(values, dtype=float)
    std = float(np.std(arr))
    if std < 1e-8:
        return [0.0] * len(values)
    mean = float(np.mean(arr))
    return [float((v - mean) / std) for v in arr]


def compute_quant_factors(
    recs: list[StockRecommendation],
    capital_inr: float = 500_000.0,
    target_vol_pct: float = 15.0,
) -> list[QuantFactorProfile]:
    """Compute Momentum(60-5), VRP(IV-HV), Z20, Hurst Exponent, and Vol-Target lots."""
    if not recs:
        return []

    raw_rows: list[tuple[StockRecommendation, float, float, float, float]] = []
    for rec in recs:
        close = rec.ohlcv["Close"].astype(float)
        if len(close) >= 66:
            mom = ((float(close.iloc[-6]) / max(float(close.iloc[-66]), 1e-6)) - 1.0) * 100.0
        else:
            mom = ((float(close.iloc[-1]) / max(float(close.iloc[0]), 1e-6)) - 1.0) * 100.0

        vrp = (rec.derivatives.atm_iv - rec.technicals.hv20) * 100.0
        z20 = rec.technicals.zscore_20d
        hurst = rec.technicals.hurst if rec.technicals.hurst != 0.50 else compute_hurst_exponent(close)
        raw_rows.append((rec, mom, vrp, z20, hurst))

    z_mom = _cross_sectional_z([r[1] for r in raw_rows])
    z_mr = _cross_sectional_z([-r[3] for r in raw_rows])  # Oversold relative to 20d mean
    z_vrp = _cross_sectional_z([r[2] for r in raw_rows])
    z_rs = _cross_sectional_z([r[0].technicals.rs_vs_nifty_20d for r in raw_rows])

    profiles: list[QuantFactorProfile] = []
    for idx, (rec, mom, vrp, z20, hurst) in enumerate(raw_rows):
        regime: HurstRegime = (
            "Trending" if hurst > 0.55 else ("Mean-Reverting" if hurst < 0.45 else "Random Walk")
        )
        vrp_edge: VolEdge = (
            "Sell Vol" if vrp >= 2.5 else ("Buy Vol" if vrp <= -2.5 else "Neutral")
        )
        # Regime-conditioned alpha: weight momentum in Trending/Random, mean-reversion in Mean-Reverting
        mr_w = 0.35 if regime == "Mean-Reverting" else 0.15
        mom_w = 0.45 if regime == "Trending" else 0.30
        raw_alpha = (
            mom_w * z_mom[idx]
            + 0.30 * z_rs[idx]
            + mr_w * z_mr[idx]
            + 0.15 * abs(z_vrp[idx])
        )
        alpha_score = round(max(5.0, min(98.0, 50.0 + raw_alpha * 18.0)), 1)

        notional = max(rec.technicals.spot * rec.meta.lot_size, 1.0)
        ann_vol = max(rec.technicals.hv20, 0.12)
        daily_target_notional = capital_inr * (target_vol_pct / 100.0)
        vol_lots = max(1, min(20, int(daily_target_notional / max(notional * ann_vol, 1.0))))

        profiles.append(
            QuantFactorProfile(
                symbol=rec.meta.symbol,
                sector=rec.meta.sector,
                momentum_60_5_pct=round(mom, 2),
                vrp_pct=round(vrp, 2),
                vrp_edge=vrp_edge,
                zscore_20d=round(z20, 2),
                hurst=hurst,
                regime=regime,
                quant_alpha_score=alpha_score,
                vol_target_lots=vol_lots,
            )
        )

    profiles.sort(key=lambda p: p.quant_alpha_score, reverse=True)
    return profiles


def compute_correlation_matrix(
    recs: list[StockRecommendation], window: int = 60
) -> pd.DataFrame:
    """Compute trailing `window`-day return correlation matrix across F&O symbols."""
    if not recs:
        return pd.DataFrame()
    series_map = {
        r.meta.symbol: np.log(r.ohlcv["Close"].astype(float) / r.ohlcv["Close"].astype(float).shift(1))
        for r in recs
    }
    ret_df = pd.DataFrame(series_map).dropna(how="all").tail(window)
    if ret_df.empty:
        return pd.DataFrame()
    return ret_df.corr().round(2)


def simulate_strategy_monte_carlo(
    symbol: str,
    strategy: OptionStrategy,
    spot: float,
    dte: int,
    vol: float,
    *,
    drift: float = 0.0,
    paths: int = 5000,
    capital_inr: float = 500_000.0,
    seed: int = 42,
) -> MonteCarloResult:
    """Simulate terminal GBM spot paths to compute EV, VaR 95%, CVaR 95%, and Half-Kelly size."""
    n_paths = max(500, int(paths))
    t_years = max(int(dte), 1) / 365.0
    sigma = max(float(vol), 0.05)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    s_t = spot * np.exp((drift - 0.5 * sigma * sigma) * t_years + sigma * math.sqrt(t_years) * z)

    unique_expiries = {leg.expiry for leg in strategy.legs}
    eval_date = strategy.eval_expiry or min(leg.expiry for leg in strategy.legs)
    is_multi_expiry = len(unique_expiries) > 1

    total_pnl = np.zeros(n_paths, dtype=float)
    for leg in strategy.legs:
        sign = 1.0 if leg.action == "BUY" else -1.0
        qty = leg.lots * leg.lot_size
        if is_multi_expiry and leg.option_type in ("CE", "PE") and leg.expiry > eval_date:
            # Interpolate exact BS valuation over 240 sorted grid points for speed & precision
            s_min, s_max = float(np.min(s_t)), float(np.max(s_t))
            grid_s = np.linspace(s_min, max(s_max, s_min + 1.0), 240)
            grid_v = np.array([leg_value_at_date(leg, float(px), eval_date) for px in grid_s])
            term_px = np.interp(s_t, grid_s, grid_v)
        elif leg.option_type == "CE":
            term_px = np.maximum(s_t - leg.strike, 0.0)
        elif leg.option_type == "PE":
            term_px = np.maximum(leg.strike - s_t, 0.0)
        else:
            term_px = s_t
        total_pnl += sign * (term_px - leg.premium) * qty

    ev = float(np.mean(total_pnl))
    med = float(np.median(total_pnl))
    pop = float(np.mean(total_pnl > 0.0) * 100.0)

    q5 = float(np.percentile(total_pnl, 5.0))
    q95 = float(np.percentile(total_pnl, 95.0))
    tail_losses = total_pnl[total_pnl <= q5]
    cvar5 = float(np.mean(tail_losses)) if len(tail_losses) > 0 else q5

    var_95_inr = max(0.0, -q5)
    cvar_95_inr = max(0.0, -cvar5)

    # Half-Kelly criterion from simulated win/loss outcomes
    wins = total_pnl[total_pnl > 0.0]
    losses = total_pnl[total_pnl < 0.0]
    if len(wins) > 0 and len(losses) > 0:
        p = len(wins) / n_paths
        avg_win = float(np.mean(wins))
        avg_loss = abs(float(np.mean(losses)))
        b = avg_win / max(avg_loss, 1e-6)
        full_kelly = max(0.0, p - (1.0 - p) / max(b, 1e-6))
        half_kelly_pct = min(25.0, round(0.5 * full_kelly * 100.0, 1))
    elif len(losses) == 0 and len(wins) > 0:
        half_kelly_pct = 25.0
    else:
        half_kelly_pct = 0.0

    # Translate Half-Kelly % into lot count relative to CVaR tail loss per current position
    curr_lots = max(strategy.legs[0].lots if strategy.legs else 1, 1)
    cvar_per_lot = max(cvar_95_inr / curr_lots, strategy.est_margin_inr / curr_lots, 1.0)
    if half_kelly_pct <= 0.0:
        kelly_lots = 0
    else:
        alloc = capital_inr * (half_kelly_pct / 100.0)
        kelly_lots = max(1, min(15, int(alloc // cvar_per_lot) or 1))

    return MonteCarloResult(
        symbol=symbol.upper(),
        strategy_name=strategy.name,
        paths_count=n_paths,
        vol_used_pct=round(sigma * 100.0, 1),
        expected_value_inr=round(ev, 2),
        median_pnl_inr=round(med, 2),
        sim_pop_pct=round(pop, 1),
        var_95_inr=round(var_95_inr, 2),
        cvar_95_inr=round(cvar_95_inr, 2),
        best_5pct_inr=round(max(0.0, q95), 2),
        half_kelly_pct=half_kelly_pct,
        kelly_suggested_lots=kelly_lots,
        pnl_samples=total_pnl,
    )
