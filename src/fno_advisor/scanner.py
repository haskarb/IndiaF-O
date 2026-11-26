"""Deep scanning module unifying market data fetching, scoring, and regime synthesis."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from fno_advisor.analytics.recommender import score_and_recommend
from fno_advisor.analytics.technicals import compute_technicals
from fno_advisor.data.base import MarketDataProvider
from fno_advisor.models import MarketRegime, StockMeta, StockRecommendation


@dataclass(frozen=True)
class ScanConfig:
    """User portfolio & scanning configuration."""

    capital_inr: float = 500_000.0
    risk_pct: float = 2.0
    risk_profile: str = "Balanced"
    period: str = "1y"
    include_news: bool = True


@dataclass
class ScanResult:
    """Output of a full F&O universe scan."""

    regime: MarketRegime
    recommendations: list[StockRecommendation]
    skipped_symbols: list[str]


def _classify_vix(vix: float) -> str:
    if vix < 13.0:
        return "Low Vol"
    if vix <= 18.0:
        return "Normal Vol"
    return "Elevated Vol"


def _summarize_sources(recs: list[StockRecommendation]) -> str:
    if not recs:
        return "No Data"
    counts = Counter(r.derivatives.source for r in recs)
    if counts.get("demo", 0) == len(recs):
        return "Demo Snapshot"
    kite_count = counts.get("kite_live", 0)
    if kite_count == len(recs):
        return "Zerodha Kite Live"
    live_count = counts.get("nse_live", 0) + kite_count
    est_count = counts.get("bs_estimated", 0)
    if live_count and est_count:
        return f"Live Spot + {live_count} Live / {est_count} BS Est."
    if kite_count:
        return "Zerodha Kite Live"
    if live_count:
        return "NSE Live Chain"
    return "Live Spot + BS Est. Chain"


def scan_universe(
    provider: MarketDataProvider,
    metas: list[StockMeta],
    config: ScanConfig | None = None,
) -> ScanResult:
    """Fetch market data, evaluate every F&O underlying, and rank recommendations."""
    cfg = config or ScanConfig()
    nifty_df, vix = provider.fetch_nifty_and_vix(period=cfg.period)
    ohlcv_map = provider.fetch_ohlcv_batch(metas, period=cfg.period)

    recommendations: list[StockRecommendation] = []
    skipped_symbols: list[str] = []

    for meta in metas:
        df = ohlcv_map.get(meta.symbol)
        if df is None or len(df) < 60:
            skipped_symbols.append(meta.symbol)
            continue
        chain = provider.fetch_option_chain(meta, df)
        news = provider.fetch_news(meta) if cfg.include_news else None
        rec = score_and_recommend(
            meta=meta,
            ohlcv=df,
            chain=chain,
            nifty_ohlcv=nifty_df if not nifty_df.empty else None,
            news=news,
            capital_inr=cfg.capital_inr,
            risk_pct=cfg.risk_pct,
            risk_profile=cfg.risk_profile,
        )
        recommendations.append(rec)

    recommendations.sort(key=lambda r: r.score.total_score, reverse=True)

    # Synthesize market regime
    nifty_spot = 0.0
    nifty_change_pct = 0.0
    nifty_trend = "Sideways"
    if not nifty_df.empty and len(nifty_df) >= 60:
        n_tech = compute_technicals(nifty_df)
        nifty_spot = n_tech.spot
        nifty_change_pct = n_tech.change_pct
        nifty_trend = n_tech.trend_state
    elif not nifty_df.empty:
        closes = nifty_df["Close"].astype(float)
        nifty_spot = round(float(closes.iloc[-1]), 2)
        if len(closes) >= 2 and closes.iloc[-2] > 0:
            nifty_change_pct = round(
                (float(closes.iloc[-1]) - float(closes.iloc[-2])) / float(closes.iloc[-2]) * 100.0,
                2,
            )

    advances = sum(1 for r in recommendations if r.technicals.change_pct >= 0)
    declines = len(recommendations) - advances

    regime = MarketRegime(
        nifty_spot=nifty_spot,
        nifty_change_pct=nifty_change_pct,
        nifty_trend=nifty_trend,
        india_vix=vix,
        vix_regime=_classify_vix(vix),
        advance_count=advances,
        decline_count=declines,
        source_summary=_summarize_sources(recommendations),
        as_of=datetime.now(),
    )

    return ScanResult(
        regime=regime,
        recommendations=recommendations,
        skipped_symbols=skipped_symbols,
    )
