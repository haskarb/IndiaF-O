"""Deterministic offline demo market data provider showcasing diverse F&O regimes."""

from __future__ import annotations

import hashlib
import math
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from fno_advisor.analytics.black_scholes import generate_synthetic_option_chain
from fno_advisor.analytics.news import analyze_news
from fno_advisor.models import NewsSnapshot, OptionChain, StockMeta

# Showcase distinct market setups across liquid NSE F&O stocks
_REGIME_PROFILES: dict[str, dict[str, float]] = {
    "RELIANCE": {"base": 2820.0, "drift": 0.0011, "vol": 0.013, "iv_mult": 1.05, "oi_bias": 0.45, "end_kick": 0.015},
    "ICICIBANK": {"base": 1180.0, "drift": 0.0012, "vol": 0.012, "iv_mult": 1.04, "oi_bias": 0.50, "end_kick": 0.018},
    "BHARTIARTL": {"base": 1480.0, "drift": 0.0013, "vol": 0.014, "iv_mult": 1.06, "oi_bias": 0.40, "end_kick": 0.016},
    "M&M": {"base": 2740.0, "drift": 0.0012, "vol": 0.015, "iv_mult": 1.24, "oi_bias": 0.40, "end_kick": 0.014},
    "SUNPHARMA": {"base": 1710.0, "drift": 0.0009, "vol": 0.012, "iv_mult": 1.28, "oi_bias": 0.35, "end_kick": 0.012},
    "LT": {"base": 3420.0, "drift": 0.0009, "vol": 0.014, "iv_mult": 1.08, "oi_bias": 0.35, "end_kick": 0.011},
    "SBIN": {"base": 780.0, "drift": 0.0008, "vol": 0.015, "iv_mult": 1.10, "oi_bias": 0.30, "end_kick": 0.010},
    "TATAMOTORS": {"base": 960.0, "drift": -0.0010, "vol": 0.017, "iv_mult": 1.12, "oi_bias": -0.55, "end_kick": -0.018},
    "TATASTEEL": {"base": 162.0, "drift": -0.0009, "vol": 0.018, "iv_mult": 1.18, "oi_bias": -0.45, "end_kick": -0.015},
    "AXISBANK": {"base": 1150.0, "drift": 0.0002, "vol": 0.013, "iv_mult": 1.26, "oi_bias": 0.05, "end_kick": 0.002},
    "INFY": {"base": 1760.0, "drift": 0.0007, "vol": 0.013, "iv_mult": 1.02, "oi_bias": 0.25, "end_kick": 0.009},
    "TCS": {"base": 3980.0, "drift": 0.0006, "vol": 0.011, "iv_mult": 1.00, "oi_bias": 0.20, "end_kick": 0.008},
    "HDFCBANK": {"base": 1640.0, "drift": 0.0005, "vol": 0.011, "iv_mult": 1.04, "oi_bias": 0.20, "end_kick": 0.007},
    "BAJFINANCE": {"base": 6850.0, "drift": -0.0005, "vol": 0.016, "iv_mult": 1.22, "oi_bias": -0.35, "end_kick": -0.011},
    "ITC": {"base": 475.0, "drift": 0.0003, "vol": 0.010, "iv_mult": 0.96, "oi_bias": 0.10, "end_kick": 0.004},
}


def _symbol_seed(symbol: str) -> int:
    digest = hashlib.sha256(symbol.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _generate_ohlcv(
    symbol: str,
    base: float,
    drift: float,
    vol: float,
    end_kick: float,
    bars: int = 240,
) -> pd.DataFrame:
    rng = np.random.default_rng(_symbol_seed(symbol))
    dates = pd.bdate_range(end=date.today(), periods=bars)

    shocks = rng.normal(loc=drift, scale=vol, size=bars)
    # Reinforce recent 25-day swing trend & last-session impulse
    shocks[-25:] += drift * 1.4
    shocks[-1] = end_kick

    closes = np.empty(bars, dtype=float)
    price = base
    for i in range(bars):
        price = max(price * math.exp(shocks[i]), 5.0)
        closes[i] = price

    opens = np.roll(closes, 1) * (1.0 + rng.normal(0.0, 0.002, bars))
    opens[0] = base
    spread = np.abs(rng.normal(0.006, 0.003, bars))
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    volumes = rng.integers(900_000, 2_800_000, size=bars).astype(float)
    volumes[-5:] *= 1.45 if abs(end_kick) > 0.01 else 0.95

    return pd.DataFrame(
        {
            "Open": np.round(opens, 2),
            "High": np.round(highs, 2),
            "Low": np.round(lows, 2),
            "Close": np.round(closes, 2),
            "Volume": volumes,
        },
        index=dates,
    )


class DemoProvider:
    """Offline deterministic provider returning realistic multi-regime F&O data."""

    def fetch_ohlcv_batch(
        self, metas: list[StockMeta], period: str = "1y"
    ) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for meta in metas:
            prof = _REGIME_PROFILES.get(
                meta.symbol,
                {
                    "base": 1200.0 if not meta.is_index else 24000.0,
                    "drift": 0.0006,
                    "vol": 0.013,
                    "end_kick": 0.008,
                },
            )
            out[meta.symbol] = _generate_ohlcv(
                symbol=meta.symbol,
                base=prof["base"],
                drift=prof["drift"],
                vol=prof["vol"],
                end_kick=prof["end_kick"],
            )
        return out

    def fetch_nifty_and_vix(self, period: str = "1y") -> tuple[pd.DataFrame, float]:
        nifty_df = _generate_ohlcv(
            symbol="NIFTY_BENCHMARK",
            base=23400.0,
            drift=0.00045,
            vol=0.0085,
            end_kick=0.0045,
        )
        return nifty_df, 14.2

    def fetch_option_chain(self, meta: StockMeta, ohlcv: pd.DataFrame) -> OptionChain:
        close = ohlcv["Close"].astype(float)
        spot = float(close.iloc[-1])
        prev = float(close.iloc[-2]) if len(close) >= 2 else spot
        change_pct = ((spot - prev) / prev * 100.0) if prev > 0 else 0.0
        log_ret = np.log(close / close.shift(1)).dropna()
        hv20 = float(log_ret.tail(20).std() * math.sqrt(252.0)) if len(log_ret) >= 20 else 0.22

        prof = _REGIME_PROFILES.get(meta.symbol, {})
        iv_mult = prof.get("iv_mult", 1.08)
        oi_bias = prof.get("oi_bias", 0.25 if change_pct > 0 else -0.25)

        return generate_synthetic_option_chain(
            meta=meta,
            spot=spot,
            hv=hv20,
            change_pct=change_pct,
            trend_bias=oi_bias,
            source="demo",
            iv_multiplier=iv_mult,
            oi_regime_bias=oi_bias * 0.3,
        )

    def fetch_news(self, meta: StockMeta) -> NewsSnapshot:
        now = datetime.now()
        today = now.date()
        catalog: dict[str, tuple[list[tuple[str, str, int]], date | None]] = {
            "RELIANCE": (
                [
                    ("Reliance beats Q3 estimates as Jio and retail profit surges", "Economic Times", 3),
                    ("Brokerage upgrades Reliance target on clean energy expansion", "Mint", 18),
                ],
                today + timedelta(days=26),
            ),
            "ICICIBANK": (
                [
                    ("ICICI Bank posts strong loan growth and stable asset quality", "Moneycontrol", 5),
                    ("Analysts raise ICICI Bank target after margin expansion", "Business Standard", 24),
                ],
                today + timedelta(days=21),
            ),
            "BHARTIARTL": (
                [
                    ("Bharti Airtel ARPU growth beats street estimates on tariff hike", "Economic Times", 6),
                ],
                today + timedelta(days=29),
            ),
            "M&M": (
                [
                    ("M&M SUV demand hits record monthly high ahead of results", "Mint", 4),
                ],
                today + timedelta(days=11),
            ),
            "INFY": (
                [
                    ("Infosys wins large European digital transformation deal", "Reuters", 4),
                    ("Board meeting scheduled for quarterly Q3 results announcement", "NSE Filings", 12),
                ],
                today + timedelta(days=4),
            ),
            "TATAMOTORS": (
                [
                    ("Tata Motors faces JLR margin pressure amid weak China demand", "Economic Times", 3),
                    ("Brokerage cuts Tata Motors target on near-term earnings headwinds", "Moneycontrol", 16),
                ],
                today + timedelta(days=18),
            ),
            "TATASTEEL": (
                [
                    ("Tata Steel European operations see weak spreads and profit warning", "Business Standard", 5),
                ],
                today + timedelta(days=20),
            ),
            "AXISBANK": (
                [
                    ("RBI monetary policy commentary keeps private banks range-bound", "Mint", 8),
                ],
                today + timedelta(days=24),
            ),
        }

        if meta.symbol in catalog:
            entries, earnings_dt = catalog[meta.symbol]
        else:
            prof = _REGIME_PROFILES.get(meta.symbol, {"drift": 0.0005})
            if prof.get("drift", 0.0) >= 0.0007:
                entries = [(f"{meta.name} sees strong institutional buying interest", "Economic Times", 7)]
            elif prof.get("drift", 0.0) <= -0.0005:
                entries = [(f"{meta.name} under pressure after weak margin commentary", "Moneycontrol", 7)]
            else:
                entries = [(f"{meta.name} trades steady ahead of monthly F&O expiry", "Mint", 10)]
            earnings_dt = today + timedelta(days=22)

        raw_items = [
            {
                "title": title,
                "publisher": pub,
                "published_at": now - timedelta(hours=hrs),
                "url": f"https://www.nseindia.com/get-quotes/equity?symbol={meta.symbol}",
            }
            for title, pub, hrs in entries
        ]
        return analyze_news(
            symbol=meta.symbol,
            raw_items=raw_items,
            upcoming_earnings_date=earnings_dt,
            ref_dt=now,
            source="demo",
        )
