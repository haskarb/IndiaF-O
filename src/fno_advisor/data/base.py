"""Abstract market data provider interface (seam for live, demo, and broker adapters)."""

from __future__ import annotations

from typing import Protocol

import pandas as pd

from fno_advisor.models import NewsSnapshot, OptionChain, StockMeta


class MarketDataProvider(Protocol):
    """Port for fetching OHLCV history, market regime benchmarks, and option chains."""

    def fetch_ohlcv_batch(
        self, metas: list[StockMeta], period: str = "1y"
    ) -> dict[str, pd.DataFrame]:
        """Fetch daily OHLCV DataFrames keyed by `meta.symbol`."""
        ...

    def fetch_nifty_and_vix(self, period: str = "1y") -> tuple[pd.DataFrame, float]:
        """Return (NIFTY 50 daily OHLCV DataFrame, current India VIX level)."""
        ...

    def fetch_option_chain(self, meta: StockMeta, ohlcv: pd.DataFrame) -> OptionChain:
        """Fetch or synthesize positional option chain for `meta`."""
        ...

    def fetch_news(self, meta: StockMeta) -> NewsSnapshot:
        """Fetch external news headlines, sentiment, and upcoming earnings alerts."""
        ...
