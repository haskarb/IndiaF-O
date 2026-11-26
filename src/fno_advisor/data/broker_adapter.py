"""Broker API adapter template for Zerodha Kite, Upstox, Dhan, or Angel One."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from fno_advisor.data.news_client import NewsClient
from fno_advisor.models import NewsSnapshot, OptionChain, StockMeta

BrokerName = Literal["zerodha_kite", "upstox", "dhan", "angel_one"]


@dataclass(frozen=True)
class BrokerConfig:
    """Credentials and client configuration for an Indian broker API."""

    broker: BrokerName
    api_key: str
    access_token: str
    client_id: str = ""


class BrokerProvider:
    """MarketDataProvider adapter template for live authenticated Indian broker feeds.

    Implement the three methods below using your broker's official Python SDK
    (`kiteconnect`, `upstox-python-sdk`, `dhanhq`, or `smartapi-python`) and pass
    an instance into `scan_universe(provider, metas, config)`.
    """

    def __init__(self, config: BrokerConfig) -> None:
        self.config = config

    def fetch_ohlcv_batch(
        self, metas: list[StockMeta], period: str = "1y"
    ) -> dict[str, pd.DataFrame]:
        """Fetch daily historical candles via broker historical data API."""
        raise NotImplementedError(
            f"Plug in {self.config.broker} historical_data() mapping for {[m.symbol for m in metas]}"
        )

    def fetch_nifty_and_vix(self, period: str = "1y") -> tuple[pd.DataFrame, float]:
        """Fetch NIFTY 50 daily candles and live India VIX LTP from broker quotes."""
        raise NotImplementedError(
            f"Plug in {self.config.broker} quote/historical lookup for NIFTY 50 and INDIA VIX"
        )

    def fetch_option_chain(self, meta: StockMeta, ohlcv: pd.DataFrame) -> OptionChain:
        """Fetch live option chain (LTP, OI, ΔOI, bid/ask, IV) for positional expiry."""
        raise NotImplementedError(
            f"Plug in {self.config.broker} live option-chain/quotes mapping for {meta.symbol}"
        )

    def fetch_news(self, meta: StockMeta) -> NewsSnapshot:
        """Fetch free external news & earnings dates (brokers do not provide news)."""
        return NewsClient().fetch_news(meta)
