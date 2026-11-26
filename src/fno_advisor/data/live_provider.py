"""Live market data provider backed by Yahoo Finance + NSE option chain (with BS fallback)."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd
import yfinance as yf

from fno_advisor.analytics.black_scholes import generate_synthetic_option_chain
from fno_advisor.data.news_client import NewsClient
from fno_advisor.data.nse_client import NseOptionChainClient
from fno_advisor.models import NewsSnapshot, OptionChain, StockMeta

OhlcvFetcher = Callable[[list[str], str], pd.DataFrame]
NseChainFetcher = Callable[[StockMeta, float], OptionChain | None]
NewsFetcher = Callable[[StockMeta], NewsSnapshot]


def _default_yf_fetcher(tickers: list[str], period: str) -> pd.DataFrame:
    return yf.download(
        tickers=tickers,
        period=period,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )


def _clean_single_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if len(cols) < 4:
        return pd.DataFrame()
    out = df[cols].copy()
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    return out


def _extract_ticker_frame(raw: pd.DataFrame, ticker: str, total_requested: int) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        level1 = set(raw.columns.get_level_values(1))
        if ticker in level0:
            return _clean_single_ohlcv(raw[ticker])
        if ticker in level1:
            return _clean_single_ohlcv(raw.xs(ticker, axis=1, level=1))
        return pd.DataFrame()
    if total_requested == 1:
        return _clean_single_ohlcv(raw)
    return pd.DataFrame()


class LiveFreeProvider:
    """Free market data adapter using yfinance + NSE public option chain with BS fallback."""

    def __init__(
        self,
        ohlcv_fetcher: OhlcvFetcher | None = None,
        nse_chain_fetcher: NseChainFetcher | None = None,
        news_fetcher: NewsFetcher | None = None,
    ) -> None:
        self._ohlcv_fetcher = ohlcv_fetcher or _default_yf_fetcher
        if nse_chain_fetcher is not None:
            self._nse_chain_fetcher = nse_chain_fetcher
        else:
            client = NseOptionChainClient()
            self._nse_chain_fetcher = client.fetch_option_chain
        self._news_fetcher = news_fetcher or NewsClient().fetch_news

    def fetch_ohlcv_batch(
        self, metas: list[StockMeta], period: str = "1y"
    ) -> dict[str, pd.DataFrame]:
        if not metas:
            return {}
        tickers = [m.yf_ticker for m in metas]
        raw = self._ohlcv_fetcher(tickers, period)
        result: dict[str, pd.DataFrame] = {}
        for meta in metas:
            df = _extract_ticker_frame(raw, meta.yf_ticker, len(tickers))
            if len(df) >= 60:
                result[meta.symbol] = df
        return result

    def fetch_nifty_and_vix(self, period: str = "1y") -> tuple[pd.DataFrame, float]:
        raw = self._ohlcv_fetcher(["^NSEI", "^INDIAVIX"], period)
        nifty_df = _extract_ticker_frame(raw, "^NSEI", 2)
        vix_df = _extract_ticker_frame(raw, "^INDIAVIX", 2)
        vix = 14.5
        if not vix_df.empty:
            last_vix = float(vix_df["Close"].iloc[-1])
            if 5.0 <= last_vix <= 90.0:
                vix = round(last_vix, 2)
        return nifty_df, vix

    def fetch_option_chain(self, meta: StockMeta, ohlcv: pd.DataFrame) -> OptionChain:
        close = ohlcv["Close"].astype(float)
        spot = float(close.iloc[-1])
        prev_close = float(close.iloc[-2]) if len(close) >= 2 else spot
        change_pct = ((spot - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

        live_chain = self._nse_chain_fetcher(meta, spot)
        if live_chain is not None and live_chain.contracts:
            return live_chain

        # Calibrated Black-Scholes fallback when NSE endpoint is unreachable or blocked
        log_ret = np.log(close / close.shift(1)).dropna()
        hv20 = float(log_ret.tail(20).std() * math.sqrt(252.0)) if len(log_ret) >= 20 else 0.24
        ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
        trend_bias = 0.45 if spot > ema20 > ema50 else (-0.45 if spot < ema20 < ema50 else 0.0)

        return generate_synthetic_option_chain(
            meta=meta,
            spot=spot,
            hv=hv20,
            change_pct=change_pct,
            trend_bias=trend_bias,
            source="bs_estimated",
        )

    def fetch_news(self, meta: StockMeta) -> NewsSnapshot:
        """Fetch live news headlines and upcoming earnings dates."""
        return self._news_fetcher(meta)
