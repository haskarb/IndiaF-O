"""Seam 3b tests: Universe resolution, DemoProvider, and LiveFreeProvider fallback seam."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd

from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.live_provider import LiveFreeProvider
from fno_advisor.data.universe import get_preset_metas, resolve_custom_symbols
from fno_advisor.models import NewsItem, NewsSnapshot, OptionChain, OptionContract, StockMeta


def _make_ohlcv(start_price: float = 1000.0, bars: int = 220) -> pd.DataFrame:
    dates = pd.bdate_range(end=date(2026, 11, 25), periods=bars)
    close = start_price + np.linspace(0.0, 120.0, bars)
    return pd.DataFrame(
        {
            "Open": close * 0.996,
            "High": close * 1.008,
            "Low": close * 0.992,
            "Close": close,
            "Volume": np.full(bars, 1_500_000, dtype=float),
        },
        index=dates,
    )


def test_resolve_custom_symbols_handles_known_and_unknown_tickers() -> None:
    metas = resolve_custom_symbols("RELIANCE, infy, NEWCO")
    by_sym = {m.symbol: m for m in metas}
    assert set(by_sym.keys()) == {"RELIANCE", "INFY", "NEWCO"}
    assert by_sym["RELIANCE"].yf_ticker == "RELIANCE.NS"
    assert by_sym["RELIANCE"].lot_size > 0
    assert by_sym["NEWCO"].yf_ticker == "NEWCO.NS"
    assert by_sym["NEWCO"].sector == "Custom"


def test_demo_provider_returns_valid_ohlcv_and_chains_for_top_15() -> None:
    provider = DemoProvider()
    metas = get_preset_metas("Top 15 Liquid F&O")
    assert len(metas) == 15

    nifty_df, vix = provider.fetch_nifty_and_vix()
    assert len(nifty_df) >= 180
    assert vix > 5.0

    ohlcv_map = provider.fetch_ohlcv_batch(metas)
    assert len(ohlcv_map) == 15
    for meta in metas:
        df = ohlcv_map[meta.symbol]
        assert len(df) >= 180
        chain = provider.fetch_option_chain(meta, df)
        assert chain.source == "demo"
        assert chain.spot > 0
        assert len(chain.contracts) >= 10


def test_live_provider_parses_multiindex_yfinance_and_falls_back_to_bs_chain() -> None:
    rel_df = _make_ohlcv(2900.0)
    nifty_df = _make_ohlcv(24000.0)
    vix_df = _make_ohlcv(14.5)

    def fake_ohlcv_fetcher(tickers: list[str], period: str) -> pd.DataFrame:
        frames = {}
        for t in tickers:
            if t == "RELIANCE.NS":
                frames[t] = rel_df
            elif t == "^NSEI":
                frames[t] = nifty_df
            elif t == "^INDIAVIX":
                frames[t] = vix_df
        return pd.concat(frames, axis=1)

    rel_meta = resolve_custom_symbols("RELIANCE")[0]
    provider = LiveFreeProvider(
        ohlcv_fetcher=fake_ohlcv_fetcher,
        nse_chain_fetcher=lambda meta, spot: None,  # Simulate NSE rate-limit/block
    )

    batch = provider.fetch_ohlcv_batch([rel_meta])
    assert "RELIANCE" in batch
    assert len(batch["RELIANCE"]) == 220

    n_df, vix = provider.fetch_nifty_and_vix()
    assert len(n_df) == 220
    assert vix == 14.5

    chain = provider.fetch_option_chain(rel_meta, batch["RELIANCE"])
    assert chain.source == "bs_estimated"
    assert chain.spot == float(rel_df["Close"].iloc[-1])
    assert len(chain.contracts) >= 10


def test_live_provider_preserves_nse_live_chain_when_available() -> None:
    rel_meta = resolve_custom_symbols("RELIANCE")[0]
    rel_df = _make_ohlcv(2900.0)
    live_chain = OptionChain(
        symbol="RELIANCE",
        spot=3020.0,
        expiry=date(2026, 12, 29),
        dte=34,
        lot_size=rel_meta.lot_size,
        contracts=[
            OptionContract(
                strike=3000.0,
                option_type="CE",
                expiry=date(2026, 12, 29),
                ltp=85.0,
                oi=500_000,
                change_in_oi=25_000,
                volume=120_000,
                iv=0.22,
            )
        ],
        source="nse_live",
        as_of=datetime.now(),
    )

    provider = LiveFreeProvider(
        ohlcv_fetcher=lambda tickers, period: rel_df,
        nse_chain_fetcher=lambda meta, spot: live_chain,
    )
    chain = provider.fetch_option_chain(rel_meta, rel_df)
    assert chain.source == "nse_live"
    assert chain.spot == 3020.0


def test_live_provider_does_not_duplicate_flat_frame_across_multi_ticker_batch() -> None:
    flat_df = _make_ohlcv(2900.0)
    metas = resolve_custom_symbols("RELIANCE, TCS")
    provider = LiveFreeProvider(
        ohlcv_fetcher=lambda tickers, period: flat_df,
        nse_chain_fetcher=lambda meta, spot: None,
    )
    batch = provider.fetch_ohlcv_batch(metas)
    assert batch == {}


def test_demo_and_live_provider_fetch_news() -> None:
    demo = DemoProvider()
    infy_meta = resolve_custom_symbols("INFY")[0]
    infy_news = demo.fetch_news(infy_meta)
    assert infy_news.source == "demo"
    assert len(infy_news.items) >= 2
    assert infy_news.days_to_earnings is not None
    assert infy_news.days_to_earnings <= 7
    assert len(infy_news.event_risk_flags) >= 1

    custom_snap = NewsSnapshot(
        symbol="RELIANCE",
        items=[
            NewsItem(
                title="Reliance beats Q3 estimates",
                publisher="ET",
                published_at=datetime.now(),
                url="https://example.com",
                sentiment_score=0.75,
                sentiment_label="Positive",
                is_event_catalyst=True,
            )
        ],
        sentiment_score=0.75,
        sentiment_label="Positive",
        source="live",
    )
    rel_meta = resolve_custom_symbols("RELIANCE")[0]
    live = LiveFreeProvider(
        ohlcv_fetcher=lambda tickers, period: _make_ohlcv(2900.0),
        nse_chain_fetcher=lambda meta, spot: None,
        news_fetcher=lambda meta: custom_snap,
    )
    assert live.fetch_news(rel_meta) == custom_snap


def test_nse_client_circuit_breaker_short_circuits_after_failures(monkeypatch) -> None:
    from fno_advisor.data.nse_client import NseOptionChainClient

    calls = {"count": 0}
    client = NseOptionChainClient(timeout_sec=1.0, max_consecutive_failures=2, cooldown_sec=60.0)

    def _fail_get(url, timeout=1.0):
        calls["count"] += 1
        raise TimeoutError("NSE timed out")

    monkeypatch.setattr(client._session, "get", _fail_get)
    meta = resolve_custom_symbols("RELIANCE")[0]

    assert client.fetch_option_chain(meta, 2900.0) is None
    assert client.fetch_option_chain(meta, 2900.0) is None
    assert calls["count"] == 2

    # Subsequent calls short-circuit immediately without hitting HTTP
    for _ in range(5):
        assert client.fetch_option_chain(meta, 2900.0) is None
    assert calls["count"] == 2
