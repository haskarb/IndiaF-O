"""Tests for implied volatility inversion, Kite InstrumentDirectory, and KiteMarketDataProvider."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from fno_advisor.analytics.black_scholes import (
    DEFAULT_RISK_FREE_RATE,
    bs_price_and_greeks,
    implied_volatility,
)
from fno_advisor.data.universe import resolve_custom_symbols
from fno_advisor.kite.instruments import InstrumentDirectory
from fno_advisor.kite.provider import KiteMarketDataProvider


@pytest.mark.parametrize("opt_type", ["CE", "PE"])
def test_implied_volatility_recovers_known_sigma(opt_type: str) -> None:
    spot, strike, t = 2900.0, 2940.0, 25.0 / 365.0
    true_iv = 0.28
    price = bs_price_and_greeks(
        spot, strike, t, DEFAULT_RISK_FREE_RATE, true_iv, opt_type  # type: ignore[arg-type]
    ).price
    recovered = implied_volatility(
        price, spot, strike, t, DEFAULT_RISK_FREE_RATE, opt_type  # type: ignore[arg-type]
    )
    assert recovered == pytest.approx(true_iv, abs=1e-3)


def _sample_instruments() -> tuple[list[dict], list[dict], date]:
    exp_near = date.today() + timedelta(days=2)  # < 7 DTE -> should skip for positional
    exp_pos = date.today() + timedelta(days=24)  # >= 7 DTE -> target positional expiry
    nse = [
        {"instrument_token": 738561, "tradingsymbol": "RELIANCE", "name": "RELIANCE", "segment": "NSE"},
        {"instrument_token": 256265, "tradingsymbol": "NIFTY 50", "name": "NIFTY 50", "segment": "INDICES"},
        {"instrument_token": 264969, "tradingsymbol": "INDIA VIX", "name": "INDIA VIX", "segment": "INDICES"},
    ]
    nfo = [
        {
            "instrument_token": 990001,
            "tradingsymbol": "RELIANCE26NOVFUT",
            "name": "RELIANCE",
            "expiry": exp_near,
            "strike": 0.0,
            "lot_size": 500,
            "instrument_type": "FUT",
        },
        {
            "instrument_token": 990002,
            "tradingsymbol": "RELIANCE26DECFUT",
            "name": "RELIANCE",
            "expiry": exp_pos,
            "strike": 0.0,
            "lot_size": 500,
            "instrument_type": "FUT",
        },
    ]
    token_id = 991000
    for strike in (2860.0, 2880.0, 2900.0, 2920.0, 2940.0):
        for opt_type in ("CE", "PE"):
            token_id += 1
            nfo.append(
                {
                    "instrument_token": token_id,
                    "tradingsymbol": f"RELIANCE26DEC{int(strike)}{opt_type}",
                    "name": "RELIANCE",
                    "expiry": exp_pos,
                    "strike": strike,
                    "lot_size": 500,
                    "instrument_type": opt_type,
                }
            )
    return nse, nfo, exp_pos


class _FakeKiteDataClient:
    def __init__(self, raise_hist_permission: bool = False) -> None:
        self.nse, self.nfo, self.exp_pos = _sample_instruments()
        self.raise_hist_permission = raise_hist_permission

    def instruments(self, exchange: str) -> list[dict]:
        return self.nse if exchange == "NSE" else self.nfo

    def historical_data(
        self, instrument_token: int, from_date: datetime, to_date: datetime, interval: str, oi: bool = False
    ) -> list[dict]:
        if self.raise_hist_permission and instrument_token == 738561:
            raise RuntimeError("Insufficient permission for historical data")
        if instrument_token == 990002 and oi:
            return [
                {"date": date.today() - timedelta(days=1), "open": 2900, "high": 2910, "low": 2890, "close": 2905, "volume": 1000, "oi": 1_000_000},
                {"date": date.today(), "open": 2905, "high": 2925, "low": 2900, "close": 2920, "volume": 1200, "oi": 1_060_000},
            ]
        bars = 90
        base = 24000.0 if instrument_token == 256265 else 2750.0
        closes = np.linspace(base, base + 150.0, bars)
        return [
            {
                "date": datetime.combine(date.today() - timedelta(days=bars - i), datetime.min.time()),
                "open": float(c * 0.995),
                "high": float(c * 1.005),
                "low": float(c * 0.990),
                "close": float(c),
                "volume": 1_200_000,
            }
            for i, c in enumerate(closes)
        ]

    def quote(self, instruments: list[str]) -> dict[str, dict]:
        spot = 2900.0
        t = 24.0 / 365.0
        out: dict[str, dict] = {}
        for inst in instruments:
            if inst == "NSE:INDIA VIX":
                out[inst] = {"last_price": 13.85}
            elif inst == "NSE:RELIANCE":
                out[inst] = {"last_price": spot}
            elif inst == "NFO:RELIANCE26DECFUT":
                out[inst] = {"last_price": 2914.0, "oi": 1_060_000}
            elif inst.startswith("NFO:RELIANCE26DEC"):
                opt_type = "CE" if inst.endswith("CE") else "PE"
                strike = float(inst.replace("NFO:RELIANCE26DEC", "").replace("CE", "").replace("PE", ""))
                theo = bs_price_and_greeks(spot, strike, t, DEFAULT_RISK_FREE_RATE, 0.24, opt_type).price  # type: ignore[arg-type]
                out[inst] = {
                    "last_price": round(theo, 2),
                    "oi": 250_000,
                    "volume": 45_000,
                    "depth": {
                        "buy": [{"price": round(max(theo - 0.5, 0.05), 2)}],
                        "sell": [{"price": round(theo + 0.5, 2)}],
                    },
                }
        return out


def test_instrument_directory_resolves_positional_expiry_futures_and_options() -> None:
    nse, nfo, exp_pos = _sample_instruments()
    directory = InstrumentDirectory(nse, nfo)
    rel_meta = resolve_custom_symbols("RELIANCE")[0]

    assert directory.spot_token(rel_meta) == 738561
    assert directory.spot_quote_key(rel_meta) == "NSE:RELIANCE"
    assert directory.index_token("INDIA VIX") == 264969
    assert directory.positional_expiry("RELIANCE", min_dte=7) == exp_pos

    fut = directory.active_future("RELIANCE", exp_pos)
    assert fut is not None
    assert fut.tradingsymbol == "RELIANCE26DECFUT"
    assert fut.lot_size == 500

    opts = directory.option_contracts("RELIANCE", exp_pos, spot=2900.0, num_steps_each_side=3)
    assert len(opts) == 10  # 5 strikes x 2 (CE, PE)


def test_kite_provider_fetches_ohlcv_vix_and_live_option_chain_with_futures_oi() -> None:
    kite = _FakeKiteDataClient()
    rel_meta = resolve_custom_symbols("RELIANCE")[0]
    provider = KiteMarketDataProvider(kite)

    nifty_df, vix = provider.fetch_nifty_and_vix()
    assert len(nifty_df) == 90
    assert vix == 13.85

    batch = provider.fetch_ohlcv_batch([rel_meta])
    assert "RELIANCE" in batch
    assert len(batch["RELIANCE"]) == 90

    chain = provider.fetch_option_chain(rel_meta, batch["RELIANCE"])
    assert chain.source == "kite_live"
    assert chain.spot == 2900.0
    assert chain.lot_size == 500
    assert chain.futures_price == 2914.0
    assert chain.futures_oi == 1_060_000
    assert chain.futures_oi_change_pct == pytest.approx(6.0, abs=0.1)
    assert len(chain.contracts) == 10
    atm_ce = next(c for c in chain.contracts if c.strike == 2900.0 and c.option_type == "CE")
    assert atm_ce.iv == pytest.approx(0.24, abs=0.02)
    assert 0.4 < atm_ce.delta < 0.7


def test_kite_provider_falls_back_for_historical_if_permission_missing() -> None:
    kite = _FakeKiteDataClient(raise_hist_permission=True)
    rel_meta = resolve_custom_symbols("RELIANCE")[0]
    fallback_df = pd.DataFrame(
        {
            "Open": np.full(80, 2800.0),
            "High": np.full(80, 2820.0),
            "Low": np.full(80, 2790.0),
            "Close": np.linspace(2750.0, 2900.0, 80),
            "Volume": np.full(80, 1_000_000.0),
        },
        index=pd.bdate_range(end=date.today(), periods=80),
    )

    class _Fallback:
        def fetch_ohlcv_batch(self, metas, period="1y"):
            return {"RELIANCE": fallback_df}

        def fetch_nifty_and_vix(self, period="1y"):
            return fallback_df, 14.0

    provider = KiteMarketDataProvider(kite, fallback_provider=_Fallback())
    batch = provider.fetch_ohlcv_batch([rel_meta])
    assert "RELIANCE" in batch
    assert len(batch["RELIANCE"]) == 80


def test_kite_provider_batches_quotes_across_multiple_symbols(monkeypatch) -> None:
    exp_pos = date.today() + timedelta(days=24)
    nse = [
        {"instrument_token": 738561, "tradingsymbol": "RELIANCE", "name": "RELIANCE", "segment": "NSE"},
        {"instrument_token": 11536, "tradingsymbol": "TCS", "name": "TCS", "segment": "NSE"},
    ]
    nfo = []
    tok = 900000
    for sym, spot in (("RELIANCE", 2900.0), ("TCS", 4000.0)):
        tok += 1
        nfo.append(
            {
                "instrument_token": tok,
                "tradingsymbol": f"{sym}26DECFUT",
                "name": sym,
                "expiry": exp_pos,
                "strike": 0.0,
                "lot_size": 250,
                "instrument_type": "FUT",
            }
        )
        for strike in (spot - 20.0, spot, spot + 20.0):
            for opt_type in ("CE", "PE"):
                tok += 1
                nfo.append(
                    {
                        "instrument_token": tok,
                        "tradingsymbol": f"{sym}26DEC{int(strike)}{opt_type}",
                        "name": sym,
                        "expiry": exp_pos,
                        "strike": strike,
                        "lot_size": 250,
                        "instrument_type": opt_type,
                    }
                )

    quote_calls: list[list[str]] = []

    class _BatchKite:
        def instruments(self, exchange: str) -> list[dict]:
            return nse if exchange == "NSE" else nfo

        def quote(self, keys: list[str]) -> dict[str, dict]:
            quote_calls.append(list(keys))
            out: dict[str, dict] = {}
            for k in keys:
                if k == "NSE:RELIANCE":
                    out[k] = {"last_price": 2900.0}
                elif k == "NSE:TCS":
                    out[k] = {"last_price": 4000.0}
                elif k.endswith("FUT"):
                    out[k] = {"last_price": 2910.0 if "RELIANCE" in k else 4015.0, "oi": 0}
                else:
                    out[k] = {"last_price": 60.0, "oi": 50_000, "volume": 10_000, "depth": {}}
            return out

        def historical_data(self, *args, **kwargs) -> list[dict]:
            return []

    provider = KiteMarketDataProvider(_BatchKite())
    metas = resolve_custom_symbols("RELIANCE, TCS")
    df_rel = pd.DataFrame(
        {"Open": [2900.0], "High": [2910.0], "Low": [2890.0], "Close": [2900.0], "Volume": [1000.0]},
        index=pd.bdate_range(end=date.today(), periods=1),
    )
    df_tcs = pd.DataFrame(
        {"Open": [4000.0], "High": [4010.0], "Low": [3990.0], "Close": [4000.0], "Volume": [1000.0]},
        index=pd.bdate_range(end=date.today(), periods=1),
    )

    chains = provider.fetch_option_chains_batch(metas, {"RELIANCE": df_rel, "TCS": df_tcs})
    assert set(chains.keys()) == {"RELIANCE", "TCS"}
    assert chains["RELIANCE"].source == "kite_live"
    assert chains["TCS"].source == "kite_live"
    # All keys across both symbols (<= 200) must be fetched in ONE batched quote() call
    assert len(quote_calls) == 1
    assert "NSE:RELIANCE" in quote_calls[0]
    assert "NSE:TCS" in quote_calls[0]
