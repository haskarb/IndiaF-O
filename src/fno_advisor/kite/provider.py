"""Zerodha Kite Connect MarketDataProvider for live OHLCV, India VIX, NFO chains, and futures OI."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from fno_advisor.analytics.black_scholes import (
    DEFAULT_RISK_FREE_RATE,
    bs_price_and_greeks,
    generate_synthetic_option_chain,
    implied_volatility,
)
from fno_advisor.data.live_provider import LiveFreeProvider
from fno_advisor.data.news_client import NewsClient
from fno_advisor.kite.instruments import InstrumentDirectory
from fno_advisor.models import NewsSnapshot, OptionChain, OptionContract, OptionType, StockMeta


def _candles_to_df(candles: list[dict]) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame()
    df = pd.DataFrame(candles)
    rename_map = {
        "date": "Date",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }
    df = df.rename(columns=rename_map)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        df = df.set_index("Date")
    for col in ("Open", "High", "Low", "Close"):
        if col not in df.columns:
            return pd.DataFrame()
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(
        subset=["Open", "High", "Low", "Close"]
    )


def _period_to_days(period: str) -> int:
    mapping = {"3mo": 95, "6mo": 190, "1y": 370, "2y": 740}
    return mapping.get(period, 370)


def _chunked(items: list[str], size: int = 200) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


class KiteMarketDataProvider:
    """MarketDataProvider backed by authenticated Zerodha Kite Connect APIs.

    Gracefully falls back to `LiveFreeProvider` for historical candles if the user's
    Kite plan lacks Historical Data add-on permissions.
    """

    def __init__(
        self,
        kite_client: Any,
        directory: InstrumentDirectory | None = None,
        fallback_provider: Any | None = None,
        news_client: NewsClient | None = None,
    ) -> None:
        self._kite = kite_client
        self._directory = directory or InstrumentDirectory.from_kite(kite_client)
        self._fallback = fallback_provider or LiveFreeProvider()
        self._news_client = news_client or NewsClient()

    @property
    def directory(self) -> InstrumentDirectory:
        return self._directory

    def _fetch_token_ohlcv(self, token: int, days: int) -> pd.DataFrame:
        to_dt = datetime.now()
        from_dt = to_dt - timedelta(days=days)
        candles = self._kite.historical_data(token, from_dt, to_dt, "day")
        return _candles_to_df(candles)

    def fetch_ohlcv_batch(
        self, metas: list[StockMeta], period: str = "1y"
    ) -> dict[str, pd.DataFrame]:
        days = _period_to_days(period)
        result: dict[str, pd.DataFrame] = {}
        fallback_needed: list[StockMeta] = []

        for meta in metas:
            token = self._directory.spot_token(meta)
            if token is None:
                fallback_needed.append(meta)
                continue
            try:
                df = self._fetch_token_ohlcv(token, days)
                if len(df) >= 60:
                    result[meta.symbol] = df
                else:
                    fallback_needed.append(meta)
            except Exception:
                fallback_needed.append(meta)

        if fallback_needed:
            try:
                fb = self._fallback.fetch_ohlcv_batch(fallback_needed, period=period)
                result.update(fb)
            except Exception:
                pass
        return result

    def fetch_nifty_and_vix(self, period: str = "1y") -> tuple[pd.DataFrame, float]:
        days = _period_to_days(period)
        nifty_df = pd.DataFrame()
        vix = 14.5

        nifty_token = self._directory.index_token("NIFTY")
        if nifty_token is not None:
            try:
                nifty_df = self._fetch_token_ohlcv(nifty_token, days)
            except Exception:
                nifty_df = pd.DataFrame()

        try:
            q = self._kite.quote(["NSE:INDIA VIX"])
            vix_val = float((q.get("NSE:INDIA VIX") or {}).get("last_price") or 0.0)
            if 5.0 <= vix_val <= 90.0:
                vix = round(vix_val, 2)
        except Exception:
            pass

        if nifty_df.empty:
            try:
                fb_nifty, fb_vix = self._fallback.fetch_nifty_and_vix(period=period)
                nifty_df = fb_nifty
                if vix == 14.5:
                    vix = fb_vix
            except Exception:
                pass

        return nifty_df, vix

    def _fetch_futures_oi_change_pct(self, fut_token: int, current_oi: int) -> float | None:
        if current_oi <= 0:
            return None
        try:
            to_dt = datetime.now()
            from_dt = to_dt - timedelta(days=7)
            candles = self._kite.historical_data(fut_token, from_dt, to_dt, "day", oi=True)
            if len(candles) >= 2:
                prev_oi = int(candles[-2].get("oi") or 0)
                if prev_oi > 0:
                    return round(((current_oi - prev_oi) / prev_oi) * 100.0, 2)
        except Exception:
            pass
        return None

    def fetch_option_chain(self, meta: StockMeta, ohlcv: pd.DataFrame) -> OptionChain:
        close = ohlcv["Close"].astype(float)
        spot_hist = float(close.iloc[-1])

        expiry = self._directory.positional_expiry(meta.symbol, min_dte=7)
        if expiry is None:
            return generate_synthetic_option_chain(
                meta=meta, spot=spot_hist, hv=0.24, change_pct=0.0, trend_bias=0.0, source="bs_estimated"
            )

        opt_specs = self._directory.option_contracts(meta.symbol, expiry, spot_hist, num_steps_each_side=10)
        fut_spec = self._directory.active_future(meta.symbol, expiry)
        spot_key = self._directory.spot_quote_key(meta)

        quote_keys = [spot_key]
        if fut_spec is not None:
            quote_keys.append(f"NFO:{fut_spec.tradingsymbol}")
        quote_keys.extend(f"NFO:{s.tradingsymbol}" for s in opt_specs)

        quotes: dict[str, dict] = {}
        try:
            for batch in _chunked(quote_keys, 200):
                quotes.update(self._kite.quote(batch))
        except Exception:
            return generate_synthetic_option_chain(
                meta=meta, spot=spot_hist, hv=0.24, change_pct=0.0, trend_bias=0.0, source="bs_estimated"
            )

        spot_live = float((quotes.get(spot_key) or {}).get("last_price") or spot_hist)
        dte = max((expiry - date.today()).days, 1)
        t_years = dte / 365.0

        futures_price: float | None = None
        futures_oi: int | None = None
        futures_oi_chg_pct: float | None = None
        lot_size = meta.lot_size

        if fut_spec is not None:
            lot_size = fut_spec.lot_size
            fq = quotes.get(f"NFO:{fut_spec.tradingsymbol}") or {}
            fp = float(fq.get("last_price") or 0.0)
            foi = int(fq.get("oi") or 0)
            futures_price = round(fp, 2) if fp > 0 else None
            futures_oi = foi if foi > 0 else None
            if foi > 0:
                futures_oi_chg_pct = self._fetch_futures_oi_change_pct(fut_spec.instrument_token, foi)

        contracts: list[OptionContract] = []
        for spec in opt_specs:
            lot_size = spec.lot_size
            q = quotes.get(f"NFO:{spec.tradingsymbol}") or {}
            ltp = float(q.get("last_price") or 0.0)
            oi = int(q.get("oi") or 0)
            vol = int(q.get("volume") or 0)
            depth = q.get("depth") or {}
            buys = depth.get("buy") or []
            sells = depth.get("sell") or []
            bid = float(buys[0].get("price") or 0.0) if buys else 0.0
            ask = float(sells[0].get("price") or 0.0) if sells else 0.0

            opt_type: OptionType = "CE" if spec.instrument_type == "CE" else "PE"
            iv = implied_volatility(
                market_price=ltp,
                spot=spot_live,
                strike=spec.strike,
                t_years=t_years,
                rate=DEFAULT_RISK_FREE_RATE,
                option_type=opt_type,
                fallback_iv=0.22,
            )
            bs = bs_price_and_greeks(
                spot=spot_live,
                strike=spec.strike,
                t_years=t_years,
                rate=DEFAULT_RISK_FREE_RATE,
                iv=iv,
                option_type=opt_type,
            )
            contracts.append(
                OptionContract(
                    strike=spec.strike,
                    option_type=opt_type,
                    expiry=expiry,
                    ltp=round(ltp if ltp > 0 else bs.price, 2),
                    oi=oi,
                    change_in_oi=0,
                    volume=vol,
                    iv=round(iv, 4),
                    bid=bid,
                    ask=ask,
                    delta=round(bs.delta, 4),
                    gamma=round(bs.gamma, 6),
                    theta=round(bs.theta, 4),
                    vega=round(bs.vega, 4),
                )
            )

        if not contracts:
            return generate_synthetic_option_chain(
                meta=meta, spot=spot_live, hv=0.24, change_pct=0.0, trend_bias=0.0, source="bs_estimated"
            )

        return OptionChain(
            symbol=meta.symbol,
            spot=round(spot_live, 2),
            expiry=expiry,
            dte=dte,
            lot_size=lot_size,
            contracts=contracts,
            futures_price=futures_price,
            futures_oi=futures_oi,
            futures_oi_change_pct=futures_oi_chg_pct,
            source="kite_live",
            as_of=datetime.now(),
        )

    def fetch_news(self, meta: StockMeta) -> NewsSnapshot:
        return self._news_client.fetch_news(meta)
