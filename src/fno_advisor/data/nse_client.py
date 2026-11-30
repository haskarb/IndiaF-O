"""NSE India public option chain client with cookie warm-up and Greek enrichment."""

from __future__ import annotations

import threading
import time
from datetime import date, datetime
from urllib.parse import quote

import requests

from fno_advisor.analytics.black_scholes import (
    DEFAULT_RISK_FREE_RATE,
    bs_price_and_greeks,
)
from fno_advisor.models import OptionChain, OptionContract, StockMeta


class NseOptionChainClient:
    """Lightweight NSE option-chain fetcher that fails gracefully if rate-limited."""

    BASE_URL = "https://www.nseindia.com"
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/option-chain",
    }

    def __init__(
        self,
        timeout_sec: float = 3.5,
        max_consecutive_failures: int = 2,
        cooldown_sec: float = 120.0,
    ) -> None:
        self.timeout_sec = timeout_sec
        self._max_consecutive_failures = max(1, max_consecutive_failures)
        self._cooldown_sec = max(1.0, cooldown_sec)
        self._session = requests.Session()
        self._session.headers.update(self.HEADERS)
        self._warmed = False
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._blocked_until = 0.0

    def _ensure_cookies(self) -> None:
        with self._lock:
            if self._warmed:
                return
            self._session.get(self.BASE_URL, timeout=self.timeout_sec)
            self._session.get(f"{self.BASE_URL}/option-chain", timeout=self.timeout_sec)
            self._warmed = True

    def _record_failure(self) -> None:
        with self._lock:
            self._warmed = False
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._max_consecutive_failures:
                self._blocked_until = time.monotonic() + self._cooldown_sec

    def _record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._blocked_until = 0.0

    def fetch_option_chain(self, meta: StockMeta, fallback_spot: float = 0.0) -> OptionChain | None:
        """Fetch positional option chain from NSE with circuit-breaker protection."""
        if time.monotonic() < self._blocked_until:
            return None
        try:
            self._ensure_cookies()
            endpoint = (
                f"{self.BASE_URL}/api/option-chain-indices?symbol={quote(meta.symbol)}"
                if meta.is_index
                else f"{self.BASE_URL}/api/option-chain-equities?symbol={quote(meta.symbol)}"
            )
            resp = self._session.get(endpoint, timeout=self.timeout_sec)
            if resp.status_code != 200:
                self._record_failure()
                return None
            payload = resp.json()
            chain = self._parse_payload(meta, payload, fallback_spot)
            if chain is not None:
                self._record_success()
            return chain
        except Exception:
            self._record_failure()
            return None

    def _parse_payload(
        self, meta: StockMeta, payload: dict, fallback_spot: float
    ) -> OptionChain | None:
        records = payload.get("records") or {}
        expiry_strs = records.get("expiryDates") or []
        raw_rows = records.get("data") or []
        if not expiry_strs or not raw_rows:
            return None

        today = date.today()
        parsed_expiries: list[tuple[str, date, int]] = []
        for s in expiry_strs:
            try:
                exp_date = datetime.strptime(s, "%d-%b-%Y").date()
                parsed_expiries.append((s, exp_date, (exp_date - today).days))
            except ValueError:
                continue
        if not parsed_expiries:
            return None

        positional = [e for e in parsed_expiries if e[2] >= 7]
        target_str, target_date, dte = positional[0] if positional else parsed_expiries[0]
        dte = max(dte, 1)

        spot = float(records.get("underlyingValue") or fallback_spot or 0.0)
        if spot <= 0:
            return None

        t_years = dte / 365.0
        contracts: list[OptionContract] = []
        for row in raw_rows:
            if row.get("expiryDate") != target_str:
                continue
            strike = float(row.get("strikePrice") or 0.0)
            if strike <= 0:
                continue
            for opt_type in ("CE", "PE"):
                side = row.get(opt_type)
                if not isinstance(side, dict):
                    continue
                ltp = float(side.get("lastPrice") or 0.0)
                oi = int(side.get("openInterest") or 0)
                doi = int(side.get("changeinOpenInterest") or 0)
                vol = int(side.get("totalTradedVolume") or 0)
                iv_pct = float(side.get("impliedVolatility") or 0.0)
                # NSE reports impliedVolatility in percentage points (e.g. 18.4 -> 0.184)
                iv = iv_pct / 100.0 if iv_pct > 0.0 else 0.20
                bid = float(side.get("bidprice") or 0.0)
                ask = float(side.get("askPrice") or 0.0)

                bs = bs_price_and_greeks(
                    spot=spot,
                    strike=strike,
                    t_years=t_years,
                    rate=DEFAULT_RISK_FREE_RATE,
                    iv=max(iv, 0.10),
                    option_type=opt_type,  # type: ignore[arg-type]
                )
                contracts.append(
                    OptionContract(
                        strike=strike,
                        option_type=opt_type,  # type: ignore[arg-type]
                        expiry=target_date,
                        ltp=ltp if ltp > 0 else round(bs.price, 2),
                        oi=oi,
                        change_in_oi=doi,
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
            return None

        return OptionChain(
            symbol=meta.symbol,
            spot=round(spot, 2),
            expiry=target_date,
            dte=dte,
            lot_size=meta.lot_size,
            contracts=contracts,
            source="nse_live",
            as_of=datetime.now(),
        )
