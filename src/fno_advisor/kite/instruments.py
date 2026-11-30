"""Kite instrument directory for NSE spot/indices and NFO futures/options contracts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from fno_advisor.models import OptionType, StockMeta

_INDEX_SPOT_SYMBOLS: dict[str, str] = {
    "NIFTY": "NIFTY 50",
    "BANKNIFTY": "NIFTY BANK",
    "FINNIFTY": "NIFTY FIN SERVICE",
    "INDIA VIX": "INDIA VIX",
}


@dataclass(frozen=True)
class NfoContractSpec:
    """Normalized NFO futures or option instrument metadata from Kite."""

    instrument_token: int
    tradingsymbol: str
    underlying: str
    expiry: date
    strike: float
    lot_size: int
    instrument_type: str  # "FUT", "CE", "PE"


def _coerce_date(raw: Any) -> date | None:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return datetime.strptime(raw.strip()[:10], "%Y-%m-%d").date()
        except ValueError:
            return None
    return None


def _match_expiry(expiries: list[date], target: date) -> date:
    """Resolve `target` against available NFO expiries (exact -> same month -> >= target -> nearest)."""
    if target in expiries:
        return target
    same_month = [e for e in expiries if (e.year, e.month) == (target.year, target.month)]
    if same_month:
        return min(same_month, key=lambda e: abs((e - target).days))
    after = [e for e in expiries if e >= target]
    if after:
        return min(after)
    return min(expiries, key=lambda e: abs((e - target).days))


class InstrumentDirectory:
    """In-memory index over Zerodha Kite NSE and NFO instrument dumps."""

    def __init__(self, nse_instruments: list[dict], nfo_instruments: list[dict]) -> None:
        self._nse_by_symbol: dict[str, dict] = {}
        for row in nse_instruments:
            ts = str(row.get("tradingsymbol") or "").strip().upper()
            if ts:
                self._nse_by_symbol[ts] = row

        self._futures_by_underlying: dict[str, list[NfoContractSpec]] = defaultdict(list)
        self._options_by_underlying: dict[str, list[NfoContractSpec]] = defaultdict(list)

        for row in nfo_instruments:
            itype = str(row.get("instrument_type") or "").strip().upper()
            if itype not in ("FUT", "CE", "PE"):
                continue
            exp = _coerce_date(row.get("expiry"))
            if exp is None:
                continue
            underlying = str(row.get("name") or "").strip().upper()
            ts = str(row.get("tradingsymbol") or "").strip().upper()
            token = int(row.get("instrument_token") or 0)
            if not underlying or not ts or token <= 0:
                continue
            spec = NfoContractSpec(
                instrument_token=token,
                tradingsymbol=ts,
                underlying=underlying,
                expiry=exp,
                strike=float(row.get("strike") or 0.0),
                lot_size=max(int(row.get("lot_size") or 1), 1),
                instrument_type=itype,
            )
            if itype == "FUT":
                self._futures_by_underlying[underlying].append(spec)
            else:
                self._options_by_underlying[underlying].append(spec)

        for specs in self._futures_by_underlying.values():
            specs.sort(key=lambda s: s.expiry)
        for specs in self._options_by_underlying.values():
            specs.sort(key=lambda s: (s.expiry, s.strike, s.instrument_type))

    @classmethod
    def from_kite(cls, kite_client: Any) -> InstrumentDirectory:
        """Download and index NSE + NFO instrument lists from an authenticated Kite client."""
        nse = kite_client.instruments("NSE")
        nfo = kite_client.instruments("NFO")
        return cls(nse_instruments=nse, nfo_instruments=nfo)

    def _spot_symbol(self, meta: StockMeta) -> str:
        sym = meta.symbol.upper()
        if meta.is_index:
            return _INDEX_SPOT_SYMBOLS.get(sym, sym)
        return sym

    def spot_token(self, meta: StockMeta) -> int | None:
        row = self._nse_by_symbol.get(self._spot_symbol(meta))
        return int(row["instrument_token"]) if row else None

    def spot_quote_key(self, meta: StockMeta) -> str:
        return f"NSE:{self._spot_symbol(meta)}"

    def index_token(self, index_symbol: str) -> int | None:
        key = _INDEX_SPOT_SYMBOLS.get(index_symbol.upper(), index_symbol.upper())
        row = self._nse_by_symbol.get(key)
        return int(row["instrument_token"]) if row else None

    def positional_expiry(
        self, symbol: str, min_dte: int = 7, ref_date: date | None = None
    ) -> date | None:
        """Return nearest NFO expiry for `symbol` with at least `min_dte` days left."""
        today = ref_date or date.today()
        sym = symbol.upper()
        expiries = sorted(
            {s.expiry for s in self._options_by_underlying.get(sym, [])}
            | {s.expiry for s in self._futures_by_underlying.get(sym, [])}
        )
        if not expiries:
            return None
        positional = [e for e in expiries if (e - today).days >= min_dte]
        if positional:
            return positional[0]
        future = [e for e in expiries if e >= today]
        return future[0] if future else expiries[-1]

    def active_future(self, symbol: str, expiry: date) -> NfoContractSpec | None:
        """Return the NFO monthly futures contract matching `expiry` (or nearest valid series)."""
        specs = self._futures_by_underlying.get(symbol.upper(), [])
        if not specs:
            return None
        matched = _match_expiry(sorted({s.expiry for s in specs}), expiry)
        return next(s for s in specs if s.expiry == matched)

    def option_contracts(
        self,
        symbol: str,
        expiry: date,
        spot: float,
        num_steps_each_side: int = 10,
    ) -> list[NfoContractSpec]:
        """Return CE/PE contracts for `expiry` centered around `spot`."""
        specs = [
            s
            for s in self._options_by_underlying.get(symbol.upper(), [])
            if s.expiry == expiry
        ]
        if not specs:
            return []
        strikes = sorted({s.strike for s in specs})
        atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
        lo_idx = max(0, atm_idx - num_steps_each_side)
        hi_idx = min(len(strikes), atm_idx + num_steps_each_side + 1)
        selected_strikes = set(strikes[lo_idx:hi_idx])
        return [s for s in specs if s.strike in selected_strikes]

    def find_option_contract(
        self,
        symbol: str,
        expiry: date,
        strike: float,
        option_type: OptionType,
    ) -> NfoContractSpec | None:
        """Look up the closest NFO option `NfoContractSpec` for order staging."""
        type_specs = [
            s
            for s in self._options_by_underlying.get(symbol.upper(), [])
            if s.instrument_type == option_type
        ]
        if not type_specs:
            return None
        matched_expiry = _match_expiry(sorted({s.expiry for s in type_specs}), expiry)
        specs = [s for s in type_specs if s.expiry == matched_expiry]
        exact = [s for s in specs if abs(s.strike - strike) < 1e-4]
        if exact:
            return exact[0]
        return min(specs, key=lambda s: abs(s.strike - strike))
