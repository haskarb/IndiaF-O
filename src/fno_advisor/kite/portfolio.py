"""Zerodha Kite portfolio, margin, and positions sync service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class KitePosition:
    """Open net position synced from Zerodha Kite."""

    tradingsymbol: str
    exchange: str
    product: str
    quantity: int
    average_price: float
    last_price: float
    pnl: float
    m2m: float


@dataclass(frozen=True)
class KiteHolding:
    """CNC equity holding synced from Zerodha Kite."""

    tradingsymbol: str
    quantity: int
    average_price: float
    last_price: float
    pnl: float


@dataclass(frozen=True)
class KiteAccountSnapshot:
    """Account-level margin, positions, holdings, and M2M summary."""

    available_margin: float
    available_cash: float
    used_margin: float
    total_m2m_pnl: float
    open_positions: list[KitePosition]
    holdings: list[KiteHolding]


class KitePortfolioService:
    """Reads live margins, positions, and holdings from an authenticated Kite client."""

    def __init__(self, kite_client: Any) -> None:
        self._kite = kite_client

    def fetch_account_snapshot(self) -> KiteAccountSnapshot:
        margins_raw = self._kite.margins("equity") or {}
        avail = margins_raw.get("available") or {}
        util = margins_raw.get("utilised") or {}

        available_margin = float(
            avail.get("live_balance")
            or margins_raw.get("net")
            or avail.get("cash")
            or 0.0
        )
        available_cash = float(avail.get("cash") or 0.0)
        used_margin = float(util.get("debits") or 0.0)

        pos_raw = (self._kite.positions() or {}).get("net") or []
        open_positions: list[KitePosition] = []
        total_m2m = 0.0
        for row in pos_raw:
            total_m2m += float(row.get("m2m") or row.get("pnl") or 0.0)
            qty = int(row.get("quantity") or 0)
            if qty == 0:
                continue
            open_positions.append(
                KitePosition(
                    tradingsymbol=str(row.get("tradingsymbol") or ""),
                    exchange=str(row.get("exchange") or "NFO"),
                    product=str(row.get("product") or "NRML"),
                    quantity=qty,
                    average_price=float(row.get("average_price") or 0.0),
                    last_price=float(row.get("last_price") or 0.0),
                    pnl=float(row.get("pnl") or 0.0),
                    m2m=float(row.get("m2m") or 0.0),
                )
            )

        holdings_raw = self._kite.holdings() or []
        holdings = [
            KiteHolding(
                tradingsymbol=str(h.get("tradingsymbol") or ""),
                quantity=int(h.get("quantity") or 0),
                average_price=float(h.get("average_price") or 0.0),
                last_price=float(h.get("last_price") or 0.0),
                pnl=float(h.get("pnl") or 0.0),
            )
            for h in holdings_raw
            if int(h.get("quantity") or 0) > 0
        ]

        return KiteAccountSnapshot(
            available_margin=round(available_margin, 2),
            available_cash=round(available_cash, 2),
            used_margin=round(used_margin, 2),
            total_m2m_pnl=round(total_m2m, 2),
            open_positions=open_positions,
            holdings=holdings,
        )
