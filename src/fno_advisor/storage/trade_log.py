"""Local JSON store for saved F&O stock and option strategy paper trades."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

TradeStatus = Literal["Watching", "Paper Open", "Closed"]
TradeType = Literal["Stock/Futures", "Option Strategy"]


@dataclass
class TradeEntry:
    """Persisted paper trade or watchlist idea."""

    trade_id: str
    created_at: str
    symbol: str
    trade_type: TradeType
    bias: str
    summary: str
    entry_ref: str
    stop_loss: float | None
    target: float | None
    max_risk_inr: float | None
    status: TradeStatus = "Watching"
    notes: str = ""

    @classmethod
    def create(
        cls,
        symbol: str,
        trade_type: TradeType,
        bias: str,
        summary: str,
        entry_ref: str,
        stop_loss: float | None = None,
        target: float | None = None,
        max_risk_inr: float | None = None,
        status: TradeStatus = "Watching",
        notes: str = "",
    ) -> TradeEntry:
        return cls(
            trade_id=uuid.uuid4().hex[:10],
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
            symbol=symbol,
            trade_type=trade_type,
            bias=bias,
            summary=summary,
            entry_ref=entry_ref,
            stop_loss=stop_loss,
            target=target,
            max_risk_inr=max_risk_inr,
            status=status,
            notes=notes,
        )


class TradeLog:
    """Thread-safe JSON-backed paper trade log."""

    def __init__(self, path: Path | str = Path("data/paper_trades.json")) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def _read_raw(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write_raw(self, rows: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def load_trades(self) -> list[TradeEntry]:
        """Return all saved trade entries ordered newest first."""
        with self._lock:
            rows = self._read_raw()
        entries: list[TradeEntry] = []
        for row in rows:
            try:
                entries.append(TradeEntry(**row))
            except TypeError:
                continue
        return entries

    def save_trade(self, entry: TradeEntry) -> TradeEntry:
        """Persist a new trade entry and return it."""
        with self._lock:
            rows = self._read_raw()
            rows.insert(0, asdict(entry))
            self._write_raw(rows)
        return entry

    def update_status(self, trade_id: str, status: TradeStatus) -> bool:
        """Update status for `trade_id`; returns True if found."""
        with self._lock:
            rows = self._read_raw()
            updated = False
            for row in rows:
                if row.get("trade_id") == trade_id:
                    row["status"] = status
                    updated = True
                    break
            if updated:
                self._write_raw(rows)
        return updated

    def delete_trade(self, trade_id: str) -> bool:
        """Delete `trade_id`; returns True if an entry was removed."""
        with self._lock:
            rows = self._read_raw()
            filtered = [r for r in rows if r.get("trade_id") != trade_id]
            if len(filtered) == len(rows):
                return False
            self._write_raw(filtered)
        return True
