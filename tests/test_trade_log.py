"""Seam 3a tests: TradeLog CRUD persistence strictly through its public interface."""

from __future__ import annotations

from pathlib import Path

from fno_advisor.storage.trade_log import TradeEntry, TradeLog


def _sample_entry(symbol: str = "RELIANCE", notes: str = "Breakout swing") -> TradeEntry:
    return TradeEntry.create(
        symbol=symbol,
        trade_type="Stock/Futures",
        bias="Bullish",
        summary=f"{symbol} LONG @ 2950-2965",
        entry_ref="2950-2965",
        stop_loss=2880.0,
        target=3090.0,
        max_risk_inr=10000.0,
        notes=notes,
    )


def test_trade_log_save_load_update_delete(tmp_path: Path) -> None:
    log = TradeLog(tmp_path / "paper_trades.json")
    assert log.load_trades() == []

    first = log.save_trade(_sample_entry("RELIANCE", "Long buildup"))
    second = log.save_trade(_sample_entry("TCS", "Bull call spread"))

    loaded = log.load_trades()
    assert len(loaded) == 2
    assert {t.symbol for t in loaded} == {"RELIANCE", "TCS"}
    assert loaded[0].status == "Watching"

    # Update status and verify persistence across a fresh TradeLog instance
    updated = log.update_status(first.trade_id, "Paper Open")
    assert updated is True

    reloaded = TradeLog(tmp_path / "paper_trades.json").load_trades()
    by_id = {t.trade_id: t for t in reloaded}
    assert by_id[first.trade_id].status == "Paper Open"
    assert by_id[second.trade_id].status == "Watching"

    # Delete first entry
    deleted = log.delete_trade(first.trade_id)
    assert deleted is True
    remaining = log.load_trades()
    assert [t.trade_id for t in remaining] == [second.trade_id]

    # Deleting non-existent ID returns False cleanly
    assert log.delete_trade("nonexistent-id") is False
