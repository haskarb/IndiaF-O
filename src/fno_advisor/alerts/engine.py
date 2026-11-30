"""Pure domain logic for IST market-hours alert gating, digest building, dedup, and formatting."""

from __future__ import annotations

import html
import json
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from fno_advisor.analytics.position_manager import PositionAdvice
from fno_advisor.models import StockRecommendation
from fno_advisor.scanner import ScanResult

IST = ZoneInfo("Asia/Kolkata")

SCHEDULE_SLOTS: tuple[tuple[str, int, int, str], ...] = (
    ("open_0925", 9, 25, "09:25 IST Post-Open"),
    ("preclose_1510", 15, 10, "15:10 IST Pre-Close"),
)

AlertCategory = Literal[
    "POSITION_EXIT",
    "POSITION_ROLL",
    "POSITION_BOOK",
    "POSITION_CHANGE",
    "EXPIRY_RISK",
    "EARNINGS_RISK",
    "CONVICTION_SETUP",
]
AlertSeverity = Literal["CRITICAL", "HIGH", "INFO"]

_SEVERITY_RANK: dict[AlertSeverity, int] = {"CRITICAL": 3, "HIGH": 2, "INFO": 1}
_CATEGORY_RANK: dict[AlertCategory, int] = {
    "POSITION_EXIT": 6,
    "POSITION_ROLL": 5,
    "POSITION_BOOK": 4,
    "POSITION_CHANGE": 3,
    "EXPIRY_RISK": 3,
    "EARNINGS_RISK": 2,
    "CONVICTION_SETUP": 1,
}
_ACTION_URGENCY: dict[str, int] = {
    "EXIT NOW": 5,
    "ROLL / ADJUST": 4,
    "BOOK PROFIT": 3,
    "TRAIL STOP": 2,
    "HOLD": 1,
}


def now_ist() -> datetime:
    """Return the current timezone-aware timestamp in Asia/Kolkata (IST)."""
    return datetime.now(IST)


def _ensure_ist(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def is_nse_trading_day(dt_ist: datetime) -> bool:
    """Return True on Monday–Friday in IST (weekend guard)."""
    return _ensure_ist(dt_ist).weekday() < 5


def is_nse_market_hours(dt_ist: datetime) -> bool:
    """Return True during NSE F&O live session (Mon–Fri, 09:15–15:30 IST)."""
    ist_dt = _ensure_ist(dt_ist)
    if not is_nse_trading_day(ist_dt):
        return False
    mins = ist_dt.hour * 60 + ist_dt.minute
    return (9 * 60 + 15) <= mins <= (15 * 60 + 30)


def active_schedule_slot(
    dt_ist: datetime,
    tolerance_minutes: int = 20,
) -> tuple[str, str] | None:
    """Return `(slot_id, slot_label)` if `dt_ist` falls within an NSE alert window."""
    ist_dt = _ensure_ist(dt_ist)
    if not is_nse_trading_day(ist_dt):
        return None
    now_minutes = ist_dt.hour * 60 + ist_dt.minute
    for slot_id, hh, mm, label in SCHEDULE_SLOTS:
        target_minutes = hh * 60 + mm
        delta = now_minutes - target_minutes
        if -1 <= delta <= tolerance_minutes:
            return slot_id, label
    return None


@dataclass(frozen=True)
class AlertConfig:
    """Thresholds and scanner defaults for market-hours alerts."""

    min_conviction_score: float = 72.0
    max_setups: int = 5
    expiry_warn_dte: int = 4
    earnings_warn_days: int = 3
    include_watching_paper: bool = False
    preset: str = "Top 15 Liquid F&O"
    capital_inr: float = 500_000.0
    risk_pct: float = 2.0
    risk_profile: str = "Balanced"


@dataclass(frozen=True)
class AlertItem:
    """Single actionable position or conviction-setup alert."""

    dedup_key: str
    category: AlertCategory
    severity: AlertSeverity
    symbol: str
    title: str
    detail: str
    action_hint: str


@dataclass
class AlertDigest:
    """Aggregated market-hours alert digest ready for formatting & dispatch."""

    generated_at_ist: datetime
    slot_label: str
    regime_summary: str
    data_source: str
    kite_connected: bool
    items: list[AlertItem]
    suppressed_count: int = 0


def _fmt_inr_compact(val: float) -> str:
    sign = "-" if val < 0 else ("+" if val > 0 else "")
    return f"{sign}₹{abs(val):,.0f}"


def _primary_strategy_name_and_pop(rec: StockRecommendation) -> tuple[str, float] | None:
    if not rec.strategies:
        return None
    strat = next((s for s in rec.strategies if s.is_primary), rec.strategies[0])
    return strat.name, float(strat.pop_pct)


def _position_alert_item(
    adv: PositionAdvice,
    cfg: AlertConfig,
    rec_by_symbol: dict[str, StockRecommendation],
) -> AlertItem | None:
    src_tag = "Kite" if adv.source == "kite_live" else "Paper"
    pnl_parts: list[str] = []
    if adv.source == "kite_live" or abs(adv.pnl_inr) > 0:
        pnl_parts.append(f"P&L {_fmt_inr_compact(adv.pnl_inr)}")
    if adv.pnl_pct is not None:
        pnl_parts.append(f"{adv.pnl_pct:+.1f}%")
    if adv.dte is not None:
        pnl_parts.append(f"{adv.dte} DTE")
    stats_str = " | ".join(pnl_parts) if pnl_parts else "Tracked"

    action_map: dict[str, tuple[AlertCategory, AlertSeverity, str]] = {
        "EXIT NOW": ("POSITION_EXIT", "CRITICAL", "EXIT"),
        "ROLL / ADJUST": ("POSITION_ROLL", "HIGH", "ROLL"),
        "BOOK PROFIT": ("POSITION_BOOK", "HIGH", "BOOK"),
    }
    if adv.action in action_map:
        cat, sev, key_tag = action_map[adv.action]
        hint = (
            adv.warnings[0]
            if adv.warnings
            else (adv.reasons[0] if adv.reasons else "Review closing basket in Exit / Hold advisor.")
        )
        return AlertItem(
            dedup_key=f"POS:{key_tag}:{adv.source}:{adv.underlying}:{adv.strategy_name}",
            category=cat,
            severity=sev,
            symbol=adv.underlying,
            title=f"[{src_tag}] {adv.action}: {adv.underlying} — {adv.strategy_name}",
            detail=f"{stats_str} · {adv.headline}",
            action_hint=hint,
        )

    if adv.dte is not None and adv.dte <= cfg.expiry_warn_dte:
        return AlertItem(
            dedup_key=f"POS:DTE:{adv.source}:{adv.underlying}:{adv.strategy_name}",
            category="EXPIRY_RISK",
            severity="HIGH",
            symbol=adv.underlying,
            title=f"[{src_tag}] Expiry Risk ({adv.dte} DTE): {adv.underlying} — {adv.strategy_name}",
            detail=f"{stats_str} · {adv.headline}",
            action_hint="Close or roll to next monthly expiry to avoid gamma/margin spike.",
        )

    rec = rec_by_symbol.get(adv.underlying)
    days_earn = rec.news.days_to_earnings if (rec and rec.news) else None
    if days_earn is not None and days_earn <= cfg.earnings_warn_days:
        return AlertItem(
            dedup_key=f"POS:EARN:{adv.source}:{adv.underlying}:{adv.strategy_name}",
            category="EARNINGS_RISK",
            severity="HIGH",
            symbol=adv.underlying,
            title=f"[{src_tag}] Earnings in {days_earn}d: {adv.underlying} — {adv.strategy_name}",
            detail=f"{stats_str} · Event volatility / gap risk ahead.",
            action_hint="Hedge open risk or reduce short gamma before results.",
        )

    return None


def build_alert_digest(
    scan_result: ScanResult,
    kite_advices: list[PositionAdvice],
    paper_advices: list[PositionAdvice],
    config: AlertConfig | None = None,
    now_dt: datetime | None = None,
    slot_label: str = "Manual Check",
    kite_connected: bool = False,
) -> AlertDigest:
    """Build prioritized alert digest across live/paper positions and top conviction setups."""
    cfg = config or AlertConfig()
    ist_now = _ensure_ist(now_dt) if now_dt is not None else now_ist()
    rec_by_symbol = {r.meta.symbol: r for r in scan_result.recommendations}

    items: list[AlertItem] = []
    for adv in [*kite_advices, *paper_advices]:
        item = _position_alert_item(adv, cfg, rec_by_symbol)
        if item is not None:
            items.append(item)

    qualifying: list[StockRecommendation] = [
        rec
        for rec in scan_result.recommendations
        if rec.signal in ("STRONG BUY", "STRONG SHORT")
        or (
            rec.signal in ("BUY", "SELL / SHORT")
            and rec.score.total_score >= cfg.min_conviction_score
        )
    ]
    qualifying.sort(key=lambda r: r.score.total_score, reverse=True)

    for rec in qualifying[: max(0, cfg.max_setups)]:
        sev: AlertSeverity = (
            "HIGH" if rec.signal in ("STRONG BUY", "STRONG SHORT") else "INFO"
        )
        strat_info = _primary_strategy_name_and_pop(rec)
        strat_str = (
            f"Strategy: {strat_info[0]} ({strat_info[1]:.0f}% PoP)"
            if strat_info is not None
            else f"Plan: {rec.trade_plan.direction}"
        )
        days_earn = rec.news.days_to_earnings if rec.news else None
        earn_note = (
            f" · ⚠️ Earnings in {days_earn}d"
            if days_earn is not None and days_earn <= cfg.earnings_warn_days
            else ""
        )
        detail = (
            f"Score {rec.score.total_score:.1f}/100 · Spot ₹{rec.technicals.spot:,.1f} · "
            f"{rec.technicals.entry_trigger} · H={rec.technicals.hurst:.2f} · "
            f"{rec.derivatives.oi_buildup}{earn_note}"
        )
        items.append(
            AlertItem(
                dedup_key=f"SETUP:{rec.signal}:{rec.meta.symbol}",
                category="CONVICTION_SETUP",
                severity=sev,
                symbol=rec.meta.symbol,
                title=f"{rec.signal}: {rec.meta.symbol} ({rec.score.total_score:.1f}/100)",
                detail=detail,
                action_hint=strat_str,
            )
        )

    items.sort(
        key=lambda i: (_SEVERITY_RANK[i.severity], _CATEGORY_RANK[i.category]),
        reverse=True,
    )

    reg = scan_result.regime
    regime_summary = (
        f"NIFTY {reg.nifty_spot:,.1f} ({reg.nifty_change_pct:+.2f}%, {reg.nifty_trend}) · "
        f"VIX {reg.india_vix:.2f} ({reg.vix_regime}) · "
        f"Breadth {reg.advance_count}A/{reg.decline_count}D"
    )
    return AlertDigest(
        generated_at_ist=ist_now,
        slot_label=slot_label,
        regime_summary=regime_summary,
        data_source=reg.source_summary,
        kite_connected=kite_connected,
        items=items,
    )


@dataclass(frozen=True)
class PositionDecisionChange:
    """State transition recorded when an open position changes Hold/Exit decision."""

    state_key: str
    position_id: str
    source: str
    underlying: str
    strategy_name: str
    previous_action: str | None
    new_action: str
    advice: PositionAdvice
    changed_at_ist: datetime


def position_state_key(adv: PositionAdvice) -> str:
    """Return a stable persistence key for an open Kite or Paper trade position."""
    if adv.source == "paper_trade":
        return f"paper_trade:{adv.position_id}"
    return f"{adv.source}:{adv.underlying}:{adv.strategy_name}"


def detect_position_changes(
    advices: list[PositionAdvice],
    prev_states: dict[str, dict[str, str]],
    now_dt: datetime | None = None,
) -> tuple[list[PositionDecisionChange], dict[str, dict[str, str]]]:
    """Compare current `advices` against `prev_states` and emit real decision transitions."""
    ist_now = _ensure_ist(now_dt) if now_dt is not None else now_ist()
    ts_str = ist_now.strftime("%Y-%m-%d %H:%M:%S IST")
    new_states: dict[str, dict[str, str]] = {}
    changes: list[PositionDecisionChange] = []

    for adv in advices:
        key = position_state_key(adv)
        prev_entry = prev_states.get(key) or {}
        prev_action = prev_entry.get("action")
        new_states[key] = {
            "action": adv.action,
            "underlying": adv.underlying,
            "strategy_name": adv.strategy_name,
            "source": adv.source,
            "headline": adv.headline,
            "updated_at_ist": ts_str,
        }

        is_urgent_new = prev_action is None and adv.action in (
            "EXIT NOW",
            "ROLL / ADJUST",
            "BOOK PROFIT",
        )
        is_flip = prev_action is not None and prev_action != adv.action
        if is_flip or is_urgent_new:
            changes.append(
                PositionDecisionChange(
                    state_key=key,
                    position_id=adv.position_id,
                    source=adv.source,
                    underlying=adv.underlying,
                    strategy_name=adv.strategy_name,
                    previous_action=prev_action,
                    new_action=adv.action,
                    advice=adv,
                    changed_at_ist=ist_now,
                )
            )

    changes.sort(key=lambda c: _ACTION_URGENCY.get(c.new_action, 0), reverse=True)
    return changes, new_states


def build_transition_digest(
    changes: list[PositionDecisionChange],
    regime_summary: str,
    data_source: str,
    kite_connected: bool,
    now_dt: datetime | None = None,
    slot_label: str = "Live Position Watch",
) -> AlertDigest:
    """Build an immediate `AlertDigest` focused strictly on Hold/Exit decision transitions."""
    ist_now = _ensure_ist(now_dt) if now_dt is not None else now_ist()
    cat_sev_map: dict[str, tuple[AlertCategory, AlertSeverity]] = {
        "EXIT NOW": ("POSITION_EXIT", "CRITICAL"),
        "ROLL / ADJUST": ("POSITION_ROLL", "HIGH"),
        "BOOK PROFIT": ("POSITION_BOOK", "HIGH"),
        "TRAIL STOP": ("POSITION_CHANGE", "HIGH"),
        "HOLD": ("POSITION_CHANGE", "INFO"),
    }

    items: list[AlertItem] = []
    for ch in changes:
        adv = ch.advice
        src_tag = "Kite" if adv.source == "kite_live" else "Paper"
        cat, sev = cat_sev_map.get(ch.new_action, ("POSITION_CHANGE", "INFO"))
        transition_txt = (
            f"{ch.previous_action} → {ch.new_action}"
            if ch.previous_action is not None
            else f"NEW {ch.new_action}"
        )

        stats: list[str] = []
        if adv.source == "kite_live" or abs(adv.pnl_inr) > 0:
            stats.append(f"P&L {_fmt_inr_compact(adv.pnl_inr)}")
        if adv.pnl_pct is not None:
            stats.append(f"{adv.pnl_pct:+.1f}%")
        if adv.dte is not None:
            stats.append(f"{adv.dte} DTE")
        if adv.live_spot is not None:
            stats.append(f"Spot ₹{adv.live_spot:,.1f}")
        stats_str = " | ".join(stats) if stats else "Tracked"

        hint = (
            adv.warnings[0]
            if adv.warnings
            else (adv.reasons[0] if adv.reasons else "Review position in Exit / Hold advisor.")
        )
        items.append(
            AlertItem(
                dedup_key=f"TRANSITION:{ch.state_key}:{ch.previous_action or 'NEW'}->{ch.new_action}:{ist_now.strftime('%H%M%S')}",
                category=cat,
                severity=sev,
                symbol=ch.underlying,
                title=f"[{src_tag}] {transition_txt}: {ch.underlying} — {ch.strategy_name}",
                detail=f"{stats_str} · {adv.headline}",
                action_hint=hint,
            )
        )

    return AlertDigest(
        generated_at_ist=ist_now,
        slot_label=slot_label,
        regime_summary=regime_summary,
        data_source=data_source,
        kite_connected=kite_connected,
        items=items,
    )


class AlertHistoryStore:
    """Thread-safe daily IST deduplication, slot lock, and position transition store."""

    def __init__(self, path: Path | str = Path("data/alert_history.json")) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def _read_raw(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_raw(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @staticmethod
    def _prune_old_days(data: dict[str, Any], ist_date: str, keep_days: int = 7) -> dict[str, Any]:
        try:
            anchor = date.fromisoformat(ist_date)
        except ValueError:
            return data
        cutoff = anchor - timedelta(days=keep_days)
        kept: dict[str, Any] = {}
        for day_key, val in data.items():
            if day_key.startswith("_"):
                kept[day_key] = val
                continue
            try:
                if date.fromisoformat(day_key) >= cutoff:
                    kept[day_key] = val
            except ValueError:
                continue
        return kept

    def load_position_states(self) -> dict[str, dict[str, str]]:
        """Return persisted last-known Hold/Exit decision map keyed by `position_state_key`."""
        with self._lock:
            data = self._read_raw()
        raw_states = data.get("_position_states")
        return dict(raw_states) if isinstance(raw_states, dict) else {}

    def load_recent_transitions(self, limit: int = 15) -> list[dict[str, str]]:
        """Return most recent recorded Hold/Exit decision transitions."""
        with self._lock:
            data = self._read_raw()
        raw_list = data.get("_recent_transitions")
        if not isinstance(raw_list, list):
            return []
        return [dict(item) for item in raw_list[: max(0, limit)] if isinstance(item, dict)]

    def save_position_states(
        self,
        states: dict[str, dict[str, str]],
        transitions: list[PositionDecisionChange] | None = None,
        max_history: int = 25,
    ) -> None:
        """Persist current `states` and prepend any new Hold/Exit decision transitions."""
        with self._lock:
            data = self._read_raw()
            data["_position_states"] = states
            if transitions:
                existing = data.get("_recent_transitions")
                history_rows = list(existing) if isinstance(existing, list) else []
                new_rows = [
                    {
                        "changed_at_ist": ch.changed_at_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
                        "source": "Kite" if ch.source == "kite_live" else "Paper",
                        "underlying": ch.underlying,
                        "strategy_name": ch.strategy_name,
                        "previous_action": ch.previous_action or "NEW",
                        "new_action": ch.new_action,
                        "headline": ch.advice.headline,
                    }
                    for ch in transitions
                ]
                data["_recent_transitions"] = (new_rows + history_rows)[:max_history]
            self._write_raw(data)

    def has_completed_slot(self, ist_date: str, slot_id: str) -> bool:
        """Return True if `slot_id` already ran on `ist_date`."""
        with self._lock:
            data = self._read_raw()
        day_rec = data.get(ist_date) or {}
        slots = day_rec.get("completed_slots") or []
        return slot_id in slots

    def filter_new_items(
        self,
        digest: AlertDigest,
        ist_date: str,
        force: bool = False,
    ) -> AlertDigest:
        """Filter out items already sent on `ist_date` unless `force=True`."""
        if force:
            return digest
        with self._lock:
            data = self._read_raw()
        sent_set = set((data.get(ist_date) or {}).get("sent_keys") or [])
        kept = [item for item in digest.items if item.dedup_key not in sent_set]
        suppressed = len(digest.items) - len(kept)
        return AlertDigest(
            generated_at_ist=digest.generated_at_ist,
            slot_label=digest.slot_label,
            regime_summary=digest.regime_summary,
            data_source=digest.data_source,
            kite_connected=digest.kite_connected,
            items=kept,
            suppressed_count=digest.suppressed_count + suppressed,
        )

    def record_run(
        self,
        ist_date: str,
        sent_keys: list[str],
        slot_id: str | None = None,
    ) -> None:
        """Persist `sent_keys` and optional `slot_id` for `ist_date`, pruning stale dates."""
        with self._lock:
            data = self._prune_old_days(self._read_raw(), ist_date)
            day_rec = dict(data.get(ist_date) or {})
            existing_keys = list(day_rec.get("sent_keys") or [])
            for k in sent_keys:
                if k not in existing_keys:
                    existing_keys.append(k)
            existing_slots = list(day_rec.get("completed_slots") or [])
            if slot_id and slot_id not in existing_slots:
                existing_slots.append(slot_id)
            day_rec["sent_keys"] = existing_keys
            day_rec["completed_slots"] = existing_slots
            day_rec["last_run_ist"] = now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
            data[ist_date] = day_rec
            self._write_raw(data)


def format_telegram_html(digest: AlertDigest, max_chars: int = 3900) -> str:
    """Render `digest` as Telegram-safe HTML capped cleanly below Telegram's 4096-char limit."""
    ts_str = digest.generated_at_ist.strftime("%d %b %Y %H:%M IST")
    kite_txt = "Connected" if digest.kite_connected else "Disconnected"
    lines: list[str] = [
        f"<b>India F&amp;O Alerts — {html.escape(digest.slot_label, quote=False)}</b>",
        f"<i>{html.escape(ts_str, quote=False)}</i>",
        html.escape(digest.regime_summary, quote=False),
        f"Feed: {html.escape(digest.data_source, quote=False)} | Kite: {kite_txt}",
        "",
    ]

    pos_items = [i for i in digest.items if i.category != "CONVICTION_SETUP"]
    setup_items = [i for i in digest.items if i.category == "CONVICTION_SETUP"]

    def _sev_icon(sev: AlertSeverity) -> str:
        if sev == "CRITICAL":
            return "🚨"
        if sev == "HIGH":
            return "⚠️"
        return "📈"

    def _append_group(header: str, group: list[AlertItem]) -> None:
        if not group:
            return
        lines.append(f"<b>{header} ({len(group)})</b>")
        for item in group:
            title_esc = html.escape(item.title, quote=False)
            detail_esc = html.escape(item.detail, quote=False)
            hint_esc = html.escape(item.action_hint, quote=False)
            block = (
                f"{_sev_icon(item.severity)} <b>{title_esc}</b>\n"
                f"   {detail_esc}\n"
                f"   <i>{hint_esc}</i>"
            )
            candidate = "\n".join(lines + [block])
            if len(candidate) > max_chars - 60:
                lines.append("<i>...truncated additional alerts to fit message limit.</i>")
                return
            lines.append(block)
        lines.append("")

    _append_group("Position Action Alerts", pos_items)
    _append_group("Top Conviction Setups", setup_items)

    if not digest.items:
        lines.append("<i>No actionable position exits or qualifying high-conviction setups right now.</i>")

    if digest.suppressed_count > 0:
        lines.append(f"<i>({digest.suppressed_count} repeat alert(s) suppressed today)</i>")

    text = "\n".join(lines).strip()
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def format_macos_notification(digest: AlertDigest) -> tuple[str, str, str]:
    """Return `(title, subtitle, body)` concise strings for macOS Notification Center."""
    crit_cnt = sum(1 for i in digest.items if i.severity == "CRITICAL")
    high_cnt = sum(1 for i in digest.items if i.severity == "HIGH")
    title = f"India F&O Alerts ({digest.slot_label})"

    if not digest.items:
        subtitle = digest.generated_at_ist.strftime("%H:%M IST")
        body = "All clear — no urgent position exits or new conviction setups."
        return title, subtitle, body

    subtitle = f"{len(digest.items)} alert(s)"
    if crit_cnt or high_cnt:
        subtitle += f" · {crit_cnt} critical, {high_cnt} high"

    top_parts = [f"{i.symbol} ({i.category.replace('POSITION_', '').replace('CONVICTION_', '')})" for i in digest.items[:4]]
    more = f" +{len(digest.items) - 4} more" if len(digest.items) > 4 else ""
    body = "; ".join(top_parts) + more
    return title, subtitle, body


def format_plain_summary(digest: AlertDigest) -> str:
    """Render `digest` as readable plain text for stdout and `data/alerts.log`."""
    ts_str = digest.generated_at_ist.strftime("%Y-%m-%d %H:%M IST")
    kite_txt = "Connected" if digest.kite_connected else "Disconnected"
    out = [
        f"[{ts_str}] {digest.slot_label} | Feed: {digest.data_source} | Kite: {kite_txt}",
        digest.regime_summary,
    ]
    if not digest.items:
        out.append("No new actionable alerts.")
    else:
        for item in digest.items:
            out.append(f"- [{item.severity}] {item.title}")
            out.append(f"  {item.detail}")
            out.append(f"  -> {item.action_hint}")
    if digest.suppressed_count > 0:
        out.append(f"({digest.suppressed_count} duplicate alert(s) suppressed today)")
    return "\n".join(out)
