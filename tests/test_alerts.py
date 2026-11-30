"""Tests for automated market-hours alerts engine, notifiers, launchd plist, and runner."""

from __future__ import annotations

import plistlib
from datetime import date, datetime, timezone
from pathlib import Path

from fno_advisor.alerts import (
    IST,
    LAUNCHD_LABEL,
    AlertConfig,
    AlertDigest,
    AlertHistoryStore,
    AlertItem,
    MacOSNotifier,
    TelegramNotifier,
    active_schedule_slot,
    build_alert_digest,
    build_launchd_plist,
    build_transition_digest,
    detect_position_changes,
    format_macos_notification,
    format_telegram_html,
    get_channel_status,
    is_nse_market_hours,
)
from fno_advisor.alerts.runner import run_alert_cycle, run_position_watch_cycle
from fno_advisor.analytics.position_manager import PositionAdvice
from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.universe import get_preset_metas
from fno_advisor.models import NewsSnapshot, StockRecommendation
from fno_advisor.scanner import ScanConfig, scan_universe
from fno_advisor.storage.trade_log import TradeEntry, TradeLog


def _sample_scan() -> tuple:
    metas = get_preset_metas("Top 15 Liquid F&O")[:6]
    result = scan_universe(DemoProvider(), metas, ScanConfig(include_news=False))
    return result, metas


def _advice(
    *,
    underlying: str,
    strategy_name: str,
    action: str,
    dte: int | None = 15,
    source: str = "kite_live",
    pnl_inr: float = -4500.0,
    pnl_pct: float | None = -22.0,
) -> PositionAdvice:
    return PositionAdvice(
        position_id=f"{source}_{underlying}_{strategy_name}",
        source=source,  # type: ignore[arg-type]
        underlying=underlying,
        strategy_name=strategy_name,
        bias="Bullish",
        structure_type="Debit",
        expiry=date(2026, 12, 29),
        dte=dte,
        action=action,  # type: ignore[arg-type]
        urgency=5 if action == "EXIT NOW" else 3,
        pnl_inr=pnl_inr,
        pnl_pct=pnl_pct,
        live_spot=1500.0,
        thesis_status="Invalidated" if action == "EXIT NOW" else "Intact",
        suggested_stop=1440.0,
        headline=f"{action} test headline for {underlying}",
        reasons=[f"{action} test reason"],
        warnings=[],
    )


def test_active_schedule_slot_respects_ist_windows_utc_conversion_and_weekends() -> None:
    # Monday 09:25 IST exact (03:55 UTC)
    mon_open_utc = datetime(2026, 11, 30, 3, 55, tzinfo=timezone.utc)
    assert active_schedule_slot(mon_open_utc) == ("open_0925", "09:25 IST Post-Open")

    # Monday 09:40 IST (+15 min catch-up inside 20m tolerance)
    mon_wakeup_ist = datetime(2026, 11, 30, 9, 40, tzinfo=IST)
    assert active_schedule_slot(mon_wakeup_ist) == ("open_0925", "09:25 IST Post-Open")

    # Monday 15:10 IST exact (09:40 UTC)
    mon_preclose_utc = datetime(2026, 11, 30, 9, 40, tzinfo=timezone.utc)
    assert active_schedule_slot(mon_preclose_utc) == ("preclose_1510", "15:10 IST Pre-Close")

    # Off-window weekday times
    assert active_schedule_slot(datetime(2026, 11, 30, 11, 0, tzinfo=IST)) is None
    assert active_schedule_slot(datetime(2026, 11, 30, 16, 0, tzinfo=IST)) is None

    # Weekend (Sunday 09:25 IST) must never trigger
    assert active_schedule_slot(datetime(2026, 11, 29, 9, 25, tzinfo=IST)) is None


def test_build_alert_digest_ranks_severity_and_flags_dte_and_earnings() -> None:
    scan_result, _ = _sample_scan()
    recs = scan_result.recommendations
    assert len(recs) >= 3

    # Force distinct scores/signals & attach <=3d earnings risk on top recommendation
    top_rec: StockRecommendation = recs[0]
    top_rec.signal = "STRONG BUY"
    top_rec.score.total_score = 84.5
    top_rec.news = NewsSnapshot(
        symbol=top_rec.meta.symbol,
        items=[],
        sentiment_score=0.4,
        sentiment_label="Positive",
        days_to_earnings=2,
        source="demo",
    )
    mid_rec = recs[1]
    mid_rec.signal = "BUY"
    mid_rec.score.total_score = 76.0
    low_rec = recs[2]
    low_rec.signal = "BUY"
    low_rec.score.total_score = 65.0  # below min_conviction_score=72

    for r in recs[3:]:
        r.signal = "WATCHLIST"
        r.score.total_score = 50.0

    kite_adv = [
        _advice(underlying="SBIN", strategy_name="Bull Call Spread", action="HOLD", dte=3),
        _advice(underlying="HDFCBANK", strategy_name="Long Futures", action="EXIT NOW", dte=18),
    ]
    paper_adv = [
        _advice(
            underlying="INFY",
            strategy_name="Bull Put Spread",
            action="BOOK PROFIT",
            dte=14,
            source="paper_trade",
            pnl_inr=12000.0,
            pnl_pct=55.0,
        ),
        _advice(
            underlying="TCS",
            strategy_name="Iron Condor",
            action="HOLD",
            dte=20,
            source="paper_trade",
        ),
    ]

    digest = build_alert_digest(
        scan_result=scan_result,
        kite_advices=kite_adv,
        paper_advices=paper_adv,
        config=AlertConfig(min_conviction_score=72.0, max_setups=1),
        now_dt=datetime(2026, 11, 30, 15, 10, tzinfo=IST),
        slot_label="15:10 IST Pre-Close",
        kite_connected=True,
    )

    # EXIT NOW comes first (CRITICAL), then DTE<=4 & BOOK PROFIT (HIGH), then top capped setup (HIGH)
    assert digest.items[0].category == "POSITION_EXIT"
    assert digest.items[0].severity == "CRITICAL"
    assert digest.items[0].symbol == "HDFCBANK"

    categories = [i.category for i in digest.items]
    assert "EXPIRY_RISK" in categories
    assert "POSITION_BOOK" in categories
    assert categories.count("CONVICTION_SETUP") == 1  # max_setups=1 enforced

    setup_item = next(i for i in digest.items if i.category == "CONVICTION_SETUP")
    assert setup_item.symbol == top_rec.meta.symbol
    assert "Earnings in 2d" in setup_item.detail
    # TCS HOLD with 20 DTE should stay quiet
    assert all(i.symbol != "TCS" for i in digest.items)


def test_formatters_escape_html_ampersands_and_stay_within_telegram_limit() -> None:
    many_items = [
        AlertItem(
            dedup_key=f"SETUP:BUY:M&M_{idx}",
            category="CONVICTION_SETUP",
            severity="HIGH",
            symbol="M&M" if idx == 0 else f"SYM{idx}",
            title=f"STRONG BUY: M&M <test> #{idx}",
            detail="Score 82.0/100 · Spot ₹3,000.0 · Long & <Strong> Buildup " + ("x" * 120),
            action_hint="Strategy: Bull Call Spread > 60% PoP",
        )
        for idx in range(35)
    ]
    digest = AlertDigest(
        generated_at_ist=datetime(2026, 11, 30, 9, 25, tzinfo=IST),
        slot_label="09:25 IST Post-Open",
        regime_summary="NIFTY 24,500 (+0.5%, Uptrend) · VIX 14.0",
        data_source="Demo & Snapshot",
        kite_connected=False,
        items=many_items,
    )

    html_msg = format_telegram_html(digest, max_chars=3900)
    assert "M&amp;M &lt;test&gt;" in html_msg
    assert "Demo &amp; Snapshot" in html_msg
    assert len(html_msg) <= 3900

    title, subtitle, body = format_macos_notification(digest)
    assert "09:25 IST Post-Open" in title
    assert "35 alert(s)" in subtitle
    assert "M&M" in body


def test_alert_history_store_deduplicates_tracks_slots_and_prunes_old_days(tmp_path: Path) -> None:
    store = AlertHistoryStore(tmp_path / "alert_history.json")
    item_a = AlertItem("SETUP:STRONG BUY:RELIANCE", "CONVICTION_SETUP", "HIGH", "RELIANCE", "A", "d", "h")
    item_b = AlertItem("POS:EXIT:kite_live:SBIN:Fut", "POSITION_EXIT", "CRITICAL", "SBIN", "B", "d", "h")

    digest = AlertDigest(
        generated_at_ist=datetime(2026, 11, 30, 9, 25, tzinfo=IST),
        slot_label="09:25 IST Post-Open",
        regime_summary="NIFTY",
        data_source="Demo",
        kite_connected=False,
        items=[item_a, item_b],
    )

    store.record_run("2026-11-10", ["OLD:KEY"], slot_id="open_0925")
    store.record_run("2026-11-30", [item_a.dedup_key], slot_id="open_0925")

    assert store.has_completed_slot("2026-11-30", "open_0925") is True
    assert store.has_completed_slot("2026-11-30", "preclose_1510") is False

    filtered = store.filter_new_items(digest, "2026-11-30", force=False)
    assert [i.symbol for i in filtered.items] == ["SBIN"]
    assert filtered.suppressed_count == 1

    forced = store.filter_new_items(digest, "2026-11-30", force=True)
    assert len(forced.items) == 2

    # Old day (2026-11-10) should have been pruned once 2026-11-30 was recorded
    raw = store._read_raw()
    assert "2026-11-10" not in raw
    assert "2026-11-30" in raw


def test_notifiers_telegram_payload_redaction_and_macos_argv(tmp_path: Path, monkeypatch) -> None:
    digest = AlertDigest(
        generated_at_ist=datetime(2026, 11, 30, 15, 10, tzinfo=IST),
        slot_label="15:10 IST Pre-Close",
        regime_summary="NIFTY 24,500",
        data_source="Demo",
        kite_connected=True,
        items=[
            AlertItem("SETUP:BUY:TCS", "CONVICTION_SETUP", "INFO", "TCS", "BUY: TCS", "Score 78", "Bull Call Spread")
        ],
    )

    # Placeholder/missing config skips cleanly
    env_file = tmp_path / ".env"
    env_file.write_text("TELEGRAM_BOT_TOKEN=your_telegram_token\nTELEGRAM_CHAT_ID=\n", encoding="utf-8")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert get_channel_status(env_file)["telegram"]["configured"] is False
    assert TelegramNotifier("", "").send(digest).status == "skipped"

    # Successful POST with captured JSON payload
    captured: list[tuple[str, dict]] = []

    def _ok_post(url: str, payload: dict, timeout: float) -> tuple[int, str]:
        captured.append((url, payload))
        return 200, '{"ok": true}'

    res = TelegramNotifier("12345:SECRET_TOKEN", "999888", post_fn=_ok_post).send(digest)
    assert res.sent is True
    assert res.status == "sent"
    assert "bot12345:SECRET_TOKEN/sendMessage" in captured[0][0]
    assert captured[0][1]["chat_id"] == "999888"
    assert captured[0][1]["parse_mode"] == "HTML"

    # Error redacts secret bot token
    def _fail_post(url: str, payload: dict, timeout: float) -> tuple[int, str]:
        raise RuntimeError(f"Connection failed for {url}")

    fail_res = TelegramNotifier("12345:SECRET_TOKEN", "999888", post_fn=_fail_post).send(digest)
    assert fail_res.sent is False
    assert fail_res.status == "failed"
    assert "SECRET_TOKEN" not in fail_res.detail
    assert "***REDACTED***" in fail_res.detail

    # macOS notifier invokes osascript cleanly via argv (no string injection)
    mac_cmds: list[list[str]] = []

    def _ok_run(cmd: list[str]) -> tuple[int, str]:
        mac_cmds.append(cmd)
        return 0, ""

    mac_res = MacOSNotifier(run_fn=_ok_run, platform_name="darwin").send(digest)
    assert mac_res.sent is True
    assert mac_cmds[0][0] == "/usr/bin/osascript"
    assert "--" in mac_cmds[0]

    non_mac = MacOSNotifier(run_fn=_ok_run, platform_name="linux").send(digest)
    assert non_mac.status == "skipped"


def test_build_launchd_plist_produces_valid_xml_with_scheduled_runner(tmp_path: Path) -> None:
    raw = build_launchd_plist(tmp_path, uv_path="/opt/homebrew/bin/uv")
    parsed = plistlib.loads(raw)
    assert parsed["Label"] == LAUNCHD_LABEL
    assert parsed["StartInterval"] == 120
    assert parsed["WorkingDirectory"] == str(tmp_path.resolve())
    assert parsed["ProgramArguments"] == [
        "/opt/homebrew/bin/uv",
        "run",
        "python",
        "-m",
        "fno_advisor.alerts.runner",
        "--scheduled",
    ]
    assert parsed["StandardOutPath"].endswith("data/launchd_alerts.out.log")


def test_run_alert_cycle_demo_dry_run_and_scheduled_fast_exit(tmp_path: Path) -> None:
    history_path = tmp_path / "alert_history.json"
    trade_log_path = tmp_path / "paper_trades.json"
    alert_log_path = tmp_path / "alerts.log"
    session_path = tmp_path / "kite_session.json"
    env_path = tmp_path / ".env"

    # Off-window scheduled run exits immediately without scanning or writing history
    off_digest, off_res, off_msg = run_alert_cycle(
        mode="demo",
        scheduled=True,
        now_dt=datetime(2026, 11, 30, 12, 0, tzinfo=IST),
        history_path=history_path,
        trade_log_path=trade_log_path,
        alert_log_path=alert_log_path,
        session_path=session_path,
        env_path=env_path,
    )
    assert off_digest is None
    assert off_res == []
    assert "Outside" in off_msg
    assert not history_path.exists()

    # Demo dry-run scans universe cleanly without mutating alert_history.json or alerts.log
    digest, results, msg = run_alert_cycle(
        mode="demo",
        config=AlertConfig(min_conviction_score=55.0, preset="Top 15 Liquid F&O"),
        channels=("telegram", "macos", "log"),
        scheduled=False,
        dry_run=True,
        include_news=False,
        send_if_empty=True,
        now_dt=datetime(2026, 11, 30, 15, 10, tzinfo=IST),
        history_path=history_path,
        trade_log_path=trade_log_path,
        alert_log_path=alert_log_path,
        session_path=session_path,
        env_path=env_path,
    )
    assert digest is not None
    assert "Evaluated" in msg
    assert len(results) == 3
    assert all(r.status in ("dry_run", "skipped") for r in results)
    assert not history_path.exists()
    assert not alert_log_path.exists()


def test_is_nse_market_hours_covers_mon_fri_window_and_excludes_offhours_weekends() -> None:
    assert is_nse_market_hours(datetime(2026, 11, 30, 9, 15, tzinfo=IST)) is True
    assert is_nse_market_hours(datetime(2026, 11, 30, 12, 30, tzinfo=IST)) is True
    assert is_nse_market_hours(datetime(2026, 11, 30, 15, 30, tzinfo=IST)) is True
    assert is_nse_market_hours(datetime(2026, 11, 30, 9, 14, tzinfo=IST)) is False
    assert is_nse_market_hours(datetime(2026, 11, 30, 15, 31, tzinfo=IST)) is False
    assert is_nse_market_hours(datetime(2026, 11, 29, 11, 0, tzinfo=IST)) is False


def test_detect_position_changes_and_transition_persistence(tmp_path: Path) -> None:
    store = AlertHistoryStore(tmp_path / "alert_history.json")
    t0 = datetime(2026, 11, 30, 10, 0, tzinfo=IST)

    # 1. Baseline: first-time HOLD baselines silently; first-time EXIT NOW alerts immediately
    adv_hold = _advice(underlying="RELIANCE", strategy_name="Bull Call Spread", action="HOLD", pnl_pct=5.0)
    adv_exit = _advice(underlying="SBIN", strategy_name="Long Futures", action="EXIT NOW", pnl_pct=-12.0)

    changes_1, states_1 = detect_position_changes([adv_hold, adv_exit], store.load_position_states(), now_dt=t0)
    assert [c.underlying for c in changes_1] == ["SBIN"]
    assert changes_1[0].previous_action is None
    assert changes_1[0].new_action == "EXIT NOW"
    store.save_position_states(states_1, transitions=changes_1)

    # 2. Unchanged decisions produce zero changes
    changes_2, states_2 = detect_position_changes([adv_hold, adv_exit], store.load_position_states(), now_dt=t0)
    assert changes_2 == []
    store.save_position_states(states_2)

    # 3. Flip RELIANCE HOLD -> EXIT NOW and SBIN EXIT NOW -> BOOK PROFIT
    adv_hold_flipped = _advice(underlying="RELIANCE", strategy_name="Bull Call Spread", action="EXIT NOW", pnl_pct=-18.0)
    adv_exit_flipped = _advice(underlying="SBIN", strategy_name="Long Futures", action="BOOK PROFIT", pnl_pct=42.0)
    t1 = datetime(2026, 11, 30, 10, 2, tzinfo=IST)

    changes_3, states_3 = detect_position_changes(
        [adv_hold_flipped, adv_exit_flipped],
        store.load_position_states(),
        now_dt=t1,
    )
    assert len(changes_3) == 2
    assert changes_3[0].underlying == "RELIANCE"  # EXIT NOW sorted above BOOK PROFIT
    assert changes_3[0].previous_action == "HOLD"
    assert changes_3[0].new_action == "EXIT NOW"

    digest = build_transition_digest(changes_3, "NIFTY 24,500", "Demo", kite_connected=True, now_dt=t1)
    assert "HOLD → EXIT NOW: RELIANCE" in digest.items[0].title
    assert digest.items[0].severity == "CRITICAL"

    store.save_position_states(states_3, transitions=changes_3)
    # Record a dated slot run with pruning to ensure _position_states and _recent_transitions survive pruning
    store.record_run("2026-11-10", ["OLD"], slot_id="open_0925")
    store.record_run("2026-11-30", ["NEW"], slot_id="open_0925")

    reloaded_states = store.load_position_states()
    assert len(reloaded_states) == 2
    recent = store.load_recent_transitions()
    assert len(recent) == 3
    assert recent[0]["previous_action"] == "HOLD"
    assert recent[0]["new_action"] == "EXIT NOW"


def test_run_position_watch_cycle_alerts_only_when_decision_flips(tmp_path: Path, monkeypatch) -> None:
    history_path = tmp_path / "alert_history.json"
    trade_log_path = tmp_path / "paper_trades.json"
    alert_log_path = tmp_path / "alerts.log"
    session_path = tmp_path / "kite_session.json"
    env_path = tmp_path / ".env"

    # Empty book -> returns early with zero notifications
    empty_d, empty_r, empty_c, empty_msg = run_position_watch_cycle(
        mode="demo",
        history_path=history_path,
        trade_log_path=trade_log_path,
        alert_log_path=alert_log_path,
        session_path=session_path,
        env_path=env_path,
    )
    assert empty_d is None and empty_r == [] and empty_c == []
    assert "No open" in empty_msg

    # Create a Paper Open RELIANCE Stock/Futures trade aligned with Demo bullish RELIANCE -> HOLD
    tlog = TradeLog(trade_log_path)
    tlog.save_trade(
        TradeEntry.create(
            symbol="RELIANCE",
            trade_type="Stock/Futures",
            bias="Bullish",
            summary="LONG 1 lot",
            entry_ref="3800 - 3850",
            stop_loss=3000.0,
            target=5000.0,
            status="Paper Open",
        )
    )

    sent_batches: list[list[str]] = []

    def _capture_mac(cmd: list[str]) -> tuple[int, str]:
        sent_batches.append(cmd)
        return 0, ""

    # Pass 1: HOLD baseline -> saved silently, 0 alerts
    d1, r1, c1, msg1 = run_position_watch_cycle(
        mode="demo",
        channels=("macos", "log"),
        history_path=history_path,
        trade_log_path=trade_log_path,
        alert_log_path=alert_log_path,
        session_path=session_path,
        env_path=env_path,
        macos_run_fn=_capture_mac,
    )
    assert "Watched 1 open position" in msg1
    assert c1 == [] and d1 is None and r1 == []
    assert AlertHistoryStore(history_path).load_position_states()

    # Pass 2: unchanged HOLD -> 0 alerts
    d2, r2, c2, _ = run_position_watch_cycle(
        mode="demo",
        channels=("macos", "log"),
        history_path=history_path,
        trade_log_path=trade_log_path,
        alert_log_path=alert_log_path,
        session_path=session_path,
        env_path=env_path,
        macos_run_fn=_capture_mac,
    )
    assert c2 == [] and d2 is None and r2 == []

    # Pass 3: force a target-hit / decision transition -> BOOK PROFIT triggers alert!
    rows = tlog._read_raw()
    rows[0]["target"] = 100.0  # Live demo spot ~3856 >= target 100 -> BOOK PROFIT!
    tlog._write_raw(rows)

    d3, r3, c3, _ = run_position_watch_cycle(
        mode="demo",
        channels=("log",),
        history_path=history_path,
        trade_log_path=trade_log_path,
        alert_log_path=alert_log_path,
        session_path=session_path,
        env_path=env_path,
    )
    assert d3 is not None
    assert len(c3) == 1
    assert c3[0].previous_action == "HOLD"
    assert c3[0].new_action == "BOOK PROFIT"
    assert len(r3) == 1 and r3[0].sent is True
    assert alert_log_path.exists()
    assert "HOLD → BOOK PROFIT: RELIANCE" in alert_log_path.read_text(encoding="utf-8")
