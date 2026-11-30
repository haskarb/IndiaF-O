"""Headless CLI runner and scheduled market-hours alert orchestration."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from fno_advisor.alerts.engine import (
    AlertConfig,
    AlertDigest,
    AlertHistoryStore,
    PositionDecisionChange,
    active_schedule_slot,
    build_alert_digest,
    build_transition_digest,
    detect_position_changes,
    format_plain_summary,
    is_nse_market_hours,
    now_ist,
)
from fno_advisor.alerts.launchd import (
    get_launchd_status,
    install_launchd_agent,
    uninstall_launchd_agent,
)
from fno_advisor.alerts.notifiers import (
    NotificationResult,
    build_test_digest,
    dispatch_digest,
    load_alert_env,
)
from fno_advisor.analytics.position_manager import (
    PositionAdvice,
    evaluate_kite_positions,
    evaluate_paper_trades,
    parse_nfo_tradingsymbol,
)
from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.live_provider import LiveFreeProvider
from fno_advisor.data.universe import get_preset_metas, resolve_custom_symbols
from fno_advisor.kite.auth import KiteAuthManager
from fno_advisor.kite.portfolio import KiteAccountSnapshot, KitePortfolioService
from fno_advisor.kite.provider import KiteMarketDataProvider
from fno_advisor.scanner import ScanConfig, evaluate_snapshot, fetch_market_snapshot
from fno_advisor.storage.trade_log import TradeEntry, TradeLog


def _parse_channels(raw: str) -> tuple[str, ...]:
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    return tuple(items) or ("telegram", "macos", "log")


def _resolve_provider_and_kite(
    mode: str,
    session_path: Path | str = Path("data/kite_session.json"),
    env_path: Path | str | None = None,
) -> tuple[Any, KiteAccountSnapshot | None, bool]:
    if mode == "demo":
        return DemoProvider(), None, False

    if mode in ("auto", "kite"):
        auth = KiteAuthManager(session_path=session_path, env_path=env_path)
        session = auth.load_session()
        if session is not None:
            try:
                client = auth.build_client(session)
                account_snap = KitePortfolioService(client).fetch_account_snapshot()
                return KiteMarketDataProvider(client), account_snap, True
            except Exception as exc:
                if mode == "kite":
                    raise RuntimeError(f"Kite session check failed: {exc}") from exc
        elif mode == "kite":
            raise RuntimeError("No active Zerodha Kite session found for today.")

    return LiveFreeProvider(), None, False


def _collect_open_underlyings(
    account_snap: KiteAccountSnapshot | None,
    trades: list[TradeEntry],
    include_watching: bool = False,
) -> list[str]:
    allowed_statuses = ("Paper Open", "Watching") if include_watching else ("Paper Open",)
    symbols: list[str] = []
    seen: set[str] = set()

    def _add(sym: str) -> None:
        clean = sym.strip().upper().replace(".NS", "")
        if clean and clean not in seen:
            seen.add(clean)
            symbols.append(clean)

    if account_snap is not None:
        for pos in account_snap.open_positions:
            underlying, _, _, _ = parse_nfo_tradingsymbol(pos.tradingsymbol, pos.exchange)
            _add(underlying)

    for entry in trades:
        if entry.status in allowed_statuses:
            raw_sym = entry.symbol.strip().upper()
            if raw_sym.endswith(("FUT", "CE", "PE")):
                parsed_sym, _, _, _ = parse_nfo_tradingsymbol(raw_sym, "NFO")
                _add(parsed_sym)
            else:
                _add(raw_sym)

    return symbols


def run_alert_cycle(
    *,
    mode: str = "auto",
    config: AlertConfig | None = None,
    channels: Sequence[str] = ("telegram", "macos", "log"),
    scheduled: bool = False,
    force: bool = False,
    dry_run: bool = False,
    include_news: bool = True,
    send_if_empty: bool = False,
    now_dt: datetime | None = None,
    history_path: Path | str = Path("data/alert_history.json"),
    trade_log_path: Path | str = Path("data/paper_trades.json"),
    alert_log_path: Path | str = Path("data/alerts.log"),
    session_path: Path | str = Path("data/kite_session.json"),
    env_path: Path | str | None = None,
    telegram_post_fn: Any = None,
    macos_run_fn: Any = None,
) -> tuple[AlertDigest | None, list[NotificationResult], str]:
    """Run one headless scan + position-check + notification dispatch cycle."""
    cfg = config or AlertConfig()
    ist_now = now_dt or now_ist()
    ist_date = ist_now.strftime("%Y-%m-%d")
    history = AlertHistoryStore(history_path)

    slot_id: str | None = None
    slot_label = "Manual Scan"
    if scheduled:
        slot = active_schedule_slot(ist_now)
        if slot is None:
            if not force:
                return None, [], "Outside 09:25 IST / 15:10 IST Mon–Fri window; skipped."
            slot_label = "Forced Market Check"
        else:
            slot_id, slot_label = slot
            if not force and history.has_completed_slot(ist_date, slot_id):
                return None, [], f"Scheduled slot '{slot_id}' already completed for {ist_date}; skipped."

    provider, account_snap, kite_connected = _resolve_provider_and_kite(
        mode=mode,
        session_path=session_path,
        env_path=env_path,
    )
    metas = get_preset_metas(cfg.preset)
    snapshot = fetch_market_snapshot(
        provider=provider,
        metas=metas,
        period="1y",
        include_news=include_news,
    )
    scan_result = evaluate_snapshot(
        snapshot,
        metas,
        ScanConfig(
            capital_inr=cfg.capital_inr,
            risk_pct=cfg.risk_pct,
            risk_profile=cfg.risk_profile,
            include_news=include_news,
        ),
    )

    rec_by_symbol = {r.meta.symbol: r for r in scan_result.recommendations}
    kite_advices: list[PositionAdvice] = []
    if account_snap is not None:
        kite_advices = evaluate_kite_positions(
            positions=account_snap.open_positions,
            holdings=account_snap.holdings,
            rec_by_symbol=rec_by_symbol,
        )

    paper_advices = evaluate_paper_trades(
        TradeLog(trade_log_path).load_trades(),
        rec_by_symbol=rec_by_symbol,
        include_watching=cfg.include_watching_paper,
    )

    raw_digest = build_alert_digest(
        scan_result=scan_result,
        kite_advices=kite_advices,
        paper_advices=paper_advices,
        config=cfg,
        now_dt=ist_now,
        slot_label=slot_label,
        kite_connected=kite_connected,
    )
    filtered_digest = history.filter_new_items(raw_digest, ist_date=ist_date, force=force)

    results: list[NotificationResult] = []
    if filtered_digest.items or send_if_empty:
        results = dispatch_digest(
            filtered_digest,
            channels=channels,
            env_path=env_path,
            log_path=alert_log_path,
            dry_run=dry_run,
            telegram_post_fn=telegram_post_fn,
            macos_run_fn=macos_run_fn,
        )

    if not dry_run:
        history.record_run(
            ist_date=ist_date,
            sent_keys=[i.dedup_key for i in filtered_digest.items],
            slot_id=slot_id,
        )
        # Keep continuous Hold/Exit state store synchronized without double-alerting on the next 2-min poll
        _, updated_states = detect_position_changes(
            [*kite_advices, *paper_advices],
            history.load_position_states(),
            now_dt=ist_now,
        )
        history.save_position_states(updated_states)

    status_msg = (
        f"Evaluated {len(scan_result.recommendations)} symbols, "
        f"{len(kite_advices)} Kite / {len(paper_advices)} paper positions; "
        f"{len(filtered_digest.items)} alert(s) ready"
        + (f" ({filtered_digest.suppressed_count} repeat suppressed)." if filtered_digest.suppressed_count else ".")
    )
    return filtered_digest, results, status_msg


def run_position_watch_cycle(
    *,
    mode: str = "auto",
    config: AlertConfig | None = None,
    channels: Sequence[str] = ("telegram", "macos", "log"),
    dry_run: bool = False,
    include_news: bool = False,
    now_dt: datetime | None = None,
    history_path: Path | str = Path("data/alert_history.json"),
    trade_log_path: Path | str = Path("data/paper_trades.json"),
    alert_log_path: Path | str = Path("data/alerts.log"),
    session_path: Path | str = Path("data/kite_session.json"),
    env_path: Path | str | None = None,
    provider_override: Any = None,
    account_snap_override: KiteAccountSnapshot | None = None,
    telegram_post_fn: Any = None,
    macos_run_fn: Any = None,
) -> tuple[AlertDigest | None, list[NotificationResult], list[PositionDecisionChange], str]:
    """Check open Kite & Paper positions and notify ONLY when a Hold/Exit decision changes."""
    cfg = config or AlertConfig()
    ist_now = now_dt or now_ist()
    history = AlertHistoryStore(history_path)

    if provider_override is not None:
        provider = provider_override
        account_snap = account_snap_override
        kite_connected = account_snap_override is not None
    else:
        provider, account_snap, kite_connected = _resolve_provider_and_kite(
            mode=mode,
            session_path=session_path,
            env_path=env_path,
        )

    trades = TradeLog(trade_log_path).load_trades()
    open_symbols = _collect_open_underlyings(
        account_snap,
        trades,
        include_watching=cfg.include_watching_paper,
    )
    if not open_symbols:
        if not dry_run and history.load_position_states():
            history.save_position_states({})
        return None, [], [], "No open Kite or Paper positions to watch."

    metas = resolve_custom_symbols(",".join(open_symbols))
    snapshot = fetch_market_snapshot(
        provider=provider,
        metas=metas,
        period="1y",
        include_news=include_news,
    )
    scan_result = evaluate_snapshot(
        snapshot,
        metas,
        ScanConfig(
            capital_inr=cfg.capital_inr,
            risk_pct=cfg.risk_pct,
            risk_profile=cfg.risk_profile,
            include_news=include_news,
        ),
    )
    rec_by_symbol = {r.meta.symbol: r for r in scan_result.recommendations}

    kite_advices: list[PositionAdvice] = []
    if account_snap is not None:
        kite_advices = evaluate_kite_positions(
            positions=account_snap.open_positions,
            holdings=account_snap.holdings,
            rec_by_symbol=rec_by_symbol,
        )

    paper_advices = evaluate_paper_trades(
        trades,
        rec_by_symbol=rec_by_symbol,
        include_watching=cfg.include_watching_paper,
    )
    all_advices = [*kite_advices, *paper_advices]
    if not all_advices:
        if not dry_run and history.load_position_states():
            history.save_position_states({})
        return None, [], [], "No active derivative or paper positions found."

    prev_states = history.load_position_states()
    changes, new_states = detect_position_changes(all_advices, prev_states, now_dt=ist_now)

    digest: AlertDigest | None = None
    results: list[NotificationResult] = []
    if changes:
        reg = scan_result.regime
        regime_summary = (
            f"NIFTY {reg.nifty_spot:,.1f} ({reg.nifty_change_pct:+.2f}%, {reg.nifty_trend}) · "
            f"VIX {reg.india_vix:.2f} ({reg.vix_regime})"
        )
        digest = build_transition_digest(
            changes=changes,
            regime_summary=regime_summary,
            data_source=reg.source_summary,
            kite_connected=kite_connected,
            now_dt=ist_now,
        )
        results = dispatch_digest(
            digest,
            channels=channels,
            env_path=env_path,
            log_path=alert_log_path,
            dry_run=dry_run,
            telegram_post_fn=telegram_post_fn,
            macos_run_fn=macos_run_fn,
        )

    if not dry_run:
        history.save_position_states(new_states, transitions=changes if changes else None)

    summary = (
        f"Watched {len(all_advices)} open position(s) across {', '.join(open_symbols)}: "
        f"{len(changes)} decision change(s) detected."
    )
    return digest, results, changes, summary


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for `fno-alerts`."""
    parser = argparse.ArgumentParser(
        prog="fno-alerts",
        description="Automated NSE F&O market-hours scanner & Telegram/macOS alert runner.",
    )
    parser.add_argument("--mode", choices=["auto", "live", "kite", "demo"], default="auto")
    parser.add_argument("--preset", default=None, help="Universe preset name (default from .env or Top 15 Liquid F&O)")
    parser.add_argument("--min-score", type=float, default=None, help="Minimum conviction score for BUY/SHORT alerts")
    parser.add_argument("--channels", default="telegram,macos,log", help="Comma-separated channels: telegram,macos,log")
    parser.add_argument(
        "--scheduled",
        action="store_true",
        help="Run full scans at 09:25 & 15:10 IST, and live Hold/Exit transition watch during 09:15–15:30 IST Mon–Fri",
    )
    parser.add_argument("--watch-positions", action="store_true", help="Check open positions now & alert only on decision change")
    parser.add_argument("--loop-seconds", type=int, default=0, help="Poll continuously every N seconds when used with --watch-positions")
    parser.add_argument("--force", action="store_true", help="Bypass schedule window and same-day deduplication")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate alerts without sending or updating alert history")
    parser.add_argument("--no-news", action="store_true", help="Skip external RSS news fetching")
    parser.add_argument("--send-test", action="store_true", help="Send a connectivity test alert to configured channels")
    parser.add_argument("--install-launchd", action="store_true", help="Install macOS launchd job for 09:25 & 15:10 IST + 2-min live watch")
    parser.add_argument("--uninstall-launchd", action="store_true", help="Remove the macOS launchd background job")
    parser.add_argument("--launchd-status", action="store_true", help="Show current macOS launchd job status")
    return parser


def _print_watch_result(
    digest: AlertDigest | None,
    results: list[NotificationResult],
    status_msg: str,
) -> int:
    print(status_msg)
    if digest is not None:
        print()
        print(format_plain_summary(digest))
    if results:
        print()
        for res in results:
            print(f"[{res.channel}] {res.status}: {res.detail}")
    return 1 if any(r.status == "failed" for r in results) else 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `fno-alerts`."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    project_root = Path(__file__).resolve().parents[3]

    if args.install_launchd:
        ok, msg = install_launchd_agent(project_root)
        print(msg)
        return 0 if ok else 1

    if args.uninstall_launchd:
        ok, msg = uninstall_launchd_agent()
        print(msg)
        return 0 if ok else 1

    if args.launchd_status:
        st_info = get_launchd_status()
        print(f"Plist: {st_info['plist_path']}")
        print(f"Installed: {st_info['installed']} | Loaded: {st_info['loaded']}")
        print(f"Detail: {st_info['detail']}")
        return 0

    channels = _parse_channels(args.channels)

    if args.send_test:
        test_digest = build_test_digest()
        results = dispatch_digest(test_digest, channels=channels, dry_run=args.dry_run)
        for res in results:
            print(f"[{res.channel}] {res.status}: {res.detail}")
        return 1 if any(r.status == "failed" for r in results) else 0

    env_cfg = load_alert_env()
    try:
        default_min_score = float(env_cfg.get("ALERT_MIN_SCORE") or 72.0)
    except ValueError:
        default_min_score = 72.0
    preset = args.preset or env_cfg.get("ALERT_PRESET") or "Top 15 Liquid F&O"
    min_score = args.min_score if args.min_score is not None else default_min_score
    cfg = AlertConfig(min_conviction_score=min_score, preset=preset)

    if args.watch_positions:
        while True:
            digest, results, _, status_msg = run_position_watch_cycle(
                mode=args.mode,
                config=cfg,
                channels=channels,
                dry_run=args.dry_run,
                include_news=not args.no_news,
            )
            rc = _print_watch_result(digest, results, status_msg)
            if args.loop_seconds <= 0:
                return rc
            try:
                time.sleep(args.loop_seconds)
            except KeyboardInterrupt:
                print("\nStopped position watch loop.")
                return rc

    if args.scheduled and not args.force:
        ist_now = now_ist()
        ist_date = ist_now.strftime("%Y-%m-%d")
        slot = active_schedule_slot(ist_now)
        history = AlertHistoryStore()
        if slot is not None and not history.has_completed_slot(ist_date, slot[0]):
            digest, results, status_msg = run_alert_cycle(
                mode=args.mode,
                config=cfg,
                channels=channels,
                scheduled=True,
                force=False,
                dry_run=args.dry_run,
                include_news=not args.no_news,
                now_dt=ist_now,
            )
            return _print_watch_result(digest, results, status_msg)
        if is_nse_market_hours(ist_now):
            digest, results, _, status_msg = run_position_watch_cycle(
                mode=args.mode,
                config=cfg,
                channels=channels,
                dry_run=args.dry_run,
                include_news=False,
                now_dt=ist_now,
            )
            return _print_watch_result(digest, results, status_msg)
        print("Outside NSE market hours (09:15–15:30 IST Mon–Fri); skipped.")
        return 0

    digest, results, status_msg = run_alert_cycle(
        mode=args.mode,
        config=cfg,
        channels=channels,
        scheduled=args.scheduled,
        force=args.force,
        dry_run=args.dry_run,
        include_news=not args.no_news,
    )
    return _print_watch_result(digest, results, status_msg)


if __name__ == "__main__":
    raise SystemExit(main())
