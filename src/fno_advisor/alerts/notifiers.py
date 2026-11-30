"""Notification delivery channels (Telegram Bot, macOS Notification Center, and log file)."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import requests
from dotenv import dotenv_values

from fno_advisor.alerts.engine import (
    AlertDigest,
    AlertItem,
    format_macos_notification,
    format_plain_summary,
    format_telegram_html,
    now_ist,
)

NotificationStatus = Literal["sent", "skipped", "failed", "dry_run"]
_PROJECT_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"


@dataclass(frozen=True)
class NotificationResult:
    """Delivery status for a single alert channel."""

    channel: str
    sent: bool
    status: NotificationStatus
    detail: str


def _is_placeholder(val: str) -> bool:
    clean = val.strip().lower()
    return not clean or clean.startswith(("your_telegram_", "your_kite_", "your_"))


def _resolve_env_path(env_path: Path | str | None = None) -> Path | None:
    if env_path is not None:
        p = Path(env_path)
        return p if p.exists() else None
    cwd_env = Path(".env")
    if cwd_env.exists():
        return cwd_env
    if _PROJECT_ROOT_ENV.exists():
        return _PROJECT_ROOT_ENV
    return None


def load_alert_env(env_path: Path | str | None = None) -> dict[str, str]:
    """Load alert configuration freshly from `.env` + environment variables."""
    resolved = _resolve_env_path(env_path)
    file_vals: dict[str, str] = {}
    if resolved is not None:
        raw = dotenv_values(resolved)
        file_vals = {k: (v or "").strip() for k, v in raw.items() if k}

    keys = (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "ALERT_MIN_SCORE",
        "ALERT_PRESET",
    )
    out: dict[str, str] = {}
    for key in keys:
        val = file_vals.get(key, "")
        if _is_placeholder(val):
            env_val = os.getenv(key, "").strip()
            val = "" if _is_placeholder(env_val) else env_val
        out[key] = val
    return out


def get_channel_status(env_path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Inspect alert channel readiness without ever returning raw secrets."""
    cfg = load_alert_env(env_path)
    tg_ready = bool(cfg.get("TELEGRAM_BOT_TOKEN") and cfg.get("TELEGRAM_CHAT_ID"))
    macos_ready = sys.platform == "darwin"
    return {
        "telegram": {
            "configured": tg_ready,
            "detail": (
                "Ready (TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID loaded)"
                if tg_ready
                else "Add TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID to .env"
            ),
        },
        "macos": {
            "configured": macos_ready,
            "detail": "Ready (macOS Notification Center)" if macos_ready else "macOS only",
        },
    }


def _default_post(url: str, json_payload: dict[str, Any], timeout: float) -> tuple[int, str]:
    resp = requests.post(url, json=json_payload, timeout=timeout)
    return resp.status_code, resp.text


def _redact(text: str, secret: str) -> str:
    if secret:
        return text.replace(secret, "***REDACTED***")
    return text


class TelegramNotifier:
    """Sends HTML-formatted F&O digests via Telegram Bot API."""

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        post_fn: Callable[[str, dict[str, Any], float], tuple[int, str]] | None = None,
        timeout_sec: float = 10.0,
    ) -> None:
        self.bot_token = bot_token.strip()
        self.chat_id = chat_id.strip()
        self._post_fn = post_fn or _default_post
        self.timeout_sec = timeout_sec

    def send(self, digest: AlertDigest, dry_run: bool = False) -> NotificationResult:
        if _is_placeholder(self.bot_token) or _is_placeholder(self.chat_id):
            return NotificationResult(
                channel="telegram",
                sent=False,
                status="skipped",
                detail="TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not configured in .env.",
            )
        if dry_run:
            return NotificationResult(
                channel="telegram",
                sent=False,
                status="dry_run",
                detail=f"Dry-run: would send {len(digest.items)} alert(s) to Telegram.",
            )
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": format_telegram_html(digest),
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            status_code, body = self._post_fn(url, payload, self.timeout_sec)
            if 200 <= status_code < 300:
                return NotificationResult(
                    channel="telegram",
                    sent=True,
                    status="sent",
                    detail=f"Delivered {len(digest.items)} alert(s) to Telegram.",
                )
            return NotificationResult(
                channel="telegram",
                sent=False,
                status="failed",
                detail=f"Telegram HTTP {status_code}: {_redact(body[:200], self.bot_token)}",
            )
        except Exception as exc:
            return NotificationResult(
                channel="telegram",
                sent=False,
                status="failed",
                detail=f"Telegram error: {_redact(str(exc), self.bot_token)}",
            )


def _default_run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=8, check=False)
    err = (proc.stderr or proc.stdout or "").strip()
    return proc.returncode, err


class MacOSNotifier:
    """Triggers native macOS Notification Center alerts safely using `osascript` argv."""

    def __init__(
        self,
        run_fn: Callable[[list[str]], tuple[int, str]] | None = None,
        platform_name: str | None = None,
    ) -> None:
        self._run_fn = run_fn or _default_run
        self._platform = platform_name or sys.platform

    def send(self, digest: AlertDigest, dry_run: bool = False) -> NotificationResult:
        if self._platform != "darwin":
            return NotificationResult(
                channel="macos",
                sent=False,
                status="skipped",
                detail="macOS notifications require Darwin.",
            )
        title, subtitle, body = format_macos_notification(digest)
        if dry_run:
            return NotificationResult(
                channel="macos",
                sent=False,
                status="dry_run",
                detail=f"Dry-run: {title} — {subtitle} | {body}",
            )
        cmd = [
            "/usr/bin/osascript",
            "-e",
            "on run argv",
            "-e",
            'display notification (item 1 of argv) with title (item 2 of argv) subtitle (item 3 of argv) sound name "Glass"',
            "-e",
            "end run",
            "--",
            body,
            title,
            subtitle,
        ]
        try:
            rc, err = self._run_fn(cmd)
            if rc == 0:
                return NotificationResult(
                    channel="macos",
                    sent=True,
                    status="sent",
                    detail=f"Displayed macOS notification ({subtitle}).",
                )
            return NotificationResult(
                channel="macos",
                sent=False,
                status="failed",
                detail=f"osascript exited {rc}: {err[:160]}",
            )
        except Exception as exc:
            return NotificationResult(
                channel="macos",
                sent=False,
                status="failed",
                detail=f"macOS notification error: {exc}",
            )


class FileLogNotifier:
    """Appends alert digests to a local rotating-friendly log file (`data/alerts.log`)."""

    def __init__(self, log_path: Path | str = Path("data/alerts.log")) -> None:
        self.log_path = Path(log_path)

    def send(self, digest: AlertDigest, dry_run: bool = False) -> NotificationResult:
        if dry_run:
            return NotificationResult(
                channel="log",
                sent=False,
                status="dry_run",
                detail=f"Dry-run: would append digest to {self.log_path}.",
            )
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = format_plain_summary(digest) + "\n" + ("-" * 60) + "\n"
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(entry)
            return NotificationResult(
                channel="log",
                sent=True,
                status="sent",
                detail=f"Logged to {self.log_path}.",
            )
        except OSError as exc:
            return NotificationResult(
                channel="log",
                sent=False,
                status="failed",
                detail=f"File log error: {exc}",
            )


def dispatch_digest(
    digest: AlertDigest,
    channels: Sequence[str] = ("telegram", "macos", "log"),
    env_path: Path | str | None = None,
    log_path: Path | str = Path("data/alerts.log"),
    dry_run: bool = False,
    telegram_post_fn: Callable[[str, dict[str, Any], float], tuple[int, str]] | None = None,
    macos_run_fn: Callable[[list[str]], tuple[int, str]] | None = None,
) -> list[NotificationResult]:
    """Dispatch `digest` across all requested notification channels."""
    env_cfg = load_alert_env(env_path)
    results: list[NotificationResult] = []
    seen: set[str] = set()

    for raw_ch in channels:
        ch = raw_ch.strip().lower()
        if not ch or ch in seen:
            continue
        seen.add(ch)
        if ch == "telegram":
            results.append(
                TelegramNotifier(
                    bot_token=env_cfg.get("TELEGRAM_BOT_TOKEN", ""),
                    chat_id=env_cfg.get("TELEGRAM_CHAT_ID", ""),
                    post_fn=telegram_post_fn,
                ).send(digest, dry_run=dry_run)
            )
        elif ch == "macos":
            results.append(MacOSNotifier(run_fn=macos_run_fn).send(digest, dry_run=dry_run))
        elif ch == "log":
            results.append(FileLogNotifier(log_path=log_path).send(digest, dry_run=dry_run))
        else:
            results.append(
                NotificationResult(
                    channel=ch,
                    sent=False,
                    status="skipped",
                    detail=f"Unknown alert channel '{ch}'.",
                )
            )
    return results


def build_test_digest(now_dt: Any = None) -> AlertDigest:
    """Create a sample connectivity-test digest for `--send-test` and UI verification."""
    ist_now = now_dt or now_ist()
    return AlertDigest(
        generated_at_ist=ist_now,
        slot_label="Connectivity Test",
        regime_summary="India F&O Advisor · Scheduled 09:25 & 15:10 IST Mon–Fri",
        data_source="Test Probe",
        kite_connected=False,
        items=[
            AlertItem(
                dedup_key="TEST:CONNECTIVITY",
                category="CONVICTION_SETUP",
                severity="INFO",
                symbol="NIFTY",
                title="TEST ALERT: Notification Pipeline Active",
                detail="Telegram Bot & macOS Notification routing verified cleanly.",
                action_hint="No trade action required (test message).",
            )
        ],
    )
