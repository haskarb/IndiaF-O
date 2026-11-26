"""Zerodha Kite Connect authentication, redirect URL parsing, and daily session persistence."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from dotenv import dotenv_values
from kiteconnect import KiteConnect

KiteFactory = Callable[[str], Any]
_PROJECT_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"


def _is_placeholder(val: str) -> bool:
    clean = val.strip().lower()
    return not clean or clean.startswith("your_kite_")


@dataclass(frozen=True)
class KiteSession:
    """Authenticated daily Zerodha Kite session (expires automatically each calendar day)."""

    api_key: str
    access_token: str
    user_id: str = ""
    user_name: str = ""
    session_date: str = ""


def build_login_url(api_key: str) -> str:
    """Return the official Zerodha Kite Connect v3 login URL for `api_key`."""
    clean_key = api_key.strip()
    return f"https://kite.zerodha.com/connect/login?v=3&api_key={clean_key}"


def parse_request_token(raw_input: str) -> str:
    """Extract `request_token` from either a full redirect URL or a raw token string."""
    text = raw_input.strip()
    if not text:
        return ""
    if "request_token=" in text or text.startswith(("http://", "https://")):
        parsed = urlparse(text)
        qs = parse_qs(parsed.query)
        tokens = qs.get("request_token")
        if tokens and tokens[0].strip():
            return tokens[0].strip()
    return text


def _default_kite_factory(api_key: str) -> Any:
    return KiteConnect(api_key=api_key)


class KiteAuthManager:
    """Manages `.env` credentials, daily `kite_session.json` persistence, and KiteConnect clients."""

    def __init__(
        self,
        session_path: Path | str = Path("data/kite_session.json"),
        env_path: Path | str | None = None,
        kite_factory: KiteFactory | None = None,
    ) -> None:
        self.session_path = Path(session_path)
        self._explicit_env_path = Path(env_path) if env_path is not None else None
        self._kite_factory = kite_factory or _default_kite_factory

    def resolve_env_path(self) -> Path | None:
        """Return the active `.env` file path (explicit path, CWD `.env`, or project root `.env`)."""
        if self._explicit_env_path is not None:
            return self._explicit_env_path if self._explicit_env_path.exists() else None
        cwd_env = Path(".env")
        if cwd_env.exists():
            return cwd_env
        if _PROJECT_ROOT_ENV.exists():
            return _PROJECT_ROOT_ENV
        return None

    def _read_env_file(self) -> dict[str, str]:
        path = self.resolve_env_path()
        if path is None:
            return {}
        raw = dotenv_values(path)
        return {k: (v or "").strip() for k, v in raw.items() if k}

    def credentials_source(self) -> str:
        """Report whether active credentials come from `.env`, `environment`, `placeholder`, or `missing`."""
        env_vals = self._read_env_file()
        file_key = env_vals.get("KITE_API_KEY", "")
        file_sec = env_vals.get("KITE_API_SECRET", "")
        if not _is_placeholder(file_key) and not _is_placeholder(file_sec):
            return ".env"
        os_key = os.getenv("KITE_API_KEY", "").strip()
        os_sec = os.getenv("KITE_API_SECRET", "").strip()
        if not _is_placeholder(os_key) and not _is_placeholder(os_sec):
            return "environment"
        if file_key or file_sec:
            return "placeholder"
        return "missing"

    def load_credentials(self) -> tuple[str, str, str]:
        """Load `(KITE_API_KEY, KITE_API_SECRET, KITE_ACCESS_TOKEN)` freshly from `.env` + env."""
        env_vals = self._read_env_file()

        def _pick(name: str) -> str:
            file_val = env_vals.get(name, "")
            if not _is_placeholder(file_val):
                return file_val
            os_val = os.getenv(name, "").strip()
            if not _is_placeholder(os_val):
                return os_val
            return ""

        return (
            _pick("KITE_API_KEY"),
            _pick("KITE_API_SECRET"),
            _pick("KITE_ACCESS_TOKEN"),
        )

    def save_session(self, session: KiteSession) -> None:
        """Persist `session` locally with restricted file permissions (`0o600`)."""
        self.session_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_path.write_text(json.dumps(asdict(session), indent=2), encoding="utf-8")
        try:
            os.chmod(self.session_path, 0o600)
        except OSError:
            pass

    def clear_session(self) -> None:
        """Remove persisted Kite session file if present."""
        if self.session_path.exists():
            try:
                self.session_path.unlink()
            except OSError:
                pass

    def load_session(self) -> KiteSession | None:
        """Load today's persisted session or `.env` access token; discards stale dates."""
        today_str = date.today().isoformat()
        if self.session_path.exists():
            try:
                raw = json.loads(self.session_path.read_text(encoding="utf-8"))
                session = KiteSession(**raw)
                if session.session_date == today_str and session.access_token and session.api_key:
                    return session
                # Stale session from an earlier day
                self.clear_session()
            except (OSError, json.JSONDecodeError, TypeError):
                pass

        api_key, _, env_token = self.load_credentials()
        if api_key and env_token:
            return KiteSession(
                api_key=api_key,
                access_token=env_token,
                user_id="",
                user_name="Env Token User",
                session_date=today_str,
            )
        return None

    def exchange_request_token(
        self,
        raw_token_or_url: str,
        api_key: str,
        api_secret: str,
    ) -> KiteSession:
        """Exchange `request_token` for a daily `access_token` and persist it."""
        req_token = parse_request_token(raw_token_or_url)
        if not req_token:
            raise ValueError("Please paste a valid Kite request_token or redirect URL.")
        if not api_key.strip() or not api_secret.strip():
            raise ValueError("Both KITE_API_KEY and KITE_API_SECRET are required.")

        client = self._kite_factory(api_key.strip())
        data = client.generate_session(req_token, api_secret=api_secret.strip())
        session = KiteSession(
            api_key=api_key.strip(),
            access_token=str(data["access_token"]),
            user_id=str(data.get("user_id") or ""),
            user_name=str(data.get("user_name") or data.get("user_shortname") or ""),
            session_date=date.today().isoformat(),
        )
        self.save_session(session)
        return session

    def build_client(self, session: KiteSession) -> Any:
        """Instantiate an authenticated KiteConnect client for `session`."""
        client = self._kite_factory(session.api_key)
        client.set_access_token(session.access_token)
        return client
