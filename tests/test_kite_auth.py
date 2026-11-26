"""Tests for Zerodha Kite auth, redirect URL parsing, and daily session persistence."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from fno_advisor.kite.auth import (
    KiteAuthManager,
    KiteSession,
    build_login_url,
    parse_request_token,
)


def test_parse_request_token_handles_raw_token_and_redirect_url() -> None:
    assert parse_request_token("tok_raw_123") == "tok_raw_123"
    url = "http://127.0.0.1/?request_token=tok_url_987&action=login&status=success"
    assert parse_request_token(url) == "tok_url_987"
    assert build_login_url("my_api_key") == "https://kite.zerodha.com/connect/login?v=3&api_key=my_api_key"


class _FakeKiteClient:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.access_token: str | None = None

    def set_access_token(self, token: str) -> None:
        self.access_token = token

    def generate_session(self, request_token: str, api_secret: str) -> dict:
        assert request_token == "req_xyz"
        assert api_secret == "sec_123"
        return {
            "access_token": "acc_today_999",
            "user_id": "AB1234",
            "user_name": "Bhaskar Trader",
        }


def test_kite_auth_manager_exchanges_persists_reloads_and_expires_daily_session(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("KITE_API_KEY", "key_env")
    monkeypatch.setenv("KITE_API_SECRET", "sec_123")
    monkeypatch.delenv("KITE_ACCESS_TOKEN", raising=False)

    session_file = tmp_path / "kite_session.json"
    env_file = tmp_path / ".env"
    mgr = KiteAuthManager(
        session_path=session_file,
        env_path=env_file,
        kite_factory=lambda api_key: _FakeKiteClient(api_key),
    )

    assert mgr.credentials_source() == "environment"
    api_key, api_secret, env_token = mgr.load_credentials()
    assert api_key == "key_env"
    assert api_secret == "sec_123"
    assert env_token == ""
    assert mgr.load_session() is None

    session = mgr.exchange_request_token(
        "https://localhost/?request_token=req_xyz&status=success",
        api_key=api_key,
        api_secret=api_secret,
    )
    assert session.access_token == "acc_today_999"
    assert session.user_id == "AB1234"
    assert session.user_name == "Bhaskar Trader"
    assert session.session_date == date.today().isoformat()

    # Fresh manager reloads valid same-day session
    mgr2 = KiteAuthManager(
        session_path=session_file,
        env_path=env_file,
        kite_factory=lambda k: _FakeKiteClient(k),
    )
    reloaded = mgr2.load_session()
    assert reloaded == session
    client = mgr2.build_client(reloaded)
    assert client.access_token == "acc_today_999"

    # Stale session from yesterday is discarded cleanly
    stale = KiteSession(
        api_key="key_env",
        access_token="old_token",
        user_id="AB1234",
        user_name="Bhaskar Trader",
        session_date=(date.today() - timedelta(days=1)).isoformat(),
    )
    mgr2.save_session(stale)
    assert mgr2.load_session() is None


def test_kite_auth_reloads_edited_env_and_ignores_placeholders(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("KITE_API_KEY", raising=False)
    monkeypatch.delenv("KITE_API_SECRET", raising=False)
    monkeypatch.delenv("KITE_ACCESS_TOKEN", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "KITE_API_KEY=your_kite_api_key\nKITE_API_SECRET=your_kite_api_secret\n",
        encoding="utf-8",
    )
    mgr = KiteAuthManager(session_path=tmp_path / "session.json", env_path=env_file)
    assert mgr.credentials_source() == "placeholder"
    assert mgr.load_credentials() == ("", "", "")

    # Updating .env on disk is picked up immediately without restarting the process
    env_file.write_text(
        "KITE_API_KEY=real_key_123\nKITE_API_SECRET=real_sec_456\nKITE_ACCESS_TOKEN=\n",
        encoding="utf-8",
    )
    assert mgr.credentials_source() == ".env"
    assert mgr.load_credentials() == ("real_key_123", "real_sec_456", "")
