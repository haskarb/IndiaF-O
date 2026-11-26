"""Seam 4 smoke test: full Streamlit dashboard renders cleanly in demo mode."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_app_renders_demo_dashboard_without_exceptions(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("FNO_ADVISOR_DEFAULT_MODE", "demo")
    monkeypatch.setenv("FNO_ADVISOR_TRADE_LOG_PATH", str(tmp_path / "paper_trades.json"))
    monkeypatch.setenv("FNO_ADVISOR_KITE_SESSION_PATH", str(tmp_path / "kite_session.json"))
    monkeypatch.setenv("FNO_ADVISOR_KITE_ENV_PATH", str(tmp_path / ".env"))

    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 6
    assert len(at.metric) >= 4
    assert any("News & Event Catalysts" in sub.value for sub in at.subheader)
