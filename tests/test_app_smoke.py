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
    monkeypatch.setenv("FNO_ADVISOR_ALERT_HISTORY_PATH", str(tmp_path / "alert_history.json"))
    monkeypatch.setenv("FNO_ADVISOR_ALERT_LOG_PATH", str(tmp_path / "alerts.log"))

    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 9
    assert len(at.metric) >= 5
    assert any(m.label == "Active F&O series" for m in at.metric)
    assert any("Exp " in md.value for md in at.markdown)
    assert any("Top conviction spotlight" in sub.value for sub in at.subheader)

    # Switch to Stock deep dive tab lazily and verify content loads cleanly
    at.session_state["main_tabs"] = ":material/analytics: Stock deep dive"
    at.run()
    assert not at.exception
    assert any("News & event catalysts" in sub.value for sub in at.subheader)

    # Switch to Exit / Hold advisor tab lazily and verify content & live monitor controls load cleanly
    at.session_state["main_tabs"] = ":material/published_with_changes: Exit / Hold advisor"
    at.run()
    assert not at.exception
    assert any("Existing strategy exit & hold advisor" in sub.value for sub in at.subheader)
    assert any("Continuous live auto-refresh" in t.label for t in at.toggle)
    assert any("Alert on decision change" in t.label for t in at.toggle)

    # Switch to Strategy backtest tab lazily and verify content loads cleanly
    at.session_state["main_tabs"] = ":material/science: Strategy backtest"
    at.run()
    assert not at.exception
    assert any("Strategy backtest bench" in sub.value for sub in at.subheader)

    # Switch to Quant lab tab lazily and verify content loads cleanly
    at.session_state["main_tabs"] = ":material/functions: Quant lab"
    at.run()
    assert not at.exception
    assert any("Institutional Quant Lab" in sub.value for sub in at.subheader)


def test_stage_on_kite_button_shows_clear_feedback_when_disconnected(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("FNO_ADVISOR_DEFAULT_MODE", "demo")
    monkeypatch.setenv("FNO_ADVISOR_TRADE_LOG_PATH", str(tmp_path / "paper_trades.json"))
    monkeypatch.setenv("FNO_ADVISOR_KITE_SESSION_PATH", str(tmp_path / "kite_session.json"))
    monkeypatch.setenv("FNO_ADVISOR_KITE_ENV_PATH", str(tmp_path / ".env"))
    monkeypatch.setenv("FNO_ADVISOR_ALERT_HISTORY_PATH", str(tmp_path / "alert_history.json"))
    monkeypatch.setenv("FNO_ADVISOR_ALERT_LOG_PATH", str(tmp_path / "alerts.log"))

    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()

    stage_btns = [b for b in at.button if b.key and b.key.startswith("stage_top_")]
    assert stage_btns
    stage_btns[0].click().run()

    assert not at.exception
    assert any("Zerodha Kite is not connected" in w.value for w in at.warning)
