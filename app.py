"""India F&O Swing & Positional Stock and Option Strategy Recommendation Dashboard."""

from __future__ import annotations

import os
from dataclasses import asdict, replace

import pandas as pd
import streamlit as st

from fno_advisor.alerts import (
    AlertConfig,
    AlertDigest,
    AlertHistoryStore,
    PositionDecisionChange,
    build_alert_digest,
    build_test_digest,
    build_transition_digest,
    detect_position_changes,
    dispatch_digest,
    format_plain_summary,
    format_telegram_html,
    get_channel_status,
    get_launchd_status,
    now_ist,
)
from fno_advisor.analytics.backtester import buy_and_hold_curve, run_strategy_backtest_suite
from fno_advisor.analytics.position_manager import (
    MANUAL_STRATEGY_CATALOG,
    PositionAdvice,
    evaluate_kite_positions,
    evaluate_manual_position,
    evaluate_paper_trades,
    parse_nfo_tradingsymbol,
)
from fno_advisor.analytics.quant import (
    compute_correlation_matrix,
    compute_quant_factors,
    scan_stat_arb_pairs,
    simulate_strategy_monte_carlo,
)
from fno_advisor.analytics.strategies import (
    build_strategy_catalog,
    evaluate_custom_strategy,
    leg_from_contract,
)
from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.live_provider import LiveFreeProvider
from fno_advisor.data.universe import UNIVERSE_PRESETS, get_preset_metas, resolve_custom_symbols
from fno_advisor.kite.auth import KiteAuthManager, KiteSession, build_login_url
from fno_advisor.kite.instruments import InstrumentDirectory
from fno_advisor.kite.orders import (
    KiteOrderStager,
    OrderSafetyError,
    StagedOrder,
    build_kite_publisher_form_html,
    stage_orders_fallback,
)
from fno_advisor.kite.portfolio import KiteAccountSnapshot, KitePortfolioService
from fno_advisor.kite.provider import KiteMarketDataProvider
from fno_advisor.models import OptionLeg, OptionStrategy, StockMeta, StockRecommendation
from fno_advisor.scanner import (
    MarketDataSnapshot,
    ScanConfig,
    ScanResult,
    evaluate_snapshot,
    fetch_market_snapshot,
)
from fno_advisor.storage.trade_log import TradeEntry, TradeLog
from fno_advisor.ui.charts import (
    backtest_equity_chart,
    candlestick_chart,
    correlation_heatmap_chart,
    monte_carlo_pnl_chart,
    oi_buildup_scatter,
    oi_profile_chart,
    pair_spread_zscore_chart,
    payoff_chart,
    score_breakdown_chart,
    sector_rotation_chart,
)
from fno_advisor.ui.components import (
    event_risk_badge,
    exit_action_badge,
    expiry_badge,
    format_contract_month,
    format_expiry_compact,
    format_inr,
    format_lakhs,
    format_strategy_expiry,
    news_badge,
    oi_badge,
    render_disclaimer,
    signal_badge,
    source_badge,
    trigger_badge,
)

st.set_page_config(
    page_title="India F&O Swing Advisor",
    page_icon=":material/candlestick_chart:",
    layout="wide",
)


@st.cache_resource(ttl=3600, max_entries=4, show_spinner="Loading Zerodha Kite NSE & NFO instruments...")
def _cached_kite_directory(api_key: str, access_token: str) -> InstrumentDirectory:
    client = KiteAuthManager().build_client(
        KiteSession(api_key=api_key, access_token=access_token)
    )
    return InstrumentDirectory.from_kite(client)


@st.cache_data(ttl=30, max_entries=8, show_spinner=False)
def _cached_kite_account(api_key: str, access_token: str) -> KiteAccountSnapshot:
    client = KiteAuthManager().build_client(
        KiteSession(api_key=api_key, access_token=access_token)
    )
    return KitePortfolioService(client).fetch_account_snapshot()


@st.cache_data(ttl=600, max_entries=12, show_spinner="Scanning NSE F&O stocks and option chains...")
def _cached_market_snapshot(
    mode: str,
    preset: str,
    custom_raw: str,
    include_news: bool,
    kite_api_key: str = "",
    kite_access_token: str = "",
) -> tuple[list[StockMeta], MarketDataSnapshot]:
    metas = get_preset_metas(preset)
    if custom_raw.strip():
        custom_metas = resolve_custom_symbols(custom_raw)
        existing = {m.symbol for m in metas}
        for cm in custom_metas:
            if cm.symbol not in existing:
                metas.append(cm)

    if mode == "Demo Snapshot":
        provider = DemoProvider()
    elif mode == "Zerodha Kite (Live)":
        if not kite_api_key or not kite_access_token:
            raise RuntimeError("Connect your Zerodha Kite session in the sidebar first.")
        session = KiteSession(api_key=kite_api_key, access_token=kite_access_token)
        client = KiteAuthManager().build_client(session)
        directory = _cached_kite_directory(kite_api_key, kite_access_token)
        provider = KiteMarketDataProvider(client, directory=directory)
    else:
        provider = LiveFreeProvider()

    snapshot = fetch_market_snapshot(
        provider=provider,
        metas=metas,
        period="1y",
        include_news=include_news,
    )
    return metas, snapshot


def _get_kite_auth() -> KiteAuthManager:
    session_path = os.getenv("FNO_ADVISOR_KITE_SESSION_PATH", "data/kite_session.json")
    env_override = os.getenv("FNO_ADVISOR_KITE_ENV_PATH")
    return KiteAuthManager(session_path=session_path, env_path=env_override)


def _render_kite_sidebar() -> tuple[KiteSession | None, KiteAccountSnapshot | None]:
    auth = _get_kite_auth()
    session = auth.load_session()
    account_snap: KiteAccountSnapshot | None = None

    with st.sidebar.expander("Zerodha Kite Connection", expanded=False):
        env_key, env_secret, _ = auth.load_credentials()
        cred_source = auth.credentials_source()
        if session is not None:
            st.success(f"Connected: {session.user_name or session.user_id or 'Kite User'}")
            try:
                account_snap = _cached_kite_account(session.api_key, session.access_token)
                st.caption(f"Available Margin: {format_inr(account_snap.available_margin)}")
            except Exception as exc:
                st.warning(f"Kite session check failed: {exc}")
            b_ref, b_disc = st.columns(2)
            with b_ref:
                if st.button("Refresh margin", key="kite_refresh_margin", width="stretch"):
                    _cached_kite_account.clear()
                    st.rerun()
            with b_disc:
                if st.button("Disconnect Kite", width="stretch"):
                    auth.clear_session()
                    _cached_kite_account.clear()
                    _cached_market_snapshot.clear()
                    st.rerun()
        else:
            if cred_source in (".env", "environment"):
                st.caption(f"Credentials loaded from `{cred_source}`.")
                api_key = env_key
                api_secret = env_secret
            else:
                if cred_source == "placeholder":
                    st.warning("Update `KITE_API_KEY` & `KITE_API_SECRET` in `.env` (placeholders detected) or enter below.")
                else:
                    st.info("Add `KITE_API_KEY` & `KITE_API_SECRET` to `.env` or enter below.")
                api_key = st.text_input("Kite API Key", value="", type="password", key="kite_manual_key")
                api_secret = st.text_input("Kite API Secret", value="", type="password", key="kite_manual_secret")

            if api_key:
                login_url = build_login_url(api_key)
                st.markdown(f"[1. Open Zerodha Kite Login]({login_url})")
            raw_token = st.text_input(
                "2. Paste request_token or redirect URL",
                placeholder="https://127.0.0.1/?request_token=...",
            )
            c_conn, c_reload = st.columns([2, 1])
            with c_conn:
                if st.button("Connect Kite Session", width="stretch"):
                    try:
                        auth.exchange_request_token(raw_token, api_key=api_key, api_secret=api_secret)
                        _cached_kite_account.clear()
                        _cached_market_snapshot.clear()
                        st.toast("Connected to Zerodha Kite for today!")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
            with c_reload:
                if st.button("Reload .env", width="stretch"):
                    st.rerun()

    return session, account_snap


def _get_trade_log() -> TradeLog:
    path = os.getenv("FNO_ADVISOR_TRADE_LOG_PATH", "data/paper_trades.json")
    return TradeLog(path)


def _get_alert_history() -> AlertHistoryStore:
    path = os.getenv("FNO_ADVISOR_ALERT_HISTORY_PATH", "data/alert_history.json")
    return AlertHistoryStore(path)


def _get_alert_log_path() -> str:
    return os.getenv("FNO_ADVISOR_ALERT_LOG_PATH", "data/alerts.log")


def _primary_strategy(rec: StockRecommendation) -> OptionStrategy | None:
    if not rec.strategies:
        return None
    for s in rec.strategies:
        if s.is_primary:
            return s
    return rec.strategies[0]


def _save_stock_idea(log: TradeLog, rec: StockRecommendation) -> None:
    tp = rec.trade_plan
    exp_tag = f"{rec.option_chain.expiry.strftime('%b %Y')} ({rec.option_chain.expiry.strftime('%d %b')})"
    log.save_trade(
        TradeEntry.create(
            symbol=rec.meta.symbol,
            trade_type="Stock/Futures",
            bias=rec.bias,
            summary=f"{tp.direction} {tp.suggested_lots} lot(s) ({tp.lot_size}/lot) | R:R 1:{tp.risk_reward:.2f}",
            entry_ref=f"₹{tp.entry_low:,.1f} – ₹{tp.entry_high:,.1f}",
            stop_loss=tp.stop_loss,
            target=tp.target1,
            max_risk_inr=tp.max_risk_inr,
            notes=f"{exp_tag} | Score {rec.score.total_score:.1f} | {rec.derivatives.oi_buildup}",
        )
    )


def _save_option_idea(log: TradeLog, symbol: str, strat: OptionStrategy) -> None:
    legs_desc = " / ".join(
        f"{l.action} {l.strike:g}{l.option_type}@{l.premium:g}" for l in strat.legs
    )
    be_str = ", ".join(f"₹{b:,.0f}" for b in strat.breakevens) or "N/A"
    exp_str = " / ".join(e.strftime("%d %b %Y") for e in sorted({l.expiry for l in strat.legs}))
    log.save_trade(
        TradeEntry.create(
            symbol=symbol,
            trade_type="Option Strategy",
            bias=strat.bias,
            summary=f"{strat.name}: {legs_desc}",
            entry_ref=f"BE: {be_str}",
            stop_loss=None,
            target=None,
            max_risk_inr=strat.max_loss_inr,
            notes=f"Exp {exp_str} | PoP {strat.pop_pct:.1f}% | Net {format_inr(strat.net_cashflow_inr)}",
        )
    )


def _render_sidebar(
    kite_session: KiteSession | None, account_snap: KiteAccountSnapshot | None
) -> tuple[str, str, str, str, int, str, float, float, bool]:
    st.sidebar.header("Scanner Controls")
    default_env = os.getenv("FNO_ADVISOR_DEFAULT_MODE", "live").lower()
    mode_options = ["Live (NSE + Yahoo Finance)", "Demo Snapshot", "Zerodha Kite (Live)"]
    if default_env == "demo":
        default_idx = 1
    elif default_env == "kite" and kite_session is not None:
        default_idx = 2
    else:
        default_idx = 0
    mode = st.sidebar.radio("Data Feed", mode_options, index=default_idx)

    preset = st.sidebar.selectbox("F&O Universe", list(UNIVERSE_PRESETS.keys()), index=0)
    custom_raw = st.sidebar.text_input(
        "Add Custom NSE Symbols",
        placeholder="e.g. HAL, BEL, TRENT",
    )

    bias_filter = st.sidebar.selectbox(
        "Direction Filter",
        ["Bullish Only", "Bullish & Bearish", "All (incl. Watchlist)"],
        index=1,
    )
    min_score = st.sidebar.slider("Minimum Conviction Score", 0, 90, 55, step=5)
    risk_profile = st.sidebar.selectbox(
        "Risk Profile", ["Conservative", "Balanced", "Aggressive"], index=1
    )

    use_kite_margin = False
    if account_snap is not None and account_snap.available_margin >= 50_000:
        use_kite_margin = st.sidebar.checkbox("Use Kite Available Margin", value=True)

    if use_kite_margin and account_snap is not None:
        capital_inr = float(account_snap.available_margin)
        st.sidebar.caption(f"Synced Capital: {format_inr(capital_inr)}")
    else:
        capital_inr = float(
            st.sidebar.number_input("Trading Capital (₹)", min_value=50_000, max_value=50_000_000, value=500_000, step=50_000)
        )
    risk_pct = float(st.sidebar.slider("Risk per Trade (%)", 0.5, 5.0, 2.0, step=0.5))
    include_news = st.sidebar.checkbox("Include News & Earnings Alerts", value=True)

    if st.sidebar.button("Refresh Market Data", width="stretch"):
        _cached_market_snapshot.clear()
        _cached_kite_account.clear()

    return (
        mode,
        preset,
        custom_raw,
        bias_filter,
        min_score,
        risk_profile,
        capital_inr,
        risk_pct,
        include_news,
    )


def _render_regime_strip(result: ScanResult) -> None:
    reg = result.regime
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "NIFTY 50 (30d)",
        f"₹{reg.nifty_spot:,.1f}" if reg.nifty_spot else "N/A",
        f"{reg.nifty_change_pct:+.2f}% · {reg.nifty_trend}",
        border=True,
        height="stretch",
        chart_data=reg.nifty_sparkline if len(reg.nifty_sparkline) >= 2 else None,
        chart_type="area",
    )
    c2.metric(
        "India VIX",
        f"{reg.india_vix:.2f}",
        reg.vix_regime,
        border=True,
        height="stretch",
    )
    c3.metric(
        "Universe breadth",
        f"{reg.advance_count} Adv / {reg.decline_count} Dec",
        f"{round(reg.advance_count / max(reg.advance_count + reg.decline_count, 1) * 100)}% positive",
        delta_color="off",
        border=True,
        height="stretch",
    )
    if result.recommendations:
        chain = result.recommendations[0].option_chain
        series_val = chain.expiry.strftime("%b %Y")
        series_delta = f"Exp {chain.expiry.strftime('%d %b %Y')} ({chain.dte} DTE)"
    else:
        series_val = "N/A"
        series_delta = "No contracts loaded"
    c4.metric(
        "Active F&O series",
        series_val,
        series_delta,
        delta_color="off",
        border=True,
        height="stretch",
    )
    c5.metric(
        "Market feed",
        reg.source_summary,
        f"{len(result.recommendations)} symbols scanned",
        delta_color="off",
        border=True,
        height="stretch",
    )


def _stage_for_kite(
    kite_session: KiteSession | None,
    rec: StockRecommendation,
    strategy: OptionStrategy | None,
) -> None:
    if kite_session is None:
        st.session_state["kite_stage_notice"] = (
            "warning",
            "Zerodha Kite is not connected. Use **Open in Kite ↗** directly (uses `.env` `KITE_API_KEY`) "
            "or open **Zerodha Kite Connection** in the sidebar to connect today's session for live NFO contract lookup and basket margin.",
        )
        st.toast("Connect Zerodha Kite in the sidebar first.")
        st.rerun(scope="app")
        return
    try:
        client = _get_kite_auth().build_client(kite_session)
        directory = _cached_kite_directory(kite_session.api_key, kite_session.access_token)
        stager = KiteOrderStager(client, directory)
        if strategy is not None:
            orders = stager.stage_option_strategy(rec.meta.symbol, strategy)
        else:
            orders = stager.stage_futures_plan(rec.meta, rec.trade_plan)
        existing: list[StagedOrder] = list(st.session_state.get("staged_kite_orders") or [])
        existing.extend(orders)
        st.session_state["staged_kite_orders"] = existing
        legs_preview = ", ".join(f"{o.transaction_type} {o.tradingsymbol} ({o.quantity})" for o in orders)
        st.session_state["kite_stage_notice"] = (
            "success",
            f"Staged {len(orders)} order(s) for **{rec.meta.symbol}**: `{legs_preview}`. Open the **Kite portfolio & orders** tab to check margin, dry-run, or execute.",
        )
        st.toast(f"Staged {len(orders)} NFO order(s) for {rec.meta.symbol}!")
        st.rerun(scope="app")
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "token" in low or "session" in low or "unauthorized" in low:
            _cached_kite_directory.clear()
            msg += " — your Kite session may have expired; reconnect in the sidebar."
        st.session_state["kite_stage_notice"] = (
            "error",
            f"Could not stage Kite order(s) for **{rec.meta.symbol}**: {msg}",
        )
        st.rerun(scope="app")


def _render_staged_basket_banner() -> None:
    notice = st.session_state.pop("kite_stage_notice", None)
    if notice:
        level, text = notice
        if level == "success":
            st.success(text, icon=":material/check_circle:")
        elif level == "warning":
            st.warning(text, icon=":material/warning:")
        else:
            st.error(text, icon=":material/error:")

    staged: list[StagedOrder] = list(st.session_state.get("staged_kite_orders") or [])
    if staged:
        preview = ", ".join(o.tradingsymbol for o in staged[:4])
        suffix = "…" if len(staged) > 4 else ""
        st.info(
            f"**Kite basket ready ({len(staged)} staged order(s)):** {preview}{suffix} — "
            "open the **Kite portfolio & orders** tab to review margin, simulate, or execute.",
            icon=":material/shopping_basket:",
        )


def _resolve_kite_api_key(kite_session: KiteSession | None) -> str:
    if kite_session is not None and kite_session.api_key:
        return kite_session.api_key
    env_key, _, _ = _get_kite_auth().load_credentials()
    return env_key


def _try_resolve_orders(
    kite_session: KiteSession | None,
    rec: StockRecommendation,
    strategy: OptionStrategy | None,
) -> list[StagedOrder]:
    if kite_session is not None:
        try:
            client = _get_kite_auth().build_client(kite_session)
            directory = _cached_kite_directory(kite_session.api_key, kite_session.access_token)
            stager = KiteOrderStager(client, directory)
            if strategy is not None:
                return stager.stage_option_strategy(rec.meta.symbol, strategy)
            return stager.stage_futures_plan(rec.meta, rec.trade_plan)
        except Exception:
            pass
    return stage_orders_fallback(
        symbol=rec.meta.symbol,
        strategy=strategy,
        meta=rec.meta,
        plan=rec.trade_plan,
    )


def _render_open_in_kite_button(
    api_key: str,
    orders: list[StagedOrder],
    label: str,
    alt: str,
    fallback_key: str,
) -> None:
    if api_key and orders:
        st.iframe(
            build_kite_publisher_form_html(api_key, orders, button_label=label),
            width="stretch",
            height=42,
            alt=alt,
        )
    elif st.button(label, icon=":material/open_in_new:", key=fallback_key, width="stretch"):
        st.session_state["kite_stage_notice"] = (
            "warning",
            "Add `KITE_API_KEY` to `.env` or connect Zerodha Kite in the sidebar to open orders in Kite.",
        )
        st.rerun(scope="app")


def _render_top_picks_tab(
    filtered: list[StockRecommendation],
    all_recs: list[StockRecommendation],
    log: TradeLog,
    kite_session: KiteSession | None,
    capital_inr: float = 500_000.0,
) -> None:
    if not filtered:
        st.info("No stocks match the current filters. Lower the Minimum Conviction Score or switch Direction Filter.")
        return

    quant_by_sym = {p.symbol: p for p in compute_quant_factors(all_recs, capital_inr=capital_inr)}

    st.subheader("Top conviction spotlight", icon=":material/workspace_premium:")
    trade_inst = st.segmented_control(
        "Instrument focus",
        ["Futures & Options", "Futures only", "Options only"],
        default="Futures & Options",
        key="top_picks_instrument",
        label_visibility="collapsed",
    )
    inst_choice = trade_inst or "Futures & Options"
    top3 = filtered[:3]
    if len(top3) >= 2:
        top3_corr = compute_correlation_matrix(top3, window=60)
        high_pairs: list[str] = []
        cols_t3 = list(top3_corr.columns)
        for i in range(len(cols_t3)):
            for j in range(i + 1, len(cols_t3)):
                val = top3_corr.iloc[i, j]
                if pd.notna(val) and float(val) >= 0.65:
                    high_pairs.append(f"{cols_t3[i]}–{cols_t3[j]} ({float(val):+.2f})")
        if high_pairs:
            st.warning(
                f"Cluster risk across Top 3 picks: {', '.join(high_pairs)} — avoid full sizing on all correlated names simultaneously.",
                icon=":material/hub:",
            )

    cols = st.columns(len(top3))
    for col, rec in zip(cols, top3):
        tp = rec.trade_plan
        strat = _primary_strategy(rec)
        qf = quant_by_sym.get(rec.meta.symbol)
        closes_20d = [round(float(x), 2) for x in rec.ohlcv["Close"].tail(20).tolist()]
        with col:
            with st.container(border=True):
                st.markdown(f"### {rec.meta.symbol} {signal_badge(rec.signal)}")
                st.caption(f"{rec.meta.name} · {rec.meta.sector}")
                st.metric(
                    f"Score {rec.score.total_score:.1f}/100",
                    f"₹{rec.technicals.spot:,.1f}",
                    f"{rec.technicals.change_pct:+.2f}% (20d trend)",
                    chart_data=closes_20d if len(closes_20d) >= 2 else None,
                    chart_type="line",
                )
                badges = [
                    expiry_badge(rec.option_chain.expiry, rec.option_chain.dte),
                    trigger_badge(rec.technicals.entry_trigger),
                    oi_badge(rec.derivatives.oi_buildup),
                    source_badge(rec.derivatives.source),
                ]
                if rec.news is not None and rec.news.source != "unavailable":
                    badges.append(news_badge(rec.news.sentiment_label, rec.news.sentiment_score))
                    er = event_risk_badge(rec.news.days_to_earnings, rec.news.event_risk_flags)
                    if er:
                        badges.append(er)
                st.markdown(" ".join(badges))
                if inst_choice != "Options only":
                    st.markdown(
                        f"**{tp.direction} futures:** {tp.suggested_lots} lot(s) ({format_lakhs(tp.est_futures_margin)} margin) · "
                        f"Entry ₹{tp.entry_low:,.1f}–₹{tp.entry_high:,.1f}  \n"
                        f"SL ₹{tp.stop_loss:,.1f} · T1 ₹{tp.target1:,.1f} · R:R `1:{tp.risk_reward:.2f}`"
                    )
                if strat and inst_choice != "Futures only":
                    st.markdown(
                        f"**Option play:** {strat.name} · PoP `{strat.pop_pct:.0f}%` · "
                        f"Max Loss {format_inr(strat.max_loss_inr)}"
                    )
                if qf is not None:
                    st.markdown(
                        f"**Quant edge:** Alpha `{qf.quant_alpha_score:.0f}/100` · "
                        f"Hurst `{qf.hurst:.2f}` ({qf.regime}) · "
                        f"VRP `{qf.vrp_pct:+.1f}%` ({qf.vrp_edge})"
                    )
                if strat is not None:
                    mc = simulate_strategy_monte_carlo(
                        rec.meta.symbol,
                        strat,
                        spot=rec.option_chain.spot,
                        dte=rec.option_chain.dte,
                        vol=rec.technicals.hv20,
                        paths=2000,
                        capital_inr=capital_inr,
                    )
                    st.markdown(
                        f"**Monte Carlo (HV20):** EV {format_inr(mc.expected_value_inr)} · "
                        f"CVaR95 {format_inr(-mc.cvar_95_inr)} · "
                        f"Half-Kelly `{mc.half_kelly_pct:.1f}%` ({mc.kelly_suggested_lots}L)"
                    )
                basket_strat = None if inst_choice == "Futures only" else strat
                b1, b2 = st.columns(2)
                with b1:
                    if st.button("Save idea", icon=":material/bookmark_add:", key=f"save_top_{rec.meta.symbol}", width="stretch"):
                        _save_stock_idea(log, rec)
                        st.toast(f"Saved {rec.meta.symbol} idea to Paper Trade Log")
                with b2:
                    if st.button("Add to basket", icon=":material/add_shopping_cart:", key=f"stage_top_{rec.meta.symbol}", width="stretch"):
                        _stage_for_kite(kite_session, rec=rec, strategy=basket_strat)
                api_key = _resolve_kite_api_key(kite_session)
                fut_orders = _try_resolve_orders(kite_session, rec, None)
                opt_orders = _try_resolve_orders(kite_session, rec, strat) if strat is not None else []
                if inst_choice == "Futures & Options" and opt_orders:
                    k1, k2 = st.columns(2)
                    with k1:
                        _render_open_in_kite_button(
                            api_key=api_key,
                            orders=fut_orders,
                            label="Open Futures ↗",
                            alt=f"Open {rec.meta.symbol} futures order in Zerodha Kite",
                            fallback_key=f"open_fut_top_{rec.meta.symbol}",
                        )
                    with k2:
                        _render_open_in_kite_button(
                            api_key=api_key,
                            orders=opt_orders,
                            label="Open Option ↗",
                            alt=f"Open {rec.meta.symbol} option basket in Zerodha Kite",
                            fallback_key=f"open_opt_top_{rec.meta.symbol}",
                        )
                elif inst_choice == "Futures only" or not opt_orders:
                    _render_open_in_kite_button(
                        api_key=api_key,
                        orders=fut_orders,
                        label="Open Futures in Kite ↗",
                        alt=f"Open {rec.meta.symbol} futures order in Zerodha Kite",
                        fallback_key=f"open_fut_top_{rec.meta.symbol}",
                    )
                else:
                    _render_open_in_kite_button(
                        api_key=api_key,
                        orders=opt_orders,
                        label="Open Option in Kite ↗",
                        alt=f"Open {rec.meta.symbol} option basket in Zerodha Kite",
                        fallback_key=f"open_opt_top_{rec.meta.symbol}",
                    )

    st.subheader("Ranked actionable F&O ideas", icon=":material/format_list_numbered:")
    rows = []
    for r in filtered:
        tp = r.trade_plan
        ps = _primary_strategy(r)
        closes_20d = [round(float(x), 2) for x in r.ohlcv["Close"].tail(20).tolist()]
        news_col = (
            f"{r.news.sentiment_label} ({r.news.sentiment_score:+.2f})"
            if r.news is not None and r.news.source != "unavailable"
            else "Off"
        )
        if r.news is not None and r.news.days_to_earnings is not None and r.news.days_to_earnings <= 14:
            event_col = f"Results in {r.news.days_to_earnings}d"
        elif r.news is not None and r.news.event_risk_flags:
            event_col = "Catalyst"
        else:
            event_col = "—"
        qf_row = quant_by_sym.get(r.meta.symbol)
        rows.append(
            {
                "Symbol": r.meta.symbol,
                "Sector": r.meta.sector,
                "Series / Expiry": format_expiry_compact(r.option_chain.expiry, r.option_chain.dte),
                "20d Trend": closes_20d,
                "Signal": [r.signal],
                "Score": r.score.total_score,
                "Quant Alpha": qf_row.quant_alpha_score if qf_row else None,
                "Hurst": qf_row.hurst if qf_row else None,
                "VRP %": qf_row.vrp_pct if qf_row else None,
                "Vol Edge": qf_row.vrp_edge if qf_row else "—",
                "Trigger": r.technicals.entry_trigger,
                "CHOP": r.technicals.chop14,
                "Spot (₹)": r.technicals.spot,
                "1D %": r.technicals.change_pct,
                "OI Buildup": [r.derivatives.oi_buildup],
                "News": news_col,
                "Event Risk": event_col,
                "PCR": r.derivatives.pcr_oi,
                "IV Regime": r.derivatives.iv_regime,
                "Entry Zone": f"₹{tp.entry_low:,.1f}–₹{tp.entry_high:,.1f}",
                "SL (₹)": tp.stop_loss,
                "Target 1 (₹)": tp.target1,
                "Futures Play": f"{tp.direction} {tp.suggested_lots}L ({format_lakhs(tp.est_futures_margin)})",
                "Option Strategy": ps.name if ps else "—",
                "PoP %": ps.pop_pct if ps else None,
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
        alt="Ranked F&O stock and option recommendations",
        column_config={
            "20d Trend": st.column_config.LineChartColumn("20d trend", color="auto"),
            "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f", color="auto"),
            "Quant Alpha": st.column_config.ProgressColumn("Quant Alpha", min_value=0, max_value=100, format="%.1f", color="auto"),
            "Hurst": st.column_config.NumberColumn("Hurst", format="%.2f"),
            "VRP %": st.column_config.NumberColumn("VRP %", format="%+.1f%%"),
            "Signal": st.column_config.MultiselectColumn(
                "Signal",
                options=["STRONG BUY", "BUY", "WATCHLIST", "SELL / SHORT", "STRONG SHORT"],
                color=["green", "green", "gray", "red", "red"],
            ),
            "OI Buildup": st.column_config.MultiselectColumn(
                "OI buildup",
                options=["Long Buildup", "Short Covering", "Short Buildup", "Long Unwinding", "Neutral"],
                color=["green", "blue", "red", "orange", "gray"],
            ),
            "Spot (₹)": st.column_config.NumberColumn("Spot (₹)", format="₹%.1f"),
            "1D %": st.column_config.NumberColumn("1D %", format="%.2f%%"),
            "PCR": st.column_config.NumberColumn("PCR", format="%.2f"),
            "SL (₹)": st.column_config.NumberColumn("SL (₹)", format="₹%.1f"),
            "Target 1 (₹)": st.column_config.NumberColumn("Target 1 (₹)", format="₹%.1f"),
            "PoP %": st.column_config.NumberColumn("PoP %", format="%.1f%%"),
        },
    )

    with st.container(border=True):
        st.plotly_chart(
            sector_rotation_chart(filtered),
            width="stretch",
            theme="streamlit",
            alt="Sector average conviction score and 1-day performance",
        )


@st.fragment
def _render_deep_dive_tab(
    recs: list[StockRecommendation], log: TradeLog, kite_session: KiteSession | None
) -> None:
    if not recs:
        st.info("No recommendations available.")
        return
    symbols = [r.meta.symbol for r in recs]
    chosen = st.selectbox("Select F&O underlying", symbols, key="deep_dive_symbol")
    rec = next(r for r in recs if r.meta.symbol == chosen)

    st.markdown(
        f"## {rec.meta.symbol} — {rec.meta.name} {signal_badge(rec.signal)} "
        f"{expiry_badge(rec.option_chain.expiry, rec.option_chain.dte)} "
        f"{trigger_badge(rec.technicals.entry_trigger)} "
        f"{oi_badge(rec.derivatives.oi_buildup)} {source_badge(rec.derivatives.source)}"
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Spot", f"₹{rec.technicals.spot:,.1f}", f"{rec.technicals.change_pct:+.2f}%", border=True, height="stretch")
    k2.metric("Score", f"{rec.score.total_score:.1f}/100", rec.technicals.trend_state, delta_color="off", border=True, height="stretch")
    k3.metric("PCR (OI)", f"{rec.derivatives.pcr_oi:.2f}", f"Max Pain ₹{rec.derivatives.max_pain:,.0f}", delta_color="off", border=True, height="stretch")
    k4.metric("ATM IV / HV20", f"{rec.derivatives.atm_iv*100:.1f}%", f"{rec.derivatives.iv_regime} ({rec.derivatives.iv_hv_ratio:.2f}x)", delta_color="off", border=True, height="stretch")
    k5.metric("ADX / CHOP / ER", f"{rec.technicals.adx14:.1f} / {rec.technicals.chop14:.0f}", f"ER {rec.technicals.efficiency_ratio:.2f} · UT {rec.technicals.ut_bot_trend}", delta_color="off", border=True, height="stretch")
    k6.metric("RS vs NIFTY (20d)", f"{rec.technicals.rs_vs_nifty_20d:+.1f}%", f"RSI {rec.technicals.rsi14:.1f} · Vol {rec.technicals.volume_ratio:.2f}x", border=True, height="stretch")

    left, right = st.columns([2, 1])
    with left:
        with st.container(border=True):
            lookback_choice = st.segmented_control(
                "Chart lookback window",
                ["30D", "60D", "110D", "1Y"],
                default="110D",
                key=f"lookback_{rec.meta.symbol}",
                label_visibility="collapsed",
            )
            lookback_bars = {"30D": 30, "60D": 60, "110D": 110, "1Y": len(rec.ohlcv)}.get(lookback_choice or "110D", 110)
            st.plotly_chart(
                candlestick_chart(rec, lookback_bars=lookback_bars),
                width="stretch",
                theme="streamlit",
                alt=f"Candlestick price chart with EMAs, Donchian band, and trade plan levels for {rec.meta.symbol}",
            )
    with right:
        tp = rec.trade_plan
        with st.container(border=True):
            st.subheader("Swing trade plan & sizing", icon=":material/target:")
            st.table(
                {
                    "Contract month": format_contract_month(rec.option_chain.expiry, rec.option_chain.dte),
                    "Direction": tp.direction,
                    "Entry zone": f"₹{tp.entry_low:,.1f} – ₹{tp.entry_high:,.1f}",
                    "Stop loss": f"₹{tp.stop_loss:,.1f}",
                    "Target 1 / 2": f"₹{tp.target1:,.1f} (1:{tp.risk_reward:.2f}) / ₹{tp.target2:,.1f}",
                    "Lot sizing": f"{tp.suggested_lots} lot(s) × {tp.lot_size} shares",
                    "Notional / lot": format_lakhs(tp.notional_value),
                    "Est. futures margin": format_lakhs(tp.est_futures_margin),
                    "Risk budget": format_inr(tp.max_risk_inr),
                },
                border="horizontal",
                width="content",
                alt=f"Swing trade plan summary for {rec.meta.symbol}",
            )
            b_save, b_stage = st.columns(2)
            with b_save:
                if st.button("Save stock plan", icon=":material/bookmark_add:", key=f"save_dd_{rec.meta.symbol}", width="stretch"):
                    _save_stock_idea(log, rec)
                    st.toast(f"Saved {rec.meta.symbol} trade plan!")
            with b_stage:
                if st.button("Add to basket", icon=":material/add_shopping_cart:", key=f"stage_dd_{rec.meta.symbol}", width="stretch"):
                    _stage_for_kite(kite_session, rec=rec, strategy=None)
            _render_open_in_kite_button(
                api_key=_resolve_kite_api_key(kite_session),
                orders=_try_resolve_orders(kite_session, rec, None),
                label="Open futures in Kite ↗",
                alt=f"Open {rec.meta.symbol} futures order in Zerodha Kite",
                fallback_key=f"open_dd_{rec.meta.symbol}",
            )

        with st.container(border=True):
            st.plotly_chart(
                score_breakdown_chart(rec.score),
                width="stretch",
                theme="streamlit",
                alt=f"6-pillar conviction score breakdown for {rec.meta.symbol}",
            )

        with st.container(border=True):
            st.markdown("**Key thesis & risk notes**")
            for reason in rec.reasons:
                st.markdown(f"- {reason}")
            for w in rec.warnings:
                st.warning(w, icon=":material/warning:")

    with st.container(border=True):
        oi_view = st.segmented_control(
            "Option chain view",
            ["Total OI", "Change in OI", "IV Smile & Skew"],
            default="Total OI",
            key=f"oi_mode_{rec.meta.symbol}",
            label_visibility="collapsed",
        )
        mode_map = {"Total OI": "total_oi", "Change in OI": "change_oi", "IV Smile & Skew": "iv_smile"}
        st.plotly_chart(
            oi_profile_chart(rec, mode=mode_map.get(oi_view or "Total OI", "total_oi")),  # type: ignore[arg-type]
            width="stretch",
            theme="streamlit",
            alt=f"Option chain open interest and volatility skew for {rec.meta.symbol}",
        )

    with st.container(border=True):
        st.subheader("News & event catalysts", icon=":material/newspaper:")
        if rec.news is None:
            st.caption("News & Earnings Alerts are disabled in the sidebar.")
        elif rec.news.source == "unavailable":
            st.caption("External news feed is currently unavailable for this symbol.")
        else:
            n_badges = news_badge(rec.news.sentiment_label, rec.news.sentiment_score)
            er = event_risk_badge(rec.news.days_to_earnings, rec.news.event_risk_flags)
            if er:
                n_badges += " " + er
            if rec.news.upcoming_earnings_date is not None:
                n_badges += f" · Next results: `{rec.news.upcoming_earnings_date.strftime('%d %b %Y')}` ({rec.news.days_to_earnings}d)"
            st.markdown(n_badges)

            if not rec.news.items:
                st.caption("No recent headlines found.")
            else:
                for item in rec.news.items[:6]:
                    cat_tag = " :violet-badge[Catalyst]" if item.is_event_catalyst else ""
                    ts = item.published_at.strftime("%d %b %H:%M")
                    badge = news_badge(item.sentiment_label)
                    title_md = f"[{item.title}]({item.url})" if item.url else item.title
                    st.markdown(f"{badge}{cat_tag} **{title_md}** — *{item.publisher} ({ts})*")


@st.fragment
def _render_strategy_lab_tab(
    recs: list[StockRecommendation],
    log: TradeLog,
    kite_session: KiteSession | None,
    capital_inr: float = 500_000.0,
) -> None:
    if not recs:
        st.info("No recommendations available.")
        return
    symbols = [r.meta.symbol for r in recs]
    chosen = st.selectbox("Select F&O underlying", symbols, key="lab_symbol")
    rec = next(r for r in recs if r.meta.symbol == chosen)
    chain = rec.option_chain

    if not rec.strategies:
        st.warning("No option contracts available to construct strategies.")
        return

    catalog = build_strategy_catalog(
        rec.meta,
        chain,
        rec.derivatives,
        max_risk_inr=rec.trade_plan.max_risk_inr,
        stock_bias=rec.bias,
        conviction_score=rec.score.total_score,
        adx14=rec.technicals.adx14,
        days_to_earnings=rec.news.days_to_earnings if rec.news else None,
        capital_inr=capital_inr,
        chop14=rec.technicals.chop14,
        efficiency_ratio=rec.technicals.efficiency_ratio,
        entry_trigger=rec.technicals.entry_trigger,
    )

    view_mode = st.segmented_control(
        "Strategy view",
        ["Recommended for setup", f"Full catalog ({len(catalog)})"],
        default="Recommended for setup",
        key=f"lab_mode_{rec.meta.symbol}",
        label_visibility="collapsed",
    )

    if (view_mode or "").startswith("Full catalog") and catalog:
        categories = ["All", "Directional", "Income & Hedge", "Range-Bound", "Volatility & Time", "Intraday / High-Risk"]
        sel_cat = st.segmented_control(
            "Filter by strategy category",
            categories,
            default="All",
            key=f"lab_cat_{rec.meta.symbol}",
            label_visibility="collapsed",
        )
        pool = catalog if (not sel_cat or sel_cat == "All") else [s for s in catalog if s.category == sel_cat]
        if not pool:
            pool = catalog
        strat_names = [f"[{s.fit_score:.0f}/100] [{s.category}] {s.name} — {s.market_view}" for s in pool]
    else:
        pool = rec.strategies
        strat_names = [f"{'★ ' if s.is_primary else ''}[{s.fit_score:.0f}/100] {s.name} ({s.bias})" for s in pool]

    strat_idx = st.selectbox(
        "Choose strategy",
        range(len(pool)),
        format_func=lambda i: strat_names[i],
        key=f"lab_strat_{rec.meta.symbol}_{view_mode}",
    )
    base_strat = pool[strat_idx]

    base_dte = 1 if "Expiry-Day" in base_strat.name else chain.dte
    with st.container(border=True):
        st.markdown(
            f"**Strategy fit score:** `{base_strat.fit_score:.1f}/100` · "
            f"**Contract series:** {format_strategy_expiry(base_strat, chain.expiry, base_dte)}  \n"
            f"**Market view:** {base_strat.market_view or base_strat.bias} · "
            f"**Typical PoP:** `{base_strat.typical_pop or f'~{base_strat.pop_pct:.0f}%'}`  \n"
            f"**How it works:** {base_strat.how_it_works or base_strat.rationale}  \n"
            f"**Risk / reward:** {base_strat.risk_reward_shape or base_strat.rationale}"
        )
        for w in base_strat.warnings:
            st.warning(w, icon=":material/warning:")

    # Interactive strike / lot customizer using evaluate_custom_strategy
    st.markdown("#### Interactive strategy customizer")
    available_ce = sorted({c.strike for c in chain.contracts if c.option_type == "CE"})
    available_pe = sorted({c.strike for c in chain.contracts if c.option_type == "PE"})
    contract_lookup = {(c.strike, c.option_type): c for c in chain.contracts}

    lot_override = st.number_input(
        "Lots",
        min_value=1,
        max_value=25,
        value=base_strat.legs[0].lots,
        step=1,
        key=f"lots_{rec.meta.symbol}_{base_strat.name}_{strat_idx}",
    )

    is_calendar = base_strat.name == "Calendar Spread"
    is_expiry_day = "Expiry-Day" in base_strat.name
    custom_legs: list[OptionLeg] = []
    leg_cols = st.columns(len(base_strat.legs))
    for i, (col, leg) in enumerate(zip(leg_cols, base_strat.legs)):
        with col:
            if leg.option_type in ("FUT", "EQ"):
                st.caption(f"Leg {i+1}: {leg.action} {leg.option_type} @ ₹{leg.premium:,.1f}")
                custom_legs.append(replace(leg, lots=int(lot_override)))
            elif is_calendar or is_expiry_day:
                st.caption(f"Leg {i+1}: {leg.action} {leg.strike:g} {leg.option_type} ({leg.expiry.strftime('%d %b')})")
                custom_legs.append(replace(leg, lots=int(lot_override)))
            else:
                strikes = available_ce if leg.option_type == "CE" else available_pe
                cur_idx = strikes.index(leg.strike) if leg.strike in strikes else 0
                sel_strike = st.selectbox(
                    f"Leg {i+1}: {leg.action} {leg.option_type}",
                    strikes,
                    index=cur_idx,
                    key=f"leg_k_{rec.meta.symbol}_{base_strat.name}_{strat_idx}_{i}",
                )
                matched = contract_lookup.get((sel_strike, leg.option_type))
                if matched is not None:
                    custom_legs.append(
                        leg_from_contract(matched, leg.action, int(lot_override), chain.lot_size)
                    )
                else:
                    custom_legs.append(replace(leg, lots=int(lot_override)))

    eval_dte = 1 if is_expiry_day else chain.dte
    eval_strat = evaluate_custom_strategy(
        name=base_strat.name,
        bias=base_strat.bias,
        legs=custom_legs,
        spot=chain.spot,
        dte=eval_dte,
        rationale=base_strat.rationale,
        is_primary=base_strat.is_primary,
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Net cashflow", format_inr(eval_strat.net_cashflow_inr), "Credit" if eval_strat.net_cashflow_inr > 0 else "Debit", delta_color="off", border=True, height="stretch")
    m2.metric("Max profit", format_inr(eval_strat.max_profit_inr), border=True, height="stretch")
    m3.metric("Max loss", format_inr(eval_strat.max_loss_inr), border=True, height="stretch")
    m4.metric("PoP (lognormal)", f"{eval_strat.pop_pct:.1f}%", border=True, height="stretch")
    m5.metric("Est. margin", format_lakhs(eval_strat.est_margin_inr), border=True, height="stretch")
    m6.metric("Net theta / day", format_inr(eval_strat.net_theta_inr), border=True, height="stretch")

    c_chart, c_legs = st.columns([3, 2])
    with c_chart:
        with st.container(border=True):
            st.plotly_chart(
                payoff_chart(eval_strat, chain.spot, eval_dte, atm_iv=rec.derivatives.atm_iv),
                width="stretch",
                theme="streamlit",
                alt=f"Payoff diagram for {rec.meta.symbol} {eval_strat.name}",
            )
    with c_legs:
        with st.container(border=True):
            st.markdown(
                f"**Contract series:** {format_strategy_expiry(eval_strat, chain.expiry, eval_dte)} · "
                f"**Lot size:** {chain.lot_size}"
            )
            be_text = ", ".join(f"₹{b:,.1f}" for b in eval_strat.breakevens) or "None"
            st.markdown(f"**Breakeven(s):** {be_text} · **Net Delta:** `{eval_strat.net_delta:+.2f}` · **Net Vega:** {format_inr(eval_strat.net_vega_inr)}")
            leg_rows = [
                {
                    "Action": l.action,
                    "Type": l.option_type,
                    "Expiry": l.expiry.strftime("%d %b"),
                    "Strike / Price": l.strike,
                    "Entry (₹)": l.premium,
                    "Lots": l.lots,
                    "IV %": round(l.iv * 100, 1),
                    "Delta": l.delta,
                }
                for l in eval_strat.legs
            ]
            st.dataframe(
                pd.DataFrame(leg_rows),
                width="stretch",
                hide_index=True,
                alt=f"Strategy legs for {rec.meta.symbol} {eval_strat.name}",
                column_config={
                    "Strike / Price": st.column_config.NumberColumn("Strike / price", format="₹%.1f"),
                    "Entry (₹)": st.column_config.NumberColumn("Entry (₹)", format="₹%.2f"),
                    "IV %": st.column_config.NumberColumn("IV %", format="%.1f%%"),
                    "Delta": st.column_config.NumberColumn("Delta", format="%.2f"),
                },
            )
            b_opt1, b_opt2 = st.columns(2)
            with b_opt1:
                if st.button("Save strategy", icon=":material/bookmark_add:", key=f"save_opt_{rec.meta.symbol}", width="stretch"):
                    _save_option_idea(log, rec.meta.symbol, eval_strat)
                    st.toast(f"Saved {rec.meta.symbol} {eval_strat.name} to Paper Trade Log")
            with b_opt2:
                if st.button("Add to basket", icon=":material/add_shopping_cart:", key=f"stage_opt_{rec.meta.symbol}", width="stretch"):
                    _stage_for_kite(kite_session, rec=rec, strategy=eval_strat)
            _render_open_in_kite_button(
                api_key=_resolve_kite_api_key(kite_session),
                orders=_try_resolve_orders(kite_session, rec, eval_strat),
                label="Open strategy in Kite ↗",
                alt=f"Open {rec.meta.symbol} {eval_strat.name} basket in Zerodha Kite",
                fallback_key=f"open_opt_{rec.meta.symbol}",
            )

    comp_exp = st.expander(
        f"Compare all {len(catalog)} strategies for {rec.meta.symbol}",
        icon=":material/compare_arrows:",
        on_change="rerun",
    )
    if comp_exp.open:
        with comp_exp:
            comp_rows = [
                {
                    "Strategy": s.name,
                    "Strategy Score": s.fit_score,
                    "Category": s.category,
                    "Contract / Expiry": format_strategy_expiry(
                        s, chain.expiry, 1 if "Expiry-Day" in s.name else chain.dte
                    ),
                    "Market view": s.market_view,
                    "Max profit": format_inr(s.max_profit_inr),
                    "Max loss": format_inr(s.max_loss_inr),
                    "Model PoP %": s.pop_pct,
                    "Typical PoP": s.typical_pop,
                    "Est. margin": format_lakhs(s.est_margin_inr),
                    "Risk / reward shape": s.risk_reward_shape,
                }
                for s in catalog
            ]
            st.dataframe(
                pd.DataFrame(comp_rows),
                width="stretch",
                hide_index=True,
                alt=f"Comparison matrix across all 18 F&O strategies for {rec.meta.symbol}",
                column_config={
                    "Strategy Score": st.column_config.ProgressColumn(
                        "Strategy score", min_value=0, max_value=100, format="%.1f", color="auto"
                    ),
                    "Model PoP %": st.column_config.NumberColumn("Model PoP %", format="%.1f%%"),
                },
            )


def _stage_raw_orders_to_basket(symbol: str, orders: list[StagedOrder]) -> None:
    if not orders:
        return
    existing: list[StagedOrder] = list(st.session_state.get("staged_kite_orders") or [])
    existing.extend(orders)
    st.session_state["staged_kite_orders"] = existing
    legs_preview = ", ".join(f"{o.transaction_type} {o.tradingsymbol} ({o.quantity})" for o in orders)
    st.session_state["kite_stage_notice"] = (
        "success",
        f"Added {len(orders)} exit order(s) for **{symbol}** to basket: `{legs_preview}`. Open **Kite portfolio & orders** to review or execute.",
    )
    st.toast(f"Added {len(orders)} exit order(s) for {symbol} to basket!")
    st.rerun(scope="app")


def _render_advice_card(
    adv: PositionAdvice,
    api_key: str,
    log: TradeLog,
    key_prefix: str,
) -> None:
    with st.container(border=True):
        badges = [exit_action_badge(adv.action)]
        if adv.expiry is not None and adv.dte is not None:
            badges.append(expiry_badge(adv.expiry, max(adv.dte, 0)))
        elif adv.dte is not None:
            badges.append(f":blue-badge[{adv.dte} DTE]")
        thesis_color = (
            "green"
            if adv.thesis_status == "Intact"
            else ("red" if adv.thesis_status == "Invalidated" else "orange")
        )
        badges.append(f":{thesis_color}-badge[Thesis: {adv.thesis_status}]")
        badges.append(f":gray-badge[{adv.structure_type} · {adv.bias}]")

        c_head, c_pnl = st.columns([3, 1])
        with c_head:
            st.markdown(f"### {adv.underlying} — {adv.strategy_name}")
            st.markdown(" ".join(badges))
        with c_pnl:
            pnl_label = f"{adv.pnl_pct:+.1f}%" if adv.pnl_pct is not None else "Tracked"
            if adv.source == "paper_trade":
                spot_txt = f"₹{adv.live_spot:,.1f}" if adv.live_spot else "Unscanned"
                st.metric("Live spot", spot_txt, pnl_label, border=True)
            else:
                st.metric("M2M P&L", format_inr(adv.pnl_inr), pnl_label, border=True)

        st.markdown(f"**Recommendation:** {adv.headline}")
        info_bits: list[str] = []
        if adv.live_spot is not None:
            info_bits.append(f"Spot: **₹{adv.live_spot:,.1f}**")
        if adv.suggested_stop is not None:
            info_bits.append(f"Suggested stop / trail: **₹{adv.suggested_stop:,.1f}**")
        if info_bits:
            st.caption(" · ".join(info_bits))

        for reason in adv.reasons:
            st.markdown(f"- {reason}")
        for warn in adv.warnings:
            st.warning(warn, icon=":material/warning:")

        if adv.legs:
            leg_exp = st.expander(f"Inspect {len(adv.legs)} open leg(s)", icon=":material/list_alt:")
            with leg_exp:
                leg_rows = [
                    {
                        "Contract": l.tradingsymbol,
                        "Type": l.instrument_type,
                        "Qty": l.quantity,
                        "Avg (₹)": l.average_price,
                        "LTP (₹)": l.last_price,
                        "P&L (₹)": l.pnl,
                    }
                    for l in adv.legs
                ]
                st.dataframe(
                    pd.DataFrame(leg_rows),
                    width="stretch",
                    hide_index=True,
                    alt=f"Open legs for {adv.underlying} {adv.strategy_name}",
                    column_config={
                        "Avg (₹)": st.column_config.NumberColumn("Avg (₹)", format="₹%.2f"),
                        "LTP (₹)": st.column_config.NumberColumn("LTP (₹)", format="₹%.2f"),
                        "P&L (₹)": st.column_config.NumberColumn("P&L (₹)", format="₹%.0f"),
                    },
                )

        if adv.exit_orders:
            c_b1, c_b2 = st.columns(2)
            with c_b1:
                if st.button(
                    "Add exit to basket",
                    icon=":material/add_shopping_cart:",
                    key=f"exit_basket_{key_prefix}",
                    width="stretch",
                ):
                    _stage_raw_orders_to_basket(adv.underlying, adv.exit_orders)
            with c_b2:
                _render_open_in_kite_button(
                    api_key=api_key,
                    orders=adv.exit_orders,
                    label=f"Close in Kite ↗ ({len(adv.exit_orders)} leg)",
                    alt=f"Close {adv.underlying} {adv.strategy_name} in Zerodha Kite",
                    fallback_key=f"exit_open_{key_prefix}",
                )
        elif adv.source == "paper_trade":
            if st.button(
                "Mark trade closed",
                icon=":material/task_alt:",
                key=f"close_paper_{key_prefix}",
                width="content",
            ):
                log.update_status(adv.position_id, "Closed")
                st.toast(f"Marked {adv.underlying} paper trade as Closed.")
                st.rerun(scope="app")


def _refresh_tracked_positions_live(
    *,
    result: ScanResult,
    log: TradeLog,
    kite_session: KiteSession | None,
    account_snap: KiteAccountSnapshot | None,
    mode: str,
    capital_inr: float,
    risk_pct: float,
    risk_profile: str,
    include_watching: bool,
    fetch_fresh: bool,
    alert_on_change: bool,
) -> tuple[
    KiteAccountSnapshot | None,
    list[PositionAdvice],
    list[PositionAdvice],
    list[PositionDecisionChange],
    str | None,
]:
    """Re-evaluate open Kite & Paper positions (fetching targeted fresh quotes when live) and detect changes."""
    rec_by_symbol: dict[str, StockRecommendation] = {r.meta.symbol: r for r in result.recommendations}
    live_snap = account_snap
    refresh_warning: str | None = None

    if fetch_fresh and kite_session is not None:
        try:
            client = _get_kite_auth().build_client(kite_session)
            live_snap = KitePortfolioService(client).fetch_account_snapshot()
        except Exception as exc:
            refresh_warning = f"Using cached Kite positions (live sync warning: {exc})"

    trades = log.load_trades()
    if fetch_fresh:
        open_syms: list[str] = []
        seen_syms: set[str] = set()
        if live_snap is not None:
            for pos in live_snap.open_positions:
                sym, _, _, _ = parse_nfo_tradingsymbol(pos.tradingsymbol, pos.exchange)
                clean = sym.strip().upper().replace(".NS", "")
                if clean and clean not in seen_syms:
                    seen_syms.add(clean)
                    open_syms.append(clean)
        allowed = ("Paper Open", "Watching") if include_watching else ("Paper Open",)
        for tr in trades:
            if tr.status in allowed:
                raw_s = tr.symbol.strip().upper()
                sym = (
                    parse_nfo_tradingsymbol(raw_s, "NFO")[0]
                    if raw_s.endswith(("FUT", "CE", "PE"))
                    else raw_s.replace(".NS", "")
                )
                if sym and sym not in seen_syms:
                    seen_syms.add(sym)
                    open_syms.append(sym)

        if open_syms:
            try:
                if mode == "Demo Snapshot":
                    provider = DemoProvider()
                elif mode == "Zerodha Kite (Live)" and kite_session is not None:
                    client = _get_kite_auth().build_client(kite_session)
                    directory = _cached_kite_directory(kite_session.api_key, kite_session.access_token)
                    provider = KiteMarketDataProvider(client, directory=directory)
                else:
                    provider = LiveFreeProvider()
                target_metas = resolve_custom_symbols(",".join(open_syms))
                live_snapshot = fetch_market_snapshot(
                    provider=provider,
                    metas=target_metas,
                    period="1y",
                    include_news=False,
                )
                refreshed = evaluate_snapshot(
                    live_snapshot,
                    target_metas,
                    ScanConfig(
                        capital_inr=capital_inr,
                        risk_pct=risk_pct,
                        risk_profile=risk_profile,
                        include_news=False,
                    ),
                )
                for rec in refreshed.recommendations:
                    rec_by_symbol[rec.meta.symbol] = rec
            except Exception as exc:
                refresh_warning = f"Using last market scan for technicals ({exc})"

    kite_advices: list[PositionAdvice] = []
    if kite_session is not None and live_snap is not None:
        kite_advices = evaluate_kite_positions(
            positions=live_snap.open_positions,
            holdings=live_snap.holdings,
            rec_by_symbol=rec_by_symbol,
        )

    paper_advices = evaluate_paper_trades(
        trades,
        rec_by_symbol=rec_by_symbol,
        include_watching=include_watching,
    )

    history = _get_alert_history()
    prev_states = history.load_position_states()
    all_tracked = [*kite_advices, *paper_advices]
    changes, new_states = detect_position_changes(all_tracked, prev_states)

    if changes:
        history.save_position_states(new_states, transitions=changes)
        st.session_state["exit_latest_changes"] = [
            f"{ch.underlying} ({ch.strategy_name}): {ch.previous_action or 'NEW'} → {ch.new_action}"
            for ch in changes
        ]
        if alert_on_change:
            reg = result.regime
            regime_summary = (
                f"NIFTY {reg.nifty_spot:,.1f} ({reg.nifty_change_pct:+.2f}%, {reg.nifty_trend}) · "
                f"VIX {reg.india_vix:.2f} ({reg.vix_regime})"
            )
            digest = build_transition_digest(
                changes=changes,
                regime_summary=regime_summary,
                data_source=reg.source_summary,
                kite_connected=kite_session is not None,
                slot_label="In-App Live Position Watch",
            )
            res_list = dispatch_digest(
                digest,
                channels=("telegram", "macos", "log"),
                env_path=os.getenv("FNO_ADVISOR_KITE_ENV_PATH") or None,
                log_path=_get_alert_log_path(),
            )
            st.session_state["exit_last_dispatch"] = [
                f"{r.channel}: {r.status}" for r in res_list
            ]
    else:
        prev_actions = {k: v.get("action") for k, v in prev_states.items()}
        new_actions = {k: v.get("action") for k, v in new_states.items()}
        if prev_actions != new_actions:
            history.save_position_states(new_states)

    st.session_state["exit_last_checked_ist"] = now_ist().strftime("%H:%M:%S IST")
    st.session_state["_exit_latest_advices"] = (kite_advices, paper_advices)
    return live_snap, kite_advices, paper_advices, changes, refresh_warning


def _render_exit_hold_live_body(
    result: ScanResult,
    log: TradeLog,
    kite_session: KiteSession | None,
    account_snap: KiteAccountSnapshot | None,
    mode: str,
    capital_inr: float,
    risk_pct: float,
    risk_profile: str,
    fetch_fresh: bool,
    alert_on_change: bool,
    cadence_label: str,
) -> tuple[list[PositionAdvice], list[PositionAdvice]]:
    """Render live-evaluated Kite & Paper positions, decision-change banner, and history."""
    api_key = _resolve_kite_api_key(kite_session)
    include_watching = st.toggle(
        "Include 'Watching' paper trade ideas",
        value=False,
        key="exit_include_watching",
    )

    live_snap, kite_advices, paper_advices, changes, refresh_warning = _refresh_tracked_positions_live(
        result=result,
        log=log,
        kite_session=kite_session,
        account_snap=account_snap,
        mode=mode,
        capital_inr=capital_inr,
        risk_pct=risk_pct,
        risk_profile=risk_profile,
        include_watching=include_watching,
        fetch_fresh=fetch_fresh,
        alert_on_change=alert_on_change,
    )

    last_checked = st.session_state.get("exit_last_checked_ist", "Just now")
    st.caption(f"Last checked: **{last_checked}** · Mode: **{cadence_label}**")
    if refresh_warning:
        st.warning(refresh_warning)

    if changes:
        for ch in changes:
            trans_txt = (
                f"{ch.previous_action} → {ch.new_action}"
                if ch.previous_action is not None
                else f"NEW {ch.new_action}"
            )
            st.toast(f"{ch.underlying}: {trans_txt}")
        change_lines = "\n".join(
            f"- **{ch.underlying} ({ch.strategy_name})**: `{ch.previous_action or 'NEW'}` → `{ch.new_action}` — {ch.advice.headline}"
            for ch in changes
        )
        dispatch_note = ", ".join(st.session_state.get("exit_last_dispatch") or [])
        st.warning(
            f"**Hold / Exit Decision Changed!**\n{change_lines}"
            + (f"\n\n*Notifications:* {dispatch_note}" if dispatch_note else ""),
            icon=":material/notifications_active:",
        )

    all_tracked = kite_advices + paper_advices
    exit_roll_cnt = sum(1 for a in all_tracked if a.action in ("EXIT NOW", "ROLL / ADJUST"))
    book_trail_cnt = sum(1 for a in all_tracked if a.action in ("BOOK PROFIT", "TRAIL STOP"))
    hold_cnt = sum(1 for a in all_tracked if a.action == "HOLD")
    total_m2m = live_snap.total_m2m_pnl if live_snap is not None else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tracked strategies", str(len(all_tracked)), f"{len(kite_advices)} Kite · {len(paper_advices)} Paper", delta_color="off", border=True, height="stretch")
    m2.metric("Exit / Roll alerts", str(exit_roll_cnt), "Action needed" if exit_roll_cnt else "All clear", delta_color="off", border=True, height="stretch")
    m3.metric("Book / Trail stops", str(book_trail_cnt), f"{hold_cnt} Hold", delta_color="off", border=True, height="stretch")
    m4.metric("Kite M2M P&L", format_inr(total_m2m), "Live synced" if live_snap else "Kite disconnected", delta_color="off", border=True, height="stretch")

    st.markdown("#### 1. Live Zerodha Kite open strategies")
    if kite_session is None:
        st.info(
            "Connect your Zerodha Kite session in the sidebar to auto-analyze live NFO positions "
            "and generate 1-click BUY-first closing baskets.",
            icon=":material/link_off:",
        )
    elif not kite_advices:
        st.success("No open NFO derivative positions found in Zerodha Kite right now.", icon=":material/check_circle:")
    else:
        for idx, adv in enumerate(kite_advices):
            _render_advice_card(adv, api_key=api_key, log=log, key_prefix=f"kite_{idx}_{adv.underlying}")

    st.markdown("#### 2. Saved paper trades")
    if not paper_advices:
        st.caption(
            "No active 'Paper Open' trades found. Mark any idea as 'Paper Open' in **Paper trade log** "
            "or toggle **Include 'Watching' paper trade ideas** above."
        )
    else:
        for idx, adv in enumerate(paper_advices):
            _render_advice_card(adv, api_key=api_key, log=log, key_prefix=f"paper_{idx}_{adv.position_id}")

    recent_transitions = _get_alert_history().load_recent_transitions(limit=12)
    trans_exp = st.expander(
        f"Recent Hold / Exit decision changes ({len(recent_transitions)})",
        icon=":material/history:",
        on_change="rerun",
    )
    if trans_exp.open:
        with trans_exp:
            if recent_transitions:
                st.dataframe(
                    pd.DataFrame(recent_transitions),
                    width="stretch",
                    hide_index=True,
                    alt="Recent Hold and Exit decision transitions",
                )
            else:
                st.caption("No Hold/Exit decision transitions recorded yet.")

    return kite_advices, paper_advices


@st.fragment
def _exit_hold_static_fragment(
    result: ScanResult,
    log: TradeLog,
    kite_session: KiteSession | None,
    account_snap: KiteAccountSnapshot | None,
    mode: str,
    capital_inr: float,
    risk_pct: float,
    risk_profile: str,
    fetch_fresh: bool,
    alert_on_change: bool,
) -> None:
    _render_exit_hold_live_body(
        result=result,
        log=log,
        kite_session=kite_session,
        account_snap=account_snap,
        mode=mode,
        capital_inr=capital_inr,
        risk_pct=risk_pct,
        risk_profile=risk_profile,
        fetch_fresh=fetch_fresh,
        alert_on_change=alert_on_change,
        cadence_label="Manual check" if fetch_fresh else "Cached scan",
    )


@st.fragment(run_every=60)
def _exit_hold_live_60(
    result: ScanResult,
    log: TradeLog,
    kite_session: KiteSession | None,
    account_snap: KiteAccountSnapshot | None,
    mode: str,
    capital_inr: float,
    risk_pct: float,
    risk_profile: str,
    alert_on_change: bool,
) -> None:
    _render_exit_hold_live_body(
        result=result,
        log=log,
        kite_session=kite_session,
        account_snap=account_snap,
        mode=mode,
        capital_inr=capital_inr,
        risk_pct=risk_pct,
        risk_profile=risk_profile,
        fetch_fresh=True,
        alert_on_change=alert_on_change,
        cadence_label="Live auto-refresh (every 1 min)",
    )


@st.fragment(run_every=120)
def _exit_hold_live_120(
    result: ScanResult,
    log: TradeLog,
    kite_session: KiteSession | None,
    account_snap: KiteAccountSnapshot | None,
    mode: str,
    capital_inr: float,
    risk_pct: float,
    risk_profile: str,
    alert_on_change: bool,
) -> None:
    _render_exit_hold_live_body(
        result=result,
        log=log,
        kite_session=kite_session,
        account_snap=account_snap,
        mode=mode,
        capital_inr=capital_inr,
        risk_pct=risk_pct,
        risk_profile=risk_profile,
        fetch_fresh=True,
        alert_on_change=alert_on_change,
        cadence_label="Live auto-refresh (every 2 min)",
    )


@st.fragment(run_every=300)
def _exit_hold_live_300(
    result: ScanResult,
    log: TradeLog,
    kite_session: KiteSession | None,
    account_snap: KiteAccountSnapshot | None,
    mode: str,
    capital_inr: float,
    risk_pct: float,
    risk_profile: str,
    alert_on_change: bool,
) -> None:
    _render_exit_hold_live_body(
        result=result,
        log=log,
        kite_session=kite_session,
        account_snap=account_snap,
        mode=mode,
        capital_inr=capital_inr,
        risk_pct=risk_pct,
        risk_profile=risk_profile,
        fetch_fresh=True,
        alert_on_change=alert_on_change,
        cadence_label="Live auto-refresh (every 5 min)",
    )


def _render_exit_hold_tab(
    result: ScanResult,
    log: TradeLog,
    kite_session: KiteSession | None,
    account_snap: KiteAccountSnapshot | None,
    mode: str,
    capital_inr: float,
    risk_pct: float,
    risk_profile: str,
) -> None:
    recs = result.recommendations
    rec_by_symbol = {r.meta.symbol: r for r in recs}
    api_key = _resolve_kite_api_key(kite_session)

    st.subheader("Existing strategy exit & hold advisor", icon=":material/published_with_changes:")
    st.caption(
        "Monitors open Zerodha Kite F&O positions, saved Paper Trades, and manual checks for "
        "thesis reversals, target/stop hits, expiry-week risk (<=4 DTE), and upcoming earnings."
    )

    with st.container(border=True):
        c_tog, c_int, c_alrt, c_btn = st.columns([1.4, 1.1, 1.3, 0.9], vertical_alignment="center")
        with c_tog:
            live_enabled = st.toggle(
                "Continuous live auto-refresh",
                value=False,
                key="exit_live_auto_refresh",
                help="Continuously poll fresh quotes & Kite positions in this tab without reloading the whole app.",
            )
        with c_int:
            interval_label = st.selectbox(
                "Refresh interval",
                ["Every 1 min", "Every 2 min", "Every 5 min"],
                index=1,
                key="exit_live_interval",
                disabled=not live_enabled,
            )
        with c_alrt:
            alert_on_change = st.toggle(
                "Alert on decision change",
                value=True,
                key="exit_alert_on_change",
                help="Send Telegram + macOS notification immediately if a position flips (e.g. HOLD → EXIT NOW).",
            )
        with c_btn:
            check_now = st.button(
                "Check now",
                icon=":material/refresh:",
                key="exit_check_now",
                width="stretch",
            )

    if live_enabled:
        if interval_label == "Every 1 min":
            _exit_hold_live_60(result, log, kite_session, account_snap, mode, capital_inr, risk_pct, risk_profile, alert_on_change)
        elif interval_label == "Every 5 min":
            _exit_hold_live_300(result, log, kite_session, account_snap, mode, capital_inr, risk_pct, risk_profile, alert_on_change)
        else:
            _exit_hold_live_120(result, log, kite_session, account_snap, mode, capital_inr, risk_pct, risk_profile, alert_on_change)
    else:
        _exit_hold_static_fragment(
            result,
            log,
            kite_session,
            account_snap,
            mode,
            capital_inr,
            risk_pct,
            risk_profile,
            check_now,
            alert_on_change,
        )

    kite_advices, paper_advices = st.session_state.get("_exit_latest_advices", ([], []))

    st.markdown("#### 3. Quick strategy health check (any broker / manual entry)")
    symbols = [r.meta.symbol for r in recs] or ["RELIANCE"]
    strat_options = list(MANUAL_STRATEGY_CATALOG.keys())
    with st.form("manual_exit_check_form"):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            m_sym = st.selectbox("Underlying", symbols, key="manual_exit_sym")
        with f2:
            m_strat = st.selectbox("Existing strategy", strat_options, key="manual_exit_strat")
        with f3:
            m_entry = st.number_input("Entry net price (₹/share)", min_value=0.05, value=50.0, step=1.0)
        with f4:
            m_curr = st.number_input("Current net price (₹/share)", min_value=0.05, value=75.0, step=1.0)

        g1, g2, g3, g4 = st.columns(4)
        default_lot = rec_by_symbol[m_sym].meta.lot_size if m_sym in rec_by_symbol else 500
        default_dte = rec_by_symbol[m_sym].option_chain.dte if m_sym in rec_by_symbol else 20
        with g1:
            m_qty = st.number_input("Quantity (shares)", min_value=1, value=int(default_lot), step=25)
        with g2:
            m_dte = st.number_input("Days to expiry (DTE)", min_value=0, max_value=180, value=int(default_dte), step=1)
        with g3:
            m_short_k = st.number_input("Short strike (optional, ₹)", min_value=0.0, value=0.0, step=10.0)
        with g4:
            submitted = st.form_submit_button("Evaluate Exit / Hold", type="primary", width="stretch")

    if submitted:
        st.session_state["manual_exit_advice"] = evaluate_manual_position(
            underlying=m_sym,
            strategy_name=m_strat,
            entry_price=float(m_entry),
            current_price=float(m_curr),
            quantity=int(m_qty),
            dte=int(m_dte),
            rec=rec_by_symbol.get(m_sym),
            short_strike=float(m_short_k) if m_short_k > 0 else None,
        )

    manual_adv: PositionAdvice | None = st.session_state.get("manual_exit_advice")
    if manual_adv is not None:
        _render_advice_card(manual_adv, api_key=api_key, log=log, key_prefix="manual_check")

    _render_alerts_panel(
        result=result,
        kite_advices=kite_advices,
        paper_advices=paper_advices,
        kite_connected=kite_session is not None,
    )


def _render_alerts_panel(
    result: ScanResult,
    kite_advices: list[PositionAdvice],
    paper_advices: list[PositionAdvice],
    kite_connected: bool,
) -> None:
    """Render in-app preview & manual test/dispatch panel for market-hours alerts."""
    st.markdown("#### 4. Automated market-hours alerts (09:25 & 15:10 IST + live Hold/Exit watch)")
    st.caption(
        "Background scheduler checks Hold/Exit transitions every **2 min during NSE market hours (09:15–15:30 IST)** "
        "and runs full scans at **09:25 AM** & **15:10 PM IST** (Mon–Fri)."
    )

    ch_status = get_channel_status(env_path=os.getenv("FNO_ADVISOR_KITE_ENV_PATH") or None)
    ld_status = get_launchd_status()
    tg_ready = bool(ch_status["telegram"]["configured"])
    mac_ready = bool(ch_status["macos"]["configured"])
    ld_active = bool(ld_status["loaded"])

    status_badges = [
        f":green-badge[Telegram: Ready]" if tg_ready else ":orange-badge[Telegram: Add token in .env]",
        f":green-badge[macOS Banner: Ready]" if mac_ready else ":gray-badge[macOS Banner: Darwin only]",
        (
            ":green-badge[Schedule: Active (launchd)]"
            if ld_active
            else (
                ":orange-badge[Schedule: Plist only (not loaded)]"
                if ld_status["installed"]
                else ":gray-badge[Schedule: Not installed]"
            )
        ),
    ]
    st.markdown(" ".join(status_badges))

    with st.container(border=True):
        c_cfg, c_btn1, c_btn2 = st.columns([2, 1.3, 1.3], vertical_alignment="bottom")
        with c_cfg:
            min_alert_score = float(
                st.slider(
                    "Minimum conviction score for setup alerts",
                    min_value=60.0,
                    max_value=90.0,
                    value=72.0,
                    step=1.0,
                    key="alert_preview_min_score",
                )
            )
        digest: AlertDigest = build_alert_digest(
            scan_result=result,
            kite_advices=kite_advices,
            paper_advices=paper_advices,
            config=AlertConfig(min_conviction_score=min_alert_score),
            slot_label="In-App Preview",
            kite_connected=kite_connected,
        )
        with c_btn1:
            send_test = st.button(
                "Send test notification",
                icon=":material/notifications:",
                key="btn_alert_send_test",
                width="stretch",
            )
        with c_btn2:
            send_now = st.button(
                f"Send digest now ({len(digest.items)})",
                icon=":material/send:",
                key="btn_alert_send_now",
                width="stretch",
                disabled=(len(digest.items) == 0),
            )

        if send_test:
            res_list = dispatch_digest(
                build_test_digest(),
                channels=("telegram", "macos", "log"),
                env_path=os.getenv("FNO_ADVISOR_KITE_ENV_PATH") or None,
            )
            for res in res_list:
                if res.sent:
                    st.success(f"**{res.channel.title()}**: {res.detail}")
                elif res.status == "skipped":
                    st.info(f"**{res.channel.title()}**: {res.detail}")
                else:
                    st.error(f"**{res.channel.title()}**: {res.detail}")

        if send_now:
            res_list = dispatch_digest(
                digest,
                channels=("telegram", "macos", "log"),
                env_path=os.getenv("FNO_ADVISOR_KITE_ENV_PATH") or None,
            )
            for res in res_list:
                if res.sent:
                    st.success(f"**{res.channel.title()}**: {res.detail}")
                elif res.status == "skipped":
                    st.info(f"**{res.channel.title()}**: {res.detail}")
                else:
                    st.error(f"**{res.channel.title()}**: {res.detail}")

        if digest.items:
            preview_rows = [
                {
                    "Severity": item.severity,
                    "Category": item.category.replace("_", " ").title(),
                    "Symbol": item.symbol,
                    "Alert": item.title,
                    "Context": item.detail,
                    "Action": item.action_hint,
                }
                for item in digest.items
            ]
            st.dataframe(
                pd.DataFrame(preview_rows),
                width="stretch",
                hide_index=True,
                alt="Preview of market-hours alerts ready to dispatch",
            )
        else:
            st.caption("No positions require exit/roll/profit-booking and no setups exceed the threshold right now.")

        setup_exp = st.expander("Preview formatted message & setup commands", icon=":material/terminal:", on_change="rerun")
        if setup_exp.open:
            with setup_exp:
                st.code(format_plain_summary(digest), language="text")
                st.caption("Telegram HTML payload preview:")
                st.code(format_telegram_html(digest), language="html")
                st.markdown(
                    "**CLI & Background Setup:**\n"
                    "- Add `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID` to `.env` for mobile alerts\n"
                    "- Test full scan: `uv run fno-alerts --mode demo --dry-run`\n"
                    "- Watch open positions once: `uv run fno-alerts --watch-positions --dry-run`\n"
                    "- Install/verify Mac background watcher: `uv run fno-alerts --install-launchd && uv run fno-alerts --launchd-status`"
                )


@st.fragment
def _render_backtest_tab(
    recs: list[StockRecommendation],
    capital_inr: float,
    risk_pct: float,
) -> None:
    st.subheader("Strategy backtest bench (daily NSE F&O history)", icon=":material/science:")
    st.caption(
        "Compares our Upgraded F&O Swing engine (EMA + CHOP/ER) against TradingView-inspired engines "
        "(Tide Rider HA Pullback, TradeIQ Impulse Breakout, and MKB UT Bot + CHOP Filter) with Indian transaction costs."
    )
    if not recs:
        st.info("No stocks available to backtest.")
        return

    c1, c2, c3 = st.columns([2, 1.5, 1])
    with c1:
        symbols = [r.meta.symbol for r in recs]
        chosen = st.selectbox("Select underlying", symbols, key="bt_symbol")
    with c2:
        dir_mode = st.segmented_control(
            "Trade direction",
            ["Long & Short", "Long Only"],
            default="Long & Short",
            key="bt_dir",
        )
    with c3:
        cost_pct = float(
            st.number_input("Round-trip cost (%)", min_value=0.0, max_value=1.0, value=0.08, step=0.02, key="bt_cost")
        )

    rec = next(r for r in recs if r.meta.symbol == chosen)
    results = run_strategy_backtest_suite(
        rec.meta.symbol,
        rec.ohlcv,
        initial_capital=capital_inr,
        risk_pct=risk_pct,
        round_trip_cost_pct=cost_pct,
        long_only=(dir_mode == "Long Only"),
    )
    bh_curve = buy_and_hold_curve(rec.ohlcv, initial_capital=capital_inr)
    best = results[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Top engine", best.strategy_name.split("(")[0].strip(), f"PF {best.profit_factor:.2f}", delta_color="off", border=True, height="stretch")
    k2.metric("Total return", f"{best.total_return_pct:+.2f}%", format_inr(best.net_pnl_inr), border=True, height="stretch")
    k3.metric("Max drawdown", f"{best.max_drawdown_pct:.2f}%", f"Sharpe {best.sharpe_ratio:.2f}", delta_color="off", border=True, height="stretch")
    k4.metric("Win rate / Avg R", f"{best.win_rate_pct:.1f}%", f"{best.avg_r_multiple:+.2f}R across {best.total_trades} trades", delta_color="off", border=True, height="stretch")

    bt_rows = [
        {
            "Strategy": r.strategy_name,
            "Total Return %": r.total_return_pct,
            "Net P&L (₹)": r.net_pnl_inr,
            "Profit Factor": r.profit_factor,
            "Win Rate %": r.win_rate_pct,
            "Max DD %": r.max_drawdown_pct,
            "Trades": r.total_trades,
            "Avg R": r.avg_r_multiple,
            "Sharpe": r.sharpe_ratio,
        }
        for r in results
    ]
    st.dataframe(
        pd.DataFrame(bt_rows),
        width="stretch",
        hide_index=True,
        alt=f"Historical backtest comparison across 4 swing engines for {rec.meta.symbol}",
        column_config={
            "Total Return %": st.column_config.NumberColumn("Total return %", format="%.2f%%"),
            "Net P&L (₹)": st.column_config.NumberColumn("Net P&L (₹)", format="₹%.0f"),
            "Profit Factor": st.column_config.NumberColumn("Profit factor", format="%.2f"),
            "Win Rate %": st.column_config.NumberColumn("Win rate %", format="%.1f%%"),
            "Max DD %": st.column_config.NumberColumn("Max DD %", format="%.2f%%"),
            "Avg R": st.column_config.NumberColumn("Avg R", format="%.2fR"),
        },
    )

    with st.container(border=True):
        st.plotly_chart(
            backtest_equity_chart(results, benchmark=bh_curve),
            width="stretch",
            theme="streamlit",
            alt=f"Equity curve comparison for {rec.meta.symbol}",
        )

    trade_exp = st.expander(f"Inspect {len(best.trades)} simulated trades — {best.strategy_name}", icon=":material/receipt_long:")
    with trade_exp:
        if not best.trades:
            st.caption("No closed trades triggered in the current lookback window.")
        else:
            t_rows = [
                {
                    "Entry": t.entry_date.strftime("%Y-%m-%d") if hasattr(t.entry_date, "strftime") else str(t.entry_date),
                    "Exit": t.exit_date.strftime("%Y-%m-%d") if hasattr(t.exit_date, "strftime") else str(t.exit_date),
                    "Dir": t.direction,
                    "Entry (₹)": t.entry_price,
                    "Exit (₹)": t.exit_price,
                    "P&L (₹)": t.pnl_inr,
                    "Return %": t.pnl_pct,
                    "R": t.r_multiple,
                    "Reason": t.exit_reason,
                }
                for t in reversed(best.trades)
            ]
            st.dataframe(
                pd.DataFrame(t_rows),
                width="stretch",
                hide_index=True,
                alt=f"Simulated trades for {rec.meta.symbol} {best.strategy_name}",
                column_config={
                    "Entry (₹)": st.column_config.NumberColumn("Entry (₹)", format="₹%.2f"),
                    "Exit (₹)": st.column_config.NumberColumn("Exit (₹)", format="₹%.2f"),
                    "P&L (₹)": st.column_config.NumberColumn("P&L (₹)", format="₹%.0f"),
                    "Return %": st.column_config.NumberColumn("Return %", format="%.2f%%"),
                    "R": st.column_config.NumberColumn("R", format="%.2fR"),
                },
            )


@st.fragment
def _render_quant_lab_tab(
    recs: list[StockRecommendation],
    top_picks: list[StockRecommendation],
    capital_inr: float,
) -> None:
    st.subheader("Institutional Quant Lab", icon=":material/functions:")
    st.caption(
        "Statistical-arbitrage pair cointegration, Hurst/Factor alpha & Volatility Risk Premium (IV − HV20), "
        "5,000-path Monte Carlo VaR/CVaR + Half-Kelly sizing, and 60-day portfolio correlation clustering."
    )
    if not recs:
        st.info("No scanned stocks available for quantitative analysis.")
        return

    scope = st.segmented_control(
        "Universe scope",
        ["Top Conviction Picks", "Full Scanned Universe"],
        default="Top Conviction Picks" if len(top_picks) >= 2 else "Full Scanned Universe",
        key="quant_scope",
        label_visibility="collapsed",
    )
    use_top = (scope == "Top Conviction Picks") and len(top_picks) >= 2
    active_recs = top_picks if use_top else recs
    active_syms = {r.meta.symbol for r in active_recs}

    module = st.segmented_control(
        "Quant module",
        ["Pairs Stat-Arb", "Factor & Hurst Matrix", "Monte Carlo & Kelly", "Correlation Risk"],
        default="Factor & Hurst Matrix" if use_top else "Pairs Stat-Arb",
        key="quant_lab_module",
        label_visibility="collapsed",
    )
    choice = module or ("Factor & Hurst Matrix" if use_top else "Pairs Stat-Arb")

    if choice == "Pairs Stat-Arb":
        pairs = scan_stat_arb_pairs(active_recs, window=60)
        if not pairs:
            st.info("Need at least 2 symbols from the same sector with 60+ sessions for pair analysis.")
            return
        pair_rows = [
            {
                "Pair": f"{p.symbol_a} / {p.symbol_b}",
                "Sector": p.sector,
                "Signal": p.signal,
                "Z-Score (σ)": p.z_score,
                "Corr 60d": p.correlation_60d,
                "Hedge β": p.hedge_ratio,
                "ADF t-stat": p.adf_tstat,
                "Half-Life (d)": p.half_life_days if p.half_life_days < 900 else None,
                "β-Neutral Lots": p.lot_ratio_label,
            }
            for p in pairs
        ]
        st.dataframe(
            pd.DataFrame(pair_rows),
            width="stretch",
            hide_index=True,
            alt="Statistical arbitrage pair cointegration and Z-score table",
            column_config={
                "Z-Score (σ)": st.column_config.NumberColumn("Z-Score (σ)", format="%+.2fσ"),
                "Corr 60d": st.column_config.NumberColumn("Corr 60d", format="%.2f"),
                "Hedge β": st.column_config.NumberColumn("Hedge β", format="%.2f"),
                "ADF t-stat": st.column_config.NumberColumn("ADF t-stat", format="%.2f"),
                "Half-Life (d)": st.column_config.NumberColumn("Half-life (d)", format="%.1f"),
            },
        )
        pair_labels = [f"{p.symbol_a} vs {p.symbol_b} ({p.signal}, {p.z_score:+.2f}σ)" for p in pairs]
        sel_idx = st.selectbox(
            "Inspect pair spread",
            range(len(pairs)),
            format_func=lambda i: pair_labels[i],
            key="quant_pair_sel",
        )
        sel_pair = pairs[sel_idx]
        st.info(
            f"**{sel_pair.symbol_a} / {sel_pair.symbol_b}** — **{sel_pair.signal}** · "
            f"**Sizing:** `{sel_pair.lot_ratio_label}` · {sel_pair.rationale}",
            icon=":material/compare_arrows:",
        )
        with st.container(border=True):
            st.plotly_chart(
                pair_spread_zscore_chart(sel_pair),
                width="stretch",
                theme="streamlit",
                alt=f"Spread Z-score chart for {sel_pair.symbol_a} vs {sel_pair.symbol_b}",
            )

    elif choice == "Factor & Hurst Matrix":
        target_vol = float(st.slider("Annualized target portfolio vol (%)", 8.0, 30.0, 15.0, step=1.0, key="quant_tvol"))
        # Always compute cross-sectional Z-scores on full universe, then filter display to scope
        all_profiles = compute_quant_factors(recs, capital_inr=capital_inr, target_vol_pct=target_vol)
        profiles = [p for p in all_profiles if p.symbol in active_syms]
        prof_rows = [
            {
                "Symbol": p.symbol,
                "Sector": p.sector,
                "Quant Alpha": p.quant_alpha_score,
                "Hurst (H)": p.hurst,
                "Regime": p.regime,
                "Mom 60-5d %": p.momentum_60_5_pct,
                "VRP % (IV-HV)": p.vrp_pct,
                "Vol Edge": p.vrp_edge,
                "Z20": p.zscore_20d,
                "Vol-Target Lots": p.vol_target_lots,
            }
            for p in profiles
        ]
        st.dataframe(
            pd.DataFrame(prof_rows),
            width="stretch",
            hide_index=True,
            alt="Cross-sectional factor, VRP, and Hurst exponent quant matrix",
            column_config={
                "Quant Alpha": st.column_config.ProgressColumn("Quant Alpha", min_value=0, max_value=100, format="%.1f", color="auto"),
                "Hurst (H)": st.column_config.NumberColumn("Hurst (H)", format="%.3f"),
                "Mom 60-5d %": st.column_config.NumberColumn("Mom 60-5d %", format="%+.2f%%"),
                "VRP % (IV-HV)": st.column_config.NumberColumn("VRP (IV−HV)", format="%+.2f%%"),
                "Z20": st.column_config.NumberColumn("Z20", format="%+.2fσ"),
            },
        )
        st.caption(
            "Hurst `H > 0.55` favors trend-following strategies; `H < 0.45` favors mean-reversion / Iron Condors. "
            "Positive VRP (`IV − HV20 >= +2.5%`) favors credit spreads & short strangles; negative VRP favors debit buyers."
        )

    elif choice == "Monte Carlo & Kelly":
        c1, c2, c3 = st.columns([1.4, 1.8, 1.4])
        symbols = [r.meta.symbol for r in active_recs]
        with c1:
            mc_sym = st.selectbox("Underlying", symbols, key="quant_mc_sym")
        rec = next(r for r in active_recs if r.meta.symbol == mc_sym)
        catalog = build_strategy_catalog(
            rec.meta,
            rec.option_chain,
            rec.derivatives,
            max_risk_inr=rec.trade_plan.max_risk_inr,
            stock_bias=rec.bias,
            conviction_score=rec.score.total_score,
            adx14=rec.technicals.adx14,
            days_to_earnings=rec.news.days_to_earnings if rec.news else None,
            capital_inr=capital_inr,
            chop14=rec.technicals.chop14,
            efficiency_ratio=rec.technicals.efficiency_ratio,
            entry_trigger=rec.technicals.entry_trigger,
        )
        with c2:
            mc_strat_idx = st.selectbox(
                "Strategy",
                range(len(catalog)),
                format_func=lambda i: f"[{catalog[i].fit_score:.0f}/100] {catalog[i].name}",
                key="quant_mc_strat",
            )
        with c3:
            vol_basis = st.segmented_control(
                "Simulation vol",
                ["Realized HV20", "Implied ATM IV"],
                default="Realized HV20",
                key="quant_mc_vol",
            )
        strat = catalog[mc_strat_idx]
        sim_vol = rec.technicals.hv20 if (vol_basis or "Realized HV20") == "Realized HV20" else rec.derivatives.atm_iv
        mc = simulate_strategy_monte_carlo(
            rec.meta.symbol,
            strat,
            spot=rec.option_chain.spot,
            dte=1 if "Expiry-Day" in strat.name else rec.option_chain.dte,
            vol=sim_vol,
            paths=5000,
            capital_inr=capital_inr,
        )
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Expected value", format_inr(mc.expected_value_inr), f"Median {format_inr(mc.median_pnl_inr)}", border=True, height="stretch")
        k2.metric("Sim PoP", f"{mc.sim_pop_pct:.1f}%", f"{mc.vol_used_pct:.1f}% vol", delta_color="off", border=True, height="stretch")
        k3.metric("VaR (95%)", format_inr(-mc.var_95_inr), "Worst 5% threshold", delta_color="off", border=True, height="stretch")
        k4.metric("CVaR (95%)", format_inr(-mc.cvar_95_inr), "Expected shortfall", delta_color="off", border=True, height="stretch")
        k5.metric("Best 5% tail", format_inr(mc.best_5pct_inr), "95th percentile", delta_color="off", border=True, height="stretch")
        k6.metric("Half-Kelly", f"{mc.half_kelly_pct:.1f}%", f"Suggest {mc.kelly_suggested_lots} lot(s)", delta_color="off", border=True, height="stretch")
        with st.container(border=True):
            st.plotly_chart(
                monte_carlo_pnl_chart(mc),
                width="stretch",
                theme="streamlit",
                alt=f"Monte Carlo P&L distribution for {mc.symbol} {mc.strategy_name}",
            )

    else:
        corr_df = compute_correlation_matrix(active_recs, window=60)
        if corr_df.empty:
            st.info("Insufficient overlapping price history to build correlation matrix.")
            return
        with st.container(border=True):
            st.plotly_chart(
                correlation_heatmap_chart(corr_df),
                width="stretch",
                theme="streamlit",
                alt="60-day return correlation matrix across scanned F&O stocks",
            )
        pairs_corr: list[tuple[str, str, float]] = []
        cols_list = list(corr_df.columns)
        for i in range(len(cols_list)):
            for j in range(i + 1, len(cols_list)):
                val = corr_df.iloc[i, j]
                if pd.notna(val):
                    pairs_corr.append((cols_list[i], cols_list[j], float(val)))
        if pairs_corr:
            pairs_corr.sort(key=lambda x: x[2], reverse=True)
            c_hi, c_lo = st.columns(2)
            with c_hi:
                st.markdown("**Highest cluster risk (avoid doubling up)**")
                for a, b, v in pairs_corr[:3]:
                    st.markdown(f"- `{a}` & `{b}`: **{v:+.2f}**")
            with c_lo:
                st.markdown("**Lowest correlation diversifiers**")
                for a, b, v in sorted(pairs_corr, key=lambda x: x[2])[:3]:
                    st.markdown(f"- `{a}` & `{b}`: **{v:+.2f}**")


def _render_screener_tab(recs: list[StockRecommendation]) -> None:
    if not recs:
        st.info("No stocks available to screen.")
        return

    c_left, c_right = st.columns([3, 2])
    with c_left:
        with st.container(border=True):
            st.plotly_chart(
                oi_buildup_scatter(recs),
                width="stretch",
                theme="streamlit",
                alt="OI buildup 4-quadrant scatter plot of price change vs OI change",
            )
    with c_right:
        with st.container(border=True):
            st.plotly_chart(
                sector_rotation_chart(recs),
                width="stretch",
                theme="streamlit",
                alt="Sector conviction score and 1-day average performance",
            )

    full_rows = [
        {
            "Symbol": r.meta.symbol,
            "Sector": r.meta.sector,
            "Series / Expiry": format_expiry_compact(r.option_chain.expiry, r.option_chain.dte),
            "20d Trend": [round(float(x), 2) for x in r.ohlcv["Close"].tail(20).tolist()],
            "Signal": [r.signal],
            "Bias": r.bias,
            "Score": r.score.total_score,
            "Spot": r.technicals.spot,
            "1D %": r.technicals.change_pct,
            "Trend": r.technicals.trend_state,
            "Trigger": r.technicals.entry_trigger,
            "CHOP14": r.technicals.chop14,
            "ER20": r.technicals.efficiency_ratio,
            "RSI14": r.technicals.rsi14,
            "ADX14": r.technicals.adx14,
            "RS 20d %": r.technicals.rs_vs_nifty_20d,
            "OI Buildup": [r.derivatives.oi_buildup],
            "OI Chg %": r.derivatives.oi_change_pct,
            "PCR": r.derivatives.pcr_oi,
            "Max Pain": r.derivatives.max_pain,
            "ATM IV %": round(r.derivatives.atm_iv * 100, 1),
            "IV Regime": r.derivatives.iv_regime,
            "News": (
                f"{r.news.sentiment_label} ({r.news.sentiment_score:+.2f})"
                if r.news is not None and r.news.source != "unavailable"
                else "Off"
            ),
            "Event Risk": (
                f"Results {r.news.days_to_earnings}d"
                if r.news is not None and r.news.days_to_earnings is not None and r.news.days_to_earnings <= 14
                else ("Catalyst" if r.news is not None and r.news.event_risk_flags else "—")
            ),
            "SL": r.trade_plan.stop_loss,
            "Target 1": r.trade_plan.target1,
            "Lot Size": r.meta.lot_size,
        }
        for r in recs
    ]
    df_full = pd.DataFrame(full_rows)
    st.dataframe(
        df_full,
        width="stretch",
        hide_index=True,
        alt="Full F&O technical, derivatives, and news screener table",
        column_config={
            "20d Trend": st.column_config.LineChartColumn("20d trend", color="auto"),
            "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f", color="auto"),
            "Quant Alpha": st.column_config.ProgressColumn("Quant Alpha", min_value=0, max_value=100, format="%.1f", color="auto"),
            "Hurst": st.column_config.NumberColumn("Hurst", format="%.2f"),
            "VRP %": st.column_config.NumberColumn("VRP %", format="%+.1f%%"),
            "Signal": st.column_config.MultiselectColumn(
                "Signal",
                options=["STRONG BUY", "BUY", "WATCHLIST", "SELL / SHORT", "STRONG SHORT"],
                color=["green", "green", "gray", "red", "red"],
            ),
            "OI Buildup": st.column_config.MultiselectColumn(
                "OI buildup",
                options=["Long Buildup", "Short Covering", "Short Buildup", "Long Unwinding", "Neutral"],
                color=["green", "blue", "red", "orange", "gray"],
            ),
            "Spot": st.column_config.NumberColumn("Spot", format="₹%.1f"),
            "1D %": st.column_config.NumberColumn("1D %", format="%.2f%%"),
            "RS 20d %": st.column_config.NumberColumn("RS 20d %", format="%.1f%%"),
            "OI Chg %": st.column_config.NumberColumn("OI chg %", format="%.1f%%"),
            "ATM IV %": st.column_config.NumberColumn("ATM IV %", format="%.1f%%"),
            "SL": st.column_config.NumberColumn("SL", format="₹%.1f"),
            "Target 1": st.column_config.NumberColumn("Target 1", format="₹%.1f"),
        },
    )
    csv_df = df_full.drop(columns=["20d Trend"]).copy()
    csv_df["Signal"] = csv_df["Signal"].apply(lambda v: v[0] if isinstance(v, list) and v else v)
    csv_df["OI Buildup"] = csv_df["OI Buildup"].apply(lambda v: v[0] if isinstance(v, list) and v else v)
    st.download_button(
        "Download screener CSV",
        icon=":material/download:",
        data=csv_df.to_csv(index=False).encode("utf-8"),
        file_name="india_fno_screener.csv",
        mime="text/csv",
    )


def _render_trade_log_tab(log: TradeLog) -> None:
    st.subheader("Saved Paper Trades & Watchlist")
    entries = log.load_trades()
    if not entries:
        st.info("No saved ideas yet. Use 'Save Idea' in Top Picks, Deep Dive, or Option Strategy Lab.")
        return

    for entry in entries:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([3, 2, 1.5, 1])
            with c1:
                st.markdown(f"**{entry.symbol}** — `{entry.trade_type}` ({entry.bias})  \n{entry.summary}")
                st.caption(f"Saved {entry.created_at} • {entry.notes}")
            with c2:
                sl_txt = f"₹{entry.stop_loss:,.1f}" if entry.stop_loss else "—"
                tgt_txt = f"₹{entry.target:,.1f}" if entry.target else "—"
                st.markdown(f"Ref: {entry.entry_ref}  \nSL: {sl_txt} | Target: {tgt_txt}")
            with c3:
                statuses = ["Watching", "Paper Open", "Closed"]
                cur_idx = statuses.index(entry.status) if entry.status in statuses else 0
                new_status = st.selectbox(
                    "Status",
                    statuses,
                    index=cur_idx,
                    key=f"status_{entry.trade_id}",
                    label_visibility="collapsed",
                )
                if new_status != entry.status:
                    log.update_status(entry.trade_id, new_status)  # type: ignore[arg-type]
                    st.rerun()
            with c4:
                if st.button("Remove", key=f"del_{entry.trade_id}", width="stretch"):
                    log.delete_trade(entry.trade_id)
                    st.rerun()


def _render_kite_portfolio_tab(
    kite_session: KiteSession | None,
    account_snap: KiteAccountSnapshot | None,
    log: TradeLog,
) -> None:
    st.subheader("Zerodha Kite Portfolio & Order Staging Desk")
    if kite_session is None:
        st.info(
            "Connect your Zerodha Kite Connect session via **Zerodha Kite Connection** in the sidebar "
            "to view live margins, open positions, holdings, and stage NFO orders."
        )
        return

    if account_snap is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Available margin", format_inr(account_snap.available_margin), border=True, height="stretch")
        m2.metric("Available cash", format_inr(account_snap.available_cash), border=True, height="stretch")
        m3.metric("Used margin", format_inr(account_snap.used_margin), border=True, height="stretch")
        m4.metric("Total M2M P&L", format_inr(account_snap.total_m2m_pnl), border=True, height="stretch")

        c_pos, c_hold = st.columns(2)
        with c_pos:
            st.markdown("#### Open net positions")
            if account_snap.open_positions:
                st.dataframe(
                    pd.DataFrame([asdict(p) for p in account_snap.open_positions]),
                    width="stretch",
                    hide_index=True,
                    alt="Open net Zerodha Kite positions",
                )
            else:
                st.caption("No open net positions.")
        with c_hold:
            st.markdown("#### Equity holdings")
            if account_snap.holdings:
                st.dataframe(
                    pd.DataFrame([asdict(h) for h in account_snap.holdings]),
                    width="stretch",
                    hide_index=True,
                    alt="Zerodha Kite equity holdings",
                )
            else:
                st.caption("No equity holdings.")

    st.markdown("#### Staged NFO orders (BUY hedge legs ordered first)")
    staged: list[StagedOrder] = list(st.session_state.get("staged_kite_orders") or [])
    if not staged:
        st.caption(
            "No orders in basket yet. Use **Add to basket** (or **Open in Kite ↗** directly) "
            "in Top Picks, Stock Deep Dive, or Option Strategy Lab."
        )
        return

    st.dataframe(
        pd.DataFrame([asdict(o) for o in staged]),
        width="stretch",
        hide_index=True,
        alt="Staged NFO orders queued for Zerodha Kite",
    )

    _render_open_in_kite_button(
        api_key=_resolve_kite_api_key(kite_session),
        orders=staged,
        label=f"Open staged basket ({len(staged)} order(s)) in Kite ↗",
        alt="Open staged NFO basket in Zerodha Kite for approval",
        fallback_key="open_staged_basket",
    )

    stager: KiteOrderStager | None = None
    try:
        client = _get_kite_auth().build_client(kite_session)
        directory = _cached_kite_directory(kite_session.api_key, kite_session.access_token)
        stager = KiteOrderStager(client, directory)
        est_margin = stager.estimate_basket_margin(staged)
        if est_margin is not None:
            st.info(f"**Kite Basket Margin Estimate:** {format_inr(est_margin)}", icon=":material/account_balance_wallet:")
    except Exception as exc:
        st.error(f"Unable to connect to Zerodha Kite for margin/execution: {exc}")

    col_clear, col_exec = st.columns([1, 3])
    with col_clear:
        if st.button("Clear staged basket", icon=":material/delete_sweep:", width="stretch"):
            st.session_state["staged_kite_orders"] = []
            st.rerun()

    if stager is None:
        return

    with col_exec:
        exec_mode = st.segmented_control(
            "Execution mode",
            ["Dry Run (Simulate Only)", "Live Order Placement (Zerodha Kite)"],
            default="Dry Run (Simulate Only)",
        )
        dry_run = (exec_mode or "Dry Run (Simulate Only)") == "Dry Run (Simulate Only)"
        live_armed = False
        confirmed = False
        if not dry_run:
            st.warning("Live mode sends real NFO orders to Zerodha Kite using your margin.")
            live_armed = st.checkbox("Arm Live Order Execution", value=False)
            confirmed = st.checkbox(
                f"I confirm placing {len(staged)} NFO order(s) on Zerodha Kite",
                value=False,
            )

        btn_label = "Simulate Staged Orders (Dry Run)" if dry_run else "Place Confirmed Orders on Kite"
        if st.button(btn_label, type="primary", width="stretch"):
            try:
                receipts = stager.execute_staged_orders(
                    staged,
                    dry_run=dry_run,
                    confirmed=confirmed,
                    live_armed=live_armed,
                )
                st.dataframe(pd.DataFrame([asdict(r) for r in receipts]), width="stretch", hide_index=True)
                if not dry_run:
                    for r in receipts:
                        log.save_trade(
                            TradeEntry.create(
                                symbol=r.tradingsymbol,
                                trade_type="Option Strategy" if ("CE" in r.tradingsymbol or "PE" in r.tradingsymbol) else "Stock/Futures",
                                bias="Bullish" if r.transaction_type == "BUY" else "Bearish",
                                summary=f"Kite {r.transaction_type} {r.quantity} @ ₹{r.price:,.2f}",
                                entry_ref=f"Order ID: {r.order_id}",
                                status="Paper Open",
                                notes="Executed via Zerodha Kite",
                            )
                        )
                    st.session_state["staged_kite_orders"] = []
                    _cached_kite_account.clear()
                    st.success("Orders placed on Zerodha Kite and recorded in Paper Trade Log.")
                else:
                    st.success("Dry Run complete — no live orders were sent to Zerodha Kite.")
            except OrderSafetyError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Kite order execution failed: {exc}")


def main() -> None:
    st.title("India F&O Swing & Positional Advisor", icon=":material/candlestick_chart:")
    render_disclaimer()

    kite_session, account_snap = _render_kite_sidebar()
    mode, preset, custom_raw, bias_filter, min_score, risk_profile, capital_inr, risk_pct, include_news = _render_sidebar(
        kite_session, account_snap
    )

    try:
        metas, snapshot = _cached_market_snapshot(
            mode,
            preset,
            custom_raw,
            include_news,
            kite_session.api_key if kite_session else "",
            kite_session.access_token if kite_session else "",
        )
        result = evaluate_snapshot(
            snapshot,
            metas,
            ScanConfig(
                capital_inr=capital_inr,
                risk_pct=risk_pct,
                risk_profile=risk_profile,
                include_news=include_news,
            ),
        )
    except Exception as exc:
        st.error(f"Failed to fetch live market data ({exc}). Switch Data Feed to 'Demo Snapshot' in the sidebar to explore offline.")
        return

    all_recs = result.recommendations
    sectors = sorted({r.meta.sector for r in all_recs})
    selected_sectors = st.sidebar.multiselect("Filter Sectors", sectors, default=sectors)

    filtered = [
        r
        for r in all_recs
        if r.score.total_score >= min_score
        and r.meta.sector in selected_sectors
        and (
            bias_filter == "All (incl. Watchlist)"
            or (bias_filter == "Bullish Only" and r.signal in ("BUY", "STRONG BUY"))
            or (bias_filter == "Bullish & Bearish" and r.signal != "WATCHLIST")
        )
    ]

    _render_regime_strip(result)
    if result.skipped_symbols:
        st.caption(f"Skipped symbols (insufficient history): {', '.join(result.skipped_symbols)}")

    _render_staged_basket_banner()

    log = _get_trade_log()
    tab_picks, tab_deep, tab_lab, tab_exit, tab_bt, tab_quant, tab_screener, tab_log, tab_kite = st.tabs(
        [
            ":material/trending_up: Top picks",
            ":material/analytics: Stock deep dive",
            ":material/tune: Option strategy lab",
            ":material/published_with_changes: Exit / Hold advisor",
            ":material/science: Strategy backtest",
            ":material/functions: Quant lab",
            ":material/table_chart: Full F&O screener",
            ":material/bookmark: Paper trade log",
            ":material/account_balance: Kite portfolio & orders",
        ],
        key="main_tabs",
        on_change="rerun",
    )
    if tab_picks.open:
        with tab_picks:
            _render_top_picks_tab(filtered, all_recs, log, kite_session, capital_inr=capital_inr)
    if tab_deep.open:
        with tab_deep:
            _render_deep_dive_tab(all_recs, log, kite_session)
    if tab_lab.open:
        with tab_lab:
            _render_strategy_lab_tab(all_recs, log, kite_session, capital_inr=capital_inr)
    if tab_exit.open:
        with tab_exit:
            _render_exit_hold_tab(
                result,
                log,
                kite_session,
                account_snap,
                mode=mode,
                capital_inr=capital_inr,
                risk_pct=risk_pct,
                risk_profile=risk_profile,
            )
    if tab_bt.open:
        with tab_bt:
            _render_backtest_tab(all_recs, capital_inr=capital_inr, risk_pct=risk_pct)
    if tab_quant.open:
        with tab_quant:
            _render_quant_lab_tab(all_recs, filtered, capital_inr=capital_inr)
    if tab_screener.open:
        with tab_screener:
            _render_screener_tab(all_recs)
    if tab_log.open:
        with tab_log:
            _render_trade_log_tab(log)
    if tab_kite.open:
        with tab_kite:
            _render_kite_portfolio_tab(kite_session, account_snap, log)


if __name__ == "__main__":
    main()
