"""India F&O Swing & Positional Stock and Option Strategy Recommendation Dashboard."""

from __future__ import annotations

import os
from dataclasses import asdict, replace

import pandas as pd
import streamlit as st

from fno_advisor.analytics.strategies import evaluate_custom_strategy, leg_from_contract
from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.live_provider import LiveFreeProvider
from fno_advisor.data.universe import UNIVERSE_PRESETS, get_preset_metas, resolve_custom_symbols
from fno_advisor.kite.auth import KiteAuthManager, KiteSession, build_login_url
from fno_advisor.kite.instruments import InstrumentDirectory
from fno_advisor.kite.orders import KiteOrderStager, OrderSafetyError, StagedOrder
from fno_advisor.kite.portfolio import KiteAccountSnapshot, KitePortfolioService
from fno_advisor.kite.provider import KiteMarketDataProvider
from fno_advisor.models import OptionLeg, OptionStrategy, StockRecommendation
from fno_advisor.scanner import ScanConfig, ScanResult, scan_universe
from fno_advisor.storage.trade_log import TradeEntry, TradeLog
from fno_advisor.ui.charts import (
    candlestick_chart,
    oi_buildup_scatter,
    oi_profile_chart,
    payoff_chart,
    score_breakdown_chart,
)
from fno_advisor.ui.components import (
    event_risk_badge,
    format_inr,
    format_lakhs,
    news_badge,
    oi_badge,
    render_disclaimer,
    signal_badge,
    source_badge,
)

st.set_page_config(
    page_title="India F&O Swing Advisor",
    page_icon="📈",
    layout="wide",
)


@st.cache_resource(ttl=3600, show_spinner="Loading Zerodha Kite NSE & NFO instruments...")
def _cached_kite_directory(api_key: str, access_token: str) -> InstrumentDirectory:
    client = KiteAuthManager().build_client(
        KiteSession(api_key=api_key, access_token=access_token)
    )
    return InstrumentDirectory.from_kite(client)


@st.cache_data(ttl=600, show_spinner="Scanning NSE F&O stocks and option chains...")
def _cached_scan(
    mode: str,
    preset: str,
    custom_raw: str,
    capital_inr: float,
    risk_pct: float,
    risk_profile: str,
    include_news: bool,
    kite_api_key: str = "",
    kite_access_token: str = "",
) -> ScanResult:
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

    cfg = ScanConfig(
        capital_inr=capital_inr,
        risk_pct=risk_pct,
        risk_profile=risk_profile,
        include_news=include_news,
    )
    return scan_universe(provider, metas, cfg)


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
                client = auth.build_client(session)
                account_snap = KitePortfolioService(client).fetch_account_snapshot()
                st.caption(f"Available Margin: {format_inr(account_snap.available_margin)}")
            except Exception as exc:
                st.warning(f"Kite session check failed: {exc}")
            if st.button("Disconnect Kite", width="stretch"):
                auth.clear_session()
                _cached_scan.clear()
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
                        _cached_scan.clear()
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


def _primary_strategy(rec: StockRecommendation) -> OptionStrategy | None:
    if not rec.strategies:
        return None
    for s in rec.strategies:
        if s.is_primary:
            return s
    return rec.strategies[0]


def _save_stock_idea(log: TradeLog, rec: StockRecommendation) -> None:
    tp = rec.trade_plan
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
            notes=f"Score {rec.score.total_score:.1f} | {rec.derivatives.oi_buildup}",
        )
    )


def _save_option_idea(log: TradeLog, symbol: str, strat: OptionStrategy) -> None:
    legs_desc = " / ".join(
        f"{l.action} {l.strike:g}{l.option_type}@{l.premium:g}" for l in strat.legs
    )
    be_str = ", ".join(f"₹{b:,.0f}" for b in strat.breakevens) or "N/A"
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
            notes=f"PoP {strat.pop_pct:.1f}% | Net {format_inr(strat.net_cashflow_inr)}",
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
        _cached_scan.clear()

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
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "NIFTY 50",
        f"₹{reg.nifty_spot:,.1f}" if reg.nifty_spot else "N/A",
        f"{reg.nifty_change_pct:+.2f}% ({reg.nifty_trend})",
    )
    c2.metric("India VIX", f"{reg.india_vix:.2f}", reg.vix_regime)
    c3.metric("Universe Breadth", f"{reg.advance_count} Adv / {reg.decline_count} Dec")
    c4.metric("Data Source", reg.source_summary)


def _stage_for_kite(
    kite_session: KiteSession | None,
    rec: StockRecommendation,
    strategy: OptionStrategy | None,
) -> None:
    if kite_session is None:
        st.toast("Connect Zerodha Kite in the sidebar first to resolve NFO contracts and stage orders.")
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
        st.toast(f"Staged {len(orders)} NFO order(s) for {rec.meta.symbol} — review in Kite Portfolio & Orders tab.")
    except Exception as exc:
        st.error(f"Could not stage Kite order(s) for {rec.meta.symbol}: {exc}")


def _render_top_picks_tab(
    filtered: list[StockRecommendation], log: TradeLog, kite_session: KiteSession | None
) -> None:
    if not filtered:
        st.info("No stocks match the current filters. Lower the Minimum Conviction Score or switch Direction Filter.")
        return

    st.subheader("Top Conviction Spotlight")
    top3 = filtered[:3]
    cols = st.columns(len(top3))
    for col, rec in zip(cols, top3):
        tp = rec.trade_plan
        strat = _primary_strategy(rec)
        with col:
            with st.container(border=True):
                st.markdown(
                    f"### {rec.meta.symbol} &nbsp; {signal_badge(rec.signal)}",
                    unsafe_allow_html=True,
                )
                st.caption(f"{rec.meta.name} • {rec.meta.sector}")
                st.markdown(
                    f"**Spot:** ₹{rec.technicals.spot:,.1f} ({rec.technicals.change_pct:+.2f}%) &nbsp;|&nbsp; "
                    f"**Score:** `{rec.score.total_score:.1f}/100`"
                )
                badges = [oi_badge(rec.derivatives.oi_buildup), source_badge(rec.derivatives.source)]
                if rec.news is not None and rec.news.source != "unavailable":
                    badges.append(news_badge(rec.news.sentiment_label, rec.news.sentiment_score))
                    er = event_risk_badge(rec.news.days_to_earnings, rec.news.event_risk_flags)
                    if er:
                        badges.append(er)
                st.markdown(" ".join(badges), unsafe_allow_html=True)
                st.markdown(
                    f"**Stock/Fut Plan ({tp.direction}):** Entry ₹{tp.entry_low:,.1f}–₹{tp.entry_high:,.1f}  \n"
                    f"SL ₹{tp.stop_loss:,.1f} | T1 ₹{tp.target1:,.1f} | R:R `1:{tp.risk_reward:.2f}`"
                )
                if strat:
                    st.markdown(
                        f"**Option Play:** {strat.name} | PoP `{strat.pop_pct:.0f}%` | "
                        f"Max Loss {format_inr(strat.max_loss_inr)}"
                    )
                b1, b2 = st.columns(2)
                with b1:
                    if st.button("Save Idea", key=f"save_top_{rec.meta.symbol}", width="stretch"):
                        _save_stock_idea(log, rec)
                        st.toast(f"Saved {rec.meta.symbol} idea to Paper Trade Log")
                with b2:
                    if st.button("Stage on Kite", key=f"stage_top_{rec.meta.symbol}", width="stretch"):
                        _stage_for_kite(kite_session, rec=rec, strategy=strat)

    st.subheader("Ranked Actionable F&O Ideas")
    rows = []
    for r in filtered:
        tp = r.trade_plan
        ps = _primary_strategy(r)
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
        rows.append(
            {
                "Symbol": r.meta.symbol,
                "Sector": r.meta.sector,
                "Signal": r.signal,
                "Score": r.score.total_score,
                "Spot (₹)": r.technicals.spot,
                "1D %": r.technicals.change_pct,
                "OI Buildup": r.derivatives.oi_buildup,
                "News": news_col,
                "Event Risk": event_col,
                "PCR": r.derivatives.pcr_oi,
                "IV Regime": r.derivatives.iv_regime,
                "Entry Zone": f"₹{tp.entry_low:,.1f}–₹{tp.entry_high:,.1f}",
                "SL (₹)": tp.stop_loss,
                "Target 1 (₹)": tp.target1,
                "Primary Option Strategy": ps.name if ps else "—",
                "PoP %": ps.pop_pct if ps else None,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_deep_dive_tab(
    recs: list[StockRecommendation], log: TradeLog, kite_session: KiteSession | None
) -> None:
    if not recs:
        st.info("No recommendations available.")
        return
    symbols = [r.meta.symbol for r in recs]
    chosen = st.selectbox("Select F&O Underlying", symbols, key="deep_dive_symbol")
    rec = next(r for r in recs if r.meta.symbol == chosen)

    st.markdown(
        f"## {rec.meta.symbol} — {rec.meta.name} &nbsp; {signal_badge(rec.signal)} "
        f"{oi_badge(rec.derivatives.oi_buildup)} {source_badge(rec.derivatives.source)}",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Spot", f"₹{rec.technicals.spot:,.1f}", f"{rec.technicals.change_pct:+.2f}%")
    k2.metric("Score", f"{rec.score.total_score:.1f}/100", rec.technicals.trend_state)
    k3.metric("PCR (OI)", f"{rec.derivatives.pcr_oi:.2f}", f"Max Pain ₹{rec.derivatives.max_pain:,.0f}")
    k4.metric("ATM IV / HV20", f"{rec.derivatives.atm_iv*100:.1f}%", f"{rec.derivatives.iv_regime} ({rec.derivatives.iv_hv_ratio:.2f}x)")
    k5.metric("RSI(14) / ADX", f"{rec.technicals.rsi14:.1f}", f"ADX {rec.technicals.adx14:.1f}")
    k6.metric("RS vs NIFTY (20d)", f"{rec.technicals.rs_vs_nifty_20d:+.1f}%", f"Vol {rec.technicals.volume_ratio:.2f}x")

    left, right = st.columns([2, 1])
    with left:
        st.plotly_chart(candlestick_chart(rec), width="stretch")
    with right:
        tp = rec.trade_plan
        with st.container(border=True):
            st.subheader("Swing Trade Plan & Sizing")
            st.markdown(
                f"- **Direction:** `{tp.direction}`\n"
                f"- **Entry Zone:** ₹{tp.entry_low:,.1f} – ₹{tp.entry_high:,.1f}\n"
                f"- **Stop Loss:** ₹{tp.stop_loss:,.1f}\n"
                f"- **Target 1:** ₹{tp.target1:,.1f} (`1:{tp.risk_reward:.2f}`)\n"
                f"- **Target 2:** ₹{tp.target2:,.1f}\n"
                f"- **Lot Size:** `{tp.lot_size}` | **Suggested Lots:** `{tp.suggested_lots}`\n"
                f"- **Notional / Lot:** {format_lakhs(tp.notional_value)}\n"
                f"- **Est. Futures Margin / Lot:** {format_lakhs(tp.est_futures_margin)}\n"
                f"- **Risk Budget:** {format_inr(tp.max_risk_inr)}"
            )
            b_save, b_stage = st.columns(2)
            with b_save:
                if st.button("Save Stock Plan", key=f"save_dd_{rec.meta.symbol}", width="stretch"):
                    _save_stock_idea(log, rec)
                    st.toast(f"Saved {rec.meta.symbol} trade plan!")
            with b_stage:
                if st.button("Stage Futures on Kite", key=f"stage_dd_{rec.meta.symbol}", width="stretch"):
                    _stage_for_kite(kite_session, rec=rec, strategy=None)

        st.plotly_chart(score_breakdown_chart(rec.score), width="stretch")

        st.markdown("**Why it scored here:**")
        for reason in rec.reasons:
            st.markdown(f"- {reason}")
        if rec.warnings:
            st.markdown("**Risk Notes:**")
            for w in rec.warnings:
                st.warning(w)

    show_chg = st.checkbox("Show Daily Change in OI instead of Total OI", value=False)
    st.plotly_chart(oi_profile_chart(rec, show_change=show_chg), width="stretch")

    st.subheader("News & Event Catalysts")
    if rec.news is None:
        st.info("News & Earnings Alerts are disabled in the sidebar.")
    elif rec.news.source == "unavailable":
        st.info("External news feed is currently unavailable for this symbol.")
    else:
        n_badges = news_badge(rec.news.sentiment_label, rec.news.sentiment_score)
        er = event_risk_badge(rec.news.days_to_earnings, rec.news.event_risk_flags)
        if er:
            n_badges += " " + er
        if rec.news.upcoming_earnings_date is not None:
            n_badges += f" &nbsp; **Next Results:** `{rec.news.upcoming_earnings_date.strftime('%d %b %Y')}` ({rec.news.days_to_earnings}d)"
        st.markdown(n_badges, unsafe_allow_html=True)

        if not rec.news.items:
            st.caption("No recent headlines found.")
        else:
            for item in rec.news.items[:6]:
                cat_tag = " `[Catalyst]`" if item.is_event_catalyst else ""
                ts = item.published_at.strftime("%d %b %H:%M")
                badge = news_badge(item.sentiment_label)
                title_md = f"[{item.title}]({item.url})" if item.url else item.title
                st.markdown(
                    f"{badge} &nbsp; **{title_md}**{cat_tag} — *{item.publisher} ({ts})*",
                    unsafe_allow_html=True,
                )


def _render_strategy_lab_tab(
    recs: list[StockRecommendation], log: TradeLog, kite_session: KiteSession | None
) -> None:
    if not recs:
        st.info("No recommendations available.")
        return
    symbols = [r.meta.symbol for r in recs]
    chosen = st.selectbox("Select Stock for Option Strategy", symbols, key="lab_symbol")
    rec = next(r for r in recs if r.meta.symbol == chosen)
    chain = rec.option_chain

    if not rec.strategies:
        st.warning("No option contracts available to construct strategies.")
        return

    strat_names = [
        f"{'★ ' if s.is_primary else ''}{s.name} ({s.bias})" for s in rec.strategies
    ]
    strat_idx = st.selectbox(
        "Recommended Positional Strategies",
        range(len(rec.strategies)),
        format_func=lambda i: strat_names[i],
    )
    base_strat = rec.strategies[strat_idx]
    st.info(f"**Rationale:** {base_strat.rationale}")

    # Interactive strike / lot customizer using evaluate_custom_strategy
    st.markdown("#### Interactive Strategy Customizer")
    available_ce = sorted({c.strike for c in chain.contracts if c.option_type == "CE"})
    available_pe = sorted({c.strike for c in chain.contracts if c.option_type == "PE"})
    contract_lookup = {(c.strike, c.option_type): c for c in chain.contracts}

    lot_override = st.number_input(
        "Lots",
        min_value=1,
        max_value=25,
        value=base_strat.legs[0].lots,
        step=1,
        key=f"lots_{rec.meta.symbol}_{strat_idx}",
    )

    custom_legs: list[OptionLeg] = []
    leg_cols = st.columns(len(base_strat.legs))
    for i, (col, leg) in enumerate(zip(leg_cols, base_strat.legs)):
        strikes = available_ce if leg.option_type == "CE" else available_pe
        cur_idx = strikes.index(leg.strike) if leg.strike in strikes else 0
        with col:
            sel_strike = st.selectbox(
                f"Leg {i+1}: {leg.action} {leg.option_type}",
                strikes,
                index=cur_idx,
                key=f"leg_k_{rec.meta.symbol}_{strat_idx}_{i}",
            )
        matched = contract_lookup.get((sel_strike, leg.option_type))
        if matched is not None:
            custom_legs.append(
                leg_from_contract(matched, leg.action, int(lot_override), chain.lot_size)
            )
        else:
            custom_legs.append(replace(leg, lots=int(lot_override)))

    eval_strat = evaluate_custom_strategy(
        name=base_strat.name,
        bias=base_strat.bias,
        legs=custom_legs,
        spot=chain.spot,
        dte=chain.dte,
        rationale=base_strat.rationale,
        is_primary=base_strat.is_primary,
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Net Cashflow", format_inr(eval_strat.net_cashflow_inr), "Credit" if eval_strat.net_cashflow_inr > 0 else "Debit")
    m2.metric("Max Profit", format_inr(eval_strat.max_profit_inr))
    m3.metric("Max Loss", format_inr(eval_strat.max_loss_inr))
    m4.metric("PoP (Lognormal)", f"{eval_strat.pop_pct:.1f}%")
    m5.metric("Est. Margin", format_lakhs(eval_strat.est_margin_inr))
    m6.metric("Net Theta / Day", format_inr(eval_strat.net_theta_inr))

    c_chart, c_legs = st.columns([3, 2])
    with c_chart:
        st.plotly_chart(payoff_chart(eval_strat, chain.spot, chain.dte), width="stretch")
    with c_legs:
        st.markdown(f"**Expiry:** {chain.expiry.strftime('%d %b %Y')} ({chain.dte} DTE) | **Lot Size:** {chain.lot_size}")
        be_text = ", ".join(f"₹{b:,.1f}" for b in eval_strat.breakevens) or "None"
        st.markdown(f"**Breakeven(s):** {be_text} | **Net Delta:** `{eval_strat.net_delta:+.2f}` | **Net Vega:** {format_inr(eval_strat.net_vega_inr)}")
        leg_rows = [
            {
                "Action": l.action,
                "Type": l.option_type,
                "Strike": l.strike,
                "Premium (₹)": l.premium,
                "Lots": l.lots,
                "IV %": round(l.iv * 100, 1),
                "Delta": l.delta,
            }
            for l in eval_strat.legs
        ]
        st.dataframe(pd.DataFrame(leg_rows), width="stretch", hide_index=True)
        b_opt1, b_opt2 = st.columns(2)
        with b_opt1:
            if st.button("Save Strategy to Paper Log", key=f"save_opt_{rec.meta.symbol}", width="stretch"):
                _save_option_idea(log, rec.meta.symbol, eval_strat)
                st.toast(f"Saved {rec.meta.symbol} {eval_strat.name} to Paper Trade Log")
        with b_opt2:
            if st.button("Stage Strategy on Kite", key=f"stage_opt_{rec.meta.symbol}", width="stretch"):
                _stage_for_kite(kite_session, rec=rec, strategy=eval_strat)


def _render_screener_tab(recs: list[StockRecommendation]) -> None:
    if not recs:
        st.info("No stocks available to screen.")
        return
    st.plotly_chart(oi_buildup_scatter(recs), width="stretch")

    full_rows = [
        {
            "Symbol": r.meta.symbol,
            "Sector": r.meta.sector,
            "Signal": r.signal,
            "Bias": r.bias,
            "Score": r.score.total_score,
            "Spot": r.technicals.spot,
            "1D %": r.technicals.change_pct,
            "Trend": r.technicals.trend_state,
            "RSI14": r.technicals.rsi14,
            "ADX14": r.technicals.adx14,
            "RS 20d %": r.technicals.rs_vs_nifty_20d,
            "OI Buildup": r.derivatives.oi_buildup,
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
    st.dataframe(df_full, width="stretch", hide_index=True)
    st.download_button(
        "Download Screener CSV",
        data=df_full.to_csv(index=False).encode("utf-8"),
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
        m1.metric("Available Margin", format_inr(account_snap.available_margin))
        m2.metric("Available Cash", format_inr(account_snap.available_cash))
        m3.metric("Used Margin", format_inr(account_snap.used_margin))
        m4.metric("Total M2M P&L", format_inr(account_snap.total_m2m_pnl))

        c_pos, c_hold = st.columns(2)
        with c_pos:
            st.markdown("#### Open Net Positions")
            if account_snap.open_positions:
                st.dataframe(
                    pd.DataFrame([asdict(p) for p in account_snap.open_positions]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No open net positions.")
        with c_hold:
            st.markdown("#### Equity Holdings")
            if account_snap.holdings:
                st.dataframe(
                    pd.DataFrame([asdict(h) for h in account_snap.holdings]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No equity holdings.")

    st.divider()
    st.markdown("#### Staged NFO Orders (BUY Hedge Legs Ordered First)")
    staged: list[StagedOrder] = list(st.session_state.get("staged_kite_orders") or [])
    if not staged:
        st.caption(
            "No orders staged yet. Use **Stage on Kite** in Top Picks, Stock Deep Dive, or Option Strategy Lab."
        )
        return

    st.dataframe(pd.DataFrame([asdict(o) for o in staged]), width="stretch", hide_index=True)

    client = _get_kite_auth().build_client(kite_session)
    directory = _cached_kite_directory(kite_session.api_key, kite_session.access_token)
    stager = KiteOrderStager(client, directory)

    est_margin = stager.estimate_basket_margin(staged)
    if est_margin is not None:
        st.info(f"**Kite Basket Margin Estimate:** {format_inr(est_margin)}")

    col_clear, col_exec = st.columns([1, 3])
    with col_clear:
        if st.button("Clear Staged Basket", width="stretch"):
            st.session_state["staged_kite_orders"] = []
            st.rerun()

    with col_exec:
        exec_mode = st.radio(
            "Execution Mode",
            ["Dry Run (Simulate Only)", "Live Order Placement (Zerodha Kite)"],
            horizontal=True,
            index=0,
        )
        dry_run = exec_mode == "Dry Run (Simulate Only)"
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
                    st.success("Orders placed on Zerodha Kite and recorded in Paper Trade Log.")
                else:
                    st.success("Dry Run complete — no live orders were sent to Zerodha Kite.")
            except OrderSafetyError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Kite order execution failed: {exc}")


def main() -> None:
    st.title("India F&O Swing & Positional Advisor")
    render_disclaimer()

    kite_session, account_snap = _render_kite_sidebar()
    mode, preset, custom_raw, bias_filter, min_score, risk_profile, capital_inr, risk_pct, include_news = _render_sidebar(
        kite_session, account_snap
    )

    try:
        result = _cached_scan(
            mode,
            preset,
            custom_raw,
            capital_inr,
            risk_pct,
            risk_profile,
            include_news,
            kite_session.api_key if kite_session else "",
            kite_session.access_token if kite_session else "",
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

    log = _get_trade_log()
    tab_picks, tab_deep, tab_lab, tab_screener, tab_log, tab_kite = st.tabs(
        [
            "Top Picks",
            "Stock Deep Dive",
            "Option Strategy Lab",
            "Full F&O Screener",
            "Paper Trade Log",
            "Kite Portfolio & Orders",
        ]
    )
    with tab_picks:
        _render_top_picks_tab(filtered, log, kite_session)
    with tab_deep:
        _render_deep_dive_tab(all_recs, log, kite_session)
    with tab_lab:
        _render_strategy_lab_tab(all_recs, log, kite_session)
    with tab_screener:
        _render_screener_tab(all_recs)
    with tab_log:
        _render_trade_log_tab(log)
    with tab_kite:
        _render_kite_portfolio_tab(kite_session, account_snap, log)


if __name__ == "__main__":
    main()
