"""Fine-grained Plotly chart builders for technicals, OI/IV skew, payoff, and breadth."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Literal

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fno_advisor.analytics.backtester import BacktestResult
from fno_advisor.analytics.black_scholes import strategy_payoff_curve
from fno_advisor.analytics.quant import MonteCarloResult, PairStatArbResult
from fno_advisor.analytics.technicals import add_indicator_columns
from fno_advisor.models import OptionStrategy, ScoreBreakdown, StockRecommendation

OIDisplayMode = Literal["total_oi", "change_oi", "iv_smile"]

_GRID_COLOR = "rgba(148, 163, 184, 0.14)"
_AXIS_LINE = "rgba(148, 163, 184, 0.28)"
_BASE_FONT = dict(family="Inter, system-ui, sans-serif", size=12)


def _apply_clean_theme(fig: go.Figure, title: str, height: int) -> None:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15), x=0.01, xanchor="left"),
        height=height,
        margin=dict(l=14, r=14, t=54, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=_BASE_FONT,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(namelength=-1),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=_GRID_COLOR,
        zeroline=False,
        linecolor=_AXIS_LINE,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=_GRID_COLOR,
        zeroline=False,
        linecolor=_AXIS_LINE,
    )


def candlestick_chart(rec: StockRecommendation, lookback_bars: int = 110) -> go.Figure:
    """3-row chart: Price + EMA20/50/200 + Donchian20 + Trade Levels, Volume, and RSI(14)."""
    df = add_indicator_columns(rec.ohlcv).tail(lookback_bars)
    tp = rec.trade_plan
    deriv = rec.derivatives

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.62, 0.17, 0.21],
    )

    # Subtle 20-day Donchian breakout channel band
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["DONCHIAN_HIGH_20"],
            mode="lines",
            line=dict(width=0.7, color="rgba(148, 163, 184, 0.35)", dash="dot"),
            name="20d High/Low",
            hovertemplate="20d High: ₹%{y:,.1f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["DONCHIAN_LOW_20"],
            mode="lines",
            line=dict(width=0.7, color="rgba(148, 163, 184, 0.35)", dash="dot"),
            fill="tonexty",
            fillcolor="rgba(148, 163, 184, 0.06)",
            showlegend=False,
            hovertemplate="20d Low: ₹%{y:,.1f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing_line_color="#10b981",
            increasing_fillcolor="rgba(16, 185, 129, 0.78)",
            decreasing_line_color="#ef4444",
            decreasing_fillcolor="rgba(239, 68, 68, 0.78)",
        ),
        row=1,
        col=1,
    )

    for col_name, color in (("EMA20", "#38bdf8"), ("EMA50", "#f59e0b"), ("EMA200", "#a855f7")):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col_name],
                mode="lines",
                name=col_name,
                line=dict(width=1.5, color=color),
                hovertemplate=f"{col_name}: ₹%{{y:,.1f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Entry zone + separated horizontal annotations (right = trade plan, left = OI walls)
    fig.add_hrect(
        y0=tp.entry_low,
        y1=tp.entry_high,
        fillcolor="rgba(56, 189, 248, 0.13)",
        line_width=0,
        row=1,
        col=1,
    )
    fig.add_hline(
        y=tp.stop_loss,
        line_dash="dash",
        line_width=1.4,
        line_color="#ef4444",
        annotation_text=f"SL ₹{tp.stop_loss:,.1f}",
        annotation_position="top right",
        annotation_font=dict(size=11, color="#fca5a5"),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=tp.target1,
        line_dash="dash",
        line_width=1.4,
        line_color="#10b981",
        annotation_text=f"T1 ₹{tp.target1:,.1f}",
        annotation_position="top right",
        annotation_font=dict(size=11, color="#6ee7b7"),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=tp.target2,
        line_dash="dot",
        line_width=1.2,
        line_color="#34d399",
        annotation_text=f"T2 ₹{tp.target2:,.1f}",
        annotation_position="bottom right",
        annotation_font=dict(size=11, color="#6ee7b7"),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=deriv.call_wall,
        line_dash="dot",
        line_width=1.2,
        line_color="#fb923c",
        annotation_text=f"Call Wall ₹{deriv.call_wall:,.0f}",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#fdba74"),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=deriv.put_wall,
        line_dash="dot",
        line_width=1.2,
        line_color="#22d3ee",
        annotation_text=f"Put Wall ₹{deriv.put_wall:,.0f}",
        annotation_position="bottom left",
        annotation_font=dict(size=11, color="#67e8f9"),
        row=1,
        col=1,
    )

    vol_colors = [
        "rgba(16, 185, 129, 0.72)" if c >= o else "rgba(239, 68, 68, 0.72)"
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Volume",
            marker_color=vol_colors,
            showlegend=False,
            hovertemplate="Vol: %{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # Shaded overbought / oversold bands + RSI line
    fig.add_hrect(y0=70, y1=90, fillcolor="rgba(239, 68, 68, 0.08)", line_width=0, row=3, col=1)
    fig.add_hrect(y0=10, y1=30, fillcolor="rgba(16, 185, 129, 0.08)", line_width=0, row=3, col=1)
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["RSI14"],
            mode="lines",
            name="RSI(14)",
            line=dict(color="#eab308", width=1.8),
            showlegend=False,
            hovertemplate="RSI(14): %{y:.1f}<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dot", line_color="rgba(148,163,184,0.45)", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="rgba(148,163,184,0.45)", row=3, col=1)

    _apply_clean_theme(
        fig,
        f"{rec.meta.symbol} — Daily swing structure & key levels ({len(df)}d)",
        height=640,
    )
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
    )
    fig.update_xaxes(
        rangebreaks=[dict(bounds=["sat", "mon"])],
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikecolor="rgba(148, 163, 184, 0.45)",
    )
    fig.update_yaxes(title_text="Price (₹)", tickprefix="₹", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[10, 90], row=3, col=1)
    return fig


def oi_profile_chart(
    rec: StockRecommendation,
    mode: OIDisplayMode | None = None,
    *,
    show_change: bool = False,
) -> go.Figure:
    """Option chain visualizer: Total OI, Daily Change in OI, or IV Smile & Skew."""
    resolved_mode: OIDisplayMode = mode or ("change_oi" if show_change else "total_oi")
    chain = rec.option_chain
    strikes = sorted({c.strike for c in chain.contracts})

    fig = go.Figure()

    if resolved_mode == "iv_smile":
        ce_iv = {c.strike: c.iv * 100.0 for c in chain.contracts if c.option_type == "CE" and c.iv > 0}
        pe_iv = {c.strike: c.iv * 100.0 for c in chain.contracts if c.option_type == "PE" and c.iv > 0}
        fig.add_trace(
            go.Scatter(
                x=strikes,
                y=[ce_iv.get(k) for k in strikes],
                mode="lines+markers",
                name="Call IV (%)",
                line=dict(color="#f87171", width=2.2),
                marker=dict(size=6),
                hovertemplate="Strike ₹%{x:,.0f}<br>Call IV: %{y:.1f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=strikes,
                y=[pe_iv.get(k) for k in strikes],
                mode="lines+markers",
                name="Put IV (%)",
                line=dict(color="#34d399", width=2.2),
                marker=dict(size=6),
                hovertemplate="Strike ₹%{x:,.0f}<br>Put IV: %{y:.1f}%<extra></extra>",
            )
        )
        hv20_pct = rec.technicals.hv20 * 100.0
        fig.add_hline(
            y=hv20_pct,
            line_dash="dash",
            line_color="#38bdf8",
            annotation_text=f"HV20 {hv20_pct:.1f}%",
            annotation_position="top left",
        )
        fig.add_vline(
            x=chain.spot,
            line_dash="dot",
            line_color="rgba(226,232,240,0.65)",
            annotation_text=f"Spot ₹{chain.spot:,.0f}",
            annotation_position="top right",
        )
        _apply_clean_theme(
            fig,
            f"{rec.meta.symbol} — Implied volatility smile & skew ({chain.expiry.strftime('%d %b %Y')})",
            height=400,
        )
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(title_text="Strike price (₹)", tickprefix="₹")
        fig.update_yaxes(title_text="Implied volatility (%)", ticksuffix="%")
        return fig

    is_change = resolved_mode == "change_oi"
    ce_map = {c.strike: (c.change_in_oi if is_change else c.oi) for c in chain.contracts if c.option_type == "CE"}
    pe_map = {c.strike: (c.change_in_oi if is_change else c.oi) for c in chain.contracts if c.option_type == "PE"}

    fig.add_trace(
        go.Bar(
            x=strikes,
            y=[ce_map.get(k, 0) for k in strikes],
            name="Call (CE)",
            marker_color="rgba(248, 113, 113, 0.85)",
            hovertemplate="Strike ₹%{x:,.0f}<br>Call OI: %{y:,}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=strikes,
            y=[pe_map.get(k, 0) for k in strikes],
            name="Put (PE)",
            marker_color="rgba(52, 211, 153, 0.85)",
            hovertemplate="Strike ₹%{x:,.0f}<br>Put OI: %{y:,}<extra></extra>",
        )
    )

    fig.add_vline(
        x=chain.spot,
        line_dash="dash",
        line_color="#e2e8f0",
        annotation_text=f"Spot ₹{chain.spot:,.0f}",
        annotation_position="top left",
    )
    if rec.derivatives.max_pain > 0:
        fig.add_vline(
            x=rec.derivatives.max_pain,
            line_dash="dot",
            line_color="#fbbf24",
            annotation_text=f"Max Pain ₹{rec.derivatives.max_pain:,.0f}",
            annotation_position="top right",
        )

    label = "Daily change in OI" if is_change else "Total open interest"
    _apply_clean_theme(
        fig,
        f"{rec.meta.symbol} — {label} ({chain.expiry.strftime('%d %b %Y')}) | Call Wall ₹{rec.derivatives.call_wall:,.0f} · Put Wall ₹{rec.derivatives.put_wall:,.0f}",
        height=400,
    )
    fig.update_layout(barmode="group", hovermode="x unified")
    fig.update_xaxes(title_text="Strike price (₹)", tickprefix="₹")
    fig.update_yaxes(title_text="Contracts")
    return fig


def payoff_chart(
    strategy: OptionStrategy,
    spot: float,
    dte: int,
    atm_iv: float = 0.22,
) -> go.Figure:
    """Interactive payoff diagram with Expiry, Mid-Expiry, T+0 curves and ±1σ move band."""
    strikes = [leg.strike for leg in strategy.legs]
    low = min(min(strikes), spot) * 0.88
    high = max(max(strikes), spot) * 1.12
    grid = np.linspace(low, high, 160)

    exp_pnl, curr_pnl = strategy_payoff_curve(strategy, grid, eval_dte=dte)
    mid_dte = max(dte // 2, 1)
    _, mid_pnl = strategy_payoff_curve(strategy, grid, eval_dte=mid_dte)

    sigma_move = max(atm_iv, 0.08) * math.sqrt(max(dte, 1) / 365.0)
    sd_low = spot * math.exp(-sigma_move)
    sd_high = spot * math.exp(sigma_move)
    pct_grid = ((grid - spot) / max(spot, 1.0)) * 100.0

    fig = go.Figure()
    # Shaded ±1σ expected move range
    fig.add_vrect(
        x0=sd_low,
        x1=sd_high,
        fillcolor="rgba(56, 189, 248, 0.07)",
        line_width=0,
        annotation_text="±1σ Expected Range",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#7dd3fc"),
    )

    fig.add_trace(
        go.Scatter(
            x=grid,
            y=np.maximum(exp_pnl, 0.0),
            fill="tozeroy",
            fillcolor="rgba(52, 211, 153, 0.16)",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=np.minimum(exp_pnl, 0.0),
            fill="tozeroy",
            fillcolor="rgba(248, 113, 113, 0.16)",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=exp_pnl,
            customdata=pct_grid,
            mode="lines",
            name="Expiry P&L (₹)",
            line=dict(color="#38bdf8", width=2.8),
            hovertemplate="Spot: ₹%{x:,.1f} (%{customdata:+.1f}%)<br>Expiry P&L: ₹%{y:,.0f}<extra></extra>",
        )
    )
    if dte > 2:
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=mid_pnl,
                mode="lines",
                name=f"Mid-expiry ({mid_dte} DTE)",
                line=dict(color="#a78bfa", width=1.8, dash="dot"),
                hovertemplate="Mid P&L: ₹%{y:,.0f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=curr_pnl,
            mode="lines",
            name=f"T+0 P&L ({dte} DTE)",
            line=dict(color="#fbbf24", width=2.0, dash="dash"),
            hovertemplate="T+0 P&L: ₹%{y:,.0f}<extra></extra>",
        )
    )

    fig.add_hline(y=0, line_color="rgba(148, 163, 184, 0.55)", line_width=1.2)
    fig.add_vline(
        x=spot,
        line_dash="dash",
        line_color="#e2e8f0",
        annotation_text=f"Spot ₹{spot:,.1f}",
        annotation_position="bottom right",
    )
    for be in strategy.breakevens:
        fig.add_vline(
            x=be,
            line_dash="dot",
            line_color="#34d399",
            annotation_text=f"BE ₹{be:,.1f}",
            annotation_position="top right",
        )

    _apply_clean_theme(
        fig,
        f"{strategy.name} — Payoff profile (PoP: {strategy.pop_pct:.1f}%)",
        height=420,
    )
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title_text="Underlying price at expiry (₹)", tickprefix="₹")
    fig.update_yaxes(title_text="Profit / loss (₹)", tickprefix="₹")
    return fig


def oi_buildup_scatter(recs: list[StockRecommendation]) -> go.Figure:
    """4-quadrant Price % Change vs OI % Change scatter plot with shaded regimes."""
    color_map = {
        "Long Buildup": "#34d399",
        "Short Covering": "#38bdf8",
        "Short Buildup": "#f87171",
        "Long Unwinding": "#fbbf24",
        "Neutral": "#94a3b8",
    }
    fig = go.Figure()

    xs = [r.derivatives.oi_change_pct for r in recs] or [0.0]
    ys = [r.technicals.change_pct for r in recs] or [0.0]
    max_x = max(5.0, max(abs(x) for x in xs) * 1.25)
    max_y = max(2.5, max(abs(y) for y in ys) * 1.25)

    # Quadrant backgrounds
    fig.add_shape(type="rect", x0=0, y0=0, x1=max_x, y1=max_y, fillcolor="rgba(52, 211, 153, 0.05)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=-max_x, y0=0, x1=0, y1=max_y, fillcolor="rgba(56, 189, 248, 0.05)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=0, y0=-max_y, x1=max_x, y1=0, fillcolor="rgba(248, 113, 113, 0.05)", line_width=0, layer="below")
    fig.add_shape(type="rect", x0=-max_x, y0=-max_y, x1=0, y1=0, fillcolor="rgba(251, 191, 36, 0.05)", line_width=0, layer="below")

    for label, x_pos, y_pos, col in (
        ("LONG BUILDUP", max_x * 0.92, max_y * 0.90, "rgba(52, 211, 153, 0.65)"),
        ("SHORT COVERING", -max_x * 0.92, max_y * 0.90, "rgba(56, 189, 248, 0.65)"),
        ("SHORT BUILDUP", max_x * 0.92, -max_y * 0.90, "rgba(248, 113, 113, 0.65)"),
        ("LONG UNWINDING", -max_x * 0.92, -max_y * 0.90, "rgba(251, 191, 36, 0.65)"),
    ):
        fig.add_annotation(
            x=x_pos,
            y=y_pos,
            text=label,
            showarrow=False,
            font=dict(size=10, color=col),
        )

    for buildup, color in color_map.items():
        subset = [r for r in recs if r.derivatives.oi_buildup == buildup]
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[r.derivatives.oi_change_pct for r in subset],
                y=[r.technicals.change_pct for r in subset],
                text=[r.meta.symbol for r in subset],
                mode="markers+text",
                textposition="top center",
                textfont=dict(size=10),
                name=buildup,
                marker=dict(
                    size=[max(11, r.score.total_score * 0.34) for r in subset],
                    color=color,
                    opacity=0.88,
                    line=dict(width=1.2, color="rgba(15, 23, 42, 0.75)"),
                ),
                customdata=[
                    [r.score.total_score, r.signal, r.meta.sector, r.derivatives.pcr_oi]
                    for r in subset
                ],
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[2]})<br>"
                    "Signal: %{customdata[1]} · Score: %{customdata[0]:.1f}<br>"
                    "OI Chg: %{x:+.2f}% · Price Chg: %{y:+.2f}% · PCR: %{customdata[3]:.2f}<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=0, line_dash="dot", line_color="rgba(148, 163, 184, 0.5)")
    fig.add_vline(x=0, line_dash="dot", line_color="rgba(148, 163, 184, 0.5)")
    _apply_clean_theme(fig, "F&O OI buildup quadrant map (price % vs OI %)", height=430)
    fig.update_xaxes(title_text="OI change (%)", range=[-max_x, max_x], ticksuffix="%")
    fig.update_yaxes(title_text="Price change (%)", range=[-max_y, max_y], ticksuffix="%")
    return fig


def score_breakdown_chart(score: ScoreBreakdown) -> go.Figure:
    """Normalized 0–100% bullet bar chart across all 6 conviction pillars."""
    pillars = [
        "News & Catalysts",
        "Quant Edge (Hurst/Z/VRP)",
        "Volatility & R:R",
        "Derivatives (OI/PCR)",
        "Momentum & RS",
        "Trend & Structure",
    ]
    earned = [
        score.news_score,
        score.quant_score,
        score.volatility_rr_score,
        score.derivatives_score,
        score.momentum_score,
        score.trend_score,
    ]
    maxima = [10.0, 12.0, 14.0, 24.0, 16.0, 24.0]
    pcts = [round((e / m) * 100.0, 1) if m > 0 else 0.0 for e, m in zip(earned, maxima)]

    bar_colors = [
        "#34d399" if p >= 75 else ("#38bdf8" if p >= 55 else ("#fbbf24" if p >= 35 else "#f87171"))
        for p in pcts
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=pillars,
            x=[100.0] * len(pillars),
            orientation="h",
            name="Max",
            marker_color="rgba(148, 163, 184, 0.14)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Bar(
            y=pillars,
            x=pcts,
            orientation="h",
            name="Fill %",
            marker_color=bar_colors,
            text=[f"{e:.1f}/{m:.0f} ({p:.0f}%)" for e, m, p in zip(earned, maxima, pcts)],
            textposition="inside",
            insidetextanchor="start",
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    _apply_clean_theme(fig, f"Conviction breakdown — {score.total_score:.1f} / 100", height=295)
    fig.update_layout(barmode="overlay", showlegend=False)
    fig.update_xaxes(range=[0, 102], title_text="Pillar strength (%)", ticksuffix="%")
    return fig


def sector_rotation_chart(recs: list[StockRecommendation]) -> go.Figure:
    """Horizontal sector strength chart ranked by average conviction score."""
    grouped: dict[str, list[StockRecommendation]] = defaultdict(list)
    for r in recs:
        grouped[r.meta.sector].append(r)

    rows = []
    for sector, items in grouped.items():
        avg_score = sum(x.score.total_score for x in items) / len(items)
        avg_chg = sum(x.technicals.change_pct for x in items) / len(items)
        bulls = sum(1 for x in items if x.signal in ("BUY", "STRONG BUY"))
        rows.append((sector, round(avg_score, 1), round(avg_chg, 2), len(items), bulls))

    rows.sort(key=lambda x: x[1])
    sectors = [r[0] for r in rows]
    avg_scores = [r[1] for r in rows]
    avg_chgs = [r[2] for r in rows]
    counts = [r[3] for r in rows]
    bull_counts = [r[4] for r in rows]

    colors = ["rgba(52, 211, 153, 0.85)" if c >= 0 else "rgba(248, 113, 113, 0.85)" for c in avg_chgs]

    fig = go.Figure(
        go.Bar(
            y=sectors,
            x=avg_scores,
            orientation="h",
            marker_color=colors,
            text=[f"{s:.1f} ({chg:+.2f}%)" for s, chg in zip(avg_scores, avg_chgs)],
            textposition="outside",
            customdata=list(zip(avg_chgs, counts, bull_counts)),
            hovertemplate=(
                "<b>%{y}</b><br>Avg Score: %{x:.1f}/100<br>"
                "Avg 1D Move: %{customdata[0]:+.2f}%<br>"
                "Bullish Picks: %{customdata[2]}/%{customdata[1]}<extra></extra>"
            ),
        )
    )
    _apply_clean_theme(fig, "Sector conviction & 1D breadth", height=max(260, 44 * len(sectors) + 90))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[0, 115], title_text="Average conviction score")
    return fig


def backtest_equity_chart(
    results: list[BacktestResult], benchmark: pd.Series | None = None
) -> go.Figure:
    """Multi-strategy equity curve chart comparing historical returns vs Buy & Hold."""
    palette = ["#34d399", "#38bdf8", "#a78bfa", "#fbbf24"]
    fig = go.Figure()

    if benchmark is not None and len(benchmark) >= 2:
        fig.add_trace(
            go.Scatter(
                x=benchmark.index,
                y=benchmark.values,
                mode="lines",
                name="Buy & Hold (Benchmark)",
                line=dict(color="rgba(148, 163, 184, 0.7)", width=1.6, dash="dot"),
                hovertemplate="Buy & Hold: ₹%{y:,.0f}<extra></extra>",
            )
        )

    for idx, res in enumerate(results):
        color = palette[idx % len(palette)]
        width = 2.6 if idx == 0 else 1.8
        fig.add_trace(
            go.Scatter(
                x=res.equity_curve.index,
                y=res.equity_curve.values,
                mode="lines",
                name=f"{res.strategy_name} ({res.total_return_pct:+.1f}%)",
                line=dict(color=color, width=width),
                hovertemplate=f"{res.strategy_name}: ₹%{{y:,.0f}}<extra></extra>",
            )
        )

    sym = results[0].symbol if results else ""
    _apply_clean_theme(fig, f"{sym} — Strategy Equity Curve Comparison", height=400)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title_text="Portfolio Equity (₹)", tickprefix="₹")
    return fig


def pair_spread_zscore_chart(pair: PairStatArbResult) -> go.Figure:
    """Rolling pair spread Z-score chart with ±2σ mean-reversion bands."""
    z = pair.spread_z_series
    fig = go.Figure()
    fig.add_hrect(y0=1.8, y1=max(3.5, float(z.max()) + 0.3), fillcolor="rgba(248, 113, 113, 0.08)", line_width=0)
    fig.add_hrect(y0=min(-3.5, float(z.min()) - 0.3), y1=-1.8, fillcolor="rgba(52, 211, 153, 0.08)", line_width=0)
    fig.add_hline(y=0.0, line_color="rgba(148, 163, 184, 0.65)", line_width=1.2)
    fig.add_hline(y=2.0, line_dash="dash", line_color="rgba(248, 113, 113, 0.8)", annotation_text="+2σ Short Spread")
    fig.add_hline(y=-2.0, line_dash="dash", line_color="rgba(52, 211, 153, 0.8)", annotation_text="-2σ Long Spread")
    fig.add_trace(
        go.Scatter(
            x=z.index,
            y=z.values,
            mode="lines",
            name="Spread Z-Score",
            line=dict(color="#38bdf8", width=2.3),
            hovertemplate="Date: %{x}<br>Z-Score: %{y:+.2f}σ<extra></extra>",
        )
    )
    _apply_clean_theme(
        fig,
        f"{pair.symbol_a} vs {pair.symbol_b} — Spread Z-Score (β={pair.hedge_ratio:.2f}, Half-life {pair.half_life_days:.1f}d)",
        height=360,
    )
    fig.update_yaxes(title_text="Z-Score (σ)")
    return fig


def monte_carlo_pnl_chart(mc: MonteCarloResult) -> go.Figure:
    """Histogram of simulated terminal P&L paths highlighting EV, VaR 95%, and CVaR 95%."""
    samples = mc.pnl_samples
    pos = samples[samples >= 0]
    neg = samples[samples < 0]

    fig = go.Figure()
    if len(pos) > 0:
        fig.add_trace(
            go.Histogram(
                x=pos,
                nbinsx=35,
                name="Profitable paths",
                marker_color="rgba(52, 211, 153, 0.78)",
                hovertemplate="P&L: ₹%{x:,.0f}<br>Count: %{y}<extra></extra>",
            )
        )
    if len(neg) > 0:
        fig.add_trace(
            go.Histogram(
                x=neg,
                nbinsx=35,
                name="Loss paths",
                marker_color="rgba(248, 113, 113, 0.78)",
                hovertemplate="P&L: ₹%{x:,.0f}<br>Count: %{y}<extra></extra>",
            )
        )

    fig.add_vline(x=0.0, line_color="rgba(148, 163, 184, 0.65)", line_width=1.2)
    fig.add_vline(
        x=mc.expected_value_inr,
        line_dash="dash",
        line_color="#38bdf8",
        annotation_text=f"EV ₹{mc.expected_value_inr:,.0f}",
        annotation_position="top right",
    )
    if mc.var_95_inr > 0:
        fig.add_vline(
            x=-mc.var_95_inr,
            line_dash="dot",
            line_color="#fbbf24",
            annotation_text=f"VaR95 -₹{mc.var_95_inr:,.0f}",
            annotation_position="top left",
        )
    if mc.cvar_95_inr > mc.var_95_inr:
        fig.add_vline(
            x=-mc.cvar_95_inr,
            line_dash="dot",
            line_color="#f87171",
            annotation_text=f"CVaR95 -₹{mc.cvar_95_inr:,.0f}",
            annotation_position="bottom left",
        )

    _apply_clean_theme(
        fig,
        f"{mc.symbol} {mc.strategy_name} — {mc.paths_count:,} GBM Paths (@ {mc.vol_used_pct:.1f}% vol)",
        height=390,
    )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Terminal P&L (₹)", tickprefix="₹")
    fig.update_yaxes(title_text="Simulated Paths")
    return fig


def correlation_heatmap_chart(corr_df: pd.DataFrame) -> go.Figure:
    """60-day return correlation matrix heatmap across scanned F&O stocks."""
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_df.values,
            x=list(corr_df.columns),
            y=list(corr_df.index),
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu",
            reversescale=True,
            text=corr_df.values,
            texttemplate="%{text:.2f}",
            hovertemplate="%{y} vs %{x}<br>Corr: %{z:.2f}<extra></extra>",
        )
    )
    n = max(len(corr_df), 6)
    _apply_clean_theme(fig, "60-Day Return Correlation Matrix (Cluster Risk Check)", height=max(420, n * 30 + 110))
    fig.update_xaxes(tickangle=-35)
    return fig
