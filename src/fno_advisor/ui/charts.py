"""Plotly chart builders for technicals, OI profile, strategy payoff, and F&O breadth."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fno_advisor.analytics.black_scholes import strategy_payoff_curve
from fno_advisor.analytics.technicals import add_indicator_columns
from fno_advisor.models import OptionStrategy, ScoreBreakdown, StockRecommendation


def candlestick_chart(rec: StockRecommendation, lookback_bars: int = 110) -> go.Figure:
    """3-row chart: Price + EMA20/50/200 + Trade Plan Levels, Volume, and RSI(14)."""
    df = add_indicator_columns(rec.ohlcv).tail(lookback_bars)
    tp = rec.trade_plan
    deriv = rec.derivatives

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.60, 0.18, 0.22],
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
            decreasing_line_color="#ef4444",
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
                line=dict(width=1.4, color=color),
            ),
            row=1,
            col=1,
        )

    # Entry zone + Stop Loss + Targets
    fig.add_hrect(
        y0=tp.entry_low,
        y1=tp.entry_high,
        fillcolor="rgba(56, 189, 248, 0.12)",
        line_width=0,
        row=1,
        col=1,
    )
    fig.add_hline(y=tp.stop_loss, line_dash="dash", line_color="#ef4444", annotation_text=f"SL ₹{tp.stop_loss:,.1f}", row=1, col=1)
    fig.add_hline(y=tp.target1, line_dash="dash", line_color="#10b981", annotation_text=f"T1 ₹{tp.target1:,.1f}", row=1, col=1)
    fig.add_hline(y=tp.target2, line_dash="dot", line_color="#34d399", annotation_text=f"T2 ₹{tp.target2:,.1f}", row=1, col=1)
    fig.add_hline(y=deriv.call_wall, line_dash="dot", line_color="#f97316", annotation_text=f"Call Wall ₹{deriv.call_wall:,.0f}", row=1, col=1)
    fig.add_hline(y=deriv.put_wall, line_dash="dot", line_color="#22d3ee", annotation_text=f"Put Wall ₹{deriv.put_wall:,.0f}", row=1, col=1)

    vol_colors = [
        "#10b981" if c >= o else "#ef4444"
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=vol_colors, showlegend=False),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["RSI14"],
            mode="lines",
            name="RSI(14)",
            line=dict(color="#eab308", width=1.6),
            showlegend=False,
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dot", line_color="#64748b", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#64748b", row=3, col=1)

    fig.update_layout(
        title=f"{rec.meta.symbol} — Daily Swing Structure & Key Levels",
        height=620,
        margin=dict(l=15, r=15, t=45, b=15),
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Vol", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[10, 90], row=3, col=1)
    return fig


def oi_profile_chart(rec: StockRecommendation, show_change: bool = False) -> go.Figure:
    """Grouped bar chart of Call vs Put OI (or ΔOI) across strikes around Spot."""
    chain = rec.option_chain
    strikes = sorted({c.strike for c in chain.contracts})
    ce_map = {c.strike: (c.change_in_oi if show_change else c.oi) for c in chain.contracts if c.option_type == "CE"}
    pe_map = {c.strike: (c.change_in_oi if show_change else c.oi) for c in chain.contracts if c.option_type == "PE"}

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[f"{k:g}" for k in strikes],
            y=[ce_map.get(k, 0) for k in strikes],
            name="Call (CE)",
            marker_color="#ef4444",
        )
    )
    fig.add_trace(
        go.Bar(
            x=[f"{k:g}" for k in strikes],
            y=[pe_map.get(k, 0) for k in strikes],
            name="Put (PE)",
            marker_color="#10b981",
        )
    )

    label = "Change in OI" if show_change else "Total Open Interest"
    fig.update_layout(
        title=f"{rec.meta.symbol} — {label} ({chain.expiry.strftime('%d %b %Y')}) | Spot ₹{chain.spot:,.1f} | Max Pain ₹{rec.derivatives.max_pain:,.0f}",
        barmode="group",
        height=380,
        margin=dict(l=15, r=15, t=45, b=15),
        template="plotly_dark",
        xaxis_title="Strike Price (₹)",
        yaxis_title="Contracts",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def payoff_chart(strategy: OptionStrategy, spot: float, dte: int) -> go.Figure:
    """Interactive payoff diagram showing Expiry P&L and T+0 Black-Scholes curve."""
    strikes = [leg.strike for leg in strategy.legs]
    low = min(min(strikes), spot) * 0.88
    high = max(max(strikes), spot) * 1.12
    grid = np.linspace(low, high, 140)
    exp_pnl, curr_pnl = strategy_payoff_curve(strategy, grid, eval_dte=dte)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=np.maximum(exp_pnl, 0.0),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.16)",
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
            fillcolor="rgba(239, 68, 68, 0.16)",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=exp_pnl,
            mode="lines",
            name="Expiry Payoff (₹)",
            line=dict(color="#38bdf8", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grid,
            y=curr_pnl,
            mode="lines",
            name=f"T+0 Payoff ({dte} DTE)",
            line=dict(color="#f59e0b", width=2.0, dash="dash"),
        )
    )

    fig.add_hline(y=0, line_color="#94a3b8", line_width=1)
    fig.add_vline(x=spot, line_dash="dash", line_color="#e2e8f0", annotation_text=f"Spot ₹{spot:,.1f}")
    for be in strategy.breakevens:
        fig.add_vline(x=be, line_dash="dot", line_color="#a7f3d0", annotation_text=f"BE ₹{be:,.1f}")

    fig.update_layout(
        title=f"{strategy.name} — Payoff Diagram (PoP: {strategy.pop_pct:.1f}%)",
        height=400,
        margin=dict(l=15, r=15, t=45, b=15),
        template="plotly_dark",
        xaxis_title="Underlying Expiry Price (₹)",
        yaxis_title="Profit / Loss (₹)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def oi_buildup_scatter(recs: list[StockRecommendation]) -> go.Figure:
    """4-quadrant Price % Change vs OI % Change scatter plot."""
    color_map = {
        "Long Buildup": "#10b981",
        "Short Covering": "#38bdf8",
        "Short Buildup": "#ef4444",
        "Long Unwinding": "#f59e0b",
        "Neutral": "#94a3b8",
    }
    fig = go.Figure()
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
                name=buildup,
                marker=dict(
                    size=[max(10, r.score.total_score * 0.32) for r in subset],
                    color=color,
                    opacity=0.88,
                ),
                customdata=[[r.score.total_score, r.signal] for r in subset],
                hovertemplate=(
                    "<b>%{text}</b><br>OI Chg: %{x:.2f}%<br>Price Chg: %{y:.2f}%<br>"
                    "Score: %{customdata[0]:.1f} (%{customdata[1]})<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=0, line_dash="dot", line_color="#64748b")
    fig.add_vline(x=0, line_dash="dot", line_color="#64748b")
    fig.update_layout(
        title="F&O OI Buildup Map (Price % vs OI %)",
        height=420,
        margin=dict(l=15, r=15, t=45, b=15),
        template="plotly_dark",
        xaxis_title="OI Change (%)",
        yaxis_title="Price Change (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def score_breakdown_chart(score: ScoreBreakdown) -> go.Figure:
    """Horizontal bar chart comparing earned points vs pillar maximums."""
    pillars = [
        "Trend & Structure",
        "Momentum & RS",
        "Derivatives (OI/PCR)",
        "Volatility & R:R",
        "News & Catalysts",
    ]
    earned = [
        score.trend_score,
        score.momentum_score,
        score.derivatives_score,
        score.volatility_rr_score,
        score.news_score,
    ]
    maxima = [28.0, 18.0, 28.0, 16.0, 10.0]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=pillars,
            x=maxima,
            orientation="h",
            name="Max",
            marker_color="rgba(148, 163, 184, 0.2)",
        )
    )
    fig.add_trace(
        go.Bar(
            y=pillars,
            x=earned,
            orientation="h",
            name="Score",
            marker_color="#38bdf8",
            text=[f"{e:.1f}/{m:.0f}" for e, m in zip(earned, maxima)],
            textposition="inside",
        )
    )
    fig.update_layout(
        title=f"Conviction Score Breakdown — {score.total_score:.1f} / 100",
        barmode="overlay",
        height=260,
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_dark",
        xaxis=dict(range=[0, 30], title="Points"),
        showlegend=False,
    )
    return fig
