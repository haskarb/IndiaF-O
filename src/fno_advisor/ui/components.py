"""Formatting helpers, styled badges, and disclaimer UI components."""

from __future__ import annotations

import streamlit as st

from fno_advisor.models import (
    ChainSource,
    NewsSentimentLabel,
    OIBuildupType,
    SignalLabel,
)


def format_inr(value: float | None, decimals: int = 0) -> str:
    """Format a number in Indian Rupee grouping (e.g. ₹1,25,400)."""
    if value is None:
        return "Unlimited"
    neg = value < 0
    abs_val = abs(value)
    if decimals > 0:
        whole_str, frac_str = f"{abs_val:.{decimals}f}".split(".")
    else:
        whole_str, frac_str = f"{round(abs_val):.0f}", ""

    if len(whole_str) > 3:
        last3 = whole_str[-3:]
        rest = whole_str[:-3]
        groups: list[str] = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted = ",".join(groups) + "," + last3
    else:
        formatted = whole_str

    if frac_str:
        formatted = f"{formatted}.{frac_str}"
    return f"{'-' if neg else ''}₹{formatted}"


def format_lakhs(value: float) -> str:
    """Format an INR amount in Lakhs/Crores for compact display."""
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:.2f} L"
    return format_inr(value)


_SIGNAL_STYLES: dict[SignalLabel, tuple[str, str]] = {
    "STRONG BUY": ("#064e3b", "#6ee7b7"),
    "BUY": ("#065f46", "#a7f3d0"),
    "WATCHLIST": ("#334155", "#cbd5e1"),
    "SELL / SHORT": ("#7f1d1d", "#fecaca"),
    "STRONG SHORT": ("#991b1b", "#fca5a5"),
}

_OI_STYLES: dict[OIBuildupType, tuple[str, str]] = {
    "Long Buildup": ("#064e3b", "#6ee7b7"),
    "Short Covering": ("#1e3a8a", "#93c5fd"),
    "Short Buildup": ("#7f1d1d", "#fca5a5"),
    "Long Unwinding": ("#78350f", "#fde68a"),
    "Neutral": ("#334155", "#cbd5e1"),
}

_SOURCE_LABELS: dict[ChainSource, tuple[str, str, str]] = {
    "kite_live": ("Kite Live", "#047857", "#6ee7b7"),
    "nse_live": ("NSE Live Chain", "#065f46", "#a7f3d0"),
    "bs_estimated": ("Live Spot + BS Est. Chain", "#78350f", "#fde68a"),
    "demo": ("Demo Snapshot", "#312e81", "#c7d2fe"),
}

_NEWS_STYLES: dict[NewsSentimentLabel, tuple[str, str]] = {
    "Positive": ("#064e3b", "#6ee7b7"),
    "Negative": ("#7f1d1d", "#fecaca"),
    "Neutral": ("#334155", "#cbd5e1"),
}


def badge_html(text: str, bg: str, fg: str) -> str:
    return (
        f'<span style="background:{bg};color:{fg};padding:2px 9px;border-radius:999px;'
        f'font-size:0.78rem;font-weight:600;display:inline-block;">{text}</span>'
    )


def signal_badge(signal: SignalLabel) -> str:
    bg, fg = _SIGNAL_STYLES.get(signal, ("#334155", "#cbd5e1"))
    return badge_html(signal, bg, fg)


def oi_badge(buildup: OIBuildupType) -> str:
    bg, fg = _OI_STYLES.get(buildup, ("#334155", "#cbd5e1"))
    return badge_html(buildup, bg, fg)


def source_badge(source: ChainSource) -> str:
    label, bg, fg = _SOURCE_LABELS.get(source, ("Unknown", "#334155", "#cbd5e1"))
    return badge_html(label, bg, fg)


def news_badge(label: NewsSentimentLabel, score: float | None = None) -> str:
    bg, fg = _NEWS_STYLES.get(label, ("#334155", "#cbd5e1"))
    txt = f"News: {label}" if score is None else f"News: {label} ({score:+.2f})"
    return badge_html(txt, bg, fg)


def event_risk_badge(days_to_earnings: int | None, flags: list[str]) -> str:
    if days_to_earnings is not None and 0 <= days_to_earnings <= 7:
        return badge_html(f"Results in {days_to_earnings}d", "#7c2d12", "#fed7aa")
    if days_to_earnings is not None and 8 <= days_to_earnings <= 14:
        return badge_html(f"Results in {days_to_earnings}d", "#78350f", "#fde68a")
    if flags:
        return badge_html("Catalyst Alert", "#78350f", "#fde68a")
    return ""


def render_disclaimer() -> None:
    st.caption(
        "Educational & quantitative research tool only — not SEBI-registered investment advice. "
        "Verify live NSE quotes, lot sizes, and broker SPAN+Exposure margins before trading."
    )
