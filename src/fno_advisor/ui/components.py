"""Formatting helpers, native Streamlit badges, and disclaimer UI components."""

from __future__ import annotations

from datetime import date

import streamlit as st

from fno_advisor.models import (
    ChainSource,
    NewsSentimentLabel,
    OIBuildupType,
    OptionStrategy,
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


_SIGNAL_COLORS: dict[SignalLabel, str] = {
    "STRONG BUY": "green",
    "BUY": "green",
    "WATCHLIST": "gray",
    "SELL / SHORT": "red",
    "STRONG SHORT": "red",
}

_OI_COLORS: dict[OIBuildupType, str] = {
    "Long Buildup": "green",
    "Short Covering": "blue",
    "Short Buildup": "red",
    "Long Unwinding": "orange",
    "Neutral": "gray",
}

_SOURCE_LABELS: dict[ChainSource, tuple[str, str]] = {
    "kite_live": ("Kite Live", "green"),
    "nse_live": ("NSE Live Chain", "green"),
    "bs_estimated": ("Live Spot + BS Est.", "orange"),
    "demo": ("Demo Snapshot", "violet"),
}

_NEWS_COLORS: dict[NewsSentimentLabel, str] = {
    "Positive": "green",
    "Negative": "red",
    "Neutral": "gray",
}

_EXIT_ACTION_COLORS: dict[str, str] = {
    "EXIT NOW": "red",
    "ROLL / ADJUST": "orange",
    "BOOK PROFIT": "green",
    "TRAIL STOP": "violet",
    "HOLD": "blue",
}

_TRIGGER_COLORS: dict[str, str] = {
    "Impulse Breakout": "green",
    "HA Pullback": "blue",
    "Trend Continuation": "gray",
    "Choppy / Range": "orange",
    "Extended / Wait": "orange",
}


def md_badge(text: str, color: str = "gray") -> str:
    """Return native Streamlit colored inline badge Markdown."""
    safe = text.replace("[", "(").replace("]", ")")
    return f":{color}-badge[{safe}]"


def trigger_badge(trigger: str) -> str:
    """Return a colored badge indicating entry timing & regime trigger."""
    return md_badge(trigger, _TRIGGER_COLORS.get(trigger, "gray"))


def exit_action_badge(action: str) -> str:
    """Return a colored badge for EXIT NOW / BOOK PROFIT / ROLL / TRAIL STOP / HOLD."""
    return md_badge(action, _EXIT_ACTION_COLORS.get(action, "gray"))


def signal_badge(signal: SignalLabel) -> str:
    return md_badge(signal, _SIGNAL_COLORS.get(signal, "gray"))


def oi_badge(buildup: OIBuildupType) -> str:
    return md_badge(buildup, _OI_COLORS.get(buildup, "gray"))


def source_badge(source: ChainSource) -> str:
    label, color = _SOURCE_LABELS.get(source, ("Unknown", "gray"))
    return md_badge(label, color)


def news_badge(label: NewsSentimentLabel, score: float | None = None) -> str:
    color = _NEWS_COLORS.get(label, "gray")
    txt = f"News: {label}" if score is None else f"News: {label} ({score:+.2f})"
    return md_badge(txt, color)


def event_risk_badge(days_to_earnings: int | None, flags: list[str]) -> str:
    if days_to_earnings is not None and 0 <= days_to_earnings <= 7:
        return md_badge(f"Results in {days_to_earnings}d", "red")
    if days_to_earnings is not None and 8 <= days_to_earnings <= 14:
        return md_badge(f"Results in {days_to_earnings}d", "orange")
    if flags:
        return md_badge("Catalyst Alert", "orange")
    return ""


def format_contract_month(expiry: date, dte: int) -> str:
    """Return full F&O contract month, exact expiry date, and DTE."""
    return f"{expiry.strftime('%b %Y')} · {expiry.strftime('%d %b %Y')} ({dte} DTE)"


def format_expiry_compact(expiry: date, dte: int) -> str:
    """Return compact contract series and expiry label for dense tables."""
    return f"{expiry.strftime('%b %y')} · {expiry.strftime('%d %b')} ({dte}d)"


def expiry_badge(expiry: date, dte: int) -> str:
    """Return a native blue Streamlit badge showing F&O contract month and expiry."""
    return md_badge(f"{expiry.strftime('%b %Y')} · Exp {expiry.strftime('%d %b')} ({dte}d)", "blue")


def format_strategy_expiry(strategy: OptionStrategy, chain_expiry: date, dte: int) -> str:
    """Format expiry metadata for single-expiry, calendar, or intraday strategies."""
    if "Expiry-Day" in strategy.name:
        return f"0-DTE Intraday ({chain_expiry.strftime('%d %b %Y')})"
    unique_expiries = sorted({leg.expiry for leg in strategy.legs})
    if len(unique_expiries) > 1:
        return " / ".join(f"{e.strftime('%b %Y')} ({e.strftime('%d %b')})" for e in unique_expiries)
    target = unique_expiries[0] if unique_expiries else chain_expiry
    return format_contract_month(target, dte)


def render_disclaimer() -> None:
    st.caption(
        "Educational & quantitative research tool only — not SEBI-registered investment advice. "
        "Verify live NSE quotes, lot sizes, and broker SPAN+Exposure margins before trading."
    )
