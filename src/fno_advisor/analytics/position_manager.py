"""Quantitative position manager recommending EXIT NOW, BOOK PROFIT, ROLL / ADJUST, TRAIL STOP, or HOLD."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from fno_advisor.analytics.black_scholes import _last_tuesday_of_month
from fno_advisor.kite.orders import _tick_round
from fno_advisor.kite.portfolio import KiteHolding, KitePosition
from fno_advisor.models import BiasLabel, LegType, StockRecommendation
from fno_advisor.kite.orders import StagedOrder
from fno_advisor.storage.trade_log import TradeEntry

ExitAction = Literal["EXIT NOW", "BOOK PROFIT", "ROLL / ADJUST", "TRAIL STOP", "HOLD"]
PositionSource = Literal["kite_live", "paper_trade", "manual"]
StructureType = Literal["Debit", "Credit", "Linear"]

_URGENCY_ORDER: dict[ExitAction, int] = {
    "EXIT NOW": 5,
    "ROLL / ADJUST": 4,
    "BOOK PROFIT": 3,
    "TRAIL STOP": 2,
    "HOLD": 1,
}

_MONTH_MAP: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
_WEEKLY_MONTH_MAP: dict[str, int] = {
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "O": 10,
    "N": 11,
    "D": 12,
}

_RE_MONTHLY_FUT = re.compile(
    r"^([A-Z0-9&_-]+?)(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)FUT$"
)
_RE_MONTHLY_OPT = re.compile(
    r"^([A-Z0-9&_-]+?)(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(\d+(?:\.\d+)?)(CE|PE)$"
)
_RE_WEEKLY_OPT = re.compile(
    r"^([A-Z0-9&_-]+?)(\d{2})([1-9OND])(\d{2})(\d+(?:\.\d+)?)(CE|PE)$"
)

MANUAL_STRATEGY_CATALOG: dict[str, tuple[BiasLabel, StructureType]] = {
    "Bull Call Spread": ("Bullish", "Debit"),
    "Bull Put Spread": ("Bullish", "Credit"),
    "Bear Put Spread": ("Bearish", "Debit"),
    "Bear Call Spread": ("Bearish", "Credit"),
    "Long Call": ("Bullish", "Debit"),
    "Long Put": ("Bearish", "Debit"),
    "Short Call (Naked)": ("Bearish", "Credit"),
    "Short Put (Naked)": ("Bullish", "Credit"),
    "Long Futures": ("Bullish", "Linear"),
    "Short Futures": ("Bearish", "Linear"),
    "Long Equity": ("Bullish", "Linear"),
    "Covered Call": ("Bullish", "Linear"),
    "Protective Put": ("Bullish", "Linear"),
    "Iron Condor": ("Neutral", "Credit"),
    "Iron Fly (Butterfly)": ("Neutral", "Credit"),
    "Short Strangle": ("Neutral", "Credit"),
    "Short Straddle": ("Neutral", "Credit"),
    "Long Straddle": ("Neutral", "Debit"),
    "Long Strangle": ("Neutral", "Debit"),
    "Calendar Spread": ("Neutral", "Debit"),
}


@dataclass(frozen=True)
class ParsedPositionLeg:
    """Normalized open F&O or equity leg parsed from broker/account state."""

    tradingsymbol: str
    exchange: str
    product: str
    underlying: str
    instrument_type: LegType
    strike: float
    expiry: date | None
    quantity: int  # >0 long, <0 short
    average_price: float
    last_price: float
    pnl: float


@dataclass
class PositionAdvice:
    """Exit / Hold / Roll / Book-Profit recommendation for an existing position."""

    position_id: str
    source: PositionSource
    underlying: str
    strategy_name: str
    bias: BiasLabel
    structure_type: StructureType
    expiry: date | None
    dte: int | None
    action: ExitAction
    urgency: int
    pnl_inr: float
    pnl_pct: float | None
    live_spot: float | None
    thesis_status: str
    suggested_stop: float | None
    headline: str
    reasons: list[str]
    warnings: list[str]
    legs: list[ParsedPositionLeg] = field(default_factory=list)
    exit_orders: list[StagedOrder] = field(default_factory=list)


def parse_nfo_tradingsymbol(
    tradingsymbol: str, exchange: str = "NFO"
) -> tuple[str, LegType, float, date | None]:
    """Parse NSE/NFO `tradingsymbol` into `(underlying, instrument_type, strike, expiry)`."""
    ts = tradingsymbol.strip().upper()
    ex = exchange.strip().upper()
    if ex != "NFO":
        return ts, "EQ", 0.0, None

    m_fut = _RE_MONTHLY_FUT.match(ts)
    if m_fut:
        sym, yy_s, mon_s = m_fut.groups()
        exp = _last_tuesday_of_month(2000 + int(yy_s), _MONTH_MAP[mon_s])
        return sym, "FUT", 0.0, exp

    m_opt = _RE_MONTHLY_OPT.match(ts)
    if m_opt:
        sym, yy_s, mon_s, strike_s, opt_t = m_opt.groups()
        exp = _last_tuesday_of_month(2000 + int(yy_s), _MONTH_MAP[mon_s])
        opt_type: LegType = "CE" if opt_t == "CE" else "PE"
        return sym, opt_type, float(strike_s), exp

    m_wk = _RE_WEEKLY_OPT.match(ts)
    if m_wk:
        sym, yy_s, mon_code, dd_s, strike_s, opt_t = m_wk.groups()
        month = _WEEKLY_MONTH_MAP[mon_code]
        try:
            exp = date(2000 + int(yy_s), month, int(dd_s))
        except ValueError:
            exp = None
        opt_type = "CE" if opt_t == "CE" else "PE"
        return sym, opt_type, float(strike_s), exp

    return ts, "EQ", 0.0, None


def identify_strategy(
    legs: list[ParsedPositionLeg],
) -> tuple[str, BiasLabel, StructureType]:
    """Classify grouped option/futures/equity legs into a named strategy, bias, and structure."""
    if not legs:
        return "Empty Position", "Neutral", "Linear"

    if len(legs) == 1:
        leg = legs[0]
        if leg.instrument_type == "EQ":
            return ("Long Equity", "Bullish", "Linear")
        if leg.instrument_type == "FUT":
            return (
                ("Long Futures", "Bullish", "Linear")
                if leg.quantity > 0
                else ("Short Futures", "Bearish", "Linear")
            )
        if leg.instrument_type == "CE":
            return (
                ("Long Call", "Bullish", "Debit")
                if leg.quantity > 0
                else ("Short Call (Naked)", "Bearish", "Credit")
            )
        return (
            ("Long Put", "Bearish", "Debit")
            if leg.quantity > 0
            else ("Short Put (Naked)", "Bullish", "Credit")
        )

    types = {leg.instrument_type for leg in legs}
    if len(legs) == 2:
        a, b = legs[0], legs[1]
        if "EQ" in types or "FUT" in types:
            opt = a if a.instrument_type in ("CE", "PE") else b
            if opt.instrument_type == "CE" and opt.quantity < 0:
                return "Covered Call", "Bullish", "Linear"
            if opt.instrument_type == "PE" and opt.quantity > 0:
                return "Protective Put", "Bullish", "Linear"

        if a.instrument_type == b.instrument_type and a.instrument_type in ("CE", "PE"):
            expiries = {leg.expiry for leg in legs if leg.expiry is not None}
            if len(expiries) == 2 and a.quantity * b.quantity < 0:
                return "Calendar Spread", "Neutral", "Debit"
            longs = [l for l in legs if l.quantity > 0]
            shorts = [l for l in legs if l.quantity < 0]
            if len(longs) == 1 and len(shorts) == 1:
                l_leg, s_leg = longs[0], shorts[0]
                if a.instrument_type == "CE":
                    if l_leg.strike < s_leg.strike:
                        return "Bull Call Spread", "Bullish", "Debit"
                    return "Bear Call Spread", "Bearish", "Credit"
                if l_leg.strike > s_leg.strike:
                    return "Bear Put Spread", "Bearish", "Debit"
                return "Bull Put Spread", "Bullish", "Credit"

        if {"CE", "PE"} == types:
            all_long = all(l.quantity > 0 for l in legs)
            all_short = all(l.quantity < 0 for l in legs)
            same_strike = abs(a.strike - b.strike) < 1e-4
            if all_long:
                return ("Long Straddle" if same_strike else "Long Strangle"), "Neutral", "Debit"
            if all_short:
                return ("Short Straddle" if same_strike else "Short Strangle"), "Neutral", "Credit"

    if len(legs) == 4 and types == {"CE", "PE"}:
        longs = [l for l in legs if l.quantity > 0]
        shorts = [l for l in legs if l.quantity < 0]
        if len(longs) == 2 and len(shorts) == 2:
            short_strikes = sorted(l.strike for l in shorts)
            if abs(short_strikes[0] - short_strikes[1]) < 1e-4:
                return "Iron Fly (Butterfly)", "Neutral", "Credit"
            return "Iron Condor", "Neutral", "Credit"

    long_val = sum(abs(l.quantity) * l.last_price for l in legs if l.quantity > 0)
    short_val = sum(abs(l.quantity) * l.last_price for l in legs if l.quantity < 0)
    net_bias: BiasLabel = "Neutral"
    struct: StructureType = "Credit" if short_val > long_val else "Debit"
    return f"Custom {len(legs)}-Leg Strategy", net_bias, struct


def build_exit_orders(legs: list[ParsedPositionLeg]) -> list[StagedOrder]:
    """Generate BUY-first closing orders for open legs (covers shorts before selling longs)."""
    raw_orders: list[StagedOrder] = []
    for leg in legs:
        if leg.quantity == 0:
            continue
        close_tx: Literal["BUY", "SELL"] = "BUY" if leg.quantity < 0 else "SELL"
        qty = abs(int(leg.quantity))
        px = _tick_round(leg.last_price) if leg.last_price > 0 else 0.0
        otype: Literal["LIMIT", "MARKET"] = "LIMIT" if px > 0 else "MARKET"
        raw_prod = leg.product.upper() if leg.product else "NRML"
        prod: Literal["NRML", "MIS", "CNC"] = (
            raw_prod if raw_prod in ("NRML", "MIS", "CNC") else "NRML"  # type: ignore[assignment]
        )
        if leg.exchange.upper() != "NFO" and prod not in ("CNC", "MIS"):
            prod = "CNC"
        raw_orders.append(
            StagedOrder(
                tradingsymbol=leg.tradingsymbol,
                exchange=leg.exchange.upper() or "NFO",
                transaction_type=close_tx,
                quantity=qty,
                order_type=otype,
                price=px,
                product=prod,
                tag="fno_exit",
            )
        )
    # Strictly BUY-to-close before SELL-to-close to prevent margin spikes
    return sorted(raw_orders, key=lambda o: 0 if o.transaction_type == "BUY" else 1)


def _evaluate_thesis(
    bias: BiasLabel,
    rec: StockRecommendation | None,
    short_strikes: list[tuple[LegType, float]],
) -> tuple[str, bool, list[str]]:
    """Return `(thesis_status, short_strike_breached, notes)`."""
    if rec is None:
        return "Unscanned", False, []

    spot = rec.technicals.spot
    notes: list[str] = []
    short_breached = False
    near_short = False

    for otype, strike in short_strikes:
        if strike <= 0:
            continue
        if otype == "CE" and spot >= strike:
            short_breached = True
            notes.append(f"Spot ₹{spot:,.1f} is above short {strike:g} CE strike.")
        elif otype == "PE" and spot <= strike:
            short_breached = True
            notes.append(f"Spot ₹{spot:,.1f} is below short {strike:g} PE strike.")
        elif abs(spot - strike) / spot <= 0.015:
            near_short = True
            notes.append(f"Spot ₹{spot:,.1f} is within 1.5% of short {strike:g} {otype}.")

    sig = rec.signal
    if bias == "Bullish":
        if sig in ("SELL / SHORT", "STRONG SHORT") or short_breached:
            notes.append(
                f"Live scanner flipped **{sig}** (Score {rec.score.total_score:.1f}/100, {rec.derivatives.oi_buildup})."
            )
            return "Invalidated", short_breached, notes
        if sig == "WATCHLIST" or near_short or rec.technicals.trend_state == "Sideways":
            notes.append(
                f"Momentum softened to **{sig}** (RSI {rec.technicals.rsi14:.1f}, Score {rec.score.total_score:.1f})."
            )
            return "Weakening", short_breached, notes
        notes.append(
            f"Bullish thesis intact (**{sig}**, Score {rec.score.total_score:.1f}/100, {rec.derivatives.oi_buildup})."
        )
        return "Intact", short_breached, notes

    if bias == "Bearish":
        if sig in ("BUY", "STRONG BUY") or short_breached:
            notes.append(
                f"Live scanner flipped **{sig}** (Score {rec.score.total_score:.1f}/100, {rec.derivatives.oi_buildup})."
            )
            return "Invalidated", short_breached, notes
        if sig == "WATCHLIST" or near_short or rec.technicals.trend_state == "Sideways":
            notes.append(
                f"Bearish momentum softened to **{sig}** (RSI {rec.technicals.rsi14:.1f})."
            )
            return "Weakening", short_breached, notes
        notes.append(
            f"Bearish thesis intact (**{sig}**, Score {rec.score.total_score:.1f}/100, {rec.derivatives.oi_buildup})."
        )
        return "Intact", short_breached, notes

    # Neutral strategy (Condor / Strangle / Straddle / Iron Fly / Calendar)
    if short_breached:
        return "Invalidated", True, notes
    if rec.technicals.adx14 >= 26.0 or near_short:
        notes.append(
            f"ADX {rec.technicals.adx14:.1f} signals breakout pressure near your neutral range."
        )
        return "Weakening", False, notes
    notes.append(
        f"Range-bound conditions supportive (ADX {rec.technicals.adx14:.1f}, IV regime {rec.derivatives.iv_regime})."
    )
    return "Intact", False, notes


def _evaluate_position_core(
    *,
    position_id: str,
    source: PositionSource,
    underlying: str,
    strategy_name: str,
    bias: BiasLabel,
    structure_type: StructureType,
    expiry: date | None,
    dte: int | None,
    pnl_inr: float,
    pnl_pct: float | None,
    rec: StockRecommendation | None,
    short_strikes: list[tuple[LegType, float]],
    has_fno_legs: bool = True,
    legs: list[ParsedPositionLeg] | None = None,
    exit_orders: list[StagedOrder] | None = None,
    explicit_stop: float | None = None,
    explicit_target: float | None = None,
) -> PositionAdvice:
    reasons: list[str] = []
    warnings: list[str] = []
    spot = rec.technicals.spot if rec is not None else None

    thesis_status, short_breached, thesis_notes = _evaluate_thesis(bias, rec, short_strikes)
    reasons.extend(thesis_notes)

    days_to_earnings = rec.news.days_to_earnings if (rec and rec.news) else None
    if days_to_earnings is not None and 0 <= days_to_earnings <= 4:
        warnings.append(
            f"Results/earnings in {days_to_earnings}d — elevated overnight gap & IV-crush risk."
        )

    if dte is not None and has_fno_legs and dte <= 4:
        warnings.append(
            f"Only {dte} DTE remaining — NSE physical-settlement margins & expiry gamma ramp sharply."
        )

    # Explicit stop-loss / target check (used by Paper Trades and Linear plans)
    stop_hit = False
    target_hit = False
    if spot is not None:
        if explicit_stop is not None:
            if (bias == "Bullish" and spot <= explicit_stop) or (
                bias == "Bearish" and spot >= explicit_stop
            ):
                stop_hit = True
                reasons.append(f"Spot ₹{spot:,.1f} breached stop-loss ₹{explicit_stop:,.1f}.")
        if explicit_target is not None:
            if (bias == "Bullish" and spot >= explicit_target) or (
                bias == "Bearish" and spot <= explicit_target
            ):
                target_hit = True
                reasons.append(f"Spot ₹{spot:,.1f} reached target ₹{explicit_target:,.1f}.")

    suggested_stop = explicit_stop
    if suggested_stop is None and rec is not None and bias in ("Bullish", "Bearish"):
        suggested_stop = rec.trade_plan.stop_loss

    action: ExitAction = "HOLD"
    headline = "Thesis intact — continue holding with disciplined stop monitoring."

    # Priority 1: Hard exits (stop hit, severe drawdown, invalidated thesis, or imminent expiry danger)
    if stop_hit:
        action = "EXIT NOW"
        headline = "Stop-loss breached — close position to protect capital."
    elif short_breached and (dte is None or dte <= 7 or (pnl_pct is not None and pnl_pct < 0)):
        action = "EXIT NOW"
        headline = "Short strike breached — exit or defend immediately before losses accelerate."
    elif structure_type == "Credit" and pnl_pct is not None and pnl_pct <= -100.0:
        action = "EXIT NOW"
        headline = f"Loss exceeds 1x credit ({pnl_pct:.1f}%) — cut defined/naked credit risk now."
    elif structure_type == "Debit" and pnl_pct is not None and pnl_pct <= -40.0:
        action = "EXIT NOW"
        headline = f"Premium drawdown reached {pnl_pct:.1f}% — close option before accelerated theta decay."
    elif structure_type == "Linear" and (
        (pnl_pct is not None and pnl_pct <= -6.0)
        or (thesis_status == "Invalidated" and (pnl_pct is None or pnl_pct <= -2.0))
    ):
        action = "EXIT NOW"
        headline = "Trend invalidated / max swing drawdown hit — exit futures/stock position."
    elif thesis_status == "Invalidated" and structure_type != "Credit":
        action = "EXIT NOW"
        headline = "Market signal reversed against position — exit rather than hoping for a rebound."
    elif (
        days_to_earnings is not None
        and 0 <= days_to_earnings <= 3
        and structure_type == "Credit"
    ):
        action = "BOOK PROFIT" if pnl_inr > 0 else "EXIT NOW"
        headline = (
            f"Earnings in {days_to_earnings}d — close credit structure to avoid gap risk."
        )
    elif dte is not None and has_fno_legs and dte <= 2:
        if structure_type == "Credit" and pnl_pct is not None and pnl_pct >= 50.0:
            action = "BOOK PROFIT"
            headline = f"{dte} DTE left with {pnl_pct:.0f}% max credit captured — close cleanly before expiry."
        else:
            action = "EXIT NOW"
            headline = f"Only {dte} DTE left — exit now to avoid expiry gamma & NSE physical delivery."
    # Priority 2: Target / Profit booking
    elif target_hit:
        action = "BOOK PROFIT"
        headline = "Price target achieved — book gains or lock full position profit."
    elif structure_type == "Credit" and pnl_pct is not None and pnl_pct >= 50.0:
        action = "BOOK PROFIT"
        headline = f"Captured {pnl_pct:.1f}% of initial credit — book profit and free margin."
    elif structure_type == "Debit" and pnl_pct is not None and pnl_pct >= 60.0:
        action = "BOOK PROFIT"
        headline = f"Option strategy up {pnl_pct:+.1f}% — book profits or scale out into strength."
    elif structure_type == "Linear" and pnl_pct is not None and pnl_pct >= 8.0:
        action = "BOOK PROFIT"
        headline = f"Swing gain {pnl_pct:+.1f}% reached — book profits near resistance."
    # Priority 3: Roll / Adjust (expiry window 3-4 DTE or invalidated credit spread still profitable/neutral)
    elif dte is not None and has_fno_legs and dte <= 4:
        action = "ROLL / ADJUST"
        headline = f"{dte} DTE remaining — roll to next monthly expiry or close before expiry week."
    elif thesis_status == "Invalidated" and structure_type == "Credit":
        action = "ROLL / ADJUST"
        headline = "Direction shifted against credit bias — adjust/roll untested wing or close."
    # Priority 4: Trail stop / lock gains
    elif pnl_pct is not None and (
        (structure_type in ("Credit", "Debit") and pnl_pct >= 25.0)
        or (structure_type == "Linear" and pnl_pct >= 4.0)
    ):
        action = "TRAIL STOP"
        headline = f"Position up {pnl_pct:+.1f}% — trail stop to protect gains while thesis plays out."
    elif thesis_status == "Weakening":
        action = "TRAIL STOP"
        headline = "Momentum is cooling — tighten stop-loss and avoid adding size."

    return PositionAdvice(
        position_id=position_id,
        source=source,
        underlying=underlying,
        strategy_name=strategy_name,
        bias=bias,
        structure_type=structure_type,
        expiry=expiry,
        dte=dte,
        action=action,
        urgency=_URGENCY_ORDER[action],
        pnl_inr=round(pnl_inr, 2),
        pnl_pct=round(pnl_pct, 1) if pnl_pct is not None else None,
        live_spot=round(spot, 2) if spot is not None else None,
        thesis_status=thesis_status,
        suggested_stop=round(suggested_stop, 2) if suggested_stop is not None else None,
        headline=headline,
        reasons=reasons,
        warnings=warnings,
        legs=legs or [],
        exit_orders=exit_orders or [],
    )


def evaluate_kite_positions(
    positions: list[KitePosition],
    holdings: list[KiteHolding],
    rec_by_symbol: dict[str, StockRecommendation],
    ref_date: date | None = None,
) -> list[PositionAdvice]:
    """Group live Zerodha Kite positions into strategies and recommend EXIT/HOLD actions."""
    today = ref_date or date.today()
    grouped: dict[str, list[ParsedPositionLeg]] = defaultdict(list)

    for p in positions:
        if p.quantity == 0:
            continue
        underlying, itype, strike, expiry = parse_nfo_tradingsymbol(p.tradingsymbol, p.exchange)
        grouped[underlying].append(
            ParsedPositionLeg(
                tradingsymbol=p.tradingsymbol,
                exchange=p.exchange,
                product=p.product,
                underlying=underlying,
                instrument_type=itype,
                strike=strike,
                expiry=expiry,
                quantity=p.quantity,
                average_price=p.average_price,
                last_price=p.last_price,
                pnl=p.m2m or p.pnl,
            )
        )

    # Attach matching CNC holdings only when open F&O options exist (Covered Call / Protective Put)
    for h in holdings:
        sym = h.tradingsymbol.strip().upper()
        if sym in grouped and h.quantity > 0:
            grouped[sym].append(
                ParsedPositionLeg(
                    tradingsymbol=sym,
                    exchange="NSE",
                    product="CNC",
                    underlying=sym,
                    instrument_type="EQ",
                    strike=0.0,
                    expiry=None,
                    quantity=h.quantity,
                    average_price=h.average_price,
                    last_price=h.last_price,
                    pnl=h.pnl,
                )
            )

    advices: list[PositionAdvice] = []
    for underlying, legs in grouped.items():
        strat_name, bias, struct_type = identify_strategy(legs)
        fno_legs = [l for l in legs if l.instrument_type != "EQ"]
        expiries = [l.expiry for l in fno_legs if l.expiry is not None]
        nearest_exp = min(expiries) if expiries else None
        dte = (nearest_exp - today).days if nearest_exp is not None else None

        total_pnl = sum(l.pnl for l in legs)
        entry_cost = abs(
            sum(
                (1 if l.quantity > 0 else -1) * abs(l.quantity) * l.average_price
                for l in (fno_legs if struct_type != "Linear" or not fno_legs else legs)
            )
        )
        pnl_pct = (total_pnl / entry_cost * 100.0) if entry_cost > 1e-6 else None

        short_strikes = [
            (l.instrument_type, l.strike)
            for l in legs
            if l.quantity < 0 and l.instrument_type in ("CE", "PE")
        ]
        # Only build closing orders for the derivative/F&O legs when paired with long CNC equity holdings
        orders_legs = fno_legs if (fno_legs and any(l.instrument_type == "EQ" for l in legs)) else legs
        exit_orders = build_exit_orders(orders_legs)
        rec = rec_by_symbol.get(underlying)

        advice = _evaluate_position_core(
            position_id=f"kite_{underlying}",
            source="kite_live",
            underlying=underlying,
            strategy_name=strat_name,
            bias=bias,
            structure_type=struct_type,
            expiry=nearest_exp,
            dte=dte,
            pnl_inr=total_pnl,
            pnl_pct=pnl_pct,
            rec=rec,
            short_strikes=short_strikes,
            has_fno_legs=bool(fno_legs),
            legs=legs,
            exit_orders=exit_orders,
        )
        advices.append(advice)

    advices.sort(key=lambda a: (a.urgency, -a.pnl_inr), reverse=True)
    return advices


def evaluate_paper_trades(
    entries: list[TradeEntry],
    rec_by_symbol: dict[str, StockRecommendation],
    include_watching: bool = False,
) -> list[PositionAdvice]:
    """Evaluate saved `Paper Open` (and optionally `Watching`) trades against live scans."""
    allowed = {"Paper Open", "Watching"} if include_watching else {"Paper Open"}
    advices: list[PositionAdvice] = []

    for entry in entries:
        if entry.status not in allowed:
            continue
        sym = entry.symbol.strip().upper()
        # Strip contract suffix if trade log recorded a raw NFO tradingsymbol
        parsed_sym, itype, strike, parsed_exp = parse_nfo_tradingsymbol(sym, "NFO")
        lookup_sym = parsed_sym if parsed_sym in rec_by_symbol else sym
        rec = rec_by_symbol.get(lookup_sym)

        bias_raw = entry.bias.lower()
        bias: BiasLabel = (
            "Bullish"
            if "bull" in bias_raw
            else ("Bearish" if "bear" in bias_raw else "Neutral")
        )
        is_opt = entry.trade_type == "Option Strategy"
        strat_name = entry.summary.split(":")[0].strip() if is_opt else f"Paper {entry.trade_type}"
        struct_type: StructureType = (
            MANUAL_STRATEGY_CATALOG.get(strat_name, (bias, "Debit"))[1]
            if is_opt
            else "Linear"
        )

        # Estimate mark-to-market % change on Stock/Futures plans when entry_ref contains prices
        pnl_pct: float | None = None
        if not is_opt and rec is not None:
            nums = [float(x.replace(",", "")) for x in re.findall(r"₹([\d,]+(?:\.\d+)?)", entry.entry_ref)]
            if nums:
                entry_mid = sum(nums) / len(nums)
                if entry_mid > 0:
                    raw_pct = (rec.technicals.spot - entry_mid) / entry_mid * 100.0
                    pnl_pct = -raw_pct if bias == "Bearish" else raw_pct

        expiry = parsed_exp or (rec.option_chain.expiry if rec else None)
        dte = (
            (expiry - date.today()).days
            if parsed_exp is not None
            else (rec.option_chain.dte if rec else None)
        )
        short_strikes = [(itype, strike)] if strike > 0 and itype in ("CE", "PE") else []

        advice = _evaluate_position_core(
            position_id=entry.trade_id,
            source="paper_trade",
            underlying=lookup_sym,
            strategy_name=f"{strat_name} ({entry.status})",
            bias=bias,
            structure_type=struct_type,
            expiry=expiry,
            dte=dte,
            pnl_inr=0.0,
            pnl_pct=pnl_pct,
            rec=rec,
            short_strikes=short_strikes,
            has_fno_legs=True,
            explicit_stop=entry.stop_loss,
            explicit_target=entry.target,
        )
        advices.append(advice)

    advices.sort(key=lambda a: a.urgency, reverse=True)
    return advices


def evaluate_manual_position(
    *,
    underlying: str,
    strategy_name: str,
    entry_price: float,
    current_price: float,
    quantity: int,
    dte: int,
    rec: StockRecommendation | None,
    short_strike: float | None = None,
) -> PositionAdvice:
    """Evaluate a manually entered existing position for any broker or quick health check."""
    default_bias, struct_type = MANUAL_STRATEGY_CATALOG.get(strategy_name, ("Neutral", "Debit"))
    qty = max(int(quantity), 1)
    basis = max(abs(float(entry_price)), 0.05)

    if struct_type == "Credit":
        # Credit strategies profit when current cost-to-close drops below entry credit
        pnl_inr = (entry_price - current_price) * qty
        pnl_pct = ((entry_price - current_price) / basis) * 100.0
    elif default_bias == "Bearish" and struct_type == "Linear":
        pnl_inr = (entry_price - current_price) * qty
        pnl_pct = ((entry_price - current_price) / basis) * 100.0
    else:
        pnl_inr = (current_price - entry_price) * qty
        pnl_pct = ((current_price - entry_price) / basis) * 100.0

    short_strikes: list[tuple[LegType, float]] = []
    if short_strike and short_strike > 0:
        inferred_type: LegType = "PE" if ("Put" in strategy_name and "Bear" not in strategy_name) else "CE"
        short_strikes.append((inferred_type, float(short_strike)))

    return _evaluate_position_core(
        position_id=f"manual_{underlying.upper()}",
        source="manual",
        underlying=underlying.upper(),
        strategy_name=strategy_name,
        bias=default_bias,
        structure_type=struct_type,
        expiry=rec.option_chain.expiry if rec else None,
        dte=max(int(dte), 0),
        pnl_inr=pnl_inr,
        pnl_pct=pnl_pct,
        rec=rec,
        short_strikes=short_strikes,
        has_fno_legs=(strategy_name != "Long Equity"),
    )
