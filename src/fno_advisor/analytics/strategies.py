"""Positional and intraday F&O strategy builder, evaluator, and 18-strategy catalog."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from fno_advisor.analytics.black_scholes import (
    DEFAULT_RISK_FREE_RATE,
    _norm_cdf,
    bs_price_and_greeks,
    leg_value_at_date,
    next_positional_expiry,
)
from fno_advisor.models import (
    BiasLabel,
    DerivativesSnapshot,
    OptionChain,
    OptionContract,
    OptionLeg,
    OptionStrategy,
    StockMeta,
)


@dataclass(frozen=True)
class StrategyMetaSpec:
    """Educational & structural metadata matching the 18-strategy catalog."""

    category: str
    market_view: str
    how_it_works: str
    typical_pop: str
    risk_reward_shape: str
    warnings: tuple[str, ...] = ()


STRATEGY_META: dict[str, StrategyMetaSpec] = {
    "Long Futures": StrategyMetaSpec(
        category="Directional",
        market_view="Bullish",
        how_it_works="Buy a futures contract tracking the underlying 1:1.",
        typical_pop="~50%",
        risk_reward_shape="Large gains or large losses. Leverage makes both bigger.",
        warnings=("Uncapped downside until ₹0; always trade with a hard stop-loss.",),
    ),
    "Short Futures": StrategyMetaSpec(
        category="Directional",
        market_view="Bearish",
        how_it_works="Sell a futures contract to profit from a decline.",
        typical_pop="~50%",
        risk_reward_shape="Same as long futures, in the other direction (unlimited upside risk).",
        warnings=("Unlimited upside loss risk; high SPAN+Exposure margin.",),
    ),
    "Long Call (OTM)": StrategyMetaSpec(
        category="Directional",
        market_view="Strong directional move",
        how_it_works="Buy an OTM call option and pay a capped upfront premium.",
        typical_pop="~20–35%",
        risk_reward_shape="You can lose only the premium. Gains can be large. Many small losses, few big wins.",
    ),
    "Long Put (OTM)": StrategyMetaSpec(
        category="Directional",
        market_view="Strong directional move",
        how_it_works="Buy an OTM put option and pay a capped upfront premium.",
        typical_pop="~20–35%",
        risk_reward_shape="You can lose only the premium. Gains can be large. Many small losses, few big wins.",
    ),
    "Covered Call": StrategyMetaSpec(
        category="Income & Hedge",
        market_view="Neutral to a little bullish",
        how_it_works="Hold the stock (1 lot) and sell an OTM call against it.",
        typical_pop="~60–70%",
        risk_reward_shape="You get premium income. The short call caps your upside gain.",
    ),
    "Protective Put": StrategyMetaSpec(
        category="Income & Hedge",
        market_view="Bullish but want a hedge",
        how_it_works="Hold the stock (1 lot) and buy a protective put below spot.",
        typical_pop="Not a profit trade",
        risk_reward_shape="Portfolio insurance. Put cost lowers upside return while capping downside.",
    ),
    "Bull Call Spread (Debit)": StrategyMetaSpec(
        category="Directional",
        market_view="Moderate directional move",
        how_it_works="Buy an ATM/near call and sell a further OTM call.",
        typical_pop="~35–50%",
        risk_reward_shape="Both the loss and the gain have a defined limit.",
    ),
    "Bear Put Spread (Debit)": StrategyMetaSpec(
        category="Directional",
        market_view="Moderate directional move",
        how_it_works="Buy an ATM/near put and sell a further OTM put.",
        typical_pop="~35–50%",
        risk_reward_shape="Both the loss and the gain have a defined limit.",
    ),
    "Bull Put Spread (Credit)": StrategyMetaSpec(
        category="Directional",
        market_view="Moderate directional view",
        how_it_works="Sell an OTM put and buy a further OTM put for protection.",
        typical_pop="~60–75%",
        risk_reward_shape="Small gain with a limit. Larger loss with a limit.",
    ),
    "Bear Call Spread (Credit)": StrategyMetaSpec(
        category="Directional",
        market_view="Moderate directional view",
        how_it_works="Sell an OTM call and buy a further OTM call for protection.",
        typical_pop="~60–75%",
        risk_reward_shape="Small gain with a limit. Larger loss with a limit.",
    ),
    "Long Straddle": StrategyMetaSpec(
        category="Volatility & Time",
        market_view="Big move, direction unknown",
        how_it_works="Buy both an ATM call and an ATM put at the same strike.",
        typical_pop="~25–40%",
        risk_reward_shape="Time decay hurts you every day. The price must move a lot.",
    ),
    "Long Strangle": StrategyMetaSpec(
        category="Volatility & Time",
        market_view="Big move, direction unknown",
        how_it_works="Buy an OTM call and an OTM put for lower cost than a straddle.",
        typical_pop="~20–35%",
        risk_reward_shape="Time decay hurts daily; needs an even larger breakout move to pay off.",
    ),
    "Short Straddle": StrategyMetaSpec(
        category="Range-Bound",
        market_view="Range-bound",
        how_it_works="Sell an ATM call and an ATM put to harvest maximum theta.",
        typical_pop="~40–55%",
        risk_reward_shape="The loss has no limit. High margin requirement.",
        warnings=("Unlimited loss risk on sharp breakouts; requires high SPAN+Exposure margin.",),
    ),
    "Short Strangle": StrategyMetaSpec(
        category="Range-Bound",
        market_view="Range-bound",
        how_it_works="Sell an OTM call and an OTM put to widen the profit zone.",
        typical_pop="~65–80%",
        risk_reward_shape="Frequent small wins. One sharp move can erase months of gains.",
        warnings=("Unlimited upside loss and severe tail-risk; monitor stop-loss or convert to Iron Condor.",),
    ),
    "Iron Condor": StrategyMetaSpec(
        category="Range-Bound",
        market_view="Range-bound",
        how_it_works="Short strangle plus outer OTM call & put wings bought for protection.",
        typical_pop="~60–75%",
        risk_reward_shape="Same idea as a short strangle, but maximum loss has a hard cap.",
    ),
    "Iron Fly (Butterfly)": StrategyMetaSpec(
        category="Range-Bound",
        market_view="Price stays near one level",
        how_it_works="Sell ATM call & ATM put and buy OTM call & put wings.",
        typical_pop="~25–40% (butterfly)",
        risk_reward_shape="Low net risk. High payoff only if price pins near the centre strike.",
    ),
    "Calendar Spread": StrategyMetaSpec(
        category="Volatility & Time",
        market_view="Neutral, with a volatility view",
        how_it_works="Sell a near-expiry ATM call and buy a far-expiry ATM call.",
        typical_pop="~40–60%",
        risk_reward_shape="Profits from faster near-term theta decay and rising far-month IV.",
    ),
    "Expiry-Day Option Selling / Scalping": StrategyMetaSpec(
        category="Intraday / High-Risk",
        market_view="Intraday",
        how_it_works="Sell OTM call & put with only a few hours left to expiry.",
        typical_pop="Varies a lot",
        risk_reward_shape="Fast, very risky gamma moves. SEBI curbs target expiry-day speculation.",
        warnings=(
            "Extreme gamma & gap risk with hours to expiry; SEBI has tightened expiry-day margin & contract rules.",
        ),
    ),
}

# Aliases for backward-compatible short names used in scanner/recommender
_META_ALIASES: dict[str, str] = {
    "Bull Call Spread": "Bull Call Spread (Debit)",
    "Bear Put Spread": "Bear Put Spread (Debit)",
    "Bull Put Spread": "Bull Put Spread (Credit)",
    "Bear Call Spread": "Bear Call Spread (Credit)",
    "Long Call": "Long Call (OTM)",
    "Long Put": "Long Put (OTM)",
}


def _find_contract(
    chain: OptionChain,
    target_strike: float,
    option_type: str,
) -> OptionContract | None:
    candidates = [c for c in chain.contracts if c.option_type == option_type]
    if not candidates:
        return None
    return min(candidates, key=lambda c: abs(c.strike - target_strike))


def leg_from_contract(
    contract: OptionContract,
    action: str,
    lots: int,
    lot_size: int,
) -> OptionLeg:
    """Construct an `OptionLeg` from a chain contract."""
    return OptionLeg(
        action=action,  # type: ignore[arg-type]
        option_type=contract.option_type,
        strike=contract.strike,
        expiry=contract.expiry,
        premium=contract.ltp,
        lots=lots,
        lot_size=lot_size,
        iv=contract.iv,
        delta=contract.delta,
        gamma=contract.gamma,
        theta=contract.theta,
        vega=contract.vega,
    )


def _expiry_payoff_at(legs: list[OptionLeg], spot: float) -> float:
    total = 0.0
    for leg in legs:
        sign = 1.0 if leg.action == "BUY" else -1.0
        qty = leg.lots * leg.lot_size
        if leg.option_type in ("FUT", "EQ"):
            total += sign * (spot - leg.premium) * qty
        else:
            intrinsic = (
                max(spot - leg.strike, 0.0)
                if leg.option_type == "CE"
                else max(leg.strike - spot, 0.0)
            )
            total += sign * (intrinsic - leg.premium) * qty
    return total


def _payoff_slope_above(legs: list[OptionLeg], spot: float) -> float:
    """Right-hand slope (INR per +1 rupee move) above `spot`."""
    slope = 0.0
    for leg in legs:
        sign = 1.0 if leg.action == "BUY" else -1.0
        qty = leg.lots * leg.lot_size
        if leg.option_type in ("FUT", "EQ"):
            slope += sign * qty
        elif leg.option_type == "CE" and spot >= leg.strike:
            slope += sign * qty
        elif leg.option_type == "PE" and spot < leg.strike:
            slope -= sign * qty
    return slope


def _find_breakevens(legs: list[OptionLeg], min_k: float, max_k: float) -> list[float]:
    """Find exact piecewise-linear zero crossings of the expiry payoff."""
    strikes = sorted({leg.strike for leg in legs})
    low_bound = max(0.01, min_k * 0.25)
    high_bound = max_k * 2.0
    breakpoints = sorted({low_bound, *strikes, high_bound})

    breakevens: list[float] = []
    for i in range(len(breakpoints) - 1):
        x1, x2 = breakpoints[i], breakpoints[i + 1]
        y1, y2 = _expiry_payoff_at(legs, x1), _expiry_payoff_at(legs, x2)
        if abs(y1) < 1e-6:
            if low_bound < x1 < high_bound:
                breakevens.append(round(x1, 2))
            continue
        if (y1 < 0 < y2) or (y1 > 0 > y2):
            root = x1 - y1 * (x2 - x1) / (y2 - y1)
            breakevens.append(round(root, 2))

    deduped: list[float] = []
    for b in sorted(breakevens):
        if not deduped or abs(b - deduped[-1]) > 0.05:
            deduped.append(b)
    return deduped


def _lognormal_prob_above(spot: float, target: float, t_years: float, iv: float, rate: float) -> float:
    if target <= 0:
        return 1.0
    if t_years <= 0 or iv <= 0:
        return 1.0 if spot > target else 0.0
    sigma = max(iv, 0.05)
    d2 = (math.log(spot / target) + (rate - 0.5 * sigma * sigma) * t_years) / (
        sigma * math.sqrt(t_years)
    )
    return _norm_cdf(d2)


def _compute_pop_from_breakevens(
    breakevens: list[float],
    payoff_fn,
    spot: float,
    min_k: float,
    max_k: float,
    dte: int,
    atm_iv: float,
    rate: float = DEFAULT_RISK_FREE_RATE,
) -> float:
    t_years = max(dte, 1) / 365.0
    boundaries = [0.0, *breakevens, float("inf")]
    pop = 0.0
    for i in range(len(boundaries) - 1):
        lo, hi = boundaries[i], boundaries[i + 1]
        if hi == float("inf"):
            probe = max(lo * 1.05, max_k * 1.15, spot * 1.05)
        elif lo == 0.0:
            probe = min(hi * 0.95, min_k * 0.85, spot * 0.95)
        else:
            probe = 0.5 * (lo + hi)

        if payoff_fn(probe) > 0:
            p_lo = 1.0 if lo <= 0.0 else _lognormal_prob_above(spot, lo, t_years, atm_iv, rate)
            p_hi = 0.0 if hi == float("inf") else _lognormal_prob_above(spot, hi, t_years, atm_iv, rate)
            pop += max(0.0, p_lo - p_hi)

    return round(min(max(pop * 100.0, 1.0), 99.0), 1)


def _estimate_margin_inr(
    legs: list[OptionLeg],
    spot: float,
    max_loss_inr: float | None,
    net_cashflow_inr: float,
    is_calendar: bool = False,
) -> float:
    has_eq = any(leg.option_type == "EQ" for leg in legs)
    has_fut = any(leg.option_type == "FUT" for leg in legs)
    if has_eq:
        eq_leg = next(leg for leg in legs if leg.option_type == "EQ")
        eq_val = spot * eq_leg.lots * eq_leg.lot_size
        return round(eq_val + max(-net_cashflow_inr, 0.0), 0)
    if has_fut:
        fut_leg = next(leg for leg in legs if leg.option_type == "FUT")
        return round(spot * fut_leg.lots * fut_leg.lot_size * 0.22, 0)
    if is_calendar:
        return round(max(-net_cashflow_inr, 0.0) * 1.25, 0)

    has_short = any(leg.action == "SELL" for leg in legs)
    if not has_short:
        return round(max(-net_cashflow_inr, 0.0), 0)

    if max_loss_inr is not None and max_loss_inr > 0:
        return round(max_loss_inr * 1.05, 0)

    short_legs = [leg for leg in legs if leg.action == "SELL"]
    short_qty = max(leg.lots * leg.lot_size for leg in short_legs)
    mult = 0.24 if len(short_legs) >= 2 else 0.18
    return round(spot * short_qty * mult, 0)


def _evaluate_calendar_strategy(
    legs: list[OptionLeg],
    spot: float,
    dte: int,
    avg_iv: float,
    net_cashflow_inr: float,
) -> tuple[float | None, float | None, list[float], float, object]:
    near_expiry = min(leg.expiry for leg in legs if leg.option_type in ("CE", "PE"))
    strikes = [leg.strike for leg in legs]
    min_k, max_k = min(strikes), max(strikes)
    grid = np.linspace(max(1.0, min_k * 0.72), max_k * 1.28, 180)

    def cal_payoff(s: float) -> float:
        total = 0.0
        for leg in legs:
            sign = 1.0 if leg.action == "BUY" else -1.0
            qty = leg.lots * leg.lot_size
            val = leg_value_at_date(leg, s, near_expiry, DEFAULT_RISK_FREE_RATE)
            total += sign * (val - leg.premium) * qty
        return total

    vals = np.array([cal_payoff(float(s)) for s in grid], dtype=float)
    max_profit_inr = round(float(np.max(vals)), 2)
    worst = float(np.min(vals))
    max_loss_inr = round(abs(min(worst, 0.0)), 2)

    breakevens: list[float] = []
    for i in range(len(grid) - 1):
        y1, y2 = float(vals[i]), float(vals[i + 1])
        if (y1 < 0 < y2) or (y1 > 0 > y2):
            root = float(grid[i]) - y1 * (float(grid[i + 1]) - float(grid[i])) / (y2 - y1)
            breakevens.append(round(root, 2))

    pop_pct = _compute_pop_from_breakevens(
        breakevens,
        cal_payoff,
        spot,
        min_k,
        max_k,
        dte,
        max(avg_iv, 0.12),
    )
    return max_profit_inr, max_loss_inr, breakevens, pop_pct, near_expiry


def evaluate_custom_strategy(
    name: str,
    bias: BiasLabel,
    legs: list[OptionLeg],
    spot: float,
    dte: int,
    rationale: str = "",
    is_primary: bool = False,
) -> OptionStrategy:
    """Evaluate payoff bounds, breakevens, PoP, margin, and net Greeks for any leg list."""
    if not legs:
        raise ValueError("Strategy must contain at least one OptionLeg")

    # Option premium cashflow at entry (FUT/EQ don't pay/collect option premium upfront)
    net_cashflow_inr = sum(
        (-leg.premium if leg.action == "BUY" else leg.premium) * leg.lots * leg.lot_size
        for leg in legs
        if leg.option_type in ("CE", "PE")
    )
    base_qty = legs[0].lots * legs[0].lot_size
    net_debit_credit_per_share = round(-net_cashflow_inr / max(base_qty, 1), 2)

    opt_expiries = {leg.expiry for leg in legs if leg.option_type in ("CE", "PE")}
    is_calendar = len(opt_expiries) > 1
    avg_iv = sum(leg.iv for leg in legs) / len(legs)

    if is_calendar:
        max_profit_inr, max_loss_inr, breakevens, pop_pct, eval_expiry = _evaluate_calendar_strategy(
            legs, spot, dte, avg_iv, net_cashflow_inr
        )
    else:
        eval_expiry = min(leg.expiry for leg in legs)
        strikes = sorted({leg.strike for leg in legs})
        min_k = min(strikes)
        max_k = max(strikes)
        eval_points = sorted({0.0, min_k * 0.6, *strikes, spot, max_k * 1.4})
        payoffs = [_expiry_payoff_at(legs, p) for p in eval_points]

        right_slope = _payoff_slope_above(legs, max_k + 1.0)
        max_profit_inr = None if right_slope > 1e-6 else round(max(payoffs), 2)
        if right_slope < -1e-6:
            max_loss_inr = None
        else:
            worst = min(payoffs)
            max_loss_inr = round(abs(min(worst, 0.0)), 2)

        breakevens = _find_breakevens(legs, min_k, max_k)
        pop_pct = _compute_pop_from_breakevens(
            breakevens,
            lambda p: _expiry_payoff_at(legs, p),
            spot,
            min_k,
            max_k,
            dte,
            max(avg_iv, 0.12),
        )

    risk_reward: float | None = None
    if max_profit_inr is not None and max_loss_inr is not None and max_loss_inr > 0:
        risk_reward = round(max_profit_inr / max_loss_inr, 2)

    net_delta = 0.0
    net_theta_inr = 0.0
    net_vega_inr = 0.0
    for leg in legs:
        sign = 1.0 if leg.action == "BUY" else -1.0
        qty = leg.lots * leg.lot_size
        net_delta += sign * leg.delta * leg.lots
        net_theta_inr += sign * leg.theta * qty
        net_vega_inr += sign * leg.vega * qty

    est_margin_inr = _estimate_margin_inr(
        legs, spot, max_loss_inr, net_cashflow_inr, is_calendar=is_calendar
    )

    meta_key = _META_ALIASES.get(name, name)
    meta_spec = STRATEGY_META.get(meta_key)

    return OptionStrategy(
        name=name,
        bias=bias,
        rationale=rationale,
        legs=legs,
        net_debit_credit_per_share=net_debit_credit_per_share,
        net_cashflow_inr=round(net_cashflow_inr, 2),
        max_profit_inr=max_profit_inr,
        max_loss_inr=max_loss_inr,
        breakevens=breakevens,
        pop_pct=pop_pct,
        risk_reward=risk_reward,
        net_delta=round(net_delta, 3),
        net_theta_inr=round(net_theta_inr, 2),
        net_vega_inr=round(net_vega_inr, 2),
        est_margin_inr=est_margin_inr,
        is_primary=is_primary,
        category=meta_spec.category if meta_spec else "Directional",
        market_view=meta_spec.market_view if meta_spec else bias,
        how_it_works=meta_spec.how_it_works if meta_spec else rationale,
        typical_pop=meta_spec.typical_pop if meta_spec else f"~{pop_pct:.0f}%",
        risk_reward_shape=meta_spec.risk_reward_shape if meta_spec else "",
        eval_expiry=eval_expiry,
        warnings=list(meta_spec.warnings) if meta_spec else [],
    )


def _size_lots_for_risk(
    sample_strategy: OptionStrategy,
    max_risk_inr: float,
) -> int:
    if sample_strategy.max_loss_inr is None or sample_strategy.max_loss_inr <= 0:
        return 1
    lots = int(max_risk_inr // sample_strategy.max_loss_inr)
    return max(1, min(lots, 10))


def _build_sized_strategy(
    name: str,
    bias: BiasLabel,
    chain: OptionChain,
    meta: StockMeta,
    contract_actions: list[tuple[OptionContract, str]],
    rationale: str,
    max_risk_inr: float,
    is_primary: bool,
) -> OptionStrategy:
    unit_legs = [leg_from_contract(c, act, 1, meta.lot_size) for c, act in contract_actions]
    unit_eval = evaluate_custom_strategy(name, bias, unit_legs, chain.spot, chain.dte, rationale)
    lots = _size_lots_for_risk(unit_eval, max_risk_inr)
    sized_legs = [leg_from_contract(c, act, lots, meta.lot_size) for c, act in contract_actions]
    return evaluate_custom_strategy(
        name, bias, sized_legs, chain.spot, chain.dte, rationale, is_primary=is_primary
    )


def _build_two_leg_strategy(
    name: str,
    bias: BiasLabel,
    chain: OptionChain,
    meta: StockMeta,
    spec1: tuple[str, str, float],
    spec2: tuple[str, str, float],
    rationale: str,
    max_risk_inr: float,
    is_primary: bool,
) -> OptionStrategy | None:
    act1, type1, target_k1 = spec1
    act2, type2, target_k2 = spec2
    c1 = _find_contract(chain, target_k1, type1)
    c2 = _find_contract(chain, target_k2, type2)
    if c1 is None or c2 is None or c1.strike == c2.strike:
        return None
    return _build_sized_strategy(
        name, bias, chain, meta, [(c1, act1), (c2, act2)], rationale, max_risk_inr, is_primary
    )


def score_strategy_fit(
    strategy: OptionStrategy,
    stock_bias: BiasLabel,
    conviction_score: float,
    derivatives: DerivativesSnapshot,
    dte: int,
    adx14: float = 20.0,
    days_to_earnings: int | None = None,
    capital_inr: float = 500_000.0,
    chop14: float = 50.0,
    efficiency_ratio: float = 0.30,
    entry_trigger: str = "Trend Continuation",
) -> float:
    """Score how well `strategy` fits the underlying's trend, IV regime, PoP, R:R, and capital (0–100)."""
    is_expiry_scalp = "Expiry-Day" in strategy.name
    is_short_vol = strategy.name in ("Short Straddle", "Short Strangle", "Iron Condor", "Iron Fly (Butterfly)")
    is_long_vol = strategy.name in ("Long Straddle", "Long Strangle")
    is_calendar = strategy.name == "Calendar Spread"
    is_futures = strategy.name in ("Long Futures", "Short Futures")
    is_credit = strategy.net_cashflow_inr > 0
    is_naked = strategy.max_loss_inr is None and not is_futures and strategy.name != "Covered Call"

    # 1. Directional & Market-Regime Fit (0–35)
    if is_expiry_scalp:
        dir_fit = 20.0 if dte <= 2 else 6.0
    elif strategy.bias == "Neutral":
        if is_long_vol:
            dir_fit = 24.0 if derivatives.iv_regime == "Low" else 14.0
            if days_to_earnings is not None and 2 <= days_to_earnings <= 10:
                dir_fit = min(32.0, dir_fit + 8.0)
        elif is_calendar:
            dir_fit = 26.0 if adx14 < 24.0 and derivatives.iv_regime != "High" else 16.0
        else:
            # Iron Condor / Iron Fly / Short Strangle / Short Straddle
            if stock_bias == "Neutral" or adx14 < 22.0:
                dir_fit = 32.0 if strategy.name == "Iron Condor" else 28.0
            elif adx14 < 28.0:
                dir_fit = 20.0
            else:
                dir_fit = 11.0
    elif strategy.bias == stock_bias:
        base = 33.0 if conviction_score >= 70.0 else (29.0 if conviction_score >= 60.0 else 23.0)
        if strategy.name == "Protective Put" and stock_bias == "Bullish":
            base = 22.0  # hedge rather than primary profit engine
        elif is_futures and conviction_score < 68.0:
            base = 22.0
        dir_fit = base
    elif stock_bias == "Neutral":
        dir_fit = 16.0
    else:
        # Opposite bias (e.g., Bear Put Spread on a Strong Buy stock)
        dir_fit = 4.0

    # 2. Volatility / IV Edge (0–20)
    iv_reg = derivatives.iv_regime
    if is_futures or strategy.name in ("Covered Call", "Protective Put"):
        if strategy.name == "Covered Call":
            iv_fit = 19.0 if iv_reg == "High" else (16.0 if iv_reg == "Normal" else 11.0)
        elif strategy.name == "Protective Put":
            iv_fit = 18.0 if iv_reg == "Low" else (14.0 if iv_reg == "Normal" else 9.0)
        else:
            iv_fit = 15.0
    elif is_long_vol or is_calendar or (not is_credit):
        iv_fit = 20.0 if iv_reg == "Low" else (15.0 if iv_reg == "Normal" else 8.0)
    else:
        iv_fit = 20.0 if iv_reg == "High" else (15.0 if iv_reg == "Normal" else 7.0)

    # 3. Probability of Profit (0–20)
    pop_fit = min(20.0, max(2.0, (strategy.pop_pct / 75.0) * 20.0))

    # 4. Risk / Reward & Defined-Risk Quality (0–15)
    if is_naked:
        rr_fit = 4.0
    elif is_futures:
        rr_fit = 11.0 if conviction_score >= 72.0 else 7.0
    elif strategy.max_profit_inr is None and strategy.max_loss_inr is not None:
        # Convex defined-loss long call / long put / protective equity
        rr_fit = 13.0 if strategy.pop_pct >= 30.0 else 11.0
    elif strategy.risk_reward is not None:
        if strategy.risk_reward >= 1.8:
            rr_fit = 15.0
        elif strategy.risk_reward >= 1.1:
            rr_fit = 13.0
        elif strategy.risk_reward >= 0.7:
            rr_fit = 11.0
        elif strategy.risk_reward >= 0.45:
            rr_fit = 9.0
        else:
            rr_fit = 7.0
    else:
        rr_fit = 10.0

    # 5. Capital Efficiency & Event Safety (0–10)
    cap_fit = 6.0 if strategy.est_margin_inr <= 0.5 * capital_inr else (4.0 if strategy.est_margin_inr <= capital_inr else 0.0)
    safety_fit = 4.0
    if is_expiry_scalp and dte > 2:
        safety_fit = 0.0
    elif is_short_vol and days_to_earnings is not None and 0 <= days_to_earnings <= 5:
        safety_fit = 0.0

    total = dir_fit + iv_fit + pop_fit + rr_fit + cap_fit + safety_fit

    # 6. CHOP / ER & Entry Trigger Regime Modifier
    is_range_short_vol = strategy.name in (
        "Iron Condor",
        "Iron Fly (Butterfly)",
        "Short Strangle",
        "Short Straddle",
    )
    if chop14 >= 60.0 or efficiency_ratio < 0.18:
        if is_range_short_vol or is_calendar:
            total += 6.0
        elif strategy.bias == stock_bias and stock_bias in ("Bullish", "Bearish"):
            total -= 5.0
    elif chop14 < 42.0 and efficiency_ratio >= 0.30:
        if strategy.bias == stock_bias and stock_bias in ("Bullish", "Bearish"):
            total += 3.0
        elif is_range_short_vol:
            total -= 4.0

    if entry_trigger in ("Impulse Breakout", "HA Pullback") and strategy.bias == stock_bias and stock_bias in ("Bullish", "Bearish"):
        total += 3.0

    return round(max(0.0, min(100.0, total)), 1)


def build_option_strategies(
    meta: StockMeta,
    chain: OptionChain,
    bias: BiasLabel,
    derivatives: DerivativesSnapshot,
    max_risk_inr: float = 25000.0,
    *,
    include_futures: bool = False,
    futures_lots: int = 1,
    conviction_score: float = 70.0,
    adx14: float = 22.0,
    days_to_earnings: int | None = None,
    capital_inr: float = 500_000.0,
    chop14: float = 50.0,
    efficiency_ratio: float = 0.30,
    entry_trigger: str = "Trend Continuation",
) -> list[OptionStrategy]:
    """Generate 2–4 IV-regime-aware option (and high-conviction futures) strategies."""
    if not chain.contracts:
        return []

    strikes = sorted({c.strike for c in chain.contracts})
    atm = min(strikes, key=lambda k: abs(k - chain.spot))
    step = meta.strike_step
    high_iv = derivatives.iv_regime == "High"
    strategies: list[OptionStrategy] = []

    if bias == "Bullish":
        target_call_short = max(atm + 2 * step, min(derivatives.call_wall, atm + 4 * step))
        bcs = _build_two_leg_strategy(
            name="Bull Call Spread",
            bias="Bullish",
            chain=chain,
            meta=meta,
            spec1=("BUY", "CE", atm),
            spec2=("SELL", "CE", target_call_short),
            rationale=(
                f"Caps upside cost by selling {target_call_short:g} CE near the Call OI wall "
                f"while capturing directional move above {atm:g}."
            ),
            max_risk_inr=max_risk_inr,
            is_primary=not high_iv,
        )

        short_put_target = min(atm - step, max(derivatives.put_wall, atm - 3 * step))
        bps = _build_two_leg_strategy(
            name="Bull Put Spread",
            bias="Bullish",
            chain=chain,
            meta=meta,
            spec1=("SELL", "PE", short_put_target),
            spec2=("BUY", "PE", short_put_target - 2 * step),
            rationale=(
                f"Monetizes elevated IV and Put OI support near {short_put_target:g} with "
                "defined downside protection."
            ),
            max_risk_inr=max_risk_inr,
            is_primary=high_iv,
        )

        strategies.extend(s for s in ([bps, bcs] if high_iv else [bcs, bps]) if s is not None)

        atm_ce = _find_contract(chain, atm, "CE")
        if atm_ce is not None:
            strategies.append(
                _build_sized_strategy(
                    "Long Call",
                    "Bullish",
                    chain,
                    meta,
                    [(atm_ce, "BUY")],
                    "Uncapped upside convex play for strong momentum breakouts.",
                    max_risk_inr,
                    is_primary=False,
                )
            )

    elif bias == "Bearish":
        target_put_short = min(atm - 2 * step, max(derivatives.put_wall, atm - 4 * step))
        bps_bear = _build_two_leg_strategy(
            name="Bear Put Spread",
            bias="Bearish",
            chain=chain,
            meta=meta,
            spec1=("BUY", "PE", atm),
            spec2=("SELL", "PE", target_put_short),
            rationale=(
                f"Lowers put debit by selling {target_put_short:g} PE near Put OI support "
                "for defined-risk downside participation."
            ),
            max_risk_inr=max_risk_inr,
            is_primary=not high_iv,
        )

        short_call_target = max(atm + step, min(derivatives.call_wall, atm + 3 * step))
        bcs_bear = _build_two_leg_strategy(
            name="Bear Call Spread",
            bias="Bearish",
            chain=chain,
            meta=meta,
            spec1=("SELL", "CE", short_call_target),
            spec2=("BUY", "CE", short_call_target + 2 * step),
            rationale=(
                f"Collects credit below Call OI resistance at {short_call_target:g} with "
                "defined risk if trend stays capped."
            ),
            max_risk_inr=max_risk_inr,
            is_primary=high_iv,
        )

        strategies.extend(
            s for s in ([bcs_bear, bps_bear] if high_iv else [bps_bear, bcs_bear]) if s is not None
        )

        atm_pe = _find_contract(chain, atm, "PE")
        if atm_pe is not None:
            strategies.append(
                _build_sized_strategy(
                    "Long Put",
                    "Bearish",
                    chain,
                    meta,
                    [(atm_pe, "BUY")],
                    "Convex bearish downside play with capped premium risk.",
                    max_risk_inr,
                    is_primary=False,
                )
            )

    else:
        sp_target = min(atm - 2 * step, max(derivatives.put_wall, atm - 3 * step))
        lp_target = sp_target - 2 * step
        sc_target = max(atm + 2 * step, min(derivatives.call_wall, atm + 3 * step))
        lc_target = sc_target + 2 * step

        sp = _find_contract(chain, sp_target, "PE")
        lp = _find_contract(chain, lp_target, "PE")
        sc = _find_contract(chain, sc_target, "CE")
        lc = _find_contract(chain, lc_target, "CE")

        if sp and lp and sc and lc and lp.strike < sp.strike < sc.strike < lc.strike:
            strategies.append(
                _build_sized_strategy(
                    "Iron Condor",
                    "Neutral",
                    chain,
                    meta,
                    [(lp, "BUY"), (sp, "SELL"), (sc, "SELL"), (lc, "BUY")],
                    f"Range-bound theta strategy anchored between {sp.strike:g} PE and {sc.strike:g} CE.",
                    max_risk_inr,
                    is_primary=True,
                )
            )

        bps_alt = _build_two_leg_strategy(
            name="Bull Put Spread",
            bias="Bullish",
            chain=chain,
            meta=meta,
            spec1=("SELL", "PE", atm - 2 * step),
            spec2=("BUY", "PE", atm - 4 * step),
            rationale="Conservative OTM credit spread with cushion below current spot.",
            max_risk_inr=max_risk_inr,
            is_primary=len(strategies) == 0,
        )
        if bps_alt:
            strategies.append(bps_alt)

    if include_futures and bias in ("Bullish", "Bearish"):
        fut_px = chain.futures_price or round(
            chain.spot * (1.0 + DEFAULT_RISK_FREE_RATE * chain.dte / 365.0), 2
        )
        lots = max(int(futures_lots), 1)
        fut_leg = _synthetic_linear_leg(
            "BUY" if bias == "Bullish" else "SELL",
            "FUT",
            fut_px,
            chain,
            meta,
            lots=lots,
        )
        strategies.append(
            evaluate_custom_strategy(
                "Long Futures" if bias == "Bullish" else "Short Futures",
                bias,
                [fut_leg],
                chain.spot,
                chain.dte,
                f"{lots} lot(s) directional {meta.symbol} monthly futures at ₹{fut_px:,.1f} (strict SL required).",
                is_primary=False,
            )
        )

    for s in strategies:
        s.fit_score = score_strategy_fit(
            s,
            stock_bias=bias,
            conviction_score=conviction_score,
            derivatives=derivatives,
            dte=chain.dte,
            adx14=adx14,
            days_to_earnings=days_to_earnings,
            capital_inr=capital_inr,
            chop14=chop14,
            efficiency_ratio=efficiency_ratio,
            entry_trigger=entry_trigger,
        )

    if strategies and not any(s.is_primary for s in strategies):
        strategies[0].is_primary = True

    return strategies


def _synthetic_linear_leg(
    action: str,
    leg_type: str,
    price: float,
    chain: OptionChain,
    meta: StockMeta,
    lots: int = 1,
) -> OptionLeg:
    return OptionLeg(
        action=action,  # type: ignore[arg-type]
        option_type=leg_type,  # type: ignore[arg-type]
        strike=round(price, 2),
        expiry=chain.expiry,
        premium=round(price, 2),
        lots=max(int(lots), 1),
        lot_size=meta.lot_size,
        iv=0.22,
        delta=1.0,
        gamma=0.0,
        theta=0.0,
        vega=0.0,
    )


def build_strategy_catalog(
    meta: StockMeta,
    chain: OptionChain,
    derivatives: DerivativesSnapshot,
    max_risk_inr: float = 25000.0,
    *,
    stock_bias: BiasLabel = "Neutral",
    conviction_score: float = 65.0,
    adx14: float = 22.0,
    days_to_earnings: int | None = None,
    capital_inr: float = 500_000.0,
    chop14: float = 50.0,
    efficiency_ratio: float = 0.30,
    entry_trigger: str = "Trend Continuation",
) -> list[OptionStrategy]:
    """Construct all 18 F&O strategies from the user's catalog for `meta` and `chain`."""
    if not chain.contracts:
        return []

    strikes = sorted({c.strike for c in chain.contracts})
    atm = min(strikes, key=lambda k: abs(k - chain.spot))
    step = meta.strike_step
    fut_px = chain.futures_price or round(chain.spot * (1.0 + DEFAULT_RISK_FREE_RATE * chain.dte / 365.0), 2)

    catalog: list[OptionStrategy] = []

    # 1. Long Futures & 2. Short Futures
    catalog.append(
        evaluate_custom_strategy(
            "Long Futures",
            "Bullish",
            [_synthetic_linear_leg("BUY", "FUT", fut_px, chain, meta)],
            chain.spot,
            chain.dte,
            f"1x long {meta.symbol} monthly futures at ₹{fut_px:,.1f} ({meta.lot_size}/lot).",
        )
    )
    catalog.append(
        evaluate_custom_strategy(
            "Short Futures",
            "Bearish",
            [_synthetic_linear_leg("SELL", "FUT", fut_px, chain, meta)],
            chain.spot,
            chain.dte,
            f"1x short {meta.symbol} monthly futures at ₹{fut_px:,.1f} ({meta.lot_size}/lot).",
        )
    )

    # 3. Long Call (OTM) & 4. Long Put (OTM)
    otm_ce = _find_contract(chain, atm + step, "CE")
    if otm_ce:
        catalog.append(
            _build_sized_strategy(
                "Long Call (OTM)",
                "Bullish",
                chain,
                meta,
                [(otm_ce, "BUY")],
                f"Low-cost convex upside play buying {otm_ce.strike:g} CE.",
                max_risk_inr,
                is_primary=False,
            )
        )
    otm_pe = _find_contract(chain, atm - step, "PE")
    if otm_pe:
        catalog.append(
            _build_sized_strategy(
                "Long Put (OTM)",
                "Bearish",
                chain,
                meta,
                [(otm_pe, "BUY")],
                f"Low-cost convex downside play buying {otm_pe.strike:g} PE.",
                max_risk_inr,
                is_primary=False,
            )
        )

    # 5. Covered Call & 6. Protective Put
    cc_ce = _find_contract(chain, max(atm + 2 * step, min(derivatives.call_wall, atm + 3 * step)), "CE")
    if cc_ce:
        catalog.append(
            evaluate_custom_strategy(
                "Covered Call",
                "Bullish",
                [
                    _synthetic_linear_leg("BUY", "EQ", chain.spot, chain, meta),
                    leg_from_contract(cc_ce, "SELL", 1, meta.lot_size),
                ],
                chain.spot,
                chain.dte,
                f"Hold {meta.lot_size} {meta.symbol} shares & sell {cc_ce.strike:g} CE for yield.",
            )
        )
    pp_pe = _find_contract(chain, min(atm - step, max(derivatives.put_wall, atm - 2 * step)), "PE")
    if pp_pe:
        catalog.append(
            evaluate_custom_strategy(
                "Protective Put",
                "Bullish",
                [
                    _synthetic_linear_leg("BUY", "EQ", chain.spot, chain, meta),
                    leg_from_contract(pp_pe, "BUY", 1, meta.lot_size),
                ],
                chain.spot,
                chain.dte,
                f"Hold {meta.lot_size} {meta.symbol} shares & hedge downside below {pp_pe.strike:g} PE.",
            )
        )

    # 7–10. Debit & Credit Vertical Spreads
    for s in (
        _build_two_leg_strategy(
            "Bull Call Spread (Debit)",
            "Bullish",
            chain,
            meta,
            ("BUY", "CE", atm),
            ("SELL", "CE", atm + 2 * step),
            f"Defined-risk bullish spread: Buy {atm:g} CE, Sell {atm + 2 * step:g} CE.",
            max_risk_inr,
            False,
        ),
        _build_two_leg_strategy(
            "Bear Put Spread (Debit)",
            "Bearish",
            chain,
            meta,
            ("BUY", "PE", atm),
            ("SELL", "PE", atm - 2 * step),
            f"Defined-risk bearish spread: Buy {atm:g} PE, Sell {atm - 2 * step:g} PE.",
            max_risk_inr,
            False,
        ),
        _build_two_leg_strategy(
            "Bull Put Spread (Credit)",
            "Bullish",
            chain,
            meta,
            ("SELL", "PE", atm - step),
            ("BUY", "PE", atm - 3 * step),
            f"High-PoP bullish credit spread above {atm - step:g} PE.",
            max_risk_inr,
            False,
        ),
        _build_two_leg_strategy(
            "Bear Call Spread (Credit)",
            "Bearish",
            chain,
            meta,
            ("SELL", "CE", atm + step),
            ("BUY", "CE", atm + 3 * step),
            f"High-PoP bearish credit spread capped below {atm + step:g} CE.",
            max_risk_inr,
            False,
        ),
    ):
        if s:
            catalog.append(s)

    # 11. Long Straddle & 12. Long Strangle
    atm_ce = _find_contract(chain, atm, "CE")
    atm_pe = _find_contract(chain, atm, "PE")
    if atm_ce and atm_pe:
        catalog.append(
            _build_sized_strategy(
                "Long Straddle",
                "Neutral",
                chain,
                meta,
                [(atm_ce, "BUY"), (atm_pe, "BUY")],
                f"Volatility breakout play buying ATM {atm:g} CE + PE.",
                max_risk_inr,
                False,
            )
        )

    strangle_ce = _find_contract(chain, atm + 2 * step, "CE")
    strangle_pe = _find_contract(chain, atm - 2 * step, "PE")
    if strangle_ce and strangle_pe:
        catalog.append(
            _build_sized_strategy(
                "Long Strangle",
                "Neutral",
                chain,
                meta,
                [(strangle_ce, "BUY"), (strangle_pe, "BUY")],
                f"Lower-cost volatility breakout buying {strangle_pe.strike:g} PE & {strangle_ce.strike:g} CE.",
                max_risk_inr,
                False,
            )
        )

    # 13. Short Straddle & 14. Short Strangle
    if atm_ce and atm_pe:
        catalog.append(
            evaluate_custom_strategy(
                "Short Straddle",
                "Neutral",
                [leg_from_contract(atm_ce, "SELL", 1, meta.lot_size), leg_from_contract(atm_pe, "SELL", 1, meta.lot_size)],
                chain.spot,
                chain.dte,
                f"Theta harvest selling ATM {atm:g} CE + PE (uncapped risk).",
            )
        )
    if strangle_ce and strangle_pe:
        catalog.append(
            evaluate_custom_strategy(
                "Short Strangle",
                "Neutral",
                [leg_from_contract(strangle_ce, "SELL", 1, meta.lot_size), leg_from_contract(strangle_pe, "SELL", 1, meta.lot_size)],
                chain.spot,
                chain.dte,
                f"High-PoP range play selling {strangle_pe.strike:g} PE & {strangle_ce.strike:g} CE.",
            )
        )

    # 15. Iron Condor & 16. Iron Fly (Butterfly)
    ic_lp = _find_contract(chain, atm - 4 * step, "PE")
    ic_sp = _find_contract(chain, atm - 2 * step, "PE")
    ic_sc = _find_contract(chain, atm + 2 * step, "CE")
    ic_lc = _find_contract(chain, atm + 4 * step, "CE")
    if ic_lp and ic_sp and ic_sc and ic_lc and ic_lp.strike < ic_sp.strike < ic_sc.strike < ic_lc.strike:
        catalog.append(
            _build_sized_strategy(
                "Iron Condor",
                "Neutral",
                chain,
                meta,
                [(ic_lp, "BUY"), (ic_sp, "SELL"), (ic_sc, "SELL"), (ic_lc, "BUY")],
                f"Defined-risk range play short {ic_sp.strike:g} PE / {ic_sc.strike:g} CE with protective wings.",
                max_risk_inr,
                False,
            )
        )

    if ic_lp and atm_pe and atm_ce and ic_lc and ic_lp.strike < atm_pe.strike <= atm_ce.strike < ic_lc.strike:
        catalog.append(
            _build_sized_strategy(
                "Iron Fly (Butterfly)",
                "Neutral",
                chain,
                meta,
                [(ic_lp, "BUY"), (atm_pe, "SELL"), (atm_ce, "SELL"), (ic_lc, "BUY")],
                f"Pinning strategy short ATM {atm:g} CE+PE with wings at {ic_lp.strike:g}/{ic_lc.strike:g}.",
                max_risk_inr,
                False,
            )
        )

    # 17. Calendar Spread (Sell near ATM CE, Buy next monthly ATM CE)
    if atm_ce:
        far_exp = next_positional_expiry(chain.expiry + timedelta(days=7), min_dte=7)
        far_dte = max((far_exp - chain.expiry).days + chain.dte, chain.dte + 21)
        far_bs = bs_price_and_greeks(
            spot=chain.spot,
            strike=atm_ce.strike,
            t_years=far_dte / 365.0,
            rate=DEFAULT_RISK_FREE_RATE,
            iv=max(atm_ce.iv, 0.14),
            option_type="CE",
        )
        far_leg = OptionLeg(
            action="BUY",
            option_type="CE",
            strike=atm_ce.strike,
            expiry=far_exp,
            premium=round(far_bs.price, 2),
            lots=1,
            lot_size=meta.lot_size,
            iv=atm_ce.iv,
            delta=round(far_bs.delta, 4),
            gamma=round(far_bs.gamma, 6),
            theta=round(far_bs.theta, 4),
            vega=round(far_bs.vega, 4),
        )
        catalog.append(
            evaluate_custom_strategy(
                "Calendar Spread",
                "Neutral",
                [leg_from_contract(atm_ce, "SELL", 1, meta.lot_size), far_leg],
                chain.spot,
                chain.dte,
                f"Sell {chain.expiry.strftime('%d %b')} {atm_ce.strike:g} CE & buy {far_exp.strftime('%d %b')} {atm_ce.strike:g} CE.",
            )
        )

    # 18. Expiry-Day Option Selling / Scalping (modeled with ~6h / 0.25 DTE remaining)
    exp_ce = _find_contract(chain, atm + step, "CE")
    exp_pe = _find_contract(chain, atm - step, "PE")
    if exp_ce and exp_pe:
        t_intraday = 0.25 / 365.0
        ce_bs = bs_price_and_greeks(chain.spot, exp_ce.strike, t_intraday, DEFAULT_RISK_FREE_RATE, max(exp_ce.iv, 0.16), "CE")
        pe_bs = bs_price_and_greeks(chain.spot, exp_pe.strike, t_intraday, DEFAULT_RISK_FREE_RATE, max(exp_pe.iv, 0.16), "PE")
        exp_legs = [
            OptionLeg("SELL", "CE", exp_ce.strike, chain.expiry, round(max(ce_bs.price, 0.5), 2), 1, meta.lot_size, exp_ce.iv, round(ce_bs.delta, 4), round(ce_bs.gamma, 6), round(ce_bs.theta, 4), round(ce_bs.vega, 4)),
            OptionLeg("SELL", "PE", exp_pe.strike, chain.expiry, round(max(pe_bs.price, 0.5), 2), 1, meta.lot_size, exp_pe.iv, round(pe_bs.delta, 4), round(pe_bs.gamma, 6), round(pe_bs.theta, 4), round(pe_bs.vega, 4)),
        ]
        catalog.append(
            evaluate_custom_strategy(
                "Expiry-Day Option Selling / Scalping",
                "Neutral",
                exp_legs,
                chain.spot,
                1,
                f"Intraday 0-DTE theta/gamma scalp selling {exp_pe.strike:g} PE & {exp_ce.strike:g} CE.",
            )
        )

    for strat in catalog:
        strat.fit_score = score_strategy_fit(
            strat,
            stock_bias=stock_bias,
            conviction_score=conviction_score,
            derivatives=derivatives,
            dte=1 if "Expiry-Day" in strat.name else chain.dte,
            adx14=adx14,
            days_to_earnings=days_to_earnings,
            capital_inr=capital_inr,
            chop14=chop14,
            efficiency_ratio=efficiency_ratio,
            entry_trigger=entry_trigger,
        )
    catalog.sort(key=lambda s: s.fit_score, reverse=True)
    return catalog
