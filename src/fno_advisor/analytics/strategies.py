"""Positional option strategy builder, payoff evaluator, breakevens, and PoP calculator."""

from __future__ import annotations

import math

import numpy as np

from fno_advisor.analytics.black_scholes import DEFAULT_RISK_FREE_RATE, _norm_cdf
from fno_advisor.models import (
    BiasLabel,
    DerivativesSnapshot,
    OptionChain,
    OptionContract,
    OptionLeg,
    OptionStrategy,
    StockMeta,
)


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
        if leg.option_type == "CE" and spot >= leg.strike:
            slope += sign * qty
        elif leg.option_type == "PE" and spot < leg.strike:
            slope -= sign * qty
    return slope


def _find_breakevens(legs: list[OptionLeg], min_k: float, max_k: float) -> list[float]:
    """Find exact piecewise-linear zero crossings of the expiry payoff."""
    strikes = sorted({leg.strike for leg in legs})
    # Include outer wings to capture slope outside lowest/highest strikes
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

    # Deduplicate close breakevens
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


def _compute_pop_pct(
    legs: list[OptionLeg],
    spot: float,
    dte: int,
    atm_iv: float,
    rate: float = DEFAULT_RISK_FREE_RATE,
) -> float:
    """Analytical Probability of Profit under lognormal expiry distribution."""
    strikes = [leg.strike for leg in legs]
    min_k = min(strikes) if strikes else spot * 0.8
    max_k = max(strikes) if strikes else spot * 1.2
    breakevens = _find_breakevens(legs, min_k, max_k)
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

        if _expiry_payoff_at(legs, probe) > 0:
            p_lo = 1.0 if lo <= 0.0 else _lognormal_prob_above(spot, lo, t_years, atm_iv, rate)
            p_hi = 0.0 if hi == float("inf") else _lognormal_prob_above(spot, hi, t_years, atm_iv, rate)
            pop += max(0.0, p_lo - p_hi)

    return round(min(max(pop * 100.0, 1.0), 99.0), 1)


def _estimate_margin_inr(
    legs: list[OptionLeg],
    spot: float,
    max_loss_inr: float | None,
    net_cashflow_inr: float,
) -> float:
    has_short = any(leg.action == "SELL" for leg in legs)
    if not has_short:
        # Pure long option(s): capital required is net debit paid
        return round(max(-net_cashflow_inr, 0.0), 0)

    if max_loss_inr is not None and max_loss_inr > 0:
        # Defined-risk credit/debit spread margin ≈ max loss + small buffer
        return round(max_loss_inr * 1.05, 0)

    # Naked short fallback SPAN estimate (~18% of notional)
    short_qty = max(leg.lots * leg.lot_size for leg in legs if leg.action == "SELL")
    return round(spot * short_qty * 0.18, 0)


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

    # Net cashflow at entry (negative = debit paid, positive = credit received)
    net_cashflow_inr = sum(
        (-leg.premium if leg.action == "BUY" else leg.premium) * leg.lots * leg.lot_size
        for leg in legs
    )
    base_qty = legs[0].lots * legs[0].lot_size
    net_debit_credit_per_share = round(-net_cashflow_inr / max(base_qty, 1), 2)

    strikes = sorted({leg.strike for leg in legs})
    min_k = min(strikes)
    max_k = max(strikes)
    eval_points = sorted({0.01, min_k * 0.6, *strikes, spot, max_k * 1.4})
    payoffs = [_expiry_payoff_at(legs, p) for p in eval_points]

    right_slope = _payoff_slope_above(legs, max_k + 1.0)

    max_profit_inr: float | None
    if right_slope > 1e-6:
        max_profit_inr = None  # Unlimited upside
    else:
        max_profit_inr = round(max(payoffs), 2)

    max_loss_inr: float | None
    if right_slope < -1e-6:
        max_loss_inr = None  # Uncapped upside loss
    else:
        worst = min(payoffs)
        max_loss_inr = round(abs(min(worst, 0.0)), 2)

    breakevens = _find_breakevens(legs, min_k, max_k)
    avg_iv = sum(leg.iv for leg in legs) / len(legs)
    pop_pct = _compute_pop_pct(legs, spot, dte, max(avg_iv, 0.12))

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

    est_margin_inr = _estimate_margin_inr(legs, spot, max_loss_inr, net_cashflow_inr)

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


def build_option_strategies(
    meta: StockMeta,
    chain: OptionChain,
    bias: BiasLabel,
    derivatives: DerivativesSnapshot,
    max_risk_inr: float = 25000.0,
) -> list[OptionStrategy]:
    """Generate 2–3 IV-regime-aware option strategies for the underlying's bias."""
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

    # Guarantee exactly one primary if strategies exist
    if strategies and not any(s.is_primary for s in strategies):
        strategies[0].is_primary = True

    return strategies
