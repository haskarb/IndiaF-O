"""Pure-Python Black-Scholes option pricing, Greeks, expiry calendar, and synthetic chains."""

from __future__ import annotations

import calendar
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np

from fno_advisor.models import (
    ChainSource,
    OptionChain,
    OptionContract,
    OptionLeg,
    OptionStrategy,
    OptionType,
    StockMeta,
)

DEFAULT_RISK_FREE_RATE = 0.065  # 6.5% India 91-day T-bill proxy


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class BSResult:
    """Black-Scholes theoretical price and per-share Greeks."""

    price: float
    delta: float
    gamma: float
    theta: float  # per calendar day
    vega: float  # per 1% (0.01) change in IV


def bs_price_and_greeks(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    iv: float,
    option_type: OptionType,
) -> BSResult:
    """Compute European Black-Scholes option price and Greeks."""
    if spot <= 0 or strike <= 0:
        return BSResult(price=0.0, delta=0.0, gamma=0.0, theta=0.0, vega=0.0)

    sigma = max(float(iv), 0.001)
    if t_years <= 0:
        intrinsic = max(spot - strike, 0.0) if option_type == "CE" else max(strike - spot, 0.0)
        if option_type == "CE":
            delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        else:
            delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
        return BSResult(price=intrinsic, delta=delta, gamma=0.0, theta=0.0, vega=0.0)

    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    discount = math.exp(-rate * t_years)
    pdf_d1 = _norm_pdf(d1)

    if option_type == "CE":
        price = spot * _norm_cdf(d1) - strike * discount * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - rate * strike * discount * _norm_cdf(d2)
        )
    else:
        price = strike * discount * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + rate * strike * discount * _norm_cdf(-d2)
        )

    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    theta_per_day = theta_annual / 365.0
    vega_per_1pct = (spot * pdf_d1 * sqrt_t) / 100.0

    return BSResult(
        price=max(price, 0.0),
        delta=delta,
        gamma=gamma,
        theta=theta_per_day,
        vega=vega_per_1pct,
    )


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    option_type: OptionType,
    fallback_iv: float = 0.22,
) -> float:
    """Invert European Black-Scholes price via bounded bisection in [0.05, 2.50]."""
    if market_price <= 0 or spot <= 0 or strike <= 0 or t_years <= 0:
        return fallback_iv

    discount = math.exp(-rate * t_years)
    intrinsic = (
        max(spot - strike * discount, 0.0)
        if option_type == "CE"
        else max(strike * discount - spot, 0.0)
    )
    if market_price <= intrinsic + 1e-4:
        return fallback_iv

    lo, hi = 0.05, 2.50
    p_lo = bs_price_and_greeks(spot, strike, t_years, rate, lo, option_type).price
    p_hi = bs_price_and_greeks(spot, strike, t_years, rate, hi, option_type).price
    if market_price <= p_lo:
        return lo
    if market_price >= p_hi:
        return hi

    for _ in range(45):
        mid = 0.5 * (lo + hi)
        p_mid = bs_price_and_greeks(spot, strike, t_years, rate, mid, option_type).price
        if abs(p_mid - market_price) < 1e-4:
            return round(mid, 4)
        if p_mid < market_price:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


def _last_tuesday_of_month(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    # Tuesday is weekday() == 1
    offset = (d.weekday() - 1) % 7
    return d - timedelta(days=offset)


def next_positional_expiry(ref_date: date | None = None, min_dte: int = 7) -> date:
    """Return the nearest NSE monthly expiry (last Tuesday) with at least `min_dte` days left."""
    today = ref_date or date.today()
    expiry = _last_tuesday_of_month(today.year, today.month)
    if (expiry - today).days < min_dte:
        if today.month == 12:
            expiry = _last_tuesday_of_month(today.year + 1, 1)
        else:
            expiry = _last_tuesday_of_month(today.year, today.month + 1)
    return expiry


def _round_to_step(value: float, step: float) -> float:
    return round(round(value / step) * step, 2)


def generate_synthetic_option_chain(
    meta: StockMeta,
    spot: float,
    hv: float,
    change_pct: float,
    trend_bias: float,
    ref_date: date | None = None,
    source: ChainSource = "bs_estimated",
    iv_multiplier: float = 1.08,
    oi_regime_bias: float = 0.0,
) -> OptionChain:
    """Generate a realistic ±10 strike Black-Scholes option chain calibrated from spot & HV.

    Used either as a fallback when NSE option chain endpoint is unreachable (`bs_estimated`)
    or in offline demo mode (`demo`).
    """
    today = ref_date or date.today()
    expiry = next_positional_expiry(today, min_dte=7)
    dte = max((expiry - today).days, 1)
    t_years = dte / 365.0

    step = meta.strike_step
    atm = _round_to_step(spot, step)
    strikes = [round(atm + i * step, 2) for i in range(-10, 11) if atm + i * step > 0]

    base_iv = max(min(hv * iv_multiplier, 0.75), 0.12)
    contracts: list[OptionContract] = []

    # Scale OI magnitude to price/lot so values feel realistic for NSE F&O
    base_oi_scale = max(80_000, int(meta.lot_size * 420))
    # Trend bias shifts put vs call OI walls & ΔOI
    directional = max(-1.0, min(1.0, trend_bias + oi_regime_bias))

    for k in strikes:
        moneyness = (k - spot) / spot  # positive for higher strikes (OTM calls / ITM puts)
        # Volatility smile + mild Indian equity put skew
        smile = 0.65 * (moneyness ** 2)
        skew = -0.18 * moneyness
        strike_iv = max(0.09, min(0.95, base_iv * (1.0 + smile + skew)))

        # Distance from ATM peaks OI at 1-3 steps OTM (call wall above spot, put wall below spot)
        dist_steps = (k - atm) / step
        ce_bell = math.exp(-0.5 * ((dist_steps - 2.0) / 2.2) ** 2) + 0.35 * math.exp(-0.5 * (dist_steps / 3.0) ** 2)
        pe_bell = math.exp(-0.5 * ((dist_steps + 2.0) / 2.2) ** 2) + 0.35 * math.exp(-0.5 * (dist_steps / 3.0) ** 2)

        put_tilt = 1.0 + 0.30 * directional
        call_tilt = 1.0 - 0.22 * directional

        ce_oi = int(base_oi_scale * ce_bell * max(0.4, call_tilt))
        pe_oi = int(base_oi_scale * pe_bell * max(0.4, put_tilt))

        # Daily ΔOI reflects buildup/short-covering consistent with trend_bias & change_pct
        ce_doi_pct = (0.04 - 0.08 * directional) * (1.0 if dist_steps >= 0 else 0.4)
        pe_doi_pct = (0.04 + 0.10 * directional) * (1.0 if dist_steps <= 0 else 0.4)
        if change_pct > 0.3 and directional > 0.15:
            pe_doi_pct = abs(pe_doi_pct) + 0.06
        elif change_pct < -0.3 and directional < -0.15:
            ce_doi_pct = abs(ce_doi_pct) + 0.06

        ce_doi = int(ce_oi * ce_doi_pct)
        pe_doi = int(pe_oi * pe_doi_pct)

        for opt_type, oi, doi, vol_mult in (
            ("CE", ce_oi, ce_doi, 0.42),
            ("PE", pe_oi, pe_doi, 0.38),
        ):
            bs = bs_price_and_greeks(
                spot=spot,
                strike=k,
                t_years=t_years,
                rate=DEFAULT_RISK_FREE_RATE,
                iv=strike_iv,
                option_type=opt_type,
            )
            ltp = round(max(bs.price, 0.05), 2)
            spread = max(0.05, round(ltp * 0.015, 2))
            contracts.append(
                OptionContract(
                    strike=k,
                    option_type=opt_type,
                    expiry=expiry,
                    ltp=ltp,
                    oi=max(oi, 100),
                    change_in_oi=doi,
                    volume=max(int(oi * vol_mult), 50),
                    iv=round(strike_iv, 4),
                    bid=round(max(ltp - spread, 0.05), 2),
                    ask=round(ltp + spread, 2),
                    delta=round(bs.delta, 4),
                    gamma=round(bs.gamma, 6),
                    theta=round(bs.theta, 4),
                    vega=round(bs.vega, 4),
                )
            )

    futures_basis = DEFAULT_RISK_FREE_RATE * (dte / 365.0) + 0.0012 * directional
    futures_price = round(spot * (1.0 + futures_basis), 2)
    futures_oi = int(base_oi_scale * 8.5)
    futures_oi_change_pct = round(directional * 4.5 + (0.8 if abs(change_pct) > 0.4 else 0.0), 2)

    return OptionChain(
        symbol=meta.symbol,
        spot=round(spot, 2),
        expiry=expiry,
        dte=dte,
        lot_size=meta.lot_size,
        contracts=contracts,
        futures_price=futures_price,
        futures_oi=futures_oi,
        futures_oi_change_pct=futures_oi_change_pct,
        source=source,
        as_of=datetime.now(),
    )


def leg_value_at_date(
    leg: OptionLeg,
    spot: float,
    eval_date: date,
    rate: float = DEFAULT_RISK_FREE_RATE,
) -> float:
    """Return theoretical per-share value of `leg` at `eval_date` for underlying price `spot`."""
    if leg.option_type in ("FUT", "EQ"):
        return float(spot)

    rem_days = max((leg.expiry - eval_date).days, 0)
    if rem_days == 0:
        return max(spot - leg.strike, 0.0) if leg.option_type == "CE" else max(leg.strike - spot, 0.0)

    return bs_price_and_greeks(
        spot=float(spot),
        strike=leg.strike,
        t_years=rem_days / 365.0,
        rate=rate,
        iv=max(leg.iv, 0.10),
        option_type=leg.option_type,
    ).price


def strategy_payoff_curve(
    strategy: OptionStrategy,
    spot_grid: np.ndarray,
    eval_dte: int,
    rate: float = DEFAULT_RISK_FREE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (expiry_pnl_inr, current_pnl_inr) across `spot_grid`."""
    expiry_pnl = np.zeros_like(spot_grid, dtype=float)
    current_pnl = np.zeros_like(spot_grid, dtype=float)

    target_expiry = strategy.eval_expiry or min(leg.expiry for leg in strategy.legs)
    eval_date = target_expiry - timedelta(days=max(eval_dte, 0))

    for leg in strategy.legs:
        sign = 1.0 if leg.action == "BUY" else -1.0
        qty = leg.lots * leg.lot_size

        exp_vals = np.array(
            [leg_value_at_date(leg, float(s), target_expiry, rate) for s in spot_grid],
            dtype=float,
        )
        expiry_pnl += sign * (exp_vals - leg.premium) * qty

        if eval_dte <= 0:
            current_pnl += sign * (exp_vals - leg.premium) * qty
        else:
            curr_vals = np.array(
                [leg_value_at_date(leg, float(s), eval_date, rate) for s in spot_grid],
                dtype=float,
            )
            current_pnl += sign * (curr_vals - leg.premium) * qty

    return expiry_pnl, current_pnl
