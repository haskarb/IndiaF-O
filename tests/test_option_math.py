"""Seam 2 tests: Black-Scholes math invariants, expiry calendar, and strategy payoff math."""

from __future__ import annotations

import math
from datetime import date

import pytest

from fno_advisor.analytics.black_scholes import (
    DEFAULT_RISK_FREE_RATE,
    bs_price_and_greeks,
    next_positional_expiry,
)
from fno_advisor.analytics.strategies import evaluate_custom_strategy
from fno_advisor.models import OptionLeg


@pytest.mark.parametrize("strike", [2400.0, 2500.0, 2600.0])
def test_put_call_parity_and_greek_bounds(strike: float) -> None:
    spot = 2500.0
    t_years = 30.0 / 365.0
    rate = DEFAULT_RISK_FREE_RATE
    iv = 0.25

    call = bs_price_and_greeks(spot, strike, t_years, rate, iv, "CE")
    put = bs_price_and_greeks(spot, strike, t_years, rate, iv, "PE")

    expected_diff = spot - strike * math.exp(-rate * t_years)
    assert call.price - put.price == pytest.approx(expected_diff, abs=1e-3)
    assert call.delta - put.delta == pytest.approx(1.0, abs=1e-4)
    assert 0.0 < call.delta < 1.0
    assert -1.0 < put.delta < 0.0
    assert call.gamma > 0.0
    assert put.gamma == pytest.approx(call.gamma, abs=1e-6)
    assert call.vega > 0.0
    assert call.theta < 0.0


def test_next_positional_expiry_uses_last_tuesday_and_rolls_when_under_min_dte() -> None:
    # Nov 2026: Nov 30 is Monday, so last Tuesday is Nov 24 (14 DTE from Nov 10).
    assert next_positional_expiry(date(2026, 11, 10), min_dte=7) == date(2026, 11, 24)

    # From Nov 20, Nov 24 is only 4 DTE (< 7), so roll to last Tuesday of Dec 2026 (Dec 29).
    assert next_positional_expiry(date(2026, 11, 20), min_dte=7) == date(2026, 12, 29)


def _leg(action: str, opt_type: str, strike: float, premium: float) -> OptionLeg:
    return OptionLeg(
        action=action,  # type: ignore[arg-type]
        option_type=opt_type,  # type: ignore[arg-type]
        strike=strike,
        expiry=date(2026, 12, 29),
        premium=premium,
        lots=1,
        lot_size=100,
        iv=0.22,
        delta=0.5 if opt_type == "CE" else -0.5,
        gamma=0.002,
        theta=-1.5,
        vega=2.0,
    )


def test_hand_worked_bull_call_spread() -> None:
    # Buy 1000 CE @ 40, Sell 1050 CE @ 18, 1 lot x 100
    # Net debit = 22/sh = Rs 2200; Max profit = (50 - 22)*100 = Rs 2800; BE = 1022
    strategy = evaluate_custom_strategy(
        name="Bull Call Spread",
        bias="Bullish",
        legs=[_leg("BUY", "CE", 1000.0, 40.0), _leg("SELL", "CE", 1050.0, 18.0)],
        spot=1005.0,
        dte=20,
    )
    assert strategy.net_debit_credit_per_share == 22.0
    assert strategy.net_cashflow_inr == -2200.0
    assert strategy.max_loss_inr == 2200.0
    assert strategy.max_profit_inr == 2800.0
    assert strategy.breakevens == [1022.0]
    assert strategy.risk_reward == 1.27
    assert 1.0 <= strategy.pop_pct <= 99.0


def test_hand_worked_bull_put_spread() -> None:
    # Sell 1000 PE @ 30, Buy 950 PE @ 12, 1 lot x 100
    # Net credit = 18/sh = Rs 1800; Max loss = (50 - 18)*100 = Rs 3200; BE = 982
    strategy = evaluate_custom_strategy(
        name="Bull Put Spread",
        bias="Bullish",
        legs=[_leg("SELL", "PE", 1000.0, 30.0), _leg("BUY", "PE", 950.0, 12.0)],
        spot=1010.0,
        dte=20,
    )
    assert strategy.net_cashflow_inr == 1800.0
    assert strategy.max_profit_inr == 1800.0
    assert strategy.max_loss_inr == 3200.0
    assert strategy.breakevens == [982.0]


def test_hand_worked_iron_condor() -> None:
    # Buy 900 PE @ 5, Sell 950 PE @ 16, Sell 1050 CE @ 18, Buy 1100 CE @ 6, 1 lot x 100
    # Net credit = (16 - 5) + (18 - 6) = 23/sh = Rs 2300
    # Wing width = 50 -> Max loss = (50 - 23)*100 = Rs 2700; BEs = [927, 1073]
    strategy = evaluate_custom_strategy(
        name="Iron Condor",
        bias="Neutral",
        legs=[
            _leg("BUY", "PE", 900.0, 5.0),
            _leg("SELL", "PE", 950.0, 16.0),
            _leg("SELL", "CE", 1050.0, 18.0),
            _leg("BUY", "CE", 1100.0, 6.0),
        ],
        spot=1000.0,
        dte=20,
    )
    assert strategy.net_cashflow_inr == 2300.0
    assert strategy.max_profit_inr == 2300.0
    assert strategy.max_loss_inr == 2700.0
    assert strategy.breakevens == [927.0, 1073.0]
