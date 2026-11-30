"""Daily historical strategy backtester comparing our upgraded engine vs TradingView models."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd

from fno_advisor.analytics.technicals import _heikin_ashi, add_indicator_columns

TradeDirection = Literal["LONG", "SHORT"]


@dataclass(frozen=True)
class BacktestTrade:
    """Single closed trade executed in the historical simulation."""

    entry_date: datetime
    exit_date: datetime
    direction: TradeDirection
    entry_price: float
    exit_price: float
    pnl_inr: float
    pnl_pct: float
    r_multiple: float
    exit_reason: str


@dataclass
class BacktestResult:
    """Performance metrics and equity curve for one strategy engine."""

    strategy_name: str
    symbol: str
    total_return_pct: float
    net_pnl_inr: float
    max_drawdown_pct: float
    win_rate_pct: float
    profit_factor: float
    total_trades: int
    avg_r_multiple: float
    sharpe_ratio: float
    equity_curve: pd.Series
    trades: list[BacktestTrade] = field(default_factory=list)


def buy_and_hold_curve(
    ohlcv: pd.DataFrame, initial_capital: float = 500_000.0, warmup: int = 50
) -> pd.Series:
    """Compute a normalized Buy & Hold equity curve starting after `warmup` bars."""
    df = ohlcv.iloc[warmup:] if len(ohlcv) > warmup + 10 else ohlcv
    close = df["Close"].astype(float)
    base = max(float(close.iloc[0]), 1e-6)
    return (initial_capital * (close / base)).rename("Buy & Hold")


def _finalize_result(
    strategy_name: str,
    symbol: str,
    initial_capital: float,
    equity_points: list[float],
    dates: pd.Index,
    trades: list[BacktestTrade],
) -> BacktestResult:
    eq = pd.Series(equity_points, index=dates, name=strategy_name)
    final_eq = float(eq.iloc[-1]) if len(eq) else initial_capital
    net_pnl = final_eq - initial_capital
    total_ret_pct = (net_pnl / initial_capital * 100.0) if initial_capital > 0 else 0.0

    running_peak = eq.cummax().replace(0.0, np.nan)
    drawdown = ((eq - running_peak) / running_peak * 100.0).fillna(0.0)
    max_dd = abs(float(drawdown.min())) if len(drawdown) else 0.0

    daily_ret = eq.pct_change().dropna()
    std = float(daily_ret.std()) if len(daily_ret) >= 2 else 0.0
    sharpe = (
        float(daily_ret.mean()) / std * math.sqrt(252.0)
        if std > 1e-9
        else 0.0
    )

    wins = [t for t in trades if t.pnl_inr > 0]
    losses = [t for t in trades if t.pnl_inr <= 0]
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    gross_win = sum(t.pnl_inr for t in wins)
    gross_loss = abs(sum(t.pnl_inr for t in losses))
    if gross_loss > 1e-6:
        pf = gross_win / gross_loss
    elif gross_win > 0:
        pf = 9.99
    else:
        pf = 0.0
    avg_r = (sum(t.r_multiple for t in trades) / len(trades)) if trades else 0.0

    return BacktestResult(
        strategy_name=strategy_name,
        symbol=symbol.upper(),
        total_return_pct=round(total_ret_pct, 2),
        net_pnl_inr=round(net_pnl, 2),
        max_drawdown_pct=round(max_dd, 2),
        win_rate_pct=round(win_rate, 1),
        profit_factor=round(min(pf, 9.99), 2),
        total_trades=len(trades),
        avg_r_multiple=round(avg_r, 2),
        sharpe_ratio=round(sharpe, 2),
        equity_curve=eq,
        trades=trades,
    )


def _simulate_engine(
    *,
    strategy_name: str,
    symbol: str,
    df: pd.DataFrame,
    ha_bull: np.ndarray,
    initial_capital: float,
    risk_pct: float,
    round_trip_cost_pct: float,
    long_only: bool,
    mode: Literal["upgraded", "tide_rider", "impulse", "ut_bot"],
) -> BacktestResult:
    warmup = min(50, max(20, len(df) // 4))
    closes = df["Close"].astype(float).to_numpy()
    highs = df["High"].astype(float).to_numpy()
    lows = df["Low"].astype(float).to_numpy()
    ema20 = df["EMA20"].astype(float).to_numpy()
    ema50 = df["EMA50"].astype(float).to_numpy()
    adx14 = df["ADX14"].astype(float).to_numpy()
    atr14 = df["ATR14"].astype(float).to_numpy()
    chop14 = df["CHOP14"].astype(float).to_numpy()
    er20 = df["ER20"].astype(float).to_numpy()
    ut_trail = df["UT_TRAIL"].astype(float).to_numpy()
    ut_trend = df["UT_TREND"].astype(float).to_numpy()
    dates = df.index

    equity = float(initial_capital)
    cost_rate = max(round_trip_cost_pct, 0.0) / 100.0
    pos_dir: TradeDirection | None = None
    entry_px = 0.0
    entry_dt = dates[warmup]
    stop_px = 0.0
    target_px = 0.0
    init_risk_per_share = 0.0
    shares = 0.0

    trades: list[BacktestTrade] = []
    eq_points: list[float] = []
    out_dates = dates[warmup:]

    def _close_pos(exit_px: float, exit_dt: datetime, reason: str) -> None:
        nonlocal equity, pos_dir
        assert pos_dir is not None
        gross = (exit_px - entry_px) * shares if pos_dir == "LONG" else (entry_px - exit_px) * shares
        fees = (entry_px + exit_px) * 0.5 * shares * cost_rate
        net = gross - fees
        equity = max(equity + net, 1000.0)
        pnl_pct = (
            ((exit_px - entry_px) / entry_px * 100.0)
            if pos_dir == "LONG"
            else ((entry_px - exit_px) / entry_px * 100.0)
        )
        denom = max(init_risk_per_share * shares, 1.0)
        r_mult = net / denom
        trades.append(
            BacktestTrade(
                entry_date=entry_dt,
                exit_date=exit_dt,
                direction=pos_dir,
                entry_price=round(entry_px, 2),
                exit_price=round(exit_px, 2),
                pnl_inr=round(net, 2),
                pnl_pct=round(pnl_pct, 2),
                r_multiple=round(r_mult, 2),
                exit_reason=reason,
            )
        )
        pos_dir = None

    for i in range(warmup, len(df)):
        c = closes[i]
        h = highs[i]
        l = lows[i]
        atr = max(atr14[i], c * 0.005)
        dt = dates[i]

        # 1. Check exits on open position
        if pos_dir is not None:
            exit_reason: str | None = None
            exit_px = c
            if pos_dir == "LONG":
                # Trail stop up to breakeven after +1R for Tide Rider & Upgraded Swing
                if mode in ("upgraded", "tide_rider") and c - entry_px >= init_risk_per_share:
                    stop_px = max(stop_px, entry_px, ema20[i] - 0.5 * atr)
                if l <= stop_px:
                    exit_px = min(c, stop_px) if stop_px > 0 else c
                    exit_reason = "Stop / Trail Hit"
                elif target_px > 0 and h >= target_px:
                    exit_px = target_px
                    exit_reason = "Target Reached"
                elif mode == "ut_bot" and ut_trend[i] < 0:
                    exit_reason = "UT Bot Flip"
                elif mode == "upgraded" and c < ema50[i] and ut_trend[i] < 0:
                    exit_reason = "Trend Exit"
            else:
                if mode in ("upgraded", "tide_rider") and entry_px - c >= init_risk_per_share:
                    stop_px = min(stop_px, entry_px, ema20[i] + 0.5 * atr)
                if h >= stop_px:
                    exit_px = max(c, stop_px)
                    exit_reason = "Stop / Trail Hit"
                elif target_px > 0 and l <= target_px:
                    exit_px = target_px
                    exit_reason = "Target Reached"
                elif mode == "ut_bot" and ut_trend[i] > 0:
                    exit_reason = "UT Bot Flip"
                elif mode == "upgraded" and c > ema50[i] and ut_trend[i] > 0:
                    exit_reason = "Trend Exit"

            if exit_reason is not None:
                _close_pos(exit_px, dt, exit_reason)

        # 2. Check new entries when flat
        if pos_dir is None:
            new_dir: TradeDirection | None = None
            new_stop = 0.0
            new_target = 0.0

            prev_hi = float(highs[max(0, i - 20) : i].max())
            prev_lo = float(lows[max(0, i - 20) : i].min())
            bar_rng = max(h - l, 1e-6)
            close_loc = (c - l) / bar_rng

            if mode == "upgraded":
                # Trend + Clean CHOP/ER regime + HA Pullback OR 20d Breakout
                bull_reg = c > ema20[i] > ema50[i] and chop14[i] < 54.0 and er20[i] >= 0.20 and adx14[i] >= 18.0
                bear_reg = c < ema20[i] < ema50[i] and chop14[i] < 54.0 and er20[i] >= 0.20 and adx14[i] >= 18.0
                if bull_reg and (c > prev_hi * 0.995 or (ha_bull[i] and not ha_bull[i - 1])):
                    new_dir = "LONG"
                    new_stop = c - 1.8 * atr
                    new_target = c + 3.2 * atr
                elif (not long_only) and bear_reg and (c < prev_lo * 1.005 or (not ha_bull[i] and ha_bull[i - 1])):
                    new_dir = "SHORT"
                    new_stop = c + 1.8 * atr
                    new_target = c - 3.2 * atr

            elif mode == "tide_rider":
                # Heikin Ashi >=2 pullback bars inside ER-qualified trend -> 3R target
                if i >= 5 and er20[i] >= 0.16 and chop14[i] < 58.0:
                    red_pb = int((~ha_bull[i - 4 : i]).sum())
                    grn_pb = int((ha_bull[i - 4 : i]).sum())
                    if c > ema50[i] and ha_bull[i] and red_pb >= 2:
                        new_dir = "LONG"
                        pb_low = float(lows[i - 4 : i + 1].min())
                        new_stop = min(pb_low - 0.25 * atr, c - 0.8 * atr)
                        new_stop = max(new_stop, c - 2.8 * atr)
                        new_target = c + 3.0 * (c - new_stop)
                    elif (not long_only) and c < ema50[i] and (not ha_bull[i]) and grn_pb >= 2:
                        new_dir = "SHORT"
                        pb_high = float(highs[i - 4 : i + 1].max())
                        new_stop = max(pb_high + 0.25 * atr, c + 0.8 * atr)
                        new_stop = min(new_stop, c + 2.8 * atr)
                        new_target = c - 3.0 * (new_stop - c)

            elif mode == "impulse":
                # TradeIQ Impulse Breakout: bar_range >= 1.8*ATR, strong close, 20-bar breakout
                if bar_rng >= 1.8 * atr14[max(0, i - 1)]:
                    if close_loc >= 0.72 and c > prev_hi and c > ema50[i]:
                        new_dir = "LONG"
                        new_stop = c - 2.0 * atr
                        new_target = 0.0  # Ride until opposite stop
                    elif (not long_only) and close_loc <= 0.28 and c < prev_lo and c < ema50[i]:
                        new_dir = "SHORT"
                        new_stop = c + 2.0 * atr
                        new_target = 0.0

            elif mode == "ut_bot":
                # UT Bot cross gated by CHOP + ADX consolidation filter
                if chop14[i] < 58.0 and adx14[i] >= 18.0:
                    if ut_trend[i] > 0 and ut_trend[i - 1] < 0 and c > ema50[i]:
                        new_dir = "LONG"
                        new_stop = min(ut_trail[i], c - 1.5 * atr)
                        new_target = c + 2.5 * (c - new_stop)
                    elif (not long_only) and ut_trend[i] < 0 and ut_trend[i - 1] > 0 and c < ema50[i]:
                        new_dir = "SHORT"
                        new_stop = max(ut_trail[i], c + 1.5 * atr)
                        new_target = c - 2.5 * (new_stop - c)

            if new_dir is not None and new_stop > 0:
                risk_dist = max(abs(c - new_stop), c * 0.005)
                risk_inr = equity * (risk_pct / 100.0)
                shares = min(risk_inr / risk_dist, equity / max(c, 1.0))
                if shares > 0:
                    pos_dir = new_dir
                    entry_px = c
                    entry_dt = dt
                    stop_px = new_stop
                    target_px = new_target
                    init_risk_per_share = risk_dist

        # Mark-to-market daily equity curve
        unrealized = 0.0
        if pos_dir is not None:
            unrealized = (c - entry_px) * shares if pos_dir == "LONG" else (entry_px - c) * shares
        eq_points.append(round(equity + unrealized, 2))

    # Close any open position at final bar close for clean accounting
    if pos_dir is not None:
        _close_pos(closes[-1], dates[-1], "End of Window")
        eq_points[-1] = round(equity, 2)

    return _finalize_result(
        strategy_name=strategy_name,
        symbol=symbol,
        initial_capital=initial_capital,
        equity_points=eq_points,
        dates=out_dates,
        trades=trades,
    )


def run_strategy_backtest_suite(
    symbol: str,
    ohlcv: pd.DataFrame,
    *,
    initial_capital: float = 500_000.0,
    risk_pct: float = 2.0,
    round_trip_cost_pct: float = 0.08,
    long_only: bool = False,
) -> list[BacktestResult]:
    """Backtest our Upgraded Swing engine vs 3 TradingView-inspired engines on daily OHLCV."""
    if len(ohlcv) < 60:
        raise ValueError(f"Need at least 60 bars to backtest {symbol}, got {len(ohlcv)}")

    df = add_indicator_columns(ohlcv)
    ha_open, ha_close = _heikin_ashi(df)
    ha_bull = (ha_close >= ha_open).to_numpy()

    specs: list[tuple[str, Literal["upgraded", "tide_rider", "impulse", "ut_bot"]]] = [
        ("Upgraded F&O Swing (EMA + CHOP/ER)", "upgraded"),
        ("Tide Rider (HA Pullback + Trail)", "tide_rider"),
        ("Impulse Breakout (TradeIQ)", "impulse"),
        ("UT Bot + CHOP Filter (MKB)", "ut_bot"),
    ]
    results = [
        _simulate_engine(
            strategy_name=name,
            symbol=symbol,
            df=df,
            ha_bull=ha_bull,
            initial_capital=initial_capital,
            risk_pct=risk_pct,
            round_trip_cost_pct=round_trip_cost_pct,
            long_only=long_only,
            mode=mode,
        )
        for name, mode in specs
    ]
    results.sort(key=lambda r: (r.profit_factor, r.total_return_pct), reverse=True)
    return results
