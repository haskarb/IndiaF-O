"""Technical indicator and realized-volatility computation for swing/positional F&O."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd

from fno_advisor.models import TechnicalSnapshot


def _wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    plus_di = 100.0 * (
        pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        / atr.replace(0.0, np.nan)
    )
    minus_di = 100.0 * (
        pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        / atr.replace(0.0, np.nan)
    )
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan))
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx.fillna(20.0)


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def _choppiness_index(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Choppiness Index (0–100): <38.2 strong trend, >61.8 sideways chop."""
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    tr_sum = tr.rolling(period, min_periods=period).sum()
    hh = high.rolling(period, min_periods=period).max()
    ll = low.rolling(period, min_periods=period).min()
    span = (hh - ll).replace(0.0, np.nan)
    ratio = (tr_sum / span).clip(lower=1e-6)
    chop = 100.0 * np.log10(ratio) / math.log10(period)
    return chop.clip(lower=0.0, upper=100.0).fillna(50.0)


def _kaufman_er(close: pd.Series, period: int = 20) -> pd.Series:
    """Kaufman Efficiency Ratio (0–1): 1 = straight line trend, 0 = pure noise."""
    c = close.astype(float)
    net_move = (c - c.shift(period)).abs()
    path_len = c.diff().abs().rolling(period, min_periods=period).sum().replace(0.0, np.nan)
    return (net_move / path_len).clip(lower=0.0, upper=1.0).fillna(0.30)


def compute_hurst_exponent(close: pd.Series, max_lag: int = 20) -> float:
    """Estimate Hurst exponent `H` via second-moment structure-function scaling of log prices."""
    c = close.astype(float).dropna()
    if len(c) < max(max_lag * 2, 40):
        return 0.50
    log_p = np.log(np.maximum(c.to_numpy(), 1e-6))
    lags = np.arange(2, min(max_lag + 1, len(log_p) // 2))
    if len(lags) < 4:
        return 0.50
    tau = np.array(
        [max(float(np.sqrt(np.mean((log_p[lag:] - log_p[:-lag]) ** 2))), 1e-8) for lag in lags]
    )
    slope, _ = np.polyfit(np.log(lags.astype(float)), np.log(tau), 1)
    return round(float(max(0.15, min(0.85, slope))), 3)


def _heikin_ashi(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Compute Heikin Ashi `(ha_open, ha_close)` series."""
    o = df["Open"].astype(float).to_numpy()
    h = df["High"].astype(float).to_numpy()
    l = df["Low"].astype(float).to_numpy()
    c = df["Close"].astype(float).to_numpy()
    ha_close = 0.25 * (o + h + l + c)
    ha_open = np.empty_like(ha_close)
    ha_open[0] = 0.5 * (o[0] + c[0])
    for i in range(1, len(c)):
        ha_open[i] = 0.5 * (ha_open[i - 1] + ha_close[i - 1])
    return pd.Series(ha_open, index=df.index), pd.Series(ha_close, index=df.index)


def _ut_bot_trail(
    df: pd.DataFrame, key_value: float = 2.0, atr_period: int = 10
) -> tuple[pd.Series, pd.Series]:
    """UT Bot ratcheting ATR trailing stop and `+1 / -1` trend direction."""
    close = df["Close"].astype(float).to_numpy()
    nloss = (key_value * _atr(df, atr_period)).fillna(0.0).to_numpy()
    trail = np.empty_like(close)
    pos = np.ones_like(close)
    trail[0] = close[0] - nloss[0]
    for i in range(1, len(close)):
        c = close[i]
        pc = close[i - 1]
        pt = trail[i - 1]
        nl = nloss[i]
        if c > pt and pc > pt:
            trail[i] = max(pt, c - nl)
        elif c < pt and pc < pt:
            trail[i] = min(pt, c + nl)
        else:
            trail[i] = c - nl if c > pt else c + nl

        if pc <= pt and c > trail[i]:
            pos[i] = 1.0
        elif pc >= pt and c < trail[i]:
            pos[i] = -1.0
        else:
            pos[i] = 1.0 if c >= trail[i] else -1.0
    return pd.Series(trail, index=df.index), pd.Series(pos, index=df.index)


def _detect_entry_trigger(
    df: pd.DataFrame,
    atr14: float,
    ema20: float,
    ema50: float,
    chop14: float,
    er20: float,
    rsi14: float,
) -> str:
    """Classify current price action using Impulse Breakout, HA Pullback, or Chop gates."""
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    spot = float(close.iloc[-1])
    bar_high = float(high.iloc[-1])
    bar_low = float(low.iloc[-1])
    bar_range = max(bar_high - bar_low, 1e-6)
    close_loc = (spot - bar_low) / bar_range

    prev20_high = float(high.iloc[-21:-1].max()) if len(high) >= 21 else float(high.iloc[:-1].max())
    prev20_low = float(low.iloc[-21:-1].min()) if len(low) >= 21 else float(low.iloc[:-1].min())

    # 1. TradeIQ Impulse Breakout: high-range expansion closing cleanly beyond 20d range
    if atr14 > 0 and bar_range >= 1.8 * atr14 and chop14 < 58.0:
        if close_loc >= 0.72 and spot > prev20_high:
            return "Impulse Breakout"
        if close_loc <= 0.28 and spot < prev20_low:
            return "Impulse Breakout"

    # 2. Tide Rider Heikin Ashi pullback resumption inside established trend
    if len(df) >= 8 and er20 >= 0.15 and chop14 < 60.0:
        ha_open, ha_close = _heikin_ashi(df.tail(10))
        ha_bull = (ha_close >= ha_open).to_numpy()
        if spot > ema50 and ha_bull[-1] and int((~ha_bull[-5:-1]).sum()) >= 2:
            return "HA Pullback"
        if spot < ema50 and (not ha_bull[-1]) and int((ha_bull[-5:-1]).sum()) >= 2:
            return "HA Pullback"

    if chop14 >= 61.8 or er20 < 0.14:
        return "Choppy / Range"

    dist_atr = abs(spot - ema20) / max(atr14, 1e-6)
    if dist_atr >= 2.6 or rsi14 >= 76.0 or rsi14 <= 24.0:
        return "Extended / Wait"

    return "Trend Continuation"


def add_indicator_columns(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `ohlcv` augmented with EMA20/50/200, Donchian20, RSI14, CHOP14, ER20, and UT Bot."""
    df = ohlcv.copy()
    close = df["Close"].astype(float)
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    ema200_span = min(200, max(len(df), 50))
    df["EMA200"] = close.ewm(span=ema200_span, adjust=False).mean()
    df["RSI14"] = _wilder_rsi(close, 14)
    df["ATR14"] = _atr(df, 14)
    df["ADX14"] = _adx(df, 14)
    df["CHOP14"] = _choppiness_index(df, 14)
    df["ER20"] = _kaufman_er(close, 20)
    ut_trail, ut_pos = _ut_bot_trail(df, key_value=2.0, atr_period=10)
    df["UT_TRAIL"] = ut_trail
    df["UT_TREND"] = ut_pos
    df["DONCHIAN_HIGH_20"] = df["High"].astype(float).rolling(20, min_periods=1).max()
    df["DONCHIAN_LOW_20"] = df["Low"].astype(float).rolling(20, min_periods=1).min()
    return df


def compute_technicals(
    ohlcv: pd.DataFrame,
    nifty_ohlcv: pd.DataFrame | None = None,
) -> TechnicalSnapshot:
    """Compute swing/positional technical indicators and historical volatility metrics."""
    if len(ohlcv) < 60:
        raise ValueError(f"Need at least 60 bars for technical analysis, got {len(ohlcv)}")

    df = ohlcv.copy()
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    spot = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    change_pct = ((spot - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    ema20_s = close.ewm(span=20, adjust=False).mean()
    ema50_s = close.ewm(span=50, adjust=False).mean()
    ema200_span = min(200, len(df))
    ema200_s = close.ewm(span=ema200_span, adjust=False).mean()

    ema20 = float(ema20_s.iloc[-1])
    ema50 = float(ema50_s.iloc[-1])
    ema200 = float(ema200_s.iloc[-1])

    rsi14 = float(_wilder_rsi(close, 14).iloc[-1])

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    hist_line = macd_line - signal_line

    macd = float(macd_line.iloc[-1])
    macd_signal = float(signal_line.iloc[-1])
    macd_hist = float(hist_line.iloc[-1])

    adx14 = float(_adx(df, 14).iloc[-1])
    atr14 = float(_atr(df, 14).iloc[-1])
    atr_pct = (atr14 / spot * 100.0) if spot > 0 else 0.0
    chop14 = float(_choppiness_index(df, 14).iloc[-1])
    er20 = float(_kaufman_er(close, 20).iloc[-1])
    hurst = compute_hurst_exponent(close)
    tail20 = close.tail(20)
    std20 = float(tail20.std()) if len(tail20) >= 5 else 0.0
    zscore_20d = ((spot - float(tail20.mean())) / std20) if std20 > 1e-8 else 0.0
    _, ut_pos_s = _ut_bot_trail(df, key_value=2.0, atr_period=10)
    ut_bot_trend: Literal["Bullish", "Bearish"] = "Bullish" if float(ut_pos_s.iloc[-1]) > 0 else "Bearish"
    entry_trigger = _detect_entry_trigger(
        df=df,
        atr14=atr14,
        ema20=ema20,
        ema50=ema50,
        chop14=chop14,
        er20=er20,
        rsi14=rsi14,
    )

    donchian_high_20 = float(high.iloc[-20:].max())
    donchian_low_20 = float(low.iloc[-20:].min())

    vol_20_avg = float(volume.iloc[-20:].mean())
    vol_5_avg = float(volume.iloc[-5:].mean())
    volume_ratio = (vol_5_avg / vol_20_avg) if vol_20_avg > 0 else 1.0

    # 20-day Relative Strength vs NIFTY (%)
    stock_ret_20 = ((spot / float(close.iloc[-21])) - 1.0) * 100.0 if len(close) >= 21 else 0.0
    nifty_ret_20 = 0.0
    if nifty_ohlcv is not None and len(nifty_ohlcv) >= 21:
        n_close = nifty_ohlcv["Close"].astype(float)
        nifty_ret_20 = ((float(n_close.iloc[-1]) / float(n_close.iloc[-21])) - 1.0) * 100.0
    rs_vs_nifty_20d = stock_ret_20 - nifty_ret_20

    # Annualized Historical Volatility (decimal, e.g. 0.24 = 24%)
    log_ret = np.log(close / close.shift(1)).dropna()
    hv20_series = log_ret.rolling(20).std() * math.sqrt(252.0)
    hv60_series = log_ret.rolling(60).std() * math.sqrt(252.0)

    hv20 = float(hv20_series.iloc[-1]) if not pd.isna(hv20_series.iloc[-1]) else 0.22
    hv60 = float(hv60_series.iloc[-1]) if not pd.isna(hv60_series.iloc[-1]) else hv20

    valid_hv20 = hv20_series.dropna()
    if len(valid_hv20) >= 20:
        hv_rank = float((valid_hv20 <= hv20).mean() * 100.0)
    else:
        hv_rank = 50.0

    # Trend classification
    if spot > ema20 > ema50 > ema200:
        trend_state = "Strong Uptrend"
    elif spot > ema50 and ema50 >= ema200 * 0.985 and spot <= ema20 * 1.005:
        trend_state = "Pullback in Uptrend"
    elif spot < ema20 < ema50 < ema200:
        trend_state = "Strong Downtrend"
    elif spot < ema50 and ema20 < ema50:
        trend_state = "Downtrend"
    elif spot > ema50:
        trend_state = "Mild Uptrend"
    else:
        trend_state = "Sideways"

    return TechnicalSnapshot(
        spot=round(spot, 2),
        prev_close=round(prev_close, 2),
        change_pct=round(change_pct, 2),
        ema20=round(ema20, 2),
        ema50=round(ema50, 2),
        ema200=round(ema200, 2),
        rsi14=round(rsi14, 2),
        macd=round(macd, 3),
        macd_signal=round(macd_signal, 3),
        macd_hist=round(macd_hist, 3),
        adx14=round(adx14, 2),
        atr14=round(atr14, 2),
        atr_pct=round(atr_pct, 2),
        donchian_high_20=round(donchian_high_20, 2),
        donchian_low_20=round(donchian_low_20, 2),
        volume_ratio=round(volume_ratio, 2),
        rs_vs_nifty_20d=round(rs_vs_nifty_20d, 2),
        hv20=round(hv20, 4),
        hv60=round(hv60, 4),
        hv_rank=round(hv_rank, 1),
        trend_state=trend_state,
        chop14=round(chop14, 1),
        efficiency_ratio=round(er20, 2),
        entry_trigger=entry_trigger,
        ut_bot_trend=ut_bot_trend,
        hurst=hurst,
        zscore_20d=round(zscore_20d, 2),
    )
