"""Technical indicator and realized-volatility computation for swing/positional F&O."""

from __future__ import annotations

import math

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


def add_indicator_columns(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `ohlcv` augmented with EMA20/50/200 and RSI14 for charting."""
    df = ohlcv.copy()
    close = df["Close"].astype(float)
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    ema200_span = min(200, max(len(df), 50))
    df["EMA200"] = close.ewm(span=ema200_span, adjust=False).mean()
    df["RSI14"] = _wilder_rsi(close, 14)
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
    )
