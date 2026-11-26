"""Multi-factor F&O swing scoring engine and trade-plan generator."""

from __future__ import annotations

import pandas as pd

from fno_advisor.analytics.derivatives import analyze_derivatives
from fno_advisor.analytics.strategies import build_option_strategies
from fno_advisor.analytics.technicals import compute_technicals
from fno_advisor.models import (
    BiasLabel,
    DerivativesSnapshot,
    NewsSnapshot,
    OptionChain,
    ScoreBreakdown,
    SignalLabel,
    StockMeta,
    StockRecommendation,
    TechnicalSnapshot,
    TradePlan,
)


def _score_pillars(
    tech: TechnicalSnapshot,
    deriv: DerivativesSnapshot,
    bias_mode: BiasLabel,
    news: NewsSnapshot | None = None,
) -> tuple[ScoreBreakdown, list[str], list[str]]:
    """Compute 0–100 conviction score for either a Bullish or Bearish thesis."""
    reasons: list[str] = []
    warnings: list[str] = []

    spot = tech.spot
    bull = bias_mode == "Bullish"

    # 1. Trend & Structure (0–30)
    trend = 0.0
    if bull:
        if spot > tech.ema20 > tech.ema50 > tech.ema200:
            trend += 16.0
            reasons.append(f"Full bullish EMA alignment (Spot ₹{spot:,.1f} > EMA20 > EMA50 > EMA200).")
        elif spot > tech.ema50 and tech.ema50 > tech.ema200:
            trend += 11.5
            reasons.append(f"Constructive uptrend above EMA50 (₹{tech.ema50:,.1f}) & EMA200.")
        elif spot > tech.ema20:
            trend += 7.0
        else:
            trend += 2.0

        if tech.adx14 >= 22:
            trend += 7.0
            reasons.append(f"Healthy trend strength (ADX {tech.adx14:.1f}).")
        elif tech.adx14 >= 16:
            trend += 4.5
        else:
            trend += 2.0

        dist_high = (tech.donchian_high_20 - spot) / max(spot, 1.0) * 100.0
        if dist_high <= 1.2:
            trend += 7.0
            reasons.append(f"Trading within {dist_high:.1f}% of 20-day breakout high (₹{tech.donchian_high_20:,.1f}).")
        elif dist_high <= 3.5:
            trend += 4.5
        else:
            trend += 2.0
    else:
        if spot < tech.ema20 < tech.ema50 < tech.ema200:
            trend += 16.0
            reasons.append(f"Full bearish EMA breakdown (Spot ₹{spot:,.1f} < EMA20 < EMA50 < EMA200).")
        elif spot < tech.ema50 and tech.ema50 < tech.ema200:
            trend += 11.5
            reasons.append(f"Downtrend below EMA50 (₹{tech.ema50:,.1f}) & EMA200.")
        elif spot < tech.ema20:
            trend += 7.0
        else:
            trend += 2.0

        if tech.adx14 >= 22:
            trend += 7.0
            reasons.append(f"Strong bearish trend momentum (ADX {tech.adx14:.1f}).")
        elif tech.adx14 >= 16:
            trend += 4.5
        else:
            trend += 2.0

        dist_low = (spot - tech.donchian_low_20) / max(spot, 1.0) * 100.0
        if dist_low <= 1.2:
            trend += 7.0
            reasons.append(f"Pressing 20-day breakdown low (₹{tech.donchian_low_20:,.1f}).")
        elif dist_low <= 3.5:
            trend += 4.5
        else:
            trend += 2.0

    # 2. Momentum & Relative Strength (0–20)
    mom = 0.0
    if bull:
        if 52 <= tech.rsi14 <= 68:
            mom += 6.0
        elif 45 <= tech.rsi14 < 52 or 68 < tech.rsi14 <= 74:
            mom += 4.0
        elif tech.rsi14 > 75:
            mom += 2.0
            warnings.append(f"RSI(14) at {tech.rsi14:.1f} is overbought; wait for minor pullback.")
        else:
            mom += 1.5

        if tech.macd > tech.macd_signal and tech.macd_hist > 0:
            mom += 5.0
        elif tech.macd_hist > 0:
            mom += 3.0
        else:
            mom += 1.0

        if tech.rs_vs_nifty_20d > 2.0:
            mom += 5.0
            reasons.append(f"Outperforming NIFTY by +{tech.rs_vs_nifty_20d:.1f}% over 20 sessions.")
        elif tech.rs_vs_nifty_20d > 0:
            mom += 3.5
        else:
            mom += 1.0

        if tech.volume_ratio >= 1.25:
            mom += 4.0
            reasons.append(f"Volume expansion ({tech.volume_ratio:.2f}x 20d avg) confirms buying.")
        elif tech.volume_ratio >= 0.95:
            mom += 2.5
        else:
            mom += 1.0
    else:
        if 32 <= tech.rsi14 <= 48:
            mom += 6.0
        elif 26 <= tech.rsi14 < 32 or 48 < tech.rsi14 <= 55:
            mom += 4.0
        elif tech.rsi14 < 25:
            mom += 2.0
            warnings.append(f"RSI(14) at {tech.rsi14:.1f} is oversold; risk of sharp short-covering bounce.")
        else:
            mom += 1.5

        if tech.macd < tech.macd_signal and tech.macd_hist < 0:
            mom += 5.0
        elif tech.macd_hist < 0:
            mom += 3.0
        else:
            mom += 1.0

        if tech.rs_vs_nifty_20d < -2.0:
            mom += 5.0
            reasons.append(f"Underperforming NIFTY by {tech.rs_vs_nifty_20d:.1f}% over 20 sessions.")
        elif tech.rs_vs_nifty_20d < 0:
            mom += 3.5
        else:
            mom += 1.0

        if tech.volume_ratio >= 1.2:
            mom += 4.0
            reasons.append(f"Elevated selling volume ({tech.volume_ratio:.2f}x 20d avg).")
        elif tech.volume_ratio >= 0.95:
            mom += 2.5
        else:
            mom += 1.0

    # 3. Derivatives Confirmation (0–30)
    deriv_score = 0.0
    if bull:
        if deriv.oi_buildup == "Long Buildup":
            deriv_score += 13.0
            reasons.append(f"Long Buildup detected (Price {tech.change_pct:+.2f}%, OI {deriv.oi_change_pct:+.1f}%).")
        elif deriv.oi_buildup == "Short Covering":
            deriv_score += 10.0
            reasons.append(f"Short Covering rally (Price {tech.change_pct:+.2f}%, OI {deriv.oi_change_pct:+.1f}%).")
        elif deriv.oi_buildup == "Neutral":
            deriv_score += 6.0
        else:
            deriv_score += 2.0

        if 0.95 <= deriv.pcr_oi <= 1.55:
            deriv_score += 9.0
            reasons.append(f"Supportive PCR ({deriv.pcr_oi:.2f}) with Put wall support at ₹{deriv.put_wall:,.0f}.")
        elif 0.75 <= deriv.pcr_oi < 0.95:
            deriv_score += 6.0
        elif deriv.pcr_oi > 1.55:
            deriv_score += 7.0
            warnings.append(f"High PCR ({deriv.pcr_oi:.2f}) can trigger short-term consolidation.")
        else:
            deriv_score += 3.0

        room_to_call_wall = (deriv.call_wall - spot) / max(spot, 1.0) * 100.0
        if room_to_call_wall >= 2.5:
            deriv_score += 8.0
        elif room_to_call_wall >= 1.0:
            deriv_score += 5.0
        else:
            deriv_score += 2.5
            warnings.append(f"Call OI resistance wall sits close at ₹{deriv.call_wall:,.0f}.")
    else:
        if deriv.oi_buildup == "Short Buildup":
            deriv_score += 13.0
            reasons.append(f"Short Buildup detected (Price {tech.change_pct:+.2f}%, OI {deriv.oi_change_pct:+.1f}%).")
        elif deriv.oi_buildup == "Long Unwinding":
            deriv_score += 10.0
            reasons.append(f"Long Unwinding pressure (Price {tech.change_pct:+.2f}%, OI {deriv.oi_change_pct:+.1f}%).")
        elif deriv.oi_buildup == "Neutral":
            deriv_score += 6.0
        else:
            deriv_score += 2.0

        if 0.45 <= deriv.pcr_oi <= 0.82:
            deriv_score += 9.0
            reasons.append(f"Bearish PCR ({deriv.pcr_oi:.2f}) capped by Call wall at ₹{deriv.call_wall:,.0f}.")
        elif 0.82 < deriv.pcr_oi <= 1.0:
            deriv_score += 6.0
        else:
            deriv_score += 3.0

        room_to_put_wall = (spot - deriv.put_wall) / max(spot, 1.0) * 100.0
        if room_to_put_wall >= 2.5:
            deriv_score += 8.0
        elif room_to_put_wall >= 1.0:
            deriv_score += 5.0
        else:
            deriv_score += 2.5
            warnings.append(f"Put OI support wall sits nearby at ₹{deriv.put_wall:,.0f}.")

    # 4. Volatility & Risk-Reward Readiness (0–20)
    vol_score = 0.0
    if 1.0 <= tech.atr_pct <= 3.2:
        vol_score += 7.0
    elif tech.atr_pct < 1.0 or tech.atr_pct <= 4.5:
        vol_score += 4.5
    else:
        vol_score += 2.0
        warnings.append(f"Elevated daily volatility (ATR {tech.atr_pct:.1f}%); size down lots.")

    if deriv.iv_regime in ("Low", "Normal"):
        vol_score += 7.0
    else:
        vol_score += 5.0

    # Clean technical risk-reward headroom
    vol_score += 6.0 if trend >= 20 else (4.0 if trend >= 13 else 2.5)

    # Rebalance technical/derivatives pillars to 90 pts + 10 pts News & Catalysts = 100 pts
    trend_scaled = round(trend * 28.0 / 30.0, 1)
    mom_scaled = round(mom * 18.0 / 20.0, 1)
    deriv_scaled = round(deriv_score * 28.0 / 30.0, 1)
    vol_scaled = round(vol_score * 16.0 / 20.0, 1)

    # 5. External News & Catalysts (0–10; 5.0 neutral baseline)
    news_score = 5.0
    if news is not None and news.source != "unavailable" and news.items:
        directional_sent = news.sentiment_score if bull else -news.sentiment_score
        news_score = round(min(max(5.0 + directional_sent * 5.0, 0.0), 10.0), 1)
        if directional_sent >= 0.15:
            reasons.append(
                f"{news.sentiment_label} news flow ({news.sentiment_score:+.2f}) supports {bias_mode.lower()} setup."
            )
        elif directional_sent <= -0.25:
            warnings.append(
                f"{news.sentiment_label} news sentiment ({news.sentiment_score:+.2f}) diverges from {bias_mode.lower()} technicals."
            )

    total = round(
        min(max(trend_scaled + mom_scaled + deriv_scaled + vol_scaled + news_score, 0.0), 100.0),
        1,
    )
    breakdown = ScoreBreakdown(
        trend_score=trend_scaled,
        momentum_score=mom_scaled,
        derivatives_score=deriv_scaled,
        volatility_rr_score=vol_scaled,
        news_score=news_score,
        total_score=total,
    )
    return breakdown, reasons, warnings


def _build_trade_plan(
    meta: StockMeta,
    tech: TechnicalSnapshot,
    deriv: DerivativesSnapshot,
    bias: BiasLabel,
    capital_inr: float,
    risk_pct: float,
    risk_profile: str,
) -> TradePlan:
    spot = tech.spot
    atr = max(tech.atr14, spot * 0.012)
    profile_mult = {"Conservative": 0.75, "Balanced": 1.0, "Aggressive": 1.35}.get(risk_profile, 1.0)
    max_risk_inr = round(capital_inr * (risk_pct / 100.0) * profile_mult, 2)

    if bias == "Bearish":
        entry_low = round(spot - 0.2 * atr, 2)
        entry_high = round(spot + 0.3 * atr, 2)
        raw_sl = spot + 1.6 * atr
        wall_sl = deriv.call_wall * 1.006 if deriv.call_wall > spot else raw_sl
        stop_loss = round(max(spot + 0.9 * atr, min(raw_sl, wall_sl, spot + 2.2 * atr)), 2)
        risk_per_share = max(stop_loss - spot, atr * 0.8)
        target1 = round(spot - 1.8 * risk_per_share, 2)
        target2 = round(spot - 3.0 * risk_per_share, 2)
        direction = "SHORT"
    else:
        entry_low = round(spot - 0.3 * atr, 2)
        entry_high = round(spot + 0.2 * atr, 2)
        raw_sl = spot - 1.6 * atr
        wall_sl = deriv.put_wall * 0.994 if deriv.put_wall < spot else raw_sl
        stop_loss = round(min(spot - 0.9 * atr, max(raw_sl, wall_sl, spot - 2.2 * atr)), 2)
        risk_per_share = max(spot - stop_loss, atr * 0.8)
        target1 = round(spot + 1.8 * risk_per_share, 2)
        target2 = round(spot + 3.0 * risk_per_share, 2)
        direction = "LONG" if bias == "Bullish" else "NEUTRAL"

    rr = round(abs(target1 - spot) / max(risk_per_share, 0.01), 2)
    notional = round(spot * meta.lot_size, 2)
    est_futures_margin = round(notional * 0.22, 0)
    risk_per_lot = risk_per_share * meta.lot_size
    suggested_lots = max(1, min(int(max_risk_inr // max(risk_per_lot, 1.0)), 10))

    return TradePlan(
        direction=direction,  # type: ignore[arg-type]
        entry_low=entry_low,
        entry_high=entry_high,
        stop_loss=stop_loss,
        target1=target1,
        target2=target2,
        risk_reward=rr,
        lot_size=meta.lot_size,
        notional_value=notional,
        est_futures_margin=est_futures_margin,
        suggested_lots=suggested_lots,
        max_risk_inr=max_risk_inr,
    )


def score_and_recommend(
    meta: StockMeta,
    ohlcv: pd.DataFrame,
    chain: OptionChain,
    nifty_ohlcv: pd.DataFrame | None = None,
    news: NewsSnapshot | None = None,
    capital_inr: float = 500000.0,
    risk_pct: float = 2.0,
    risk_profile: str = "Balanced",
) -> StockRecommendation:
    """Run full technical, derivatives, news, option-strategy, and scoring pipeline."""
    tech = compute_technicals(ohlcv, nifty_ohlcv=nifty_ohlcv)
    deriv = analyze_derivatives(chain, tech.change_pct, tech.hv20, tech.hv_rank)

    bull_score, bull_reasons, bull_warnings = _score_pillars(tech, deriv, "Bullish", news=news)
    bear_score, bear_reasons, bear_warnings = _score_pillars(tech, deriv, "Bearish", news=news)

    # Select winning thesis
    if bull_score.total_score >= bear_score.total_score:
        score = bull_score
        reasons = bull_reasons
        warnings = bull_warnings
        if score.total_score >= 76:
            signal: SignalLabel = "STRONG BUY"
            bias: BiasLabel = "Bullish"
        elif score.total_score >= 62:
            signal = "BUY"
            bias = "Bullish"
        else:
            signal = "WATCHLIST"
            bias = "Neutral" if score.total_score < 54 else "Bullish"
    else:
        score = bear_score
        reasons = bear_reasons
        warnings = bear_warnings
        if score.total_score >= 76:
            signal = "STRONG SHORT"
            bias = "Bearish"
        elif score.total_score >= 62:
            signal = "SELL / SHORT"
            bias = "Bearish"
        else:
            signal = "WATCHLIST"
            bias = "Neutral" if score.total_score < 54 else "Bearish"

    if chain.dte < 7:
        warnings.append(f"Only {chain.dte} DTE remaining; elevated expiry gamma & theta decay.")
    if chain.source == "bs_estimated":
        warnings.append("Option chain premiums & OI are Black-Scholes estimates (NSE endpoint unavailable).")
    if news is not None and news.event_risk_flags:
        warnings.extend(news.event_risk_flags)

    trade_plan = _build_trade_plan(
        meta=meta,
        tech=tech,
        deriv=deriv,
        bias=bias,
        capital_inr=capital_inr,
        risk_pct=risk_pct,
        risk_profile=risk_profile,
    )
    strategies = build_option_strategies(
        meta=meta,
        chain=chain,
        bias=bias,
        derivatives=deriv,
        max_risk_inr=trade_plan.max_risk_inr,
    )

    if not reasons:
        reasons.append(f"Mixed technicals ({tech.trend_state}); monitor for breakout confirmation.")

    return StockRecommendation(
        meta=meta,
        signal=signal,
        bias=bias,
        score=score,
        technicals=tech,
        derivatives=deriv,
        trade_plan=trade_plan,
        strategies=strategies,
        reasons=reasons[:5],
        warnings=list(dict.fromkeys(warnings)),
        ohlcv=ohlcv,
        option_chain=chain,
        news=news,
    )
