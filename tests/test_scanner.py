"""Seam 1 tests: Deep module `scan_universe(provider, metas, config)` via in-memory adapter."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from fno_advisor.analytics.black_scholes import bs_price_and_greeks, DEFAULT_RISK_FREE_RATE
from fno_advisor.analytics.news import analyze_news
from fno_advisor.data.demo_provider import DemoProvider
from fno_advisor.data.universe import get_preset_metas
from fno_advisor.models import NewsSnapshot, OptionChain, OptionContract, StockMeta
from fno_advisor.scanner import ScanConfig, scan_universe


def _trend_ohlcv(start: float, end: float, bars: int = 220, last_day_pct: float = 0.018) -> pd.DataFrame:
    dates = pd.bdate_range(end=date(2026, 11, 25), periods=bars)
    rng = np.random.default_rng(42)
    closes = np.linspace(start, end, bars)
    # Realistic ~1.2% daily swing noise so HV20 sits near ~19-20%
    noise = rng.normal(0.0, 0.011, bars)
    closes = closes * np.exp(noise - noise.mean())
    closes[-1] = closes[-2] * (1.0 + last_day_pct)
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    highs = np.maximum(opens, closes) * 1.007
    lows = np.minimum(opens, closes) * 0.993
    vols = np.full(bars, 1_000_000.0)
    vols[-5:] = 1_500_000.0
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=dates,
    )


def _chain_for(
    meta: StockMeta,
    spot: float,
    iv: float,
    fut_oi_chg_pct: float,
    ce_oi_bias: float = 1.0,
    pe_oi_bias: float = 1.0,
) -> OptionChain:
    expiry = date(2026, 12, 29)
    dte = 34
    t = dte / 365.0
    atm = round(spot / meta.strike_step) * meta.strike_step
    contracts: list[OptionContract] = []
    for i in range(-6, 7):
        k = round(atm + i * meta.strike_step, 2)
        if k <= 0:
            continue
        ce_bs = bs_price_and_greeks(spot, k, t, DEFAULT_RISK_FREE_RATE, iv, "CE")
        pe_bs = bs_price_and_greeks(spot, k, t, DEFAULT_RISK_FREE_RATE, iv, "PE")
        ce_oi = int((120_000 if i == 2 else 60_000) * ce_oi_bias)
        pe_oi = int((120_000 if i == -2 else 60_000) * pe_oi_bias)
        contracts.append(
            OptionContract(
                strike=k,
                option_type="CE",
                expiry=expiry,
                ltp=round(max(ce_bs.price, 0.5), 2),
                oi=ce_oi,
                change_in_oi=int(ce_oi * 0.05),
                volume=30_000,
                iv=iv,
                delta=ce_bs.delta,
                gamma=ce_bs.gamma,
                theta=ce_bs.theta,
                vega=ce_bs.vega,
            )
        )
        contracts.append(
            OptionContract(
                strike=k,
                option_type="PE",
                expiry=expiry,
                ltp=round(max(pe_bs.price, 0.5), 2),
                oi=pe_oi,
                change_in_oi=int(pe_oi * 0.05),
                volume=30_000,
                iv=iv,
                delta=pe_bs.delta,
                gamma=pe_bs.gamma,
                theta=pe_bs.theta,
                vega=pe_bs.vega,
            )
        )
    return OptionChain(
        symbol=meta.symbol,
        spot=round(spot, 2),
        expiry=expiry,
        dte=dte,
        lot_size=meta.lot_size,
        contracts=contracts,
        futures_price=round(spot * 1.005, 2),
        futures_oi=1_000_000,
        futures_oi_change_pct=fut_oi_chg_pct,
        source="nse_live",
        as_of=datetime.now(),
    )


class _InMemoryAdapter:
    """In-memory MarketDataProvider adapter for testing `scan_universe`."""

    def __init__(self) -> None:
        self.metas = [
            StockMeta("BULLCO", "BULLCO.NS", "Bull Co", "IT", 500, 20.0),
            StockMeta("HIGHIVCO", "HIGHIVCO.NS", "High IV Co", "Pharma", 500, 20.0),
            StockMeta("BEARCO", "BEARCO.NS", "Bear Co", "Metals", 500, 20.0),
            StockMeta("PAINCO", "PAINCO.NS", "Pain Co", "Auto", 500, 50.0),
        ]
        self.ohlcv = {
            "BULLCO": _trend_ohlcv(800.0, 1000.0, last_day_pct=0.018),
            "HIGHIVCO": _trend_ohlcv(800.0, 1000.0, last_day_pct=0.018),
            "BEARCO": _trend_ohlcv(1200.0, 900.0, last_day_pct=-0.020),
            "PAINCO": _trend_ohlcv(950.0, 1000.0, last_day_pct=0.005),
        }
        self.nifty = _trend_ohlcv(23000.0, 24000.0, last_day_pct=0.004)

    def fetch_ohlcv_batch(self, metas: list[StockMeta], period: str = "1y") -> dict[str, pd.DataFrame]:
        return {m.symbol: self.ohlcv[m.symbol] for m in metas if m.symbol in self.ohlcv}

    def fetch_nifty_and_vix(self, period: str = "1y") -> tuple[pd.DataFrame, float]:
        return self.nifty, 14.0

    def fetch_option_chain(self, meta: StockMeta, ohlcv: pd.DataFrame) -> OptionChain:
        spot = float(ohlcv["Close"].iloc[-1])
        if meta.symbol == "BULLCO":
            return _chain_for(meta, spot, iv=0.18, fut_oi_chg_pct=6.5, ce_oi_bias=0.8, pe_oi_bias=1.3)
        if meta.symbol == "HIGHIVCO":
            return _chain_for(meta, spot, iv=0.45, fut_oi_chg_pct=6.0, ce_oi_bias=0.8, pe_oi_bias=1.3)
        if meta.symbol == "BEARCO":
            return _chain_for(meta, spot, iv=0.22, fut_oi_chg_pct=7.0, ce_oi_bias=1.4, pe_oi_bias=0.7)

        # PAINCO: hand-calculated 3-strike chain where exact Max Pain is 1000.0
        # Payouts:
        # @950: CE=0, PE=(1000-950)*1000 + (1050-950)*500 = 100,000
        # @1000: CE=(1000-950)*500=25,000; PE=(1050-1000)*500=25,000 -> total=50,000 (MIN)
        # @1050: CE=(1050-950)*500 + (1050-1000)*1000 = 100,000
        exp = date(2026, 12, 29)
        return OptionChain(
            symbol="PAINCO",
            spot=1000.0,
            expiry=exp,
            dte=34,
            lot_size=500,
            contracts=[
                OptionContract(950.0, "CE", exp, 60.0, 500, 10, 100, 0.22),
                OptionContract(950.0, "PE", exp, 8.0, 100, 10, 100, 0.22),
                OptionContract(1000.0, "CE", exp, 28.0, 1000, 20, 200, 0.22),
                OptionContract(1000.0, "PE", exp, 24.0, 1000, 20, 200, 0.22),
                OptionContract(1050.0, "CE", exp, 9.0, 100, 10, 100, 0.22),
                OptionContract(1050.0, "PE", exp, 58.0, 500, 10, 100, 0.22),
            ],
            source="nse_live",
            as_of=datetime.now(),
        )

    def fetch_news(self, meta: StockMeta) -> NewsSnapshot:
        now = datetime.now()
        if meta.symbol == "BULLCO":
            return analyze_news(
                meta.symbol,
                [
                    {
                        "title": "Bull Co beats estimates and surges on strong order win",
                        "publisher": "ET",
                        "published_at": now - timedelta(hours=2),
                        "url": "https://example.com/bull",
                    }
                ],
                ref_dt=now,
                source="live",
            )
        if meta.symbol == "BEARCO":
            return analyze_news(
                meta.symbol,
                [
                    {
                        "title": "Bear Co misses estimates amid margin pressure warning",
                        "publisher": "MC",
                        "published_at": now - timedelta(hours=2),
                        "url": "https://example.com/bear",
                    }
                ],
                upcoming_earnings_date=date.today() + timedelta(days=3),
                ref_dt=now,
                source="live",
            )
        return analyze_news(meta.symbol, [], ref_dt=now, source="live")


def test_scan_universe_produces_directional_picks_strategies_and_max_pain() -> None:
    adapter = _InMemoryAdapter()
    result = scan_universe(adapter, adapter.metas, ScanConfig(capital_inr=500_000.0, risk_pct=2.0))
    by_sym = {r.meta.symbol: r for r in result.recommendations}

    bull = by_sym["BULLCO"]
    assert bull.signal in ("BUY", "STRONG BUY")
    assert bull.trade_plan.direction == "LONG"
    assert bull.trade_plan.stop_loss < bull.trade_plan.entry_low < bull.trade_plan.target1 < bull.trade_plan.target2
    primary_bull = next(s for s in bull.strategies if s.is_primary)
    assert primary_bull.name == "Bull Call Spread"

    high_iv = by_sym["HIGHIVCO"]
    assert high_iv.derivatives.iv_regime == "High"
    primary_high_iv = next(s for s in high_iv.strategies if s.is_primary)
    assert primary_high_iv.name == "Bull Put Spread"

    bear = by_sym["BEARCO"]
    assert bear.signal in ("SELL / SHORT", "STRONG SHORT")
    assert bear.trade_plan.direction == "SHORT"
    assert bear.trade_plan.stop_loss > bear.trade_plan.entry_high > bear.trade_plan.target1 > bear.trade_plan.target2
    primary_bear = next(s for s in bear.strategies if s.is_primary)
    assert primary_bear.name == "Bear Put Spread"

    pain = by_sym["PAINCO"]
    assert pain.derivatives.max_pain == 1000.0

    assert result.regime.vix_regime == "Normal Vol"
    assert result.regime.advance_count + result.regime.decline_count == 4


def test_scan_universe_position_sizing_scales_with_risk_budget() -> None:
    adapter = _InMemoryAdapter()
    tight = scan_universe(adapter, [adapter.metas[0]], ScanConfig(capital_inr=500_000.0, risk_pct=0.5))
    wide = scan_universe(adapter, [adapter.metas[0]], ScanConfig(capital_inr=2_000_000.0, risk_pct=5.0))
    assert wide.recommendations[0].trade_plan.suggested_lots >= tight.recommendations[0].trade_plan.suggested_lots
    assert wide.recommendations[0].trade_plan.max_risk_inr > tight.recommendations[0].trade_plan.max_risk_inr


def test_scan_universe_with_demo_provider_end_to_end() -> None:
    metas = get_preset_metas("Top 15 Liquid F&O")
    result = scan_universe(DemoProvider(), metas, ScanConfig())
    assert len(result.recommendations) == 15
    scores = [r.score.total_score for r in result.recommendations]
    assert scores == sorted(scores, reverse=True)


def test_scan_universe_integrates_news_score_and_earnings_warnings() -> None:
    adapter = _InMemoryAdapter()
    with_news = scan_universe(adapter, adapter.metas, ScanConfig(include_news=True))
    by_sym = {r.meta.symbol: r for r in with_news.recommendations}

    assert by_sym["BULLCO"].news is not None
    assert by_sym["BULLCO"].score.news_score > 5.0
    assert by_sym["BEARCO"].news is not None
    assert by_sym["BEARCO"].score.news_score > 5.0  # bearish news confirms bearish thesis
    assert any("Earnings in 3d" in w for w in by_sym["BEARCO"].warnings)

    without_news = scan_universe(adapter, adapter.metas, ScanConfig(include_news=False))
    for rec in without_news.recommendations:
        assert rec.news is None
        assert rec.score.news_score == 5.0


def test_evaluate_snapshot_rescores_capital_without_refetching_provider() -> None:
    from fno_advisor.scanner import evaluate_snapshot, fetch_market_snapshot

    adapter = _InMemoryAdapter()
    snapshot = fetch_market_snapshot(adapter, adapter.metas, include_news=True)

    tight = evaluate_snapshot(snapshot, adapter.metas, ScanConfig(capital_inr=500_000.0, risk_pct=1.0))
    wide = evaluate_snapshot(snapshot, adapter.metas, ScanConfig(capital_inr=2_500_000.0, risk_pct=4.0))

    assert len(tight.recommendations) == len(wide.recommendations) == 4
    t_bull = next(r for r in tight.recommendations if r.meta.symbol == "BULLCO")
    w_bull = next(r for r in wide.recommendations if r.meta.symbol == "BULLCO")
    assert w_bull.trade_plan.max_risk_inr > t_bull.trade_plan.max_risk_inr
    assert w_bull.trade_plan.suggested_lots >= t_bull.trade_plan.suggested_lots


def test_high_conviction_directional_setup_includes_futures_in_recommended_strategies() -> None:
    adapter = _InMemoryAdapter()
    bull_meta, _, bear_meta, _ = adapter.metas

    # With sufficient capital & high conviction score (>=65), Long Futures & Short Futures appear
    high_cap = scan_universe(adapter, [bull_meta, bear_meta], ScanConfig(capital_inr=1_000_000.0))
    by_sym = {r.meta.symbol: r for r in high_cap.recommendations}
    assert any(s.name == "Long Futures" for s in by_sym["BULLCO"].strategies)
    assert any(s.name == "Short Futures" for s in by_sym["BEARCO"].strategies)

    # When capital is below est_futures_margin, Futures are omitted from Recommended strategies
    low_cap = scan_universe(adapter, [bull_meta], ScanConfig(capital_inr=50_000.0))
    assert not any(s.name == "Long Futures" for s in low_cap.recommendations[0].strategies)


def test_conviction_score_integrates_quant_edge_pillar_and_rewards_hurst_persistence() -> None:
    adapter = _InMemoryAdapter()
    dates = adapter.ohlcv["BULLCO"].index
    n = len(dates)

    # Smooth persistent uptrend (Hurst >= 0.58, low CHOP) vs oscillating choppy range
    smooth = np.linspace(800.0, 1180.0, n)
    adapter.ohlcv["TRENDCO"] = pd.DataFrame(
        {
            "Open": smooth - 2.0,
            "High": smooth + 5.0,
            "Low": smooth - 4.0,
            "Close": smooth,
            "Volume": np.full(n, 1_500_000.0),
        },
        index=dates,
    )
    osc = 950.0 + np.sin(np.arange(n) * 1.2) * 35.0
    osc[-1] = 1005.0
    adapter.ohlcv["CHOPCO"] = pd.DataFrame(
        {
            "Open": osc - 5.0,
            "High": osc + 14.0,
            "Low": osc - 14.0,
            "Close": osc,
            "Volume": np.full(n, 1_500_000.0),
        },
        index=dates,
    )
    trend_meta = StockMeta("TRENDCO", "TRENDCO.NS", "Trend Co", "IT", 500, 20.0)
    chop_meta = StockMeta("CHOPCO", "CHOPCO.NS", "Chop Co", "IT", 500, 20.0)
    adapter.fetch_option_chain = lambda meta, ohlcv: _chain_for(  # type: ignore[method-assign]
        meta, float(ohlcv["Close"].iloc[-1]), iv=0.18, fut_oi_chg_pct=6.5, ce_oi_bias=0.8, pe_oi_bias=1.3
    )

    res = scan_universe(adapter, [trend_meta, chop_meta], ScanConfig())
    by_sym = {r.meta.symbol: r for r in res.recommendations}
    trend_rec = by_sym["TRENDCO"]
    chop_rec = by_sym["CHOPCO"]

    assert 0.0 <= trend_rec.score.quant_score <= 12.0
    pillar_sum = (
        trend_rec.score.trend_score
        + trend_rec.score.momentum_score
        + trend_rec.score.derivatives_score
        + trend_rec.score.volatility_rr_score
        + trend_rec.score.quant_score
        + trend_rec.score.news_score
    )
    assert abs(trend_rec.score.total_score - round(pillar_sum, 1)) <= 0.2
    assert trend_rec.score.quant_score > chop_rec.score.quant_score
