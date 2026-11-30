"""Core typed domain models for the India F&O Advisor."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal

import pandas as pd

OptionType = Literal["CE", "PE"]
LegType = Literal["CE", "PE", "FUT", "EQ"]
ChainSource = Literal["kite_live", "nse_live", "bs_estimated", "demo"]
OIBuildupType = Literal[
    "Long Buildup",
    "Short Covering",
    "Short Buildup",
    "Long Unwinding",
    "Neutral",
]
IVRegime = Literal["Low", "Normal", "High"]
SignalLabel = Literal[
    "STRONG BUY",
    "BUY",
    "WATCHLIST",
    "SELL / SHORT",
    "STRONG SHORT",
]
BiasLabel = Literal["Bullish", "Bearish", "Neutral"]
DirectionLabel = Literal["LONG", "SHORT", "NEUTRAL"]
NewsSentimentLabel = Literal["Positive", "Negative", "Neutral"]
NewsSource = Literal["live", "demo", "unavailable"]


@dataclass(frozen=True)
class StockMeta:
    """Metadata describing an NSE F&O underlying."""

    symbol: str
    yf_ticker: str
    name: str
    sector: str
    lot_size: int
    strike_step: float
    is_index: bool = False


@dataclass
class OptionContract:
    """Single option strike contract for a given expiry and option type."""

    strike: float
    option_type: OptionType
    expiry: date
    ltp: float
    oi: int
    change_in_oi: int
    volume: int
    iv: float
    bid: float = 0.0
    ask: float = 0.0
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0


@dataclass
class OptionChain:
    """Option chain snapshot for a single underlying and target positional expiry."""

    symbol: str
    spot: float
    expiry: date
    dte: int
    lot_size: int
    contracts: list[OptionContract]
    futures_price: float | None = None
    futures_oi: int | None = None
    futures_oi_change_pct: float | None = None
    source: ChainSource = "bs_estimated"
    as_of: datetime = field(default_factory=datetime.now)


@dataclass
class TechnicalSnapshot:
    """Swing/positional technical and realized-volatility metrics."""

    spot: float
    prev_close: float
    change_pct: float
    ema20: float
    ema50: float
    ema200: float
    rsi14: float
    macd: float
    macd_signal: float
    macd_hist: float
    adx14: float
    atr14: float
    atr_pct: float
    donchian_high_20: float
    donchian_low_20: float
    volume_ratio: float
    rs_vs_nifty_20d: float
    hv20: float
    hv60: float
    hv_rank: float
    trend_state: str
    chop14: float = 50.0
    efficiency_ratio: float = 0.30
    entry_trigger: str = "Trend Continuation"
    ut_bot_trend: Literal["Bullish", "Bearish"] = "Bullish"
    hurst: float = 0.50
    zscore_20d: float = 0.0


@dataclass
class DerivativesSnapshot:
    """Option chain and open-interest analytics."""

    oi_buildup: OIBuildupType
    oi_change_pct: float
    pcr_oi: float
    pcr_change_oi: float
    max_pain: float
    call_wall: float
    put_wall: float
    atm_iv: float
    iv_hv_ratio: float
    iv_regime: IVRegime
    futures_basis_pct: float
    source: ChainSource


@dataclass
class ScoreBreakdown:
    """6-pillar directional conviction score (0–100)."""

    trend_score: float
    momentum_score: float
    derivatives_score: float
    volatility_rr_score: float
    total_score: float
    news_score: float = 5.0
    quant_score: float = 6.0


@dataclass
class NewsItem:
    """Single external news headline with lexicon sentiment and catalyst tagging."""

    title: str
    publisher: str
    published_at: datetime
    url: str
    sentiment_score: float
    sentiment_label: NewsSentimentLabel
    is_event_catalyst: bool = False


@dataclass
class NewsSnapshot:
    """Aggregated news sentiment and upcoming event-risk state for an F&O underlying."""

    symbol: str
    items: list[NewsItem]
    sentiment_score: float
    sentiment_label: NewsSentimentLabel
    upcoming_earnings_date: date | None = None
    days_to_earnings: int | None = None
    event_risk_flags: list[str] = field(default_factory=list)
    source: NewsSource = "unavailable"


@dataclass
class TradePlan:
    """Actionable swing stock/futures entry, stop-loss, targets, and sizing."""

    direction: DirectionLabel
    entry_low: float
    entry_high: float
    stop_loss: float
    target1: float
    target2: float
    risk_reward: float
    lot_size: int
    notional_value: float
    est_futures_margin: float
    suggested_lots: int
    max_risk_inr: float


@dataclass
class OptionLeg:
    """Single leg of a multi-leg F&O or equity strategy."""

    action: Literal["BUY", "SELL"]
    option_type: LegType
    strike: float
    expiry: date
    premium: float
    lots: int
    lot_size: int
    iv: float
    delta: float
    gamma: float
    theta: float
    vega: float


@dataclass
class OptionStrategy:
    """Evaluated F&O strategy with payoff metrics, net Greeks, and educational metadata."""

    name: str
    bias: BiasLabel
    rationale: str
    legs: list[OptionLeg]
    net_debit_credit_per_share: float
    net_cashflow_inr: float
    max_profit_inr: float | None
    max_loss_inr: float | None
    breakevens: list[float]
    pop_pct: float
    risk_reward: float | None
    net_delta: float
    net_theta_inr: float
    net_vega_inr: float
    est_margin_inr: float
    is_primary: bool = False
    category: str = "Directional"
    market_view: str = ""
    how_it_works: str = ""
    typical_pop: str = ""
    risk_reward_shape: str = ""
    eval_expiry: date | None = None
    warnings: list[str] = field(default_factory=list)
    fit_score: float = 0.0


@dataclass
class StockRecommendation:
    """Complete recommendation output combining stock, derivatives, and option plays."""

    meta: StockMeta
    signal: SignalLabel
    bias: BiasLabel
    score: ScoreBreakdown
    technicals: TechnicalSnapshot
    derivatives: DerivativesSnapshot
    trade_plan: TradePlan
    strategies: list[OptionStrategy]
    reasons: list[str]
    warnings: list[str]
    ohlcv: pd.DataFrame
    option_chain: OptionChain
    news: NewsSnapshot | None = None


@dataclass
class MarketRegime:
    """Overall market context across NIFTY 50, India VIX, and F&O breadth."""

    nifty_spot: float
    nifty_change_pct: float
    nifty_trend: str
    india_vix: float
    vix_regime: str
    advance_count: int
    decline_count: int
    source_summary: str
    nifty_sparkline: list[float] = field(default_factory=list)
    as_of: datetime = field(default_factory=datetime.now)
