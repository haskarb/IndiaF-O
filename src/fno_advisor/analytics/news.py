"""Financial-lexicon news sentiment scorer and Indian F&O event-catalyst detector."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Mapping, Sequence

from fno_advisor.models import (
    NewsItem,
    NewsSentimentLabel,
    NewsSnapshot,
    NewsSource,
)

_POSITIVE_PHRASES: dict[str, float] = {
    "beats estimates": 0.9,
    "beat estimates": 0.9,
    "beats q": 0.85,
    "order win": 0.8,
    "new order": 0.75,
    "rate cut": 0.65,
    "clean chit": 0.85,
    "usfda approval": 0.9,
    "target raised": 0.75,
    "guidance raised": 0.85,
    "record profit": 0.85,
    "margin expansion": 0.75,
    "share buyback": 0.7,
    "capacity expansion": 0.65,
}

_NEGATIVE_PHRASES: dict[str, float] = {
    "form 483": -0.95,
    "margin pressure": -0.85,
    "misses estimates": -0.9,
    "missed estimates": -0.9,
    "guidance cut": -0.9,
    "target cut": -0.75,
    "sebi notice": -0.85,
    "sebi probe": -0.9,
    "import alert": -0.95,
    "profit warning": -0.9,
    "debt concern": -0.75,
    "pledge increase": -0.7,
}

_POSITIVE_WORDS: dict[str, float] = {
    "beat": 0.7,
    "beats": 0.75,
    "surge": 0.75,
    "surges": 0.75,
    "surged": 0.75,
    "soar": 0.7,
    "soars": 0.7,
    "rally": 0.65,
    "rallies": 0.65,
    "upgrade": 0.8,
    "upgrades": 0.8,
    "upgraded": 0.8,
    "outperform": 0.7,
    "buy": 0.5,
    "bullish": 0.75,
    "growth": 0.55,
    "profit": 0.45,
    "bagged": 0.8,
    "wins": 0.65,
    "win": 0.65,
    "approved": 0.75,
    "approval": 0.75,
    "expansion": 0.55,
    "strong": 0.6,
    "record": 0.55,
    "dividend": 0.45,
    "buyback": 0.65,
    "acquisition": 0.4,
    "partnership": 0.45,
    "deal": 0.4,
}

_NEGATIVE_WORDS: dict[str, float] = {
    "miss": -0.7,
    "misses": -0.75,
    "missed": -0.75,
    "slump": -0.8,
    "slumps": -0.8,
    "plunge": -0.85,
    "plunges": -0.85,
    "fall": -0.55,
    "falls": -0.55,
    "drop": -0.55,
    "drops": -0.55,
    "downgrade": -0.85,
    "downgrades": -0.85,
    "downgraded": -0.85,
    "underperform": -0.7,
    "sell": -0.55,
    "bearish": -0.75,
    "warning": -0.8,
    "observation": -0.55,
    "observations": -0.55,
    "usfda": -0.35,
    "penalty": -0.8,
    "fine": -0.65,
    "probe": -0.75,
    "fraud": -0.95,
    "default": -0.9,
    "loss": -0.7,
    "losses": -0.75,
    "weak": -0.65,
    "cut": -0.55,
    "cuts": -0.55,
    "pressure": -0.55,
    "lawsuit": -0.75,
    "resigns": -0.7,
    "resignation": -0.7,
    "delay": -0.55,
}

_NEGATION_WORDS = {
    "no",
    "not",
    "never",
    "fails",
    "failed",
    "fail",
    "unable",
    "without",
    "misses",
    "missed",
    "halt",
    "halted",
    "unlikely",
}

_CATALYST_KEYWORDS = (
    "q1",
    "q2",
    "q3",
    "q4",
    "results",
    "earnings",
    "board meeting",
    "dividend",
    "bonus",
    "split",
    "buyback",
    "agm",
    "rbi",
    "monetary policy",
    "rate decision",
    "budget",
    "usfda",
    "sebi",
    "merger",
    "demerger",
    "ipo",
    "f&o ban",
    "guidance",
)


@dataclass(frozen=True)
class HeadlineScore:
    """Lexicon sentiment and catalyst detection output for a single headline."""

    sentiment_score: float
    sentiment_label: NewsSentimentLabel
    is_event_catalyst: bool


def _label_from_score(score: float) -> NewsSentimentLabel:
    if score >= 0.15:
        return "Positive"
    if score <= -0.15:
        return "Negative"
    return "Neutral"


def score_headline(title: str) -> HeadlineScore:
    """Score an Indian equity/F&O headline in [-1.0, +1.0] with negation handling."""
    lower = title.lower()
    is_catalyst = any(kw in lower for kw in _CATALYST_KEYWORDS)

    tokens = re.findall(r"[a-z0-9']+", lower)
    total = 0.0
    hits = 0

    # Phrase pass first
    for phrase, weight in _POSITIVE_PHRASES.items():
        if phrase in lower:
            # Check if a negation word precedes the phrase in the headline
            idx = lower.find(phrase)
            prefix_tokens = re.findall(r"[a-z0-9']+", lower[:idx])[-3:]
            if any(t in _NEGATION_WORDS for t in prefix_tokens):
                total -= abs(weight)
            else:
                total += weight
            hits += 1

    for phrase, weight in _NEGATIVE_PHRASES.items():
        if phrase in lower:
            total += weight
            hits += 1

    # Token pass with 3-token negation window
    for i, tok in enumerate(tokens):
        window = tokens[max(0, i - 3) : i]
        negated = any(w in _NEGATION_WORDS for w in window)
        if tok in _POSITIVE_WORDS:
            val = _POSITIVE_WORDS[tok]
            total += (-val * 0.9) if negated else val
            hits += 1
        elif tok in _NEGATIVE_WORDS:
            val = _NEGATIVE_WORDS[tok]
            total += (-val * 0.5) if negated else val
            hits += 1

    if hits == 0:
        score = 0.0
    else:
        # Smooth saturation into [-1, 1]
        score = round(math.tanh(total / max(1.0, math.sqrt(hits))), 3)

    return HeadlineScore(
        sentiment_score=score,
        sentiment_label=_label_from_score(score),
        is_event_catalyst=is_catalyst,
    )


def neutral_news_snapshot(
    symbol: str, source: NewsSource = "unavailable"
) -> NewsSnapshot:
    """Return a neutral fallback `NewsSnapshot` when no headlines are available."""
    return NewsSnapshot(
        symbol=symbol,
        items=[],
        sentiment_score=0.0,
        sentiment_label="Neutral",
        upcoming_earnings_date=None,
        days_to_earnings=None,
        event_risk_flags=[],
        source=source,
    )


def analyze_news(
    symbol: str,
    raw_items: Sequence[Mapping[str, object]],
    upcoming_earnings_date: date | None = None,
    ref_dt: datetime | None = None,
    source: NewsSource = "live",
) -> NewsSnapshot:
    """Score headlines, apply exponential recency decay, and detect earnings/event risks."""
    now = ref_dt or datetime.now()
    scored_items: list[NewsItem] = []

    for raw in raw_items:
        title = str(raw.get("title") or "").strip()
        if not title:
            continue
        publisher = str(raw.get("publisher") or "Market News").strip()
        url = str(raw.get("url") or "").strip()
        pub_dt = raw.get("published_at")
        if not isinstance(pub_dt, datetime):
            pub_dt = now

        res = score_headline(title)
        scored_items.append(
            NewsItem(
                title=title,
                publisher=publisher,
                published_at=pub_dt,
                url=url,
                sentiment_score=res.sentiment_score,
                sentiment_label=res.sentiment_label,
                is_event_catalyst=res.is_event_catalyst,
            )
        )

    scored_items.sort(key=lambda x: x.published_at, reverse=True)

    # Exponential recency decay (~72h half-life)
    weighted_sum = 0.0
    weight_total = 0.0
    for item in scored_items:
        age_hours = max(0.0, (now - item.published_at).total_seconds() / 3600.0)
        decay = math.exp(-age_hours / 72.0)
        weight = decay * (1.2 if item.is_event_catalyst else 1.0)
        weighted_sum += item.sentiment_score * weight
        weight_total += weight

    agg_score = round(weighted_sum / weight_total, 3) if weight_total > 0 else 0.0
    agg_label = _label_from_score(agg_score)

    days_to_earnings: int | None = None
    event_risk_flags: list[str] = []
    if upcoming_earnings_date is not None:
        days_to_earnings = (upcoming_earnings_date - now.date()).days
        if 0 <= days_to_earnings <= 7:
            event_risk_flags.append(
                f"Earnings in {days_to_earnings}d ({upcoming_earnings_date.strftime('%d %b')}): "
                "elevated overnight gap & post-results IV crush risk; prefer defined-risk spreads."
            )
        elif 8 <= days_to_earnings <= 14:
            event_risk_flags.append(
                f"Upcoming quarterly results in {days_to_earnings}d ({upcoming_earnings_date.strftime('%d %b')}); "
                "monitor pre-earnings IV expansion."
            )

    neg_catalysts = [
        it for it in scored_items[:5] if it.is_event_catalyst and it.sentiment_label == "Negative"
    ]
    if neg_catalysts:
        event_risk_flags.append(
            f"Negative catalyst headline: \"{neg_catalysts[0].title}\""
        )

    return NewsSnapshot(
        symbol=symbol,
        items=scored_items,
        sentiment_score=agg_score,
        sentiment_label=agg_label,
        upcoming_earnings_date=upcoming_earnings_date,
        days_to_earnings=days_to_earnings,
        event_risk_flags=event_risk_flags,
        source=source,
    )
