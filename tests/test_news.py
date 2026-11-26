"""News sentiment scoring, Indian F&O catalyst detection, and NewsClient boundary tests."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from fno_advisor.analytics.news import analyze_news, score_headline
from fno_advisor.data.news_client import NewsClient
from fno_advisor.models import StockMeta


def test_score_headline_detects_indian_fno_positive_negative_negation_and_catalysts() -> None:
    pos1 = score_headline("Reliance beats Q3 estimates as Jio profit surges")
    assert pos1.sentiment_score > 0.25
    assert pos1.sentiment_label == "Positive"
    assert pos1.is_event_catalyst is True

    pos2 = score_headline("L&T bagged Rs 5,000 cr infrastructure order")
    assert pos2.sentiment_score > 0.2
    assert pos2.sentiment_label == "Positive"

    neg1 = score_headline("Sun Pharma receives USFDA Form 483 warning observation")
    assert neg1.sentiment_score < -0.25
    assert neg1.sentiment_label == "Negative"
    assert neg1.is_event_catalyst is True

    neg2 = score_headline("Company misses estimates as margin pressure hits")
    assert neg2.sentiment_score < -0.25
    assert neg2.sentiment_label == "Negative"

    negated = score_headline("Stock fails to beat profit estimates")
    assert negated.sentiment_score < 0.0
    assert negated.sentiment_label == "Negative"

    cat1 = score_headline("Board meeting for Q2 results next week")
    assert cat1.is_event_catalyst is True

    cat2 = score_headline("RBI monetary policy rate decision ahead")
    assert cat2.is_event_catalyst is True


def test_analyze_news_weights_recency_and_flags_imminent_earnings() -> None:
    ref = datetime(2026, 11, 26, 12, 0)
    raw_items = [
        {
            "title": "Stock surges after strong order win",
            "publisher": "ET",
            "published_at": ref - timedelta(days=9),
            "url": "https://example.com/old",
        },
        {
            "title": "Company misses estimates amid margin pressure and downgrade",
            "publisher": "MC",
            "published_at": ref - timedelta(hours=3),
            "url": "https://example.com/new",
        },
    ]

    near_snap = analyze_news(
        symbol="SUNPHARMA",
        raw_items=raw_items,
        upcoming_earnings_date=date(2026, 11, 29),
        ref_dt=ref,
        source="live",
    )
    assert near_snap.sentiment_score < 0.0
    assert near_snap.sentiment_label == "Negative"
    assert near_snap.days_to_earnings == 3
    assert any("IV" in f or "Earnings" in f or "earnings" in f for f in near_snap.event_risk_flags)

    far_snap = analyze_news(
        symbol="SUNPHARMA",
        raw_items=raw_items,
        upcoming_earnings_date=date(2026, 12, 21),
        ref_dt=ref,
        source="live",
    )
    assert far_snap.days_to_earnings == 25
    assert not any("IV" in f or "gap" in f.lower() for f in far_snap.event_risk_flags)


def test_news_client_parses_yfinance_and_rss_with_dedup_and_graceful_fallback() -> None:
    meta = StockMeta("RELIANCE", "RELIANCE.NS", "Reliance Industries", "Energy & Infra", 500, 20.0)
    today = date.today()
    earnings_dt = today + timedelta(days=4)

    def fake_yf_fetcher(yf_ticker: str) -> tuple[list[dict], date | None]:
        assert yf_ticker == "RELIANCE.NS"
        return (
            [
                {
                    "content": {
                        "title": "Reliance beats Q3 estimates as Jio profit surges",
                        "pubDate": f"{today.isoformat()}T09:30:00Z",
                        "provider": {"displayName": "Yahoo Finance"},
                        "canonicalUrl": {"url": "https://finance.yahoo.com/news/rel-1"},
                    }
                },
                {
                    "content": {
                        "title": "Brokerage upgrades Reliance target on retail growth",
                        "pubDate": f"{today.isoformat()}T08:00:00Z",
                        "provider": {"displayName": "Reuters"},
                        "canonicalUrl": {"url": "https://finance.yahoo.com/news/rel-2"},
                    }
                },
            ],
            earnings_dt,
        )

    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>Reliance beats Q3 estimates as Jio profit surges - Economic Times</title>
          <link>https://news.google.com/articles/1</link>
          <pubDate>{today.strftime('%a, %d %b %Y')} 10:00:00 GMT</pubDate>
          <source>Economic Times</source>
        </item>
        <item>
          <title>Reliance signs clean energy expansion deal - Mint</title>
          <link>https://news.google.com/articles/2</link>
          <pubDate>{today.strftime('%a, %d %b %Y')} 07:00:00 GMT</pubDate>
          <source>Mint</source>
        </item>
      </channel>
    </rss>"""

    client = NewsClient(
        yf_fetcher=fake_yf_fetcher,
        rss_fetcher=lambda query: rss_xml,
    )
    snap = client.fetch_news(meta)
    assert snap.source == "live"
    assert snap.upcoming_earnings_date == earnings_dt
    assert snap.days_to_earnings == 4
    assert snap.sentiment_label == "Positive"
    # Duplicate "Reliance beats Q3 estimates as Jio profit surges" should be deduplicated
    titles = [item.title for item in snap.items]
    assert len(titles) == 3
    assert any("clean energy expansion" in t.lower() for t in titles)

    # Graceful fallback when both external sources fail
    def failing_yf(_ticker: str) -> tuple[list[dict], date | None]:
        raise RuntimeError("Network blocked")

    def failing_rss(_query: str) -> str:
        raise TimeoutError("RSS timeout")

    failing_client = NewsClient(yf_fetcher=failing_yf, rss_fetcher=failing_rss)
    fallback_snap = failing_client.fetch_news(meta)
    assert fallback_snap.source == "unavailable"
    assert fallback_snap.items == []
    assert fallback_snap.sentiment_label == "Neutral"
    assert fallback_snap.sentiment_score == 0.0
