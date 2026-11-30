"""Free external news & earnings calendar client (yfinance + Google News India RSS)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable
from urllib.parse import quote_plus

import requests
from requests.adapters import HTTPAdapter
import yfinance as yf

from fno_advisor.analytics.news import analyze_news, neutral_news_snapshot
from fno_advisor.models import NewsSnapshot, StockMeta

YfNewsFetcher = Callable[[str], tuple[list[dict], date | None]]
RssFetcher = Callable[[str], str]


def _parse_datetime(raw: object, fallback: datetime) -> datetime:
    if isinstance(raw, datetime):
        return raw.astimezone(timezone.utc).replace(tzinfo=None) if raw.tzinfo else raw
    if isinstance(raw, (int, float)):
        try:
            return datetime.fromtimestamp(float(raw))
        except (OSError, ValueError):
            return fallback
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return dt.astimezone(timezone.utc).replace(tzinfo=None) if dt.tzinfo else dt
        except ValueError:
            pass
        try:
            dt = parsedate_to_datetime(s)
            return dt.astimezone(timezone.utc).replace(tzinfo=None) if dt.tzinfo else dt
        except (TypeError, ValueError):
            pass
    return fallback


def _extract_earnings_date(cal: object) -> date | None:
    if not cal:
        return None
    raw_dates = None
    if isinstance(cal, dict):
        raw_dates = cal.get("Earnings Date")
    elif hasattr(cal, "loc") and "Earnings Date" in getattr(cal, "index", []):
        raw_dates = cal.loc["Earnings Date"].tolist()

    if not raw_dates:
        return None
    if not isinstance(raw_dates, (list, tuple)):
        raw_dates = [raw_dates]

    today = date.today()
    candidates: list[date] = []
    for item in raw_dates:
        if isinstance(item, datetime):
            candidates.append(item.date())
        elif isinstance(item, date):
            candidates.append(item)
    future = sorted(d for d in candidates if d >= today)
    return future[0] if future else None


def _default_yf_fetcher(yf_ticker: str) -> tuple[list[dict], date | None]:
    ticker = yf.Ticker(yf_ticker)
    news_list = list(getattr(ticker, "news", None) or [])
    earnings_date: date | None = None
    try:
        earnings_date = _extract_earnings_date(ticker.calendar)
    except Exception:
        earnings_date = None
    return news_list, earnings_date


def _default_rss_fetcher(query: str, session: requests.Session | None = None) -> str:
    url = (
        "https://news.google.com/rss/search"
        f"?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    )
    client = session or requests
    resp = client.get(
        url,
        timeout=3.0,
        headers={"User-Agent": "Mozilla/5.0 (compatible; FnOAdvisor/0.1)"},
    )
    resp.raise_for_status()
    return resp.text


def _normalize_title(title: str) -> str:
    cleaned = re.sub(r"\s+-\s+[^-]+$", "", title).strip().lower()
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip()


def _parse_yf_items(raw_items: list[dict], fallback_dt: datetime) -> list[dict]:
    parsed: list[dict] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        content = entry.get("content") if isinstance(entry.get("content"), dict) else entry
        title = str(content.get("title") or "").strip()
        if not title:
            continue
        provider = content.get("provider")
        if isinstance(provider, dict):
            publisher = str(provider.get("displayName") or "Yahoo Finance")
        else:
            publisher = str(content.get("publisher") or "Yahoo Finance")

        canon = content.get("canonicalUrl")
        if isinstance(canon, dict):
            url = str(canon.get("url") or "")
        else:
            url = str(content.get("link") or "")

        pub_raw = content.get("pubDate") or content.get("providerPublishTime")
        pub_dt = _parse_datetime(pub_raw, fallback_dt)
        parsed.append(
            {
                "title": title,
                "publisher": publisher,
                "published_at": pub_dt,
                "url": url,
            }
        )
    return parsed


def _parse_rss_xml(xml_text: str, fallback_dt: datetime) -> list[dict]:
    if not xml_text or not xml_text.strip():
        return []
    root = ET.fromstring(xml_text)
    parsed: list[dict] = []
    for item in root.findall("./channel/item"):
        raw_title = (item.findtext("title") or "").strip()
        if not raw_title:
            continue
        source_el = item.find("source")
        publisher = (source_el.text or "").strip() if source_el is not None and source_el.text else "Google News"
        # Strip trailing " - Publisher" suffix if Google News appended it
        clean_title = re.sub(r"\s+-\s+[^-]+$", "", raw_title).strip() or raw_title
        url = (item.findtext("link") or "").strip()
        pub_dt = _parse_datetime(item.findtext("pubDate"), fallback_dt)
        parsed.append(
            {
                "title": clean_title,
                "publisher": publisher,
                "published_at": pub_dt,
                "url": url,
            }
        )
    return parsed


class NewsClient:
    """Fetches, deduplicates, and scores free Indian F&O news & earnings dates."""

    def __init__(
        self,
        yf_fetcher: YfNewsFetcher | None = None,
        rss_fetcher: RssFetcher | None = None,
    ) -> None:
        self._yf_fetcher = yf_fetcher or _default_yf_fetcher
        if rss_fetcher is not None:
            self._rss_fetcher = rss_fetcher
            self._rss_session = None
        else:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            sess.headers.update({"User-Agent": "Mozilla/5.0 (compatible; FnOAdvisor/0.1)"})
            self._rss_session = sess
            self._rss_fetcher = lambda q: _default_rss_fetcher(q, session=sess)

    def fetch_news(self, meta: StockMeta, max_items: int = 8) -> NewsSnapshot:
        now = datetime.now()
        combined: list[dict] = []
        earnings_date: date | None = None
        any_source_ok = False

        try:
            yf_raw, earnings_date = self._yf_fetcher(meta.yf_ticker)
            combined.extend(_parse_yf_items(yf_raw, now))
            any_source_ok = True
        except Exception:
            pass

        query = f"{meta.name} NSE stock" if not meta.is_index else f"{meta.symbol} NSE India"
        try:
            xml_text = self._rss_fetcher(query)
            combined.extend(_parse_rss_xml(xml_text, now))
            any_source_ok = True
        except Exception:
            pass

        if not any_source_ok and not combined and earnings_date is None:
            return neutral_news_snapshot(meta.symbol, source="unavailable")

        # Deduplicate preserving most recent item
        combined.sort(key=lambda x: x["published_at"], reverse=True)
        seen: set[str] = set()
        deduped: list[dict] = []
        for item in combined:
            norm = _normalize_title(item["title"])
            if not norm or norm in seen:
                continue
            seen.add(norm)
            deduped.append(item)
            if len(deduped) >= max_items:
                break

        return analyze_news(
            symbol=meta.symbol,
            raw_items=deduped,
            upcoming_earnings_date=earnings_date,
            ref_dt=now,
            source="live",
        )
