"""新闻抓取与三层降噪过滤引擎（Finnhub company-news）。

降噪漏斗：
1. 时间窗口：仅保留过去 24 小时；
2. 软文过滤：剔除 “Why ... Stock Is Moving / N Stocks to Buy / Should You Buy” 等标题党；
3. 来源与聚类：仅保留主流权威媒体，按事件类型聚类，每类最多保留最新 2 条。
"""

from __future__ import annotations

import html
import logging
import os
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

import config

logger = logging.getLogger(__name__)

_SOFT_ARTICLE_REGEXES = [re.compile(pattern, re.IGNORECASE) for pattern in config.SOFT_ARTICLE_PATTERNS]

# 顺序即优先级：先命中者作为事件标签
_EVENT_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    (
        "监管/诉讼/政策",
        (
            "lawsuit", "sues", "sued", "probe", "investigation", "antitrust", "regulator", "regulatory",
            "fine", "penalty", "export control", "sanction", "tariff", "subpoena", "injunction",
            " sec ", "ftc", "doj", "commerce department", "ban ",
        ),
    ),
    (
        "并购/投资",
        (
            "acquisition", "acquire", "merger", "merges", "buyout", "takeover", "stake",
            "strategic investment", "invests", "investment", "joint venture",
        ),
    ),
    (
        "财报/业绩",
        (
            "earnings", "quarterly", "quarter ", "revenue", "profit", "guidance", "eps",
            "results", "sales", "outlook", "beats", "misses", "forecast",
        ),
    ),
    (
        "分析师评级",
        (
            "upgrade", "downgrade", "price target", "initiates", "rating", "overweight",
            "underweight", "analyst", "neutral",
        ),
    ),
    (
        "资本运作",
        (
            "dividend", "buyback", "repurchase", "offering", "senior notes", "credit facility",
            "financing", "ipo", "stock split", "debt sale",
        ),
    ),
    (
        "产品/订单/合作",
        (
            "launch", "unveil", "partner", "partnership", "contract", "supply", "customer",
            "order", "product", "chip", "factory", "plant", "expansion", "collaborat",
        ),
    ),
    (
        "人事/治理",
        ("ceo", "cfo", "coo", "resign", "step down", "appoint", "board", "executive", "management"),
    ),
    (
        "宏观/行业",
        ("fed", "inflation", "interest rate", "rate cut", "rate hike", "jobs", "cpi", "oil", "economy"),
    ),
]


def _clean_text(value: Any, max_chars: int) -> str:
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"
    return text


def _media_tier(source: str) -> Optional[int]:
    lowered = source.lower()
    for alias, tier in sorted(config.AUTHORITATIVE_MEDIA.items(), key=lambda item: -len(item[0])):
        if alias in lowered:
            return tier
    return None


def _is_soft_article(headline: str) -> bool:
    return any(regex.search(headline) for regex in _SOFT_ARTICLE_REGEXES)


def _classify_event(headline: str, summary: str) -> str:
    text = f" {headline} {summary} ".lower()
    for event, keywords in _EVENT_RULES:
        if any(keyword in text for keyword in keywords):
            return event
    return "其他"


def _parse_published_at(article: Dict[str, Any]) -> Optional[datetime]:
    raw = article.get("datetime", article.get("publishedAt"))
    if raw is None:
        return None
    try:
        if isinstance(raw, (int, float)):
            return datetime.fromtimestamp(float(raw), tz=timezone.utc)
        text = str(raw).strip()
        if text.replace(".", "", 1).isdigit():
            return datetime.fromtimestamp(float(text), tz=timezone.utc)
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def _safe_url(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    url = value.strip()
    if re.match(r"^https?://", url, re.IGNORECASE):
        return url[:500]
    return ""


def _normalize_title_key(headline: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", headline.lower())


class NewsFetcher:
    def __init__(self, api_key: Optional[str] = None, session: Optional[requests.Session] = None) -> None:
        resolved_key = api_key if api_key is not None else os.getenv("FINNHUB_API_KEY", "")
        self.api_key = (resolved_key or "").strip()
        self.session = session or requests.Session()

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def fetch(
        self,
        ticker: str,
        company_name: Optional[str] = None,
        hours: int = config.NEWS_LOOKBACK_HOURS,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        ticker = ticker.strip().upper()
        current_time = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        result: Dict[str, Any] = {
            "ticker": ticker,
            "company_name": company_name or ticker,
            "available": False,
            "fetch_time": current_time.isoformat(),
            "lookback_hours": hours,
            "funnel": {
                "raw_count": 0,
                "invalid_or_stale": 0,
                "after_time_window": 0,
                "soft_article_dropped": 0,
                "untrusted_source_dropped": 0,
                "duplicate_dropped": 0,
                "kept_count": 0,
            },
            "events": [],
            "articles": [],
            "reason": None,
        }

        if not self.api_key:
            result["reason"] = "FINNHUB_API_KEY 未配置"
            logger.info("%s 新闻抓取跳过：FINNHUB_API_KEY 未配置", ticker)
            return result

        from_date = (current_time - timedelta(hours=hours + 1)).strftime("%Y-%m-%d")
        to_date = current_time.strftime("%Y-%m-%d")
        params = {"symbol": ticker, "from": from_date, "to": to_date, "token": self.api_key}

        try:
            response = self.session.get(
                config.FINNHUB_COMPANY_NEWS_URL,
                params=params,
                timeout=config.NEWS_REQUEST_TIMEOUT,
            )
        except requests.RequestException as exc:
            # 不记录异常文本，避免 URL 中的 token 泄露
            logger.warning("%s Finnhub 请求异常：%s", ticker, type(exc).__name__)
            result["reason"] = f"Finnhub 网络异常（{type(exc).__name__}）"
            return result

        if response.status_code != 200:
            message = ""
            try:
                body = response.json()
                if isinstance(body, dict):
                    message = str(body.get("error") or body.get("message") or "")
            except ValueError:
                message = ""
            if response.status_code == 429:
                message = "Finnhub 请求限流，请降低频率或稍后重试"
            result["reason"] = f"Finnhub HTTP {response.status_code}" + (f"：{message[:120]}" if message else "")
            logger.warning("%s 新闻抓取失败：%s", ticker, result["reason"])
            return result

        try:
            payload = response.json()
        except ValueError:
            result["reason"] = "Finnhub 返回非 JSON 数据"
            logger.warning("%s %s", ticker, result["reason"])
            return result

        if not isinstance(payload, list):
            result["reason"] = "Finnhub 返回格式异常（预期列表）"
            logger.warning("%s %s", ticker, result["reason"])
            return result

        result["available"] = True
        funnel = result["funnel"]
        funnel["raw_count"] = len(payload)

        candidates: List[Tuple[datetime, Dict[str, Any]]] = []
        for raw_article in payload:
            if not isinstance(raw_article, dict):
                funnel["invalid_or_stale"] += 1
                continue
            published_at = _parse_published_at(raw_article)
            headline = _clean_text(raw_article.get("headline"), 240)
            if published_at is None or not headline:
                funnel["invalid_or_stale"] += 1
                continue
            # 窗口：过去 N 小时；允许最多 2 小时时钟偏差，其余视为无效未来时间
            if published_at < current_time - timedelta(hours=hours) or published_at > current_time + timedelta(hours=2):
                funnel["invalid_or_stale"] += 1
                continue

            summary = _clean_text(raw_article.get("summary"), config.NEWS_SUMMARY_MAX_CHARS)
            source = _clean_text(raw_article.get("source"), 80) or "未知来源"
            url = _safe_url(raw_article.get("url"))
            event = _classify_event(headline, summary)
            article = {
                "headline": headline,
                "summary": summary,
                "source": source,
                "url": url,
                "event": event,
                "published_at": published_at.isoformat(),
            }
            candidates.append((published_at, article))

        funnel["after_time_window"] = len(candidates)

        # 第二层：软文/荐股/标题党关键词过滤
        after_soft: List[Tuple[datetime, Dict[str, Any]]] = []
        for published_at, article in candidates:
            if _is_soft_article(article["headline"]):
                funnel["soft_article_dropped"] += 1
                continue
            after_soft.append((published_at, article))

        # 第三层：权威媒体白名单
        after_source: List[Tuple[datetime, Dict[str, Any]]] = []
        for published_at, article in after_soft:
            tier = _media_tier(article["source"])
            if tier is None:
                funnel["untrusted_source_dropped"] += 1
                continue
            article["media_tier"] = tier
            after_source.append((published_at, article))

        # 去重：同一规范化标题或同一 URL 只保留媒体层级更高/更新的一条
        after_source.sort(key=lambda item: (item[1]["media_tier"], -item[0].timestamp()))
        seen_titles = set()
        seen_urls = set()
        deduped: List[Tuple[datetime, Dict[str, Any]]] = []
        for published_at, article in after_source:
            title_key = _normalize_title_key(article["headline"])
            url_key = article["url"].rstrip("/").lower()
            if (title_key and title_key in seen_titles) or (url_key and url_key in seen_urls):
                funnel["duplicate_dropped"] += 1
                continue
            if title_key:
                seen_titles.add(title_key)
            if url_key:
                seen_urls.add(url_key)
            deduped.append((published_at, article))

        # 按事件聚类
        grouped: Dict[str, List[Tuple[datetime, Dict[str, Any]]]] = defaultdict(list)
        for item in deduped:
            grouped[item[1]["event"]].append(item)

        def rank_key(item: Tuple[datetime, Dict[str, Any]]) -> Tuple[int, float]:
            published_at, article = item
            return article["media_tier"], -published_at.timestamp()

        matched_counts = {event: len(items) for event, items in grouped.items()}
        clusters: List[Dict[str, Any]] = []
        for event, items in grouped.items():
            items.sort(key=rank_key)
            best_tier = min(article["media_tier"] for _, article in items)
            latest = max(published for published, _ in items)
            clusters.append(
                {
                    "event": event,
                    "best_tier": best_tier,
                    "latest": latest,
                    "items": items[: config.NEWS_MAX_PER_EVENT],
                }
            )
        clusters.sort(key=lambda cluster: (cluster["best_tier"], -cluster["latest"].timestamp()))
        clusters = clusters[: config.NEWS_MAX_EVENTS]

        pool: List[Tuple[datetime, Dict[str, Any]]] = []
        for cluster in clusters:
            pool.extend(cluster["items"])
        pool.sort(key=rank_key)
        selected = pool[: config.NEWS_MAX_ARTICLES]
        funnel["kept_count"] = len(selected)

        selected_by_event: Dict[str, List[Tuple[datetime, Dict[str, Any]]]] = defaultdict(list)
        for item in selected:
            selected_by_event[item[1]["event"]].append(item)

        events_out: List[Dict[str, Any]] = []
        for event, items in selected_by_event.items():
            items.sort(key=rank_key)
            events_out.append(
                {
                    "event": event,
                    "matched_count": matched_counts.get(event, len(items)),
                    "selected_count": len(items),
                    "latest_at": items[0][0].isoformat(),
                    "headlines": [article["headline"] for _, article in items],
                }
            )

        result["events"] = events_out
        result["articles"] = [article for _, article in selected]
        logger.info(
            "%s 新闻降噪：原始 %d → 24h %d → 剔除软文 %d → 权威媒体 %d → 去重/聚类保留 %d",
            ticker,
            funnel["raw_count"],
            funnel["after_time_window"],
            funnel["soft_article_dropped"],
            funnel["after_time_window"] - funnel["soft_article_dropped"] - funnel["untrusted_source_dropped"],
            funnel["kept_count"],
        )
        return result
