"""核心量化与微观结构计算引擎（纯数学逻辑，不调用大模型）。

五大维度：
1. 量价结构与筹码分布：ATR14、VPVR/POC、CMF20、量比、支撑/止损与量价信号
2. 大师级基本面与周期雷达：巴菲特安全边际、温斯坦四阶段、马克斯情绪钟摆
3. 期权做市商微观结构：未来两个到期日的 Call Wall / Put Wall 与净 GEX 估算
4. 产业链先行传导与超额收益：行业 ETF Alpha、上下游关联标的涨跌幅
5. 10 年历史相似分形回测：15 日标准化收益率 + 波动率特征，余弦相似度 Top15
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy.spatial.distance import cdist
from scipy.stats import norm

import config

logger = logging.getLogger(__name__)

_SINA_KLINE_URL = "https://stock.finance.sina.com.cn/usstock/api/jsonp_v2.php/var%20_{ticker}_=/US_MinKService.getDailyK"
_SINA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}

_NASDAQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}
_NASDAQ_SUMMARY_URL = "https://api.nasdaq.com/api/quote/{ticker}/summary?assetclass=stocks"
_NASDAQ_PROFILE_URL = "https://api.nasdaq.com/api/company/{ticker}/company-profile?assetclass=stocks"
_NASDAQ_FINANCIALS_URL = "https://api.nasdaq.com/api/company/{ticker}/financials?frequency=1"
_NASDAQ_FORECAST_URL = "https://api.nasdaq.com/api/analyst/{ticker}/earnings-forecast"
_NASDAQ_OPTION_CHAIN_URL = (
    "https://api.nasdaq.com/api/quote/{ticker}/option-chain"
    "?assetclass=stocks&limit=5000&fromdate={fromdate}&todate={todate}"
)

_SEC_HEADERS = {
    "User-Agent": "US-Equity-Research research@example.com",
    "Accept-Encoding": "gzip, deflate",
}
_SEC_TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
_SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_SEC_TICKER_CIK_CACHE: Dict[str, str] = {}

_PERIOD_DAYS = {
    "1mo": 21,
    "3mo": 63,
    "6mo": 126,
    "1y": 252,
    "2y": 504,
    "5y": 1260,
    "10y": 2520,
    "max": 10**6,
}

_COLUMN_MAP = {
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "adj close": "Adj Close",
    "volume": "Volume",
}


class DataUnavailableError(RuntimeError):
    """行情数据不足以完成量化分析时抛出。"""


def _supply_chain_edge_metadata(ticker: str, peer: str) -> Dict[str, Any]:
    """Return edge-level evidence; reverse lookup supports the same disclosed relationship."""
    evidence_map = getattr(config, "SUPPLY_CHAIN_EDGE_EVIDENCE", {})
    evidence = evidence_map.get((ticker, peer))
    direction = "disclosed_from_company"
    if evidence is None:
        evidence = evidence_map.get((peer, ticker))
        direction = "reverse_edge_view"
    if evidence is None:
        return {
            "relationship_type": "industry_inference",
            "evidence_status": "unverified_industry_inference",
            "source_url": None,
            "source_title": None,
            "source_date": None,
            "last_verified": None,
            "evidence_direction": None,
        }
    return {**evidence, "evidence_direction": direction}


def _history_data_policy(source: str) -> Dict[str, str]:
    """描述历史价格与成交量口径；不对供应商成交量做未经验证的二次调整。"""
    normalized_source = str(source or "unknown").strip().lower()
    if normalized_source == "yahoo":
        return {
            "price_basis": "Yahoo Finance OHLC with yfinance auto_adjust=True; OHLC is adjusted using Yahoo's adjusted-close ratio, which reflects split and dividend adjustments.",
            "volume_basis": "Yahoo-reported daily Volume; yfinance auto_adjust does not transform the Volume column.",
            "volume_corporate_action_status": "Provider-side split adjustment is not independently verified by this pipeline; no additional local volume adjustment is applied.",
        }
    if normalized_source == "sina":
        return {
            "price_basis": "Sina Finance daily OHLC; corporate-action adjustment basis is unverified.",
            "volume_basis": "Sina Finance reported daily Volume; adjustment basis is unverified.",
            "volume_corporate_action_status": "Unverified; no local adjustment is applied.",
        }
    return {
        "price_basis": "Unknown; source-specific adjustment basis is unavailable.",
        "volume_basis": "Unknown; source-specific volume basis is unavailable.",
        "volume_corporate_action_status": "Unknown; no local adjustment is applied.",
    }


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def _to_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _parse_loose_number(value: Any) -> Optional[float]:
    """解析带货币/千分位/百分号或占位符（--、N/A）的数值。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return _to_float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    if text in {"", "--", "-", "N/A", "NA", "nan", "None"}:
        return None
    return _to_float(text)


def _http_get_json(url: str, headers: Dict[str, str], timeout: float = 18.0, retries: int = 2) -> Any:
    last_error: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(0.7)
    raise RuntimeError(f"HTTP JSON 获取失败：{type(last_error).__name__}") from last_error


def _round_opt(value: Any, digits: int = 2) -> Optional[float]:
    number = _to_float(value)
    if number is None:
        return None
    return round(number, digits)


def sanitize_for_json(obj: Any) -> Any:
    """递归把 numpy / pandas / NaN 值转换成可 JSON 序列化的原生类型。"""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        number = float(obj)
        return number if math.isfinite(number) else None
    if isinstance(obj, (int, str)) or obj is None:
        return obj
    return str(obj)


def _fmt_date(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except Exception:
        return None


def _period_rank(period: str) -> int:
    return _PERIOD_DAYS.get(str(period).lower(), 0)


# ---------------------------------------------------------------------------
# 行情下载与清洗
# ---------------------------------------------------------------------------
def _normalize_ohlcv(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """标准化日线 OHLCV；任何关键字段缺失或结构异常时拒绝整批数据。"""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None

    mapped: Dict[Any, str] = {}
    used = set()
    for col in df.columns:
        parts = [str(p) for p in col] if isinstance(col, tuple) else [str(col)]
        for part in parts:
            key = part.strip().lower()
            if key in _COLUMN_MAP and _COLUMN_MAP[key] not in used:
                mapped[col] = _COLUMN_MAP[key]
                used.add(_COLUMN_MAP[key])
                break

    required = ("Open", "High", "Low", "Close", "Volume")
    if any(column not in used for column in required):
        return None

    clean = df[list(mapped.keys())].copy()
    clean.columns = list(mapped.values())
    clean = clean.loc[:, ~clean.columns.duplicated(keep="first")]
    clean = clean[list(required)]

    for col in required:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    try:
        index = pd.DatetimeIndex(pd.to_datetime(clean.index, errors="coerce"))
        if index.hasnans:
            return None
        if index.tz is not None:
            index = index.tz_localize(None)
        clean.index = index
    except (TypeError, ValueError, OverflowError):
        return None

    # 不静默去重或重排：这些情况可能掩盖上游数据源问题。
    if clean.index.has_duplicates or not clean.index.is_monotonic_increasing:
        return None

    values = clean.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return None

    prices = clean[["Open", "High", "Low", "Close"]]
    if (prices <= 0).any().any() or (clean["Volume"] < 0).any():
        return None

    # OHLC 必须满足真实 K 线的价格边界关系。
    if (clean["High"] < clean[["Open", "Close", "Low"]].max(axis=1)).any():
        return None
    if (clean["Low"] > clean[["Open", "Close", "High"]].min(axis=1)).any():
        return None

    return clean.astype(float)


def _extract_ticker_frame(raw: Any, ticker: str) -> Optional[pd.DataFrame]:
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        return None

    df = raw
    if isinstance(df.columns, pd.MultiIndex):
        level0 = [str(x) for x in df.columns.get_level_values(0)]
        level1 = [str(x) for x in df.columns.get_level_values(1)]
        target = ticker.upper()

        if any(x.upper() == target for x in level0):
            cols = [c for c in df.columns if str(c[0]).upper() == target]
            sub = df[cols].copy()
            sub.columns = [c[1] for c in cols]
            df = sub
        elif any(x.upper() == target for x in level1):
            cols = [c for c in df.columns if str(c[1]).upper() == target]
            sub = df[cols].copy()
            sub.columns = [c[0] for c in cols]
            df = sub
        else:
            all_prices = all(
                any(str(p).strip().lower() in _COLUMN_MAP for p in (c if isinstance(c, tuple) else (c,)))
                for c in df.columns
            )
            if not all_prices:
                return None

    return _normalize_ohlcv(df)


def _download_batch(tickers: Sequence[str], period: str) -> Optional[pd.DataFrame]:
    kwargs: Dict[str, Any] = {
        "tickers": list(tickers),
        "period": period,
        "interval": "1d",
        "group_by": "ticker",
        "auto_adjust": True,
        "progress": False,
        "threads": len(tickers) > 1,
        "timeout": config.YFINANCE_TIMEOUT_SECONDS,
    }
    try:
        return yf.download(**kwargs)
    except TypeError:
        kwargs.pop("timeout", None)
        return yf.download(**kwargs)


def _fetch_sina_history(ticker: str, period: str) -> pd.DataFrame:
    """Yahoo 限流时的日线兜底数据源（新浪财经美股日 K）。"""
    ticker = ticker.strip().upper()
    url = _SINA_KLINE_URL.format(ticker=ticker)
    response = requests.get(
        url,
        params={"symbol": ticker, "_": str(int(time.time()))},
        headers=_SINA_HEADERS,
        timeout=config.YFINANCE_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    text = response.text
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        raise DataUnavailableError(f"新浪财经 {ticker} 返回格式异常")

    rows = json.loads(text[start : end + 1])
    if not isinstance(rows, list) or not rows:
        raise DataUnavailableError(f"新浪财经 {ticker} 无日线数据")

    records: List[Tuple[Any, float, float, float, float, float]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            day = pd.to_datetime(row.get("d"))
            open_p = float(row["o"])
            high_p = float(row["h"])
            low_p = float(row["l"])
            close_p = float(row["c"])
            # 成交量缺失或非数值时丢弃该条记录，绝不伪造为 0。
            raw_volume = row.get("v")
            if raw_volume is None or str(raw_volume).strip() == "":
                continue
            volume = float(raw_volume)
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(x) and x > 0 for x in (open_p, high_p, low_p, close_p)):
            continue
        if not math.isfinite(volume):
            continue
        # 负成交量保留给统一校验器拒绝，不能静默截断为 0。
        records.append((day, open_p, high_p, low_p, close_p, volume))

    if not records:
        raise DataUnavailableError(f"新浪财经 {ticker} 无有效日线记录")

    frame = pd.DataFrame(records, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    frame = frame.set_index("Date")
    period_days = _PERIOD_DAYS.get(str(period).lower())
    if period_days is not None and period != "max":
        calendar_days = int(math.ceil(period_days * 365.0 / 252.0)) + 15
        cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=calendar_days)
        frame = frame[frame.index >= cutoff]

    clean = _normalize_ohlcv(frame)
    if clean is None or clean.empty:
        raise DataUnavailableError(f"新浪财经 {ticker} 清洗后无有效日线")
    return clean


# ---------------------------------------------------------------------------
# 技术指标（纯函数，便于单测）
# ---------------------------------------------------------------------------
def wilder_rma(values: pd.Series, period: int) -> pd.Series:
    """Wilder 平滑：首值取前 period 个样本的简单均值，其后 RMA_t=(RMA_{t-1}*(n-1)+x_t)/n。"""
    result = pd.Series(np.nan, index=values.index, dtype=float)
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if len(array) < period:
        return result
    seed_slice = array[:period]
    if np.all(np.isnan(seed_slice)):
        return result
    result.iloc[period - 1] = float(np.nanmean(seed_slice))
    previous = float(result.iloc[period - 1])
    for idx in range(period, len(array)):
        current = array[idx]
        if np.isnan(current):
            result.iloc[idx] = previous
        else:
            previous = (previous * (period - 1) + current) / period
            result.iloc[idx] = previous
    return result


def compute_atr(df: pd.DataFrame, period: int = config.ATR_PERIOD) -> pd.Series:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    prev_close = df["Close"].shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    true_range = true_range.fillna(high - low).clip(lower=0.0)
    return wilder_rma(true_range, period)


def compute_rsi(close: pd.Series, period: int = config.RSI_PERIOD) -> pd.Series:
    close = pd.to_numeric(close, errors="coerce").astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0.0).fillna(0.0)
    loss = (-delta.clip(upper=0.0)).fillna(0.0)

    # 从第一个有效涨跌日开始计算，避免把首个 0 值混入种子均值
    avg_gain = wilder_rma(gain.iloc[1:], period).reindex(close.index)
    avg_loss = wilder_rma(loss.iloc[1:], period).reindex(close.index)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def compute_cmf(df: pd.DataFrame, period: int = config.CMF_PERIOD) -> pd.Series:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)
    spread = (high - low).replace(0.0, np.nan)
    multiplier = ((close - low) - (high - close)) / spread
    multiplier = multiplier.fillna(0.0).clip(-1.0, 1.0)
    money_flow_volume = multiplier * volume
    volume_sum = volume.rolling(period, min_periods=period).sum().replace(0.0, np.nan)
    return money_flow_volume.rolling(period, min_periods=period).sum() / volume_sum


def daily_return_pct(df: Optional[pd.DataFrame]) -> Optional[float]:
    if df is None or df.empty or len(df) < 2:
        return None
    close = df["Close"].dropna()
    if len(close) < 2:
        return None
    prev = _to_float(close.iloc[-2])
    last = _to_float(close.iloc[-1])
    if prev is None or last is None or prev <= 0:
        return None
    return (last / prev - 1.0) * 100.0


def aligned_return_pair(
    stock_df: pd.DataFrame, other_df: Optional[pd.DataFrame]
) -> Tuple[Optional[float], Optional[float], Optional[pd.Timestamp]]:
    """在共同交易日上计算个股与其他标的的最近一日涨跌幅，避免跨日错配。"""
    if other_df is None or other_df.empty:
        return None, None, None
    common = stock_df.index.intersection(other_df.index)
    if len(common) < 2:
        return None, None, None
    stock_close = stock_df["Close"].reindex(common).astype(float)
    other_close = other_df["Close"].reindex(common).astype(float)
    stock_prev, stock_last = _to_float(stock_close.iloc[-2]), _to_float(stock_close.iloc[-1])
    other_prev, other_last = _to_float(other_close.iloc[-2]), _to_float(other_close.iloc[-1])
    if None in (stock_prev, stock_last, other_prev, other_last):
        return None, None, None
    if stock_prev <= 0 or other_prev <= 0:
        return None, None, None
    stock_ret = (stock_last / stock_prev - 1.0) * 100.0
    other_ret = (other_last / other_prev - 1.0) * 100.0
    return stock_ret, other_ret, pd.Timestamp(common[-1])


def _score_range(value: Optional[float], low: float, high: float) -> Optional[float]:
    if value is None:
        return None
    return float(np.clip((value - low) / (high - low) * 100.0, 0.0, 100.0))


def _score_lower_better(value: Optional[float], good: float, bad: float) -> Optional[float]:
    if value is None:
        return None
    return float(np.clip((bad - value) / (bad - good) * 100.0, 0.0, 100.0))


def _expanding_zscore(values: pd.Series, min_periods: int = 60) -> pd.Series:
    """逐时点扩展标准化；每个日期只使用当日及之前的观测，避免未来数据泄漏。"""
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    expanding = numeric.expanding(min_periods=min_periods)
    mean = expanding.mean()
    std = expanding.std(ddof=1).replace(0.0, np.nan)
    result = (numeric - mean) / std
    return result.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# 量化引擎
# ---------------------------------------------------------------------------
class QuantEngine:
    def __init__(self) -> None:
        self._history_cache: Dict[str, Dict[str, Any]] = {}
        self._history_source: Dict[str, str] = {}
        self._info_cache: Dict[str, Dict[str, Any]] = {}
        self._info_source: Dict[str, str] = {}
        self._statement_cache: Dict[Tuple[str, str], Optional[pd.DataFrame]] = {}
        self._ticker_cache: Dict[str, yf.Ticker] = {}
        self._sec_facts_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    # ----------------------------- 数据层 -----------------------------
    def _yf_ticker(self, ticker: str) -> yf.Ticker:
        if ticker not in self._ticker_cache:
            self._ticker_cache[ticker] = yf.Ticker(ticker)
        return self._ticker_cache[ticker]

    def _has_cached_history(self, ticker: str, period: str) -> bool:
        cached = self._history_cache.get(ticker)
        if not cached:
            return False
        return _period_rank(cached.get("period", "")) >= _period_rank(period)

    def prefetch_histories(
        self, tickers: Iterable[str], period: str = "6mo", chunk_size: int = config.YFINANCE_CHUNK_SIZE
    ) -> Dict[str, int]:
        """批量预取日线行情（分批以降低限流风险），结果写入内存缓存。"""
        normalized: List[str] = []
        seen = set()
        for raw_ticker in tickers:
            ticker = str(raw_ticker).strip().upper()
            if ticker and ticker not in seen:
                seen.add(ticker)
                normalized.append(ticker)

        missing = [ticker for ticker in normalized if not self._has_cached_history(ticker, period)]
        fetched = 0
        failed: List[str] = []

        for offset in range(0, len(missing), max(1, chunk_size)):
            chunk = missing[offset : offset + max(1, chunk_size)]
            raw = None
            try:
                raw = _download_batch(chunk, period)
            except Exception as exc:  # 网络/接口异常时继续后续批次
                logger.warning("批量行情下载失败 chunk=%s..: %s", chunk[:3], type(exc).__name__)
            for ticker in chunk:
                frame = _extract_ticker_frame(raw, ticker) if raw is not None else None
                if frame is not None and not frame.empty:
                    self._history_cache[ticker] = {"period": period, "df": frame}
                    self._history_source[ticker] = "yahoo"
                    fetched += 1
                else:
                    failed.append(ticker)
            if offset + chunk_size < len(missing):
                time.sleep(config.RATE_LIMIT_SECONDS)

        if failed:
            # 新浪美股日K的复权口径尚未得到可靠验证，不能与 Yahoo 自动复权行情混用。
            # 在口径确认前采取 fail-closed：保留失败状态，不将新浪数据送入指标或回测。
            logger.warning(
                "Yahoo 批量行情不可用；因新浪美股日线复权口径未核实，跳过备用源: %s",
                ", ".join(failed[:12]),
            )

        if failed:
            logger.warning("行情预取未获得有效数据(%d): %s", len(failed), ", ".join(failed[:12]))
        logger.info("行情预取完成：请求 %d 只，新获取 %d 只，缺失 %d 只", len(missing), fetched, len(failed))
        return {"requested": len(missing), "fetched": fetched, "failed": len(failed)}

    def fetch_history(self, ticker: str, period: str = "10y") -> pd.DataFrame:
        ticker = ticker.strip().upper()
        if self._has_cached_history(ticker, period):
            return self._history_cache[ticker]["df"]

        raw = None
        last_error: Optional[Exception] = None
        try:
            raw = _download_batch([ticker], period)
        except Exception as exc:
            last_error = exc
            logger.warning("%s 行情下载失败(%s)，尝试 Ticker.history 回退", ticker, type(exc).__name__)

        frame = _extract_ticker_frame(raw, ticker) if raw is not None else None
        source = "yahoo"
        if frame is None or frame.empty:
            try:
                try:
                    fallback = self._yf_ticker(ticker).history(
                        period=period,
                        interval="1d",
                        auto_adjust=True,
                        actions=False,
                        timeout=config.YFINANCE_TIMEOUT_SECONDS,
                    )
                except TypeError:
                    fallback = self._yf_ticker(ticker).history(
                        period=period, interval="1d", auto_adjust=True, actions=False
                    )
                frame = _normalize_ohlcv(fallback)
            except Exception as exc:
                last_error = exc

        if frame is None or frame.empty:
            yahoo_reason = type(last_error).__name__ if last_error else "empty"
            raise DataUnavailableError(
                f"{ticker} 无法获取可信行情: Yahoo={yahoo_reason}; "
                "新浪备用行情复权口径未核实，已安全停用，避免混用导致历史收益率和指标失真"
            )

        if frame is None or frame.empty:
            raise DataUnavailableError(f"{ticker} 行情为空（代码可能无效或数据源受限）")
        if len(frame) < config.MIN_HISTORY_DAYS:
            raise DataUnavailableError(
                f"{ticker} 有效交易日仅 {len(frame)} 天，少于最低要求 {config.MIN_HISTORY_DAYS} 天"
            )

        self._history_cache[ticker] = {"period": period, "df": frame}
        self._history_source[ticker] = source
        return frame

    def _cached_history(self, ticker: str, period: str) -> Optional[pd.DataFrame]:
        if self._has_cached_history(ticker, period):
            return self._history_cache[ticker]["df"]
        try:
            return self.fetch_history(ticker, period)
        except DataUnavailableError:
            return None

    def _sec_ticker_cik(self, ticker: str) -> Optional[str]:
        if not _SEC_TICKER_CIK_CACHE:
            try:
                payload = _http_get_json(_SEC_TICKER_MAP_URL, _SEC_HEADERS, timeout=20, retries=2)
            except Exception as exc:
                logger.debug("SEC ticker->CIK 映射获取失败: %s", type(exc).__name__)
                return None
            if isinstance(payload, dict):
                for item in payload.values():
                    if not isinstance(item, dict):
                        continue
                    symbol = str(item.get("ticker") or "").upper()
                    cik = item.get("cik_str")
                    if symbol and cik is not None:
                        _SEC_TICKER_CIK_CACHE[symbol] = str(cik).zfill(10)
        upper = ticker.upper()
        return _SEC_TICKER_CIK_CACHE.get(upper) or _SEC_TICKER_CIK_CACHE.get(upper.replace("-", "."))

    def _sec_facts(self, ticker: str) -> Optional[Dict[str, Any]]:
        if ticker in self._sec_facts_cache:
            return self._sec_facts_cache[ticker]
        facts: Optional[Dict[str, Any]] = None
        try:
            cik = self._sec_ticker_cik(ticker)
            if cik:
                payload = _http_get_json(_SEC_FACTS_URL.format(cik=cik), _SEC_HEADERS, timeout=30, retries=1)
                if isinstance(payload, dict):
                    facts = payload
        except Exception as exc:
            logger.debug("%s SEC companyfacts 获取失败: %s", ticker, type(exc).__name__)
        self._sec_facts_cache[ticker] = facts
        return facts

    @staticmethod
    def _sec_latest_annual_metric(gaap: Dict[str, Any], tags: Sequence[str]) -> Optional[float]:
        for tag in tags:
            units = ((gaap.get(tag) or {}).get("units") or {})
            candidates: List[Tuple[str, str, float]] = []
            for values in units.values():
                for item in values or []:
                    if not isinstance(item, dict):
                        continue
                    form = str(item.get("form") or "")
                    if not form.startswith("10-K") or str(item.get("fp") or "") != "FY":
                        continue
                    end = str(item.get("end") or "")
                    value = _to_float(item.get("val"))
                    if not end or value is None:
                        continue
                    start = str(item.get("start") or "")
                    if start:
                        try:
                            if (date.fromisoformat(end) - date.fromisoformat(start)).days < 300:
                                continue
                        except ValueError:
                            pass
                    candidates.append((end, str(item.get("filed") or ""), value))
            if candidates:
                candidates.sort(key=lambda item: (item[0], item[1]))
                return candidates[-1][2]
        return None

    def _sec_trailing_eps(self, ticker: str) -> Optional[float]:
        facts = self._sec_facts(ticker)
        if not facts:
            return None
        gaap = ((facts.get("facts") or {}).get("us-gaap") or {})
        eps = self._sec_latest_annual_metric(gaap, ["EarningsPerShareDiluted", "EarningsPerShareBasic"])
        if eps is not None:
            return eps
        net_income = self._sec_latest_annual_metric(gaap, ["NetIncomeLoss", "ProfitLoss"])
        shares = self._sec_latest_annual_metric(
            gaap, ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]
        )
        if net_income is not None and shares and shares > 0:
            return net_income / shares
        return None

    def _nasdaq_fundamentals_snapshot(self, ticker: str, spot: Optional[float] = None) -> Dict[str, Any]:
        errors: List[str] = []

        def fetch(label: str, url: str, timeout: float = 15.0) -> Dict[str, Any]:
            try:
                payload = _http_get_json(url, _NASDAQ_HEADERS, timeout=timeout, retries=2)
                return payload if isinstance(payload, dict) else {}
            except Exception as exc:
                errors.append(f"{label}:{type(exc).__name__}")
                return {}

        summary_payload = fetch("summary", _NASDAQ_SUMMARY_URL.format(ticker=ticker))
        profile_payload = fetch("profile", _NASDAQ_PROFILE_URL.format(ticker=ticker))
        financials_payload = fetch("financials", _NASDAQ_FINANCIALS_URL.format(ticker=ticker), timeout=20.0)
        forecast_payload = fetch("forecast", _NASDAQ_FORECAST_URL.format(ticker=ticker))

        summary_data = ((summary_payload.get("data") or {}).get("summaryData") or {})
        profile_data = (profile_payload.get("data") or {})
        financials = (financials_payload.get("data") or {})

        def summary_value(key: str) -> Any:
            item = summary_data.get(key)
            return item.get("value") if isinstance(item, dict) else item

        def profile_value(key: str) -> Any:
            item = profile_data.get(key)
            return item.get("value") if isinstance(item, dict) else item

        def table_row(table_name: str, labels: Sequence[str]) -> Optional[float]:
            rows = ((financials.get(table_name) or {}).get("rows") or [])
            lookup: Dict[str, Any] = {}
            for row in rows:
                if isinstance(row, dict):
                    lookup[str(row.get("value1") or "").strip().lower()] = row.get("value2")
            for label in labels:
                value = _parse_loose_number(lookup.get(label.strip().lower()))
                if value is not None:
                    return value
            return None

        scale = 1000.0  # Nasdaq 财报表金额单位为千美元
        market_cap = _parse_loose_number(summary_value("MarketCap"))
        revenue = table_row("incomeStatementTable", ["Total Revenue"])
        net_income = table_row(
            "incomeStatementTable",
            ["Net Income Applicable to Common Shareholders", "Net Income", "Net Income-Cont. Operations"],
        )
        ebit = table_row("incomeStatementTable", ["Earnings Before Interest and Tax", "Operating Income"])
        pretax = table_row("incomeStatementTable", ["Earnings Before Tax", "Income Before Tax"])
        tax = table_row("incomeStatementTable", ["Income Tax", "Income Tax Expense"])
        ocf = table_row("cashFlowTable", ["Net Cash Flow-Operating", "Net Cash Provided by Operating Activities"])
        capex = table_row("cashFlowTable", ["Capital Expenditures", "Capital Expenditure"])
        cash = table_row("balanceSheetTable", ["Cash and Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])
        short_investments = table_row("balanceSheetTable", ["Short-Term Investments", "Short Term Investments"])
        short_debt = table_row("balanceSheetTable", ["Short-Term Debt / Current Portion of Long-Term Debt", "Short-Term Debt"])
        long_debt = table_row("balanceSheetTable", ["Long-Term Debt", "Long Term Debt"])
        equity = table_row("balanceSheetTable", ["Total Equity", "Stock Holders Equity", "Total Stockholders Equity"])

        fcf = (ocf - abs(capex)) * scale if ocf is not None and capex is not None else None
        # Nasdaq's current table-row parser does not establish fiscal-period
        # alignment across income and balance-sheet tables. It also exposes only
        # one equity balance, not average equity; do not synthesize ROE or ROIC.
        total_debt = None
        total_cash = None
        roic: Optional[float] = None
        roe = None

        yearly_rows = (((forecast_payload.get("data") or {}).get("yearlyForecast") or {}).get("rows") or [])
        forecasts: List[Tuple[str, float]] = []
        for row in yearly_rows:
            if not isinstance(row, dict):
                continue
            eps_value = _parse_loose_number(row.get("consensusEPSForecast"))
            if eps_value is not None and eps_value > 0:
                forecasts.append((str(row.get("fiscalEnd") or ""), eps_value))

        def forecast_sort_key(item: Tuple[str, float]) -> datetime:
            for fmt in ("%b %Y", "%B %Y"):
                try:
                    return datetime.strptime(item[0], fmt)
                except ValueError:
                    continue
            return datetime.max

        forecasts.sort(key=forecast_sort_key)
        fy1_eps = forecasts[0][1] if forecasts else None
        fy2_eps = forecasts[1][1] if len(forecasts) > 1 else None

        price = _to_float(spot) or _parse_loose_number(summary_value("PreviousClose"))
        trailing_eps: Optional[float] = None
        try:
            trailing_eps = self._sec_trailing_eps(ticker)
        except Exception as exc:
            logger.debug("%s SEC EPS 获取失败: %s", ticker, type(exc).__name__)

        forward_pe = price / fy1_eps if price and fy1_eps and fy1_eps > 0 else None
        trailing_pe = price / trailing_eps if price and trailing_eps and trailing_eps > 0 else None
        growth_pct: Optional[float] = None
        if fy1_eps and trailing_eps and trailing_eps > 0:
            growth_pct = (fy1_eps / trailing_eps - 1.0) * 100.0
        elif fy1_eps and fy2_eps and fy1_eps > 0:
            growth_pct = (fy2_eps / fy1_eps - 1.0) * 100.0
        peg = forward_pe / growth_pct if forward_pe and growth_pct and growth_pct > 0 else None

        raw_dividend = _parse_loose_number(summary_value("Yield"))
        dividend_yield = raw_dividend / 100.0 if raw_dividend is not None else None
        profit_margin = net_income / revenue if net_income is not None and revenue and revenue > 0 else None
        price_to_book = market_cap / (equity * scale) if market_cap and equity and equity > 0 else None
        company_name = profile_value("CompanyName")
        sector = summary_value("Sector") or profile_value("Sector")
        industry = summary_value("Industry") or profile_value("Industry")

        info: Dict[str, Any] = {
            "_source": "nasdaq+sec" if trailing_eps is not None else "nasdaq",
            "longName": company_name,
            "shortName": company_name,
            "sector": sector,
            "industry": industry,
            "currency": "USD",
            "marketCap": market_cap,
            "freeCashflow": fcf,
            "returnOnEquity": roe,
            "returnOnInvestedCapital": roic,
            "totalDebt": total_debt,
            "totalCash": total_cash,
            "forwardPE": forward_pe,
            "trailingPE": trailing_pe,
            "pegRatio": peg,
            "trailingEps": trailing_eps,
            "forwardEps": fy1_eps,
            "dividendYield": dividend_yield,
            "profitMargins": profit_margin,
            "priceToBook": price_to_book,
        }
        if errors:
            logger.debug("%s Nasdaq 基本面部分接口失败：%s", ticker, ", ".join(errors))
        if not any(value is not None for key, value in info.items() if key != "_source"):
            return {}
        return info

    def _get_info(self, ticker: str, spot: Optional[float] = None) -> Dict[str, Any]:
        if ticker in self._info_cache:
            return self._info_cache[ticker]
        info: Dict[str, Any] = {}
        source = ""

        if self._history_source.get(ticker) != "sina":
            try:
                raw = self._yf_ticker(ticker).get_info()
                if isinstance(raw, dict) and raw:
                    info = dict(raw)
                    source = "yfinance"
            except Exception as exc:
                logger.warning("%s 基本面 info 获取失败: %s", ticker, type(exc).__name__)
        else:
            logger.info("%s Yahoo 行情受限，基本面回退 Nasdaq + SEC EDGAR", ticker)

        required = ("marketCap", "freeCashflow", "returnOnEquity", "forwardPE", "returnOnInvestedCapital")
        if not info or any(info.get(key) is None for key in required):
            try:
                fallback = self._nasdaq_fundamentals_snapshot(ticker, spot=spot)
            except Exception as exc:
                fallback = {}
                logger.warning("%s Nasdaq/SEC 基本面回退失败: %s", ticker, type(exc).__name__)
            if fallback:
                if info:
                    for key, value in fallback.items():
                        if key == "_source":
                            continue
                        if info.get(key) in (None, "") and value is not None:
                            info[key] = value
                    source = f"{source}+{fallback.get('_source', 'fallback')}" if source else fallback.get("_source", "fallback")
                else:
                    info = {key: value for key, value in fallback.items() if key != "_source"}
                    source = fallback.get("_source", "fallback")
                logger.info("%s 基本面数据已补齐：来源 %s", ticker, source)

        if not info:
            try:
                fast = self._yf_ticker(ticker).fast_info
                fallback_keys = {
                    "marketCap": "market_cap",
                    "lastPrice": "last_price",
                    "currency": "currency",
                    "yearHigh": "year_high",
                    "yearLow": "year_low",
                }
                for target_key, fast_key in fallback_keys.items():
                    value = None
                    if hasattr(fast, "get"):
                        value = fast.get(fast_key)
                    if value is None:
                        value = getattr(fast, fast_key, None)
                    if value is not None:
                        info[target_key] = value
                if info:
                    source = "yfinance.fast_info"
            except Exception:
                pass

        self._info_cache[ticker] = info
        self._info_source[ticker] = source or "missing"
        return info

    def _get_statement(self, ticker: str, kind: str) -> Optional[pd.DataFrame]:
        key = (ticker, kind)
        if key in self._statement_cache:
            return self._statement_cache[key]

        ticker_obj = self._yf_ticker(ticker)
        getter_name = {
            "income": "get_income_stmt",
            "balance": "get_balance_sheet",
            "cashflow": "get_cashflow_stmt",
        }[kind]
        attr_name = {"income": "income_stmt", "balance": "balance_sheet", "cashflow": "cashflow"}[kind]
        statement: Optional[pd.DataFrame] = None

        getter = getattr(ticker_obj, getter_name, None)
        if callable(getter):
            for frequency in ("trailing", "yearly"):
                try:
                    candidate = getter(freq=frequency)
                    if isinstance(candidate, pd.DataFrame) and not candidate.empty:
                        statement = candidate
                        break
                except Exception:
                    continue

        if statement is None:
            try:
                candidate = getattr(ticker_obj, attr_name, None)
                if callable(candidate):
                    candidate = candidate()
                if isinstance(candidate, pd.DataFrame) and not candidate.empty:
                    statement = candidate
            except Exception as exc:
                logger.debug("%s %s 报表获取失败: %s", ticker, kind, type(exc).__name__)

        self._statement_cache[key] = statement
        return statement

    @staticmethod
    def _statement_period_metadata(statement: Optional[pd.DataFrame]) -> Dict[str, Any]:
        """Expose report-period dates without guessing when provider columns are not dates."""
        if statement is None or statement.empty:
            return {"period_end": None, "period_count": 0, "period_basis": "unavailable"}
        dated_columns = []
        for column in statement.columns:
            parsed = pd.to_datetime(column, errors="coerce")
            if not pd.isna(parsed):
                dated_columns.append(parsed)
        if not dated_columns:
            return {
                "period_end": None,
                "period_count": len(statement.columns),
                "period_basis": "column_labels_unverified",
            }
        return {
            "period_end": max(dated_columns).date().isoformat(),
            "period_count": len(dated_columns),
            "period_basis": "statement_column_dates",
        }

    @staticmethod
    def _ordered_statement_columns(statement: pd.DataFrame) -> List[Any]:
        dated = []
        undated = []
        for position, column in enumerate(statement.columns):
            parsed = pd.to_datetime(column, errors="coerce")
            if pd.isna(parsed):
                undated.append((position, column))
            else:
                dated.append((parsed, position, column))
        if not dated:
            return list(statement.columns)
        dated.sort(key=lambda item: item[0], reverse=True)
        return [item[2] for item in dated] + [item[1] for item in undated]

    @staticmethod
    def _find_statement_value(statement: Optional[pd.DataFrame], labels: Sequence[str]) -> Optional[float]:
        if statement is None or statement.empty:
            return None

        def normalize(label: Any) -> str:
            return re.sub(r"[^a-z0-9]+", "", str(label).lower())

        lookup: Dict[str, Any] = {}
        for idx in statement.index:
            lookup.setdefault(normalize(idx), idx)

        for label in labels:
            key = normalize(label)
            if key not in lookup:
                continue
            row = statement.loc[lookup[key]]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            for column in QuantEngine._ordered_statement_columns(statement):
                value = _to_float(pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0])
                if value is not None and np.isfinite(value):
                    return value
        return None

    @staticmethod
    def _find_statement_value_at_period(
        statement: Optional[pd.DataFrame],
        labels: Sequence[str],
        period_end: str,
    ) -> Optional[float]:
        """Read a financial value only from the exact requested report date."""
        if statement is None or statement.empty or not period_end:
            return None
        target = pd.to_datetime(period_end, errors="coerce")
        if pd.isna(target):
            return None
        matching_columns = []
        for column in statement.columns:
            parsed = pd.to_datetime(column, errors="coerce")
            if not pd.isna(parsed) and parsed.date() == target.date():
                matching_columns.append(column)
        if len(matching_columns) != 1:
            return None
        column = matching_columns[0]

        def normalize(label: Any) -> str:
            return re.sub(r"[^a-z0-9]+", "", str(label).lower())

        lookup: Dict[str, Any] = {}
        for idx in statement.index:
            lookup.setdefault(normalize(idx), idx)
        for label in labels:
            key = normalize(label)
            if key not in lookup:
                continue
            row = statement.loc[lookup[key]]
            if isinstance(row, pd.DataFrame):
                if len(row) != 1:
                    return None
                row = row.iloc[0]
            raw_value = row[column]
            if isinstance(raw_value, pd.Series):
                return None
            value = _to_float(pd.to_numeric(raw_value, errors="coerce"))
            if value is not None and np.isfinite(value):
                return value
        return None

    # --------------------- 维度 1：量价结构与筹码 ---------------------
    def _volume_price_structure(self, df: pd.DataFrame) -> Dict[str, Any]:
        close = df["Close"].astype(float)
        last_close = float(close.iloc[-1])
        atr_series = compute_atr(df, config.ATR_PERIOD)
        atr = _to_float(atr_series.iloc[-1])
        atr_pct = (atr / last_close * 100.0) if (atr is not None and last_close > 0) else None

        cmf_series = compute_cmf(df, config.CMF_PERIOD)
        cmf = _to_float(cmf_series.iloc[-1])
        if cmf is None:
            cmf_attitude = "数据不足"
        elif cmf >= 0.15:
            cmf_attitude = "明显流入（吸筹）"
        elif cmf >= 0.05:
            cmf_attitude = "温和流入"
        elif cmf <= -0.15:
            cmf_attitude = "明显流出（派发）"
        elif cmf <= -0.05:
            cmf_attitude = "温和流出"
        else:
            cmf_attitude = "中性"

        volume = df["Volume"].astype(float)
        today_volume = _to_float(volume.iloc[-1])
        lookback = config.VOLUME_RATIO_LOOKBACK
        avg_volume = None
        volume_ratio = None
        if len(volume) >= lookback + 1:
            prior = volume.iloc[-lookback - 1 : -1]
            avg_volume = _to_float(prior.mean())
        elif len(volume) > 1:
            prior = volume.iloc[:-1]
            avg_volume = _to_float(prior.mean())
        if avg_volume is not None and avg_volume > 0 and today_volume is not None:
            volume_ratio = today_volume / avg_volume

        # VPVR：近 60 日以典型价 (H+L+C)/3 为价格落点，将当日成交量分配到 30 个价格桶
        recent = df.iloc[-config.VPVR_LOOKBACK_DAYS :]
        typical_price = ((recent["High"] + recent["Low"] + recent["Close"]) / 3.0).to_numpy(dtype=float)
        recent_volume = recent["Volume"].to_numpy(dtype=float)
        price_low = float(recent["Low"].min())
        price_high = float(recent["High"].max())
        total_volume = float(np.nansum(recent_volume))

        poc: Optional[Dict[str, Any]] = None
        value_area: Optional[Dict[str, float]] = None
        support = None
        stop_loss = None
        stop_loss_distance_pct = None
        if price_high > price_low and total_volume > 0:
            counts, edges = np.histogram(
                typical_price,
                bins=config.VPVR_BINS,
                range=(price_low, price_high),
                weights=recent_volume,
            )
            counts = np.nan_to_num(counts, nan=0.0)
            poc_idx = int(np.argmax(counts))
            poc_low = float(edges[poc_idx])
            poc_high = float(edges[poc_idx + 1])
            poc_volume = float(counts[poc_idx])
            poc = {
                "low": _round_opt(poc_low, 2),
                "high": _round_opt(poc_high, 2),
                "mid": _round_opt((poc_low + poc_high) / 2.0, 2),
                "volume_share_pct": _round_opt(poc_volume / total_volume * 100.0, 2),
                "below_price": bool(last_close >= poc_low),
                "acts_as": "support" if last_close >= poc_low else "broken_resistance",
                "distance_from_price_pct": _round_opt((last_close / ((poc_low + poc_high) / 2.0) - 1.0) * 100.0, 2),
            }

            order = np.argsort(counts)[::-1]
            cumulative = np.cumsum(counts[order])
            target = config.VPVR_VALUE_AREA_RATIO * total_volume
            covered = int(np.searchsorted(cumulative, target)) + 1
            chosen = order[: min(covered, len(order))]
            value_area = {
                "low": _round_opt(float(edges[chosen].min()), 2),
                "high": _round_opt(float(edges[chosen + 1].max()), 2),
                "coverage_ratio": config.VPVR_VALUE_AREA_RATIO,
            }

            support = poc_low
            if atr is not None:
                stop_loss = support - 1.0 * atr
                stop_loss_distance_pct = (stop_loss / last_close - 1.0) * 100.0

        signal = "筹码数据不足"
        near_support = False
        is_breakdown = False
        is_shrink_pullback = False
        is_breakout = False
        if poc is not None and support is not None and atr is not None:
            poc_low_raw = float(support)
            poc_high_raw = float(poc_low_raw + (price_high - price_low) / config.VPVR_BINS)
            today_row = df.iloc[-1]
            today_low = float(today_row["Low"])
            prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else last_close

            near_support = bool(
                today_low <= poc_high_raw + 0.5 * atr
                and last_close >= poc_low_raw - 0.25 * atr
                and last_close <= poc_high_raw + 1.5 * atr
            )
            is_shrink_pullback = bool(
                near_support and volume_ratio is not None and volume_ratio < 0.9 and last_close >= poc_low_raw * 0.995
            )
            is_breakdown = bool(
                last_close < poc_low_raw
                and volume_ratio is not None
                and volume_ratio >= config.FILTER_VOLUME_RATIO_MIN
            )
            is_breakout = bool(
                last_close > poc_high_raw
                and last_close > prev_close
                and volume_ratio is not None
                and volume_ratio >= config.FILTER_VOLUME_RATIO_MIN
            )

            if is_breakdown:
                signal = "放量破位（跌破POC支撑）"
            elif is_shrink_pullback:
                signal = "缩量回踩支撑"
            elif last_close < poc_low_raw:
                signal = "跌破POC支撑（量能未确认）"
            elif is_breakout:
                signal = "放量突破筹码密集区"
            else:
                signal = "筹码区间内震荡"

        return {
            "last_close": _round_opt(last_close, 2),
            "daily_change_pct": _round_opt(daily_return_pct(df), 2),
            "atr14": _round_opt(atr, 2),
            "atr_pct": _round_opt(atr_pct, 2),
            "cmf20": _round_opt(cmf, 4),
            "cmf_attitude": cmf_attitude,
            "volume": _round_opt(today_volume, 0),
            "avg_volume_20": _round_opt(avg_volume, 0),
            "volume_ratio": _round_opt(volume_ratio, 2),
            "poc": poc,
            "value_area": value_area,
            "support": _round_opt(support, 2),
            "stop_loss": _round_opt(stop_loss, 2),
            "stop_loss_distance_pct": _round_opt(stop_loss_distance_pct, 2),
            "volume_price_signal": signal,
            "is_near_support": near_support,
            "is_shrink_pullback": is_shrink_pullback,
            "is_volume_breakdown": is_breakdown,
            "is_volume_breakout": is_breakout,
        }

    # --------------------- 维度 2：基本面与大师雷达 ---------------------
    def _estimate_roic(self, ticker: str, info: Dict[str, Any]) -> Tuple[Optional[float], str]:
        direct = _to_float(info.get("returnOnInvestedCapital"))
        if direct is not None and np.isfinite(direct):
            return direct * 100.0, "provider_reported_period_unverified"

        income = self._get_statement(ticker, "income")
        balance = self._get_statement(ticker, "balance")
        income_period = self._statement_period_metadata(income)
        balance_period = self._statement_period_metadata(balance)
        if (
            income_period["period_basis"] != "statement_column_dates"
            or balance_period["period_basis"] != "statement_column_dates"
            or not income_period["period_end"]
            or income_period["period_end"] != balance_period["period_end"]
        ):
            return None, "statement_period_mismatch_or_unverified"

        period_end = income_period["period_end"]
        ebit = self._find_statement_value_at_period(
            income, ["EBIT", "Operating Income", "OperatingIncome"], period_end
        )
        pretax = self._find_statement_value_at_period(
            income, ["Pretax Income", "Income Before Tax"], period_end
        )
        tax = self._find_statement_value_at_period(
            income, ["Tax Provision", "Income Tax Expense"], period_end
        )
        if ebit is None or pretax is None or tax is None or pretax <= 0:
            return None, "missing_income_tax_inputs"
        tax_rate = tax / pretax
        if not np.isfinite(tax_rate) or tax_rate < 0.0 or tax_rate > 0.60:
            return None, "invalid_effective_tax_rate"
        nopat = ebit * (1.0 - tax_rate)

        # Never mix provider .info values with statement values: all capital inputs
        # must come from the same dated balance-sheet statement.
        total_debt = self._find_statement_value_at_period(balance, ["Total Debt"], period_end)
        equity = self._find_statement_value_at_period(
            balance,
            [
                "Stockholders Equity",
                "Total Stockholder Equity",
                "Common Stock Equity",
                "Total Equity Gross Minority Interest",
            ],
            period_end,
        )
        cash = self._find_statement_value_at_period(
            balance,
            [
                "Cash And Cash Equivalents",
                "Cash Cash Equivalents And Short Term Investments",
                "Cash Financial",
            ],
            period_end,
        )
        if total_debt is None or equity is None or cash is None:
            return None, "missing_same_period_balance_inputs"
        invested_capital = total_debt + equity - cash
        if not np.isfinite(invested_capital) or invested_capital <= 0:
            return None, "invalid_invested_capital"
        return nopat / invested_capital * 100.0, "estimated_same_period_statement_ending_capital"

    def _get_ttm_cashflow_statement(self, ticker: str) -> Optional[pd.DataFrame]:
        """Fetch only Yahoo's explicitly trailing-twelve-month cash-flow statement."""
        key = (ticker, "cashflow_ttm")
        if key in self._statement_cache:
            return self._statement_cache[key]

        statement: Optional[pd.DataFrame] = None
        try:
            ticker_obj = self._yf_ticker(ticker)
            candidate = getattr(ticker_obj, "ttm_cashflow", None)
            if callable(candidate):
                candidate = candidate()
            if isinstance(candidate, pd.DataFrame) and not candidate.empty:
                statement = candidate
        except Exception as exc:
            logger.debug("%s TTM cashflow 获取失败: %s", ticker, type(exc).__name__)

        self._statement_cache[key] = statement
        return statement

    def _fundamentals(self, ticker: str, spot: Optional[float] = None) -> Dict[str, Any]:
        info = self._get_info(ticker, spot=spot)
        market_cap = _to_float(info.get("marketCap"))
        provider_fcf = _to_float(info.get("freeCashflow"))
        cashflow_statement = self._get_ttm_cashflow_statement(ticker)
        fcf = self._find_statement_value(cashflow_statement, ["Free Cash Flow", "FreeCashFlow"])
        fcf_source = "ttm_cashflow_statement" if fcf is not None else "missing"
        fcf_period_basis = "provider_reported_trailing_twelve_months" if fcf is not None else "unavailable"
        if fcf is None:
            operating_cash = self._find_statement_value(
                cashflow_statement, ["Operating Cash Flow", "Total Cash From Operating Activities"]
            )
            capex = self._find_statement_value(cashflow_statement, ["Capital Expenditure", "Capital Expenditures"])
            if operating_cash is not None and capex is not None:
                fcf = operating_cash - abs(capex)
                fcf_source = "ttm_cashflow_statement_derived"
                fcf_period_basis = "provider_reported_trailing_twelve_months"
        if fcf is None and provider_fcf is not None:
            # Keep the provider value visible, but do not use it for yield/scoring
            # because Yahoo's .info field does not expose a verifiable period here.
            fcf = provider_fcf
            fcf_source = "info_period_unverified"
            fcf_period_basis = "provider_defined_period_unverified"

        fcf_yield = None
        if (
            fcf is not None
            and fcf_period_basis == "provider_reported_trailing_twelve_months"
            and market_cap is not None
            and market_cap > 0
        ):
            fcf_yield = fcf / market_cap * 100.0
        fcf_yield_unavailable_reason = (
            None if fcf_yield is not None
            else "market_cap_unavailable" if fcf_period_basis == "provider_reported_trailing_twelve_months"
            else "fcf_period_unverified" if fcf is not None
            else "ttm_cashflow_unavailable"
        )

        roe_pct = None
        raw_roe = _to_float(info.get("returnOnEquity"))
        if raw_roe is not None:
            roe_pct = raw_roe * 100.0
        info_source = getattr(self, "_info_source", {}).get(ticker, "")
        roe_source = (
            "yfinance.info.returnOnEquity"
            if roe_pct is not None and "yfinance" in info_source.split("+")
            else info_source + ".info.returnOnEquity"
            if roe_pct is not None and info_source
            else "provider_returnOnEquity_unverified" if roe_pct is not None
            else "missing"
        )
        roic_pct, roic_source = self._estimate_roic(ticker, info)

        forward_pe = _to_float(info.get("forwardPE"))
        trailing_pe = _to_float(info.get("trailingPE"))
        peg_provider_field = "pegRatio"
        peg = _to_float(info.get(peg_provider_field))
        if peg is None:
            peg_provider_field = "trailingPegRatio"
            peg = _to_float(info.get(peg_provider_field))

        raw_dividend_yield = _to_float(info.get("dividendYield"))
        raw_profit_margin = _to_float(info.get("profitMargins"))

        return {
            "company_name": info.get("longName") or info.get("shortName") or ticker,
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "currency": info.get("currency") or "USD",
            "market_cap": market_cap,
            "market_cap_b": _round_opt(market_cap / 1e9, 2) if market_cap is not None else None,
            "fcf": fcf,
            "fcf_b": _round_opt(fcf / 1e9, 2) if fcf is not None else None,
            "fcf_source": fcf_source,
            "fcf_period_basis": fcf_period_basis,
            "fcf_period_end": self._statement_period_metadata(cashflow_statement)["period_end"],
            "fcf_yield_pct": _round_opt(fcf_yield, 2),
            "fcf_yield_available": fcf_yield is not None,
            "fcf_yield_unavailable_reason": fcf_yield_unavailable_reason,
            "roe_pct": _round_opt(roe_pct, 2),
            "roe_source": roe_source,
            "roe_period_basis": "provider_defined_not_independently_verified" if roe_pct is not None else "unavailable",
            "roic_pct": _round_opt(roic_pct, 2),
            "roic_source": roic_source,
            "roic_period_basis": (
                "provider_reported_period_unverified"
                if roic_source == "provider_reported_period_unverified"
                else "same_dated_income_and_balance_statements_ending_capital"
                if roic_source == "estimated_same_period_statement_ending_capital"
                else "unavailable"
            ),
            "forward_pe": _round_opt(forward_pe, 2),
            "trailing_pe": _round_opt(trailing_pe, 2),
            "peg": _round_opt(peg, 2),
            "price_to_book": _round_opt(info.get("priceToBook"), 2),
            "dividend_yield_pct": _round_opt(raw_dividend_yield * 100.0, 2) if raw_dividend_yield is not None else None,
            "profit_margin_pct": _round_opt(raw_profit_margin * 100.0, 2) if raw_profit_margin is not None else None,
            "trailing_eps": _round_opt(info.get("trailingEps"), 2),
            "forward_eps": _round_opt(info.get("forwardEps"), 2),
            "fundamental_metric_metadata": {
                "forward_pe": {
                    "provider_field": "forwardPE",
                    "period_basis": "provider_defined_not_independently_verified" if forward_pe is not None else "unavailable",
                },
                "trailing_pe": {
                    "provider_field": "trailingPE",
                    "period_basis": "provider_defined_not_independently_verified" if trailing_pe is not None else "unavailable",
                },
                "peg": {
                    "provider_field": peg_provider_field if peg is not None else None,
                    "period_basis": "provider_defined_not_independently_verified" if peg is not None else "unavailable",
                },
                "profit_margin_pct": {
                    "provider_field": "profitMargins",
                    "period_basis": "provider_defined_not_independently_verified" if raw_profit_margin is not None else "unavailable",
                },
                "dividend_yield_pct": {
                    "provider_field": "dividendYield",
                    "period_basis": "provider_defined_not_independently_verified" if raw_dividend_yield is not None else "unavailable",
                },
                "price_to_book": {
                    "provider_field": "priceToBook",
                    "period_basis": "provider_defined_not_independently_verified" if _to_float(info.get("priceToBook")) is not None else "unavailable",
                },
                "trailing_eps": {
                    "provider_field": "trailingEps",
                    "period_basis": "provider_defined_not_independently_verified" if _to_float(info.get("trailingEps")) is not None else "unavailable",
                },
                "forward_eps": {
                    "provider_field": "forwardEps",
                    "period_basis": "provider_defined_not_independently_verified" if _to_float(info.get("forwardEps")) is not None else "unavailable",
                },
            },
            "source": self._info_source.get(ticker) or info.get("_source") or "missing",
            "statement_periods": {
                kind: self._statement_period_metadata(self._statement_cache.get((ticker, kind)))
                for kind in ("income", "balance", "cashflow")
            } | {"cashflow_ttm": self._statement_period_metadata(cashflow_statement)},
            "info_metric_period_basis": "provider_defined_not_independently_verified",
        }

    @staticmethod
    def _score_buffett(fundamentals: Dict[str, Any]) -> Dict[str, Any]:
        sub_scores: Dict[str, Optional[float]] = {}
        notes: List[str] = []

        fcf_yield = fundamentals.get("fcf_yield_pct")
        sub_scores["fcf_yield"] = _score_range(fcf_yield, 0.0, 6.0)
        if fcf_yield is None:
            notes.append("FCF收益率缺失")

        roe = fundamentals.get("roe_pct")
        sub_scores["roe"] = _score_range(roe, 0.0, 25.0)
        if roe is None:
            notes.append("ROE缺失")

        roic = fundamentals.get("roic_pct")
        sub_scores["roic"] = _score_range(roic, 0.0, 20.0)
        if roic is None:
            notes.append("ROIC缺失")

        forward_pe = fundamentals.get("forward_pe")
        if forward_pe is None:
            sub_scores["forward_pe"] = None
            notes.append("Forward PE缺失")
        elif forward_pe <= 0:
            sub_scores["forward_pe"] = 0.0
            notes.append("Forward PE为负（亏损）")
        else:
            sub_scores["forward_pe"] = _score_lower_better(forward_pe, 12.0, 45.0)

        peg = fundamentals.get("peg")
        if peg is None or peg <= 0:
            sub_scores["peg"] = None
            notes.append("PEG缺失或为负")
        else:
            sub_scores["peg"] = _score_lower_better(peg, 1.0, 3.0)

        available = {k: v for k, v in sub_scores.items() if v is not None}
        completeness = sum(config.BUFFETT_WEIGHTS[k] for k in available)
        if available and completeness > 0:
            raw_score = sum(sub_scores[k] * config.BUFFETT_WEIGHTS[k] for k in available) / completeness
            # 缺失项按中性 50 分收缩，避免数据不完整时给出虚高/虚低分
            score = raw_score * completeness + 50.0 * (1.0 - completeness)
        else:
            raw_score = None
            score = 50.0

        thresholds = {
            "fcf_yield": "0%→0分，6%→100分（线性）",
            "roe": "0%→0分，25%→100分（线性）",
            "roic": "0%→0分，20%→100分（线性）",
            "forward_pe": "12倍→100分，45倍→0分（越低越好）",
            "peg": "1.0→100分，3.0→0分（越低越好）",
        }
        return {
            "score": _round_opt(score, 1),
            "raw_score": _round_opt(raw_score, 1),
            "completeness_pct": _round_opt(completeness * 100.0, 1),
            "weights": config.BUFFETT_WEIGHTS,
            "sub_scores": {k: _round_opt(v, 1) for k, v in sub_scores.items()},
            "thresholds": thresholds,
            "notes": notes,
        }

    @staticmethod
    def _evaluate_weinstein(df: pd.DataFrame) -> Dict[str, Any]:
        close = df["Close"].astype(float)
        last_close = float(close.iloc[-1])
        ema20 = close.ewm(span=20, adjust=False).mean()
        sma50 = close.rolling(50).mean()
        sma150 = close.rolling(150).mean()
        sma200 = close.rolling(200).mean()

        ema20_v = _to_float(ema20.iloc[-1])
        sma50_v = _to_float(sma50.iloc[-1])
        sma150_v = _to_float(sma150.iloc[-1])
        sma200_v = _to_float(sma200.iloc[-1])

        if sma200_v is None or sma50_v is None or ema20_v is None or sma150_v is None or len(close) < 221:
            return {
                "stage": None,
                "stage_label": "数据不足（需≥221个交易日）",
                "score": 50.0,
                "ema20": _round_opt(ema20_v, 2),
                "sma50": _round_opt(sma50_v, 2),
                "sma150": _round_opt(sma150_v, 2),
                "sma200": _round_opt(sma200_v, 2),
                "sma200_slope_20d_pct": None,
                "sma50_slope_10d_pct": None,
                "ma200_deviation_pct": None,
                "signals": ["历史数据不足，无法判定温斯坦阶段"],
            }

        prev_sma200_20 = _to_float(sma200.iloc[-21])
        prev_sma50_10 = _to_float(sma50.iloc[-11])
        slope200 = (sma200_v / prev_sma200_20 - 1.0) * 100.0 if prev_sma200_20 and prev_sma200_20 > 0 else None
        slope50 = (sma50_v / prev_sma50_10 - 1.0) * 100.0 if prev_sma50_10 and prev_sma50_10 > 0 else None
        if slope200 is None:
            return {
                "stage": None,
                "stage_label": "数据不足（无法计算200日线斜率）",
                "score": 50.0,
                "ema20": _round_opt(ema20_v, 2),
                "sma50": _round_opt(sma50_v, 2),
                "sma150": _round_opt(sma150_v, 2),
                "sma200": _round_opt(sma200_v, 2),
                "sma200_slope_20d_pct": None,
                "sma50_slope_10d_pct": _round_opt(slope50, 2),
                "ma200_deviation_pct": _round_opt((last_close / sma200_v - 1.0) * 100.0, 2),
                "signals": ["200日线斜率不可用"],
            }

        window_252 = close.iloc[-252:] if len(close) >= 252 else close
        high_52w = _to_float(window_252.max())
        drawdown_from_high = (last_close / high_52w - 1.0) * 100.0 if high_52w and high_52w > 0 else None
        ret_120d = (last_close / float(close.iloc[-121]) - 1.0) * 100.0 if len(close) >= 121 else None

        above200 = last_close > sma200_v
        above150 = last_close > sma150_v
        above50 = last_close > sma50_v
        ma200_dev = (last_close / sma200_v - 1.0) * 100.0
        perfect_bull_stack = ema20_v > sma50_v > sma150_v > sma200_v
        perfect_bear_stack = ema20_v < sma50_v < sma150_v < sma200_v

        # 温斯坦四阶段规则（30周均线用 SMA150 + SMA200 双重确认）
        if above200 and above150 and sma50_v > sma200_v and slope200 > 0.2:
            stage = 2
        elif (not above200) and (slope200 < -0.2 or (not above50 and sma50_v < sma200_v)):
            stage = 4
        elif above200 and (sma50_v <= sma200_v or slope200 <= 0.2) and (
            (ret_120d is not None and ret_120d > 8.0)
            or (drawdown_from_high is not None and drawdown_from_high > -15.0)
        ):
            stage = 3
        elif abs(slope200) <= 1.0 and ma200_dev <= 3.0:
            stage = 1
        elif above200 and slope200 > 0.0:
            stage = 2
        elif (not above200) and slope200 < 0.0:
            stage = 4
        elif above200:
            stage = 3
        else:
            stage = 1

        stage_info = {
            1: ("第一阶段：底部吸筹/筑底", 55.0),
            2: ("第二阶段：主升浪（机构累积）", 88.0),
            3: ("第三阶段：高位震荡/派发", 40.0),
            4: ("第四阶段：下跌趋势（规避）", 15.0),
        }
        label, base_score = stage_info[stage]
        if stage == 2:
            score = base_score + float(np.clip(slope200, 0.0, 3.0) * 4.0)
            if not above50:
                score -= 5.0
        elif stage == 1:
            score = base_score + (5.0 if last_close > ema20_v else 0.0)
        elif stage == 3:
            score = base_score + (5.0 if slope200 > 0 else 0.0) - (5.0 if not above200 else 0.0)
        else:
            score = base_score
        score = float(np.clip(score, 0.0, 100.0))

        signals: List[str] = []
        if perfect_bull_stack:
            signals.append("均线多头排列：EMA20>SMA50>SMA150>SMA200")
        if perfect_bear_stack:
            signals.append("均线空头排列：EMA20<SMA50<SMA150<SMA200")
        signals.append("收盘站上200日线" if above200 else "收盘跌破200日线")
        signals.append(f"200日线20日斜率 {slope200:+.2f}%")
        if slope50 is not None:
            signals.append(f"50日线10日斜率 {slope50:+.2f}%")
        if drawdown_from_high is not None:
            signals.append(f"距52周高点 {drawdown_from_high:+.2f}%")
        if ret_120d is not None:
            signals.append(f"近120日涨跌 {ret_120d:+.2f}%")

        return {
            "stage": stage,
            "stage_label": label,
            "score": _round_opt(score, 1),
            "ema20": _round_opt(ema20_v, 2),
            "sma50": _round_opt(sma50_v, 2),
            "sma150": _round_opt(sma150_v, 2),
            "sma200": _round_opt(sma200_v, 2),
            "sma200_slope_20d_pct": _round_opt(slope200, 2),
            "sma50_slope_10d_pct": _round_opt(slope50, 2),
            "ma200_deviation_pct": _round_opt(ma200_dev, 2),
            "distance_from_52w_high_pct": _round_opt(drawdown_from_high, 2),
            "return_120d_pct": _round_opt(ret_120d, 2),
            "perfect_bull_stack": bool(perfect_bull_stack),
            "above_sma200": bool(above200),
            "above_sma50": bool(above50),
            "signals": signals,
        }

    @staticmethod
    def _evaluate_marks(df: pd.DataFrame) -> Dict[str, Any]:
        close = df["Close"].astype(float)
        last_close = float(close.iloc[-1])
        rsi_series = compute_rsi(close, config.RSI_PERIOD)
        rsi = _to_float(rsi_series.iloc[-1])
        sma200_series = close.rolling(200).mean()
        sma200 = _to_float(sma200_series.iloc[-1])
        ma200_dev = ((last_close / sma200 - 1.0) * 100.0) if (sma200 is not None and sma200 > 0) else None

        rsi_component = None
        dev_component = None
        if rsi is not None:
            rsi_component = float(np.interp(rsi, [20, 30, 45, 60, 70, 85], [100, 90, 75, 55, 30, 5]))
        if ma200_dev is not None:
            dev_component = float(np.interp(ma200_dev, [-25, -15, 0, 10, 25, 40], [100, 90, 65, 40, 20, 5]))

        components = [v for v in (rsi_component, dev_component) if v is not None]
        score = float(np.mean(components)) if components else 50.0

        if rsi is not None and (rsi >= 70 or (ma200_dev is not None and ma200_dev >= 25)):
            sentiment = "亢奋/过热（逆向警惕）"
        elif rsi is not None and (rsi >= 60 or (ma200_dev is not None and ma200_dev >= 10)):
            sentiment = "偏乐观（情绪升温）"
        elif rsi is not None and (rsi <= 30 or (ma200_dev is not None and ma200_dev <= -15)):
            sentiment = "恐慌/超卖（逆向机会区）"
        elif (rsi is not None and rsi <= 45) or (ma200_dev is not None and ma200_dev <= 0):
            sentiment = "偏谨慎（情绪低温）"
        else:
            sentiment = "中性"

        return {
            "score": _round_opt(score, 1),
            "score_meaning": "逆向机会分：越高代表情绪越悲观/超卖，越低代表越亢奋/过热",
            "sentiment_label": sentiment,
            "rsi14": _round_opt(rsi, 2),
            "ma200_deviation_pct": _round_opt(ma200_dev, 2),
            "rsi_component": _round_opt(rsi_component, 1),
            "ma200_deviation_component": _round_opt(dev_component, 1),
            "mapping": {
                "rsi14": "20→100分，30→90，45→75，60→55，70→30，85→5（线性插值）",
                "ma200_deviation": "-25%→100分，-15%→90，0%→65，+10%→40，+25%→20，+40%→5（线性插值）",
            },
        }

    @staticmethod
    def _rating_for_total(total: float) -> str:
        if total >= 75.0:
            return "强烈关注（多因子共振）"
        if total >= 60.0:
            return "偏多（等待触发）"
        if total >= 45.0:
            return "中性（区间应对）"
        if total >= 30.0:
            return "偏空（防守优先）"
        return "高风险（规避/对冲）"

    def _master_radar(
        self, fundamentals: Dict[str, Any], df: pd.DataFrame
    ) -> Dict[str, Any]:
        buffett = self._score_buffett(fundamentals)
        weinstein = self._evaluate_weinstein(df)
        marks = self._evaluate_marks(df)
        weights = config.MASTER_WEIGHTS
        total = (
            weights["buffett"] * float(buffett["score"] or 50.0)
            + weights["weinstein"] * float(weinstein["score"] or 50.0)
            + weights["marks"] * float(marks["score"] or 50.0)
        )
        return {
            "total_score": _round_opt(total, 1),
            "rating": self._rating_for_total(total),
            "weights": weights,
            "buffett": buffett,
            "weinstein": weinstein,
            "marks": marks,
        }

    # --------------------- 维度 3：期权微观结构 ---------------------
    @staticmethod
    def _option_column(frame: pd.DataFrame, names: Sequence[str]) -> pd.Series:
        if frame is None or frame.empty:
            return pd.Series(dtype=float)
        for name in names:
            if name in frame.columns:
                return pd.to_numeric(frame[name], errors="coerce")
        return pd.Series(np.nan, index=frame.index, dtype=float)

    def _option_frame(
        self, raw_frame: pd.DataFrame, spot: float, expiry: str, right: str
    ) -> pd.DataFrame:
        if raw_frame is None or raw_frame.empty:
            return pd.DataFrame()
        strike = pd.to_numeric(self._option_column(raw_frame, ["strike"]), errors="coerce")
        open_interest = pd.to_numeric(
            self._option_column(raw_frame, ["openInterest", "open_interest"]), errors="coerce"
        )
        volume = pd.to_numeric(self._option_column(raw_frame, ["volume"]), errors="coerce")
        iv = pd.to_numeric(
            self._option_column(raw_frame, ["impliedVolatility", "implied_volatility"]), errors="coerce"
        )

        frame = pd.DataFrame(
            {"strike": strike, "open_interest": open_interest, "volume": volume, "iv": iv}
        ).dropna(subset=["strike"])
        frame = frame[frame["strike"] > 0]
        if frame.empty:
            return frame

        # 缺失/非法 OI、成交量或 IV 不得伪装成 0 或默认波动率；负值视为无效数据。
        frame.loc[frame["open_interest"] < 0, "open_interest"] = np.nan
        frame.loc[frame["volume"] < 0, "volume"] = np.nan
        frame["iv_valid"] = np.isfinite(frame["iv"]) & (frame["iv"] > 0.01) & (frame["iv"] < 5.0)
        frame["gex_input_valid"] = (
            frame["open_interest"].notna()
            & ((frame["open_interest"] == 0) | frame["iv_valid"])
        )

        days = (pd.Timestamp(expiry).date() - date.today()).days
        tenor = max(days, 0) / 365.0
        if tenor <= 0:
            tenor = 1.0 / 365.0

        sigma = frame["iv"].where(frame["iv_valid"]).to_numpy(dtype=float)
        strikes = frame["strike"].to_numpy(dtype=float)
        valid_iv = frame["iv_valid"].to_numpy(dtype=bool)
        safe_sigma = np.where(valid_iv, sigma, 1.0)
        sqrt_t = math.sqrt(tenor)
        d1 = (np.log(spot / strikes) + (config.RISK_FREE_RATE + 0.5 * safe_sigma**2) * tenor) / (safe_sigma * sqrt_t)
        gamma = norm.pdf(d1) / (spot * safe_sigma * sqrt_t)
        gamma = np.where(valid_iv, gamma, np.nan)
        # 估算美元 Gamma 敞口（标的每变动 1% 对应的 Delta 对冲金额，单合约乘数 100）。
        # 没有真实 IV 或 OI 的合约不参与 GEX；上层会将不完整 GEX 标记为不可用。
        frame["gamma"] = gamma
        frame["gex"] = gamma * frame["open_interest"].to_numpy(dtype=float) * 100.0 * spot * spot * 0.01
        frame.loc[frame["open_interest"] == 0, "gex"] = 0.0
        frame["expiry"] = expiry
        frame["right"] = right
        return frame

    @staticmethod
    def _mid_quote_prices(bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
        """只用有效双边报价计算中间价；不以可能陈旧的 Last 成交价兜底。"""
        bid = np.asarray(bid, dtype=float)
        ask = np.asarray(ask, dtype=float)
        if bid.shape != ask.shape:
            raise ValueError("bid/ask shape mismatch")
        valid = (
            np.isfinite(bid)
            & np.isfinite(ask)
            & (bid > 0)
            & (ask > 0)
            & (ask >= bid)
        )
        return np.where(valid, (bid + ask) / 2.0, np.nan)

    @staticmethod
    def _estimate_implied_vols(
        prices: np.ndarray, spot: float, strikes: np.ndarray, tenor: float, right: str
    ) -> np.ndarray:
        prices = np.asarray(prices, dtype=float)
        strikes = np.asarray(strikes, dtype=float)
        if prices.size == 0 or strikes.size != prices.size or spot <= 0 or tenor <= 0:
            return np.full(prices.shape, np.nan, dtype=float)
        valid_strikes = np.isfinite(strikes) & (strikes > 0)
        safe_strikes = np.where(valid_strikes, strikes, spot)
        if right == "call":
            intrinsic = np.maximum(spot - safe_strikes, 0.0)
        else:
            intrinsic = np.maximum(safe_strikes - spot, 0.0)
        valid = valid_strikes & np.isfinite(prices) & (prices > intrinsic + 1e-4)
        lo = np.full(prices.shape, 0.01, dtype=float)
        hi = np.full(prices.shape, 3.0, dtype=float)
        sqrt_t = math.sqrt(tenor)
        discount = math.exp(-config.RISK_FREE_RATE * tenor)
        for _ in range(45):
            mid = (lo + hi) / 2.0
            d1 = (np.log(spot / safe_strikes) + (config.RISK_FREE_RATE + 0.5 * mid**2) * tenor) / (mid * sqrt_t)
            d2 = d1 - mid * sqrt_t
            if right == "call":
                bs_price = spot * norm.cdf(d1) - safe_strikes * discount * norm.cdf(d2)
            else:
                bs_price = safe_strikes * discount * norm.cdf(-d2) - spot * norm.cdf(-d1)
            below = bs_price < prices
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        iv = (lo + hi) / 2.0
        return np.where(valid & (iv > 0.011) & (iv < 2.99), iv, np.nan)

    def _load_nasdaq_option_chains(
        self, ticker: str, spot: float
    ) -> Tuple[List[str], List[pd.DataFrame], List[pd.DataFrame], List[str]]:
        today = date.today()
        end_date = today + timedelta(days=60)
        url = _NASDAQ_OPTION_CHAIN_URL.format(
            ticker=ticker, fromdate=today.isoformat(), todate=end_date.isoformat()
        )
        payload = _http_get_json(url, _NASDAQ_HEADERS, timeout=25, retries=2)
        rows = (((payload.get("data") or {}).get("table") or {}).get("rows") or []) if isinstance(payload, dict) else []
        if not rows:
            raise RuntimeError("Nasdaq 期权链无数据")

        groups: List[Tuple[date, List[Dict[str, Any]]]] = []
        current_date: Optional[date] = None
        current_rows: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            group_text = str(row.get("expirygroup") or "").strip()
            if group_text:
                parsed_date: Optional[date] = None
                for fmt in ("%B %d, %Y", "%b %d, %Y"):
                    try:
                        parsed_date = datetime.strptime(group_text, fmt).date()
                        break
                    except ValueError:
                        continue
                if parsed_date is not None and parsed_date != current_date:
                    if current_date is not None and current_rows:
                        groups.append((current_date, current_rows))
                    current_date = parsed_date
                    current_rows = []
            if current_date is not None and row.get("strike") not in (None, "", "--"):
                current_rows.append(row)
        if current_date is not None and current_rows:
            groups.append((current_date, current_rows))

        selected = sorted(
            [(expiry, group_rows) for expiry, group_rows in groups if expiry >= today],
            key=lambda item: item[0],
        )[: config.OPTION_EXPIRATIONS_COUNT]
        if not selected:
            raise RuntimeError("Nasdaq 期权链无未到期合约")

        call_frames: List[pd.DataFrame] = []
        put_frames: List[pd.DataFrame] = []
        errors: List[str] = []
        expirations: List[str] = []
        for expiry, group_rows in selected:
            def column(key: str) -> np.ndarray:
                parsed = [_parse_loose_number(item.get(key)) for item in group_rows]
                return np.array([np.nan if value is None else value for value in parsed], dtype=float)

            strikes = column("strike")
            tenor_days = max((expiry - today).days, 0)
            tenor = max(tenor_days, 1) / 365.0
            expirations.append(expiry.isoformat())
            for right, prefix in (("call", "c_"), ("put", "p_")):
                bid = column(prefix + "Bid")
                ask = column(prefix + "Ask")
                # Last 可能是陈旧成交；缺失、零价或交叉报价均不用于反推 IV。
                mid = self._mid_quote_prices(bid, ask)
                iv = self._estimate_implied_vols(mid, spot, strikes, tenor, right)
                oi = column(prefix + "Openinterest")
                volume = column(prefix + "Volume")
                raw = pd.DataFrame(
                    {
                        "strike": strikes,
                        "openInterest": oi,
                        "volume": volume,
                        "impliedVolatility": iv,
                    }
                )
                frame = self._option_frame(raw, spot, expiry.isoformat(), right)
                if frame.empty:
                    errors.append(f"nasdaq {expiry.isoformat()} {right}:empty")
                elif right == "call":
                    call_frames.append(frame)
                else:
                    put_frames.append(frame)
        return expirations, call_frames, put_frames, errors

    def _options_microstructure(self, ticker: str, spot: float) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "available": False,
            "method": "近两个到期日 OI 聚合；GEX≈Γ×OI×100×S²×0.01，看涨为正、看跌为负（做市商方向假设的估算值）",
            "expirations": [],
        }
        call_frames: List[pd.DataFrame] = []
        put_frames: List[pd.DataFrame] = []
        errors: List[str] = []
        source: Optional[str] = None
        yahoo_error: Optional[str] = None

        if self._history_source.get(ticker) != "sina":
            ticker_obj = self._yf_ticker(ticker)
            raw_expirations: List[str] = []
            try:
                raw_expirations = list(ticker_obj.options or [])
            except Exception as exc:
                yahoo_error = type(exc).__name__
            if raw_expirations:
                expirations = sorted(raw_expirations)[: config.OPTION_EXPIRATIONS_COUNT]
                for expiry in expirations:
                    try:
                        chain = ticker_obj.option_chain(expiry)
                    except Exception as exc:
                        errors.append(f"yahoo {expiry}:{type(exc).__name__}")
                        continue
                    calls = self._option_frame(getattr(chain, "calls", None), spot, expiry, "call")
                    puts = self._option_frame(getattr(chain, "puts", None), spot, expiry, "put")
                    if not calls.empty:
                        call_frames.append(calls)
                    if not puts.empty:
                        put_frames.append(puts)
                if call_frames or put_frames:
                    source = "yahoo"
        else:
            yahoo_error = "Yahoo行情受限"

        if source is None:
            try:
                expirations, call_frames, put_frames, errors = self._load_nasdaq_option_chains(ticker, spot)
                source = "nasdaq"
            except Exception as exc:
                base["reason"] = f"期权链获取失败（Yahoo:{yahoo_error or '无数据'}；Nasdaq:{type(exc).__name__}）"
                base["errors"] = errors[-4:]
                return base
            if not call_frames and not put_frames:
                base["reason"] = "期权链获取失败（Nasdaq无有效合约）"
                base["errors"] = errors[-4:]
                return base

        logger.info("%s 期权链来源：%s（到期日 %s）", ticker, source, "、".join(expirations))

        all_calls = pd.concat(call_frames, ignore_index=True) if call_frames else pd.DataFrame()
        all_puts = pd.concat(put_frames, ignore_index=True) if put_frames else pd.DataFrame()
        all_frames = [frame for frame in (all_calls, all_puts) if not frame.empty]
        both_option_sides_present = not all_calls.empty and not all_puts.empty
        oi_data_complete = both_option_sides_present and all(
            frame["open_interest"].notna().all() for frame in all_frames
        )
        gex_data_complete = both_option_sides_present and all(
            frame["gex_input_valid"].all() for frame in all_frames
        )

        def sum_known(series: pd.Series) -> float:
            return series.sum(min_count=1)

        call_by_strike = (
            all_calls.groupby("strike", as_index=False)
            .agg(call_oi=("open_interest", sum_known), call_volume=("volume", sum_known), call_gex=("gex", sum_known))
            if not all_calls.empty
            else pd.DataFrame(columns=["strike", "call_oi", "call_volume", "call_gex"])
        )
        put_by_strike = (
            all_puts.groupby("strike", as_index=False)
            .agg(put_oi=("open_interest", sum_known), put_volume=("volume", sum_known), put_gex=("gex", sum_known))
            if not all_puts.empty
            else pd.DataFrame(columns=["strike", "put_oi", "put_volume", "put_gex"])
        )
        merged = pd.merge(call_by_strike, put_by_strike, on="strike", how="outer").fillna(0.0)
        if merged.empty:
            base["reason"] = "期权链无有效行权价"
            return base

        total_call_oi = float(call_by_strike["call_oi"].sum()) if not call_by_strike.empty else 0.0
        total_put_oi = float(put_by_strike["put_oi"].sum()) if not put_by_strike.empty else 0.0

        call_wall = None
        if not call_by_strike.empty and total_call_oi > 0:
            row = call_by_strike.loc[call_by_strike["call_oi"].idxmax()]
            strike = float(row["strike"])
            call_wall = {
                "strike": _round_opt(strike, 2),
                "open_interest": _round_opt(row["call_oi"], 0),
                "oi_share_pct": _round_opt(float(row["call_oi"]) / total_call_oi * 100.0, 1),
                "distance_pct": _round_opt((strike / spot - 1.0) * 100.0, 2),
                "position": "above_spot_resistance" if strike > spot else "below_spot",
            }
        put_wall = None
        if not put_by_strike.empty and total_put_oi > 0:
            row = put_by_strike.loc[put_by_strike["put_oi"].idxmax()]
            strike = float(row["strike"])
            put_wall = {
                "strike": _round_opt(strike, 2),
                "open_interest": _round_opt(row["put_oi"], 0),
                "oi_share_pct": _round_opt(float(row["put_oi"]) / total_put_oi * 100.0, 1),
                "distance_pct": _round_opt((strike / spot - 1.0) * 100.0, 2),
                "position": "below_spot_support" if strike < spot else "above_spot",
            }

        merged["net_gex"] = merged.get("call_gex", 0.0) - merged.get("put_gex", 0.0)
        net_gex = float(merged["net_gex"].sum())
        sorted_merged = merged.sort_values("strike").reset_index(drop=True)
        cumulative = sorted_merged["net_gex"].cumsum()
        gamma_flip = None
        for idx in range(1, len(sorted_merged)):
            prev_cum = float(cumulative.iloc[idx - 1])
            curr_cum = float(cumulative.iloc[idx])
            if prev_cum < 0.0 <= curr_cum:
                strike_prev = float(sorted_merged.loc[idx - 1, "strike"])
                strike_curr = float(sorted_merged.loc[idx, "strike"])
                denominator = curr_cum - prev_cum
                if denominator > 0:
                    gamma_flip = strike_prev + (strike_curr - strike_prev) * (-prev_cum / denominator)
                else:
                    gamma_flip = strike_curr
                break

        top_net_gex = sorted_merged.reindex(sorted_merged["net_gex"].abs().sort_values(ascending=False).index).head(5)
        top_gex_levels = [
            {
                "strike": _round_opt(row["strike"], 2),
                "net_gex_billion": _round_opt(float(row["net_gex"]) / 1e9, 3),
            }
            for _, row in top_net_gex.iterrows()
        ]

        if not oi_data_complete:
            call_wall = None
            put_wall = None
            total_call_oi_out = None
            total_put_oi_out = None
            put_call_ratio_out = None
        else:
            total_call_oi_out = _round_opt(total_call_oi, 0)
            total_put_oi_out = _round_opt(total_put_oi, 0)
            put_call_ratio_out = _round_opt(total_put_oi / total_call_oi, 3) if total_call_oi > 0 else None

        if not gex_data_complete:
            net_gex_out = None
            gamma_flip_out = None
            net_gex_regime_out = None
            top_gex_levels_out: List[Dict[str, Any]] = []
        else:
            net_gex_out = _round_opt(net_gex / 1e9, 3)
            gamma_flip_out = _round_opt(gamma_flip, 2)
            net_gex_regime_out = "正Gamma（方向假设估算，非真实做市商持仓）" if net_gex >= 0 else "负Gamma（方向假设估算，非真实做市商持仓）"
            top_gex_levels_out = top_gex_levels

        result = {
            "available": True,
            "source": source,
            "oi_data_complete": oi_data_complete,
            "gex_available": gex_data_complete,
            "gex_unavailable_reason": None if gex_data_complete else "至少一个合约缺少有效 OI 或有效隐含波动率；未使用默认 IV 填补",
            "iv_fallback_used": False,
            "method": base["method"],
            "expirations": sorted(set(all_calls.get("expiry", pd.Series(dtype=str)).tolist() + all_puts.get("expiry", pd.Series(dtype=str)).tolist())),
            "errors": errors,
            "call_wall": call_wall,
            "put_wall": put_wall,
            "total_call_oi": total_call_oi_out,
            "total_put_oi": total_put_oi_out,
            "put_call_oi_ratio": put_call_ratio_out,
            "net_gex_billion": net_gex_out,
            "gamma_flip_estimate": gamma_flip_out,
            "net_gex_regime": net_gex_regime_out,
            "top_gex_levels": top_gex_levels_out,
            "spot_reference": _round_opt(spot, 2),
        }
        return result

    # --------------------- 维度 4：Alpha 与产业链 ---------------------
    def _alpha_and_chain(self, ticker: str, history: pd.DataFrame) -> Dict[str, Any]:
        sector_etf = config.TICKER_SECTOR_ETF.get(ticker, config.BENCHMARK_ETF)
        chain = config.SUPPLY_CHAIN_MAP.get(ticker, {})
        relationship_status = getattr(config, "SUPPLY_CHAIN_RELATIONSHIP_STATUS", "unverified_industry_inference")
        upstream = list(chain.get("upstream", []))
        downstream = list(chain.get("downstream", []))

        peer_roles: List[Tuple[str, str]] = []
        seen = {ticker}
        for peer in upstream:
            if peer not in seen:
                seen.add(peer)
                peer_roles.append((peer, "upstream"))
        for peer in downstream:
            if peer not in seen:
                seen.add(peer)
                peer_roles.append((peer, "downstream"))

        prefetch_list = [sector_etf] + [peer for peer, _ in peer_roles]
        self.prefetch_histories(prefetch_list, period="6mo")

        etf_history = self._cached_history(sector_etf, "6mo")
        stock_ret, etf_ret, alpha_date = aligned_return_pair(history, etf_history)
        alpha_pct = (stock_ret - etf_ret) if (stock_ret is not None and etf_ret is not None) else None

        peers_out: List[Dict[str, Any]] = []
        by_role: Dict[str, List[float]] = {"upstream": [], "downstream": []}
        for peer, role in peer_roles:
            peer_history = self._cached_history(peer, "6mo")
            change = daily_return_pct(peer_history)
            peer_date = _fmt_date(peer_history.index[-1]) if peer_history is not None and not peer_history.empty else None
            if change is not None:
                by_role[role].append(change)
            edge_metadata = _supply_chain_edge_metadata(ticker, peer)
            peers_out.append(
                {
                    "ticker": peer,
                    "role": role,
                    "relationship_status": edge_metadata["evidence_status"],
                    **edge_metadata,
                    "change_pct": _round_opt(change, 2),
                    "as_of": peer_date,
                    "available": change is not None,
                }
            )

        def average(values: List[float]) -> Optional[float]:
            return float(np.mean(values)) if values else None

        all_peer_changes = by_role["upstream"] + by_role["downstream"]
        return {
            "stock_daily_change_pct": _round_opt(daily_return_pct(history), 2),
            "sector_etf": sector_etf,
            "sector_etf_basis": getattr(config, "TICKER_SECTOR_ETF_BASIS", "unknown"),
            "sector_etf_note": getattr(config, "TICKER_SECTOR_ETF_NOTE", "Benchmark classification basis unavailable."),
            "alpha_date": _fmt_date(alpha_date),
            "alpha_stock_return_pct": _round_opt(stock_ret, 2),
            "sector_etf_change_pct": _round_opt(etf_ret, 2),
            "alpha_pct": _round_opt(alpha_pct, 2),
            "alpha_definition": "个股涨跌幅 - 对应行业ETF涨跌幅（同一共同交易日）",
            "alpha_available": alpha_pct is not None,
            "chain": {"upstream": upstream, "downstream": downstream},
            "chain_relationship_status": (
                "mixed_edge_level_evidence"
                if any(p["evidence_status"] == "verified_company_disclosure" for p in peers_out)
                else relationship_status
            ),
            "chain_relationship_note": "Each peer edge carries its own evidence status; edges without cited company disclosure remain industry-level hypotheses, not verified direct supplier/customer relationships.",
            "peers": peers_out,
            "upstream_avg_change_pct": _round_opt(average(by_role["upstream"]), 2),
            "downstream_avg_change_pct": _round_opt(average(by_role["downstream"]), 2),
            "peer_avg_change_pct": _round_opt(average(all_peer_changes), 2),
        }

    # --------------------- 维度 5：10 年分形回测 ---------------------
    def _fractal_backtest(self, df: pd.DataFrame) -> Dict[str, Any]:
        window = config.FRACTAL_WINDOW
        top_n = config.FRACTAL_TOP_N
        exclude = config.FRACTAL_EXCLUDE_RECENT_DAYS
        horizons = list(config.FRACTAL_HORIZONS)

        close = df["Close"].dropna().astype(float)
        total_rows = len(close)
        if total_rows < config.FRACTAL_MIN_ROWS:
            return {
                "available": False,
                "reason": f"历史行情仅 {total_rows} 个交易日，低于分形回测最低要求 {config.FRACTAL_MIN_ROWS}",
                "sample_count": 0,
                "stats": {},
                "matches": [],
            }

        close_values = close.to_numpy(dtype=float)
        returns = close.pct_change().dropna()
        values = returns.to_numpy(dtype=float)
        n_returns = len(values)

        returns_series = pd.Series(values, index=returns.index)
        vol15 = returns_series.rolling(window, min_periods=window).std(ddof=1)
        # 不能用整段 10 年数据统一标准化历史样本，否则早期样本会泄漏未来波动率。
        # expanding z-score 在每个日期只引用当时及之前的波动率观测。
        vol_z = _expanding_zscore(vol15, min_periods=60)

        def build_feature(window_values: np.ndarray, vz: float) -> np.ndarray:
            mean = float(np.mean(window_values))
            std = float(np.std(window_values, ddof=1))
            if not math.isfinite(std) or std <= 1e-12:
                shape = np.zeros(window, dtype=float)
            else:
                shape = (window_values - mean) / std
            vol_value = float(np.clip(vz if math.isfinite(vz) else 0.0, -3.0, 3.0))
            # 15 维标准化收益形态 + 1 维相对波动率特征
            return np.concatenate([shape, np.array([vol_value], dtype=float)])

        current_window = values[-window:]
        current_vz = _to_float(vol_z.iloc[-1]) or 0.0
        current_feature = build_feature(current_window, current_vz)
        if float(np.linalg.norm(current_feature)) <= 1e-12:
            return {
                "available": False,
                "reason": "当前15日收益率序列方差为0，余弦相似度无定义",
                "sample_count": 0,
                "stats": {},
                "matches": [],
            }

        first_end = window - 1
        last_end = n_returns - 1 - exclude
        if last_end < first_end:
            return {
                "available": False,
                "reason": "排除最近30个交易日后无足够历史窗口",
                "sample_count": 0,
                "stats": {},
                "matches": [],
            }

        end_positions = np.arange(first_end, last_end + 1)
        features = np.vstack(
            [
                build_feature(values[end - window + 1 : end + 1], float(vol_z.iloc[end]) if pd.notna(vol_z.iloc[end]) else 0.0)
                for end in end_positions
            ]
        )

        # 余弦相似度 = 1 - scipy cosine distance
        distances = cdist(features, current_feature.reshape(1, -1), metric="cosine").ravel()
        similarities = np.nan_to_num(1.0 - distances, nan=0.0, posinf=0.0, neginf=0.0)

        # 相似度降序；同分时优先较近样本
        order = np.lexsort((-end_positions, -similarities))
        selected_count = min(top_n, len(order))

        def forward_outcome(end_close_idx: int, horizon: int) -> Tuple[Optional[float], Optional[float]]:
            entry = float(close_values[end_close_idx])
            path = close_values[end_close_idx : end_close_idx + horizon + 1]
            if entry <= 0 or len(path) < horizon + 1:
                return None, None
            forward_return = (path[-1] / entry - 1.0) * 100.0
            running_peak = np.maximum.accumulate(path)
            max_drawdown = float(np.min(path / running_peak - 1.0) * 100.0)
            return float(forward_return), max_drawdown

        matches: List[Dict[str, Any]] = []
        for rank in range(selected_count):
            pos = int(order[rank])
            end_return_idx = int(end_positions[pos])
            end_close_idx = end_return_idx + 1
            match: Dict[str, Any] = {
                "rank": rank + 1,
                "date": _fmt_date(close.index[end_close_idx]),
                "similarity": _round_opt(float(similarities[pos]), 4),
            }
            for horizon in horizons:
                fwd, mdd = forward_outcome(end_close_idx, horizon)
                match[f"forward_{horizon}d_return_pct"] = _round_opt(fwd, 2)
                match[f"forward_{horizon}d_max_drawdown_pct"] = _round_opt(mdd, 2)
            matches.append(match)

        stats: Dict[str, Any] = {}
        for horizon in horizons:
            future_returns = np.array(
                [m[f"forward_{horizon}d_return_pct"] for m in matches if m.get(f"forward_{horizon}d_return_pct") is not None],
                dtype=float,
            )
            drawdowns = np.array(
                [m[f"forward_{horizon}d_max_drawdown_pct"] for m in matches if m.get(f"forward_{horizon}d_max_drawdown_pct") is not None],
                dtype=float,
            )
            if len(future_returns) == 0:
                stats[f"{horizon}d"] = {"sample_count": 0}
                continue
            stats[f"{horizon}d"] = {
                "sample_count": int(len(future_returns)),
                "win_rate_pct": _round_opt(float(np.mean(future_returns > 0.0) * 100.0), 1),
                "avg_return_pct": _round_opt(float(np.mean(future_returns)), 2),
                "median_return_pct": _round_opt(float(np.median(future_returns)), 2),
                "avg_max_drawdown_pct": _round_opt(float(np.mean(drawdowns)), 2) if len(drawdowns) else None,
                "worst_return_pct": _round_opt(float(np.min(future_returns)), 2),
                "best_return_pct": _round_opt(float(np.max(future_returns)), 2),
            }

        return {
            "available": True,
            "method": "15日标准化收益率(15维)+逐时点扩展标准化的15日已实现波动率z分(1维)，余弦相似度取Top15；排除最近30个交易日",
            "volatility_normalization": "point-in-time expanding z-score; min_periods=60; no future observations",
            "window_days": window,
            "feature_dim": window + 1,
            "top_n_requested": top_n,
            "sample_count": len(matches),
            "excluded_recent_trading_days": exclude,
            "history_start": _fmt_date(close.index[0]),
            "history_end": _fmt_date(close.index[-1]),
            "history_rows": int(total_rows),
            "candidate_windows": int(len(end_positions)),
            "current_15d_realized_vol_annualized_pct": _round_opt(
                float(np.std(current_window, ddof=1) * math.sqrt(252.0) * 100.0), 2
            ),
            "stats": stats,
            "matches": matches,
        }

    # ----------------------------- 快速筛选 -----------------------------
    def quick_screen(self, ticker: str) -> Dict[str, Any]:
        """Top100 前置漏斗所需的最小指标：日涨跌幅、行业 ETF Alpha、当日量比。"""
        ticker = ticker.strip().upper()
        result: Dict[str, Any] = {"ticker": ticker, "available": False}
        history = self._cached_history(ticker, "6mo")
        if history is None or history.empty:
            result["reason"] = "行情缺失"
            return result

        change = daily_return_pct(history)
        volume_ratio = _volume_ratio_from_history(history)
        etf = config.TICKER_SECTOR_ETF.get(ticker, config.BENCHMARK_ETF)
        etf_history = self._cached_history(etf, "6mo")
        stock_ret, etf_ret, alpha_date = aligned_return_pair(history, etf_history)
        alpha_pct = (stock_ret - etf_ret) if (stock_ret is not None and etf_ret is not None) else None

        result.update(
            {
                "available": True,
                "as_of": _fmt_date(history.index[-1]),
                "last_close": _round_opt(float(history["Close"].iloc[-1]), 2),
                "daily_change_pct": _round_opt(change, 2),
                "sector_etf": etf,
                "sector_etf_change_pct": _round_opt(etf_ret, 2),
                "alpha_pct": _round_opt(alpha_pct, 2),
                "alpha_date": _fmt_date(alpha_date),
                "volume_ratio": _round_opt(volume_ratio, 2),
            }
        )
        return result

    # ----------------------------- 主入口 -----------------------------
    def analyze(self, ticker: str) -> Dict[str, Any]:
        ticker = ticker.strip().upper()
        history = self.fetch_history(ticker, period="10y")
        volume_price = self._volume_price_structure(history)
        spot = float(volume_price.get("last_close") or history["Close"].iloc[-1])
        fundamentals = self._fundamentals(ticker, spot=spot)
        master_radar = self._master_radar(fundamentals, history)

        options = self._options_microstructure(ticker, spot)
        alpha = self._alpha_and_chain(ticker, history)
        fractal = self._fractal_backtest(history)

        warnings: List[str] = []
        history_source = self._history_source.get(ticker, "unknown")
        if history_source == "sina":
            warnings.append("Yahoo 行情受限，本次历史行情回退新浪财经日线")
        if not options.get("available"):
            warnings.append(f"期权数据不可用：{options.get('reason', '未知原因')}")
        if not fractal.get("available"):
            warnings.append(f"分形回测不可用：{fractal.get('reason', '未知原因')}")
        if alpha.get("alpha_pct") is None:
            warnings.append("行业ETF数据缺失，Alpha不可用")
        buffett_completeness = master_radar["buffett"].get("completeness_pct")
        if buffett_completeness is not None and buffett_completeness < 100.0:
            warnings.append(f"巴菲特因子数据完整度 {buffett_completeness}%")
        if len(history) < 252:
            warnings.append(f"历史行情仅 {len(history)} 个交易日，部分长期指标可能失真")

        result = {
            "ticker": ticker,
            "company_name": fundamentals.get("company_name") or ticker,
            "as_of": _fmt_date(history.index[-1]),
            "history_start": _fmt_date(history.index[0]),
            "history_rows": int(len(history)),
            "currency": fundamentals.get("currency") or "USD",
            "sector": fundamentals.get("sector"),
            "industry": fundamentals.get("industry"),
            "volume_price": volume_price,
            "fundamentals": fundamentals,
            "master_radar": master_radar,
            "options": options,
            "alpha": alpha,
            "fractal": fractal,
            "data_quality": {
                "history_rows": int(len(history)),
                "history_source": history_source,
                **_history_data_policy(history_source),
                "fundamentals_source": self._info_source.get(ticker),
                "options_source": options.get("source"),
                "warnings": warnings,
            },
        }
        return sanitize_for_json(result)


def _volume_ratio_from_history(df: pd.DataFrame, lookback: int = config.VOLUME_RATIO_LOOKBACK) -> Optional[float]:
    volume = df["Volume"].astype(float)
    if len(volume) < 2:
        return None
    today = _to_float(volume.iloc[-1])
    if len(volume) >= lookback + 1:
        avg = _to_float(volume.iloc[-lookback - 1 : -1].mean())
    else:
        avg = _to_float(volume.iloc[:-1].mean())
    if today is None or avg is None or avg <= 0:
        return None
    return today / avg
