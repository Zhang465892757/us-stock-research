"""主控流水线：单票实测（--ticker MU）与 Top100 异动扫描（--mode top100）。

流程：量化引擎 → Finnhub 新闻降噪 → DeepSeek 投研卡片 → Markdown 落盘 → PushPlus 推送。
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from dotenv import load_dotenv

import config
from ai_analyst import AIAnalyst
from news_fetcher import NewsFetcher
from quant_engine import DataUnavailableError, QuantEngine
from wechat_pusher import WeChatPusher, extract_markdown_title

logger = logging.getLogger("main")


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    for noisy in ("yfinance", "urllib3", "peewee", "httpx", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _pace() -> None:
    """外部 API 之间的限流间隔。"""
    time.sleep(1.2)


def _normalize_ticker(raw: str) -> str:
    ticker = raw.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,11}", ticker):
        raise ValueError(f"非法股票代码：{raw!r}")
    return ticker


def _opt_number(value: Any, pattern: str = "{:+.2f}") -> str:
    if isinstance(value, (int, float)):
        return pattern.format(value)
    return "数据缺失"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="美股 Top100 对冲基金级双引擎智能投研推送系统（V1-V3 融合架构）"
    )
    parser.add_argument("--ticker", help="单只股票代码，例如 --ticker MU")
    parser.add_argument(
        "--mode",
        choices=("single", "top100"),
        help="运行模式：single（需 --ticker）或 top100；只给 --ticker 时默认 single，无参数默认 top100",
    )
    parser.add_argument("--limit", type=int, default=None, help="top100 模式下仅扫描股票池前 N 只（调试用）")
    parser.add_argument(
        "--max-analyze",
        type=int,
        default=config.TOP100_MAX_ANALYZE,
        help="top100 模式下最多深度分析 N 只异动股（默认 5，0 表示不限制）",
    )
    parser.add_argument("--output-dir", default="reports", help="Markdown 报告输出目录（默认 reports）")
    parser.add_argument("--no-push", action="store_true", help="跳过 PushPlus 推送")
    parser.add_argument("--verbose", action="store_true", help="输出 DEBUG 日志")
    return parser


def _save_report(report: str, output_dir: Path, ticker: str, as_of: Optional[str]) -> Path:
    safe_date = re.sub(r"[^0-9A-Za-z\-]", "", str(as_of or datetime.now().strftime("%Y-%m-%d")))[:20] or "report"
    path = output_dir / f"{safe_date}_{ticker}.md"
    path.write_text(report.strip() + "\n", encoding="utf-8")
    return path


def process_ticker(
    ticker: str,
    engine: QuantEngine,
    news_fetcher: NewsFetcher,
    analyst: AIAnalyst,
    pusher: WeChatPusher,
    output_dir: Path,
    do_push: bool = True,
) -> Dict[str, Any]:
    logger.info("---------- [%s] 开始分析 ----------", ticker)

    quant = engine.analyze(ticker)
    _pace()

    news = news_fetcher.fetch(ticker, company_name=quant.get("company_name"))
    _pace()

    report = analyst.generate(quant, news)
    _pace()

    as_of = quant.get("as_of")
    report_path = _save_report(report, output_dir, ticker, as_of)

    vp = quant.get("volume_price") or {}
    master = quant.get("master_radar") or {}
    alpha = quant.get("alpha") or {}
    fractal = quant.get("fractal") or {}
    stats = fractal.get("stats") or {}
    logger.info(
        "[%s] 量化摘要：收盘 %s（%s）| Alpha %s（vs %s）| 大师雷达 %s/100（%s）| 量价信号：%s",
        ticker,
        _opt_number(vp.get("last_close"), "{:.2f}"),
        _opt_number(alpha.get("stock_daily_change_pct"), "{:+.2f}%"),
        _opt_number(alpha.get("alpha_pct"), "{:+.2f}%"),
        alpha.get("sector_etf") or "-",
        _opt_number(master.get("total_score"), "{:.1f}"),
        master.get("rating") or "数据缺失",
        vp.get("volume_price_signal") or "数据缺失",
    )
    if fractal.get("available"):
        logger.info(
            "[%s] 分形回测：%s个样本 | 5日胜率 %s / 均收益 %s | 10日胜率 %s / 均收益 %s / 均回撤 %s",
            ticker,
            fractal.get("sample_count"),
            _opt_number((stats.get("5d") or {}).get("win_rate_pct"), "{:.1f}%"),
            _opt_number((stats.get("5d") or {}).get("avg_return_pct"), "{:+.2f}%"),
            _opt_number((stats.get("10d") or {}).get("win_rate_pct"), "{:.1f}%"),
            _opt_number((stats.get("10d") or {}).get("avg_return_pct"), "{:+.2f}%"),
            _opt_number((stats.get("10d") or {}).get("avg_max_drawdown_pct"), "{:+.2f}%"),
        )
    else:
        logger.warning("[%s] 分形回测不可用：%s", ticker, fractal.get("reason"))
    logger.info(
        "[%s] 新闻：可用=%s，保留权威事件 %d 条；报告 %d 可见字符，已写入 %s",
        ticker,
        news.get("available"),
        len(news.get("articles") or []),
        AIAnalyst.count_report_chars(report),
        report_path,
    )

    if do_push:
        company = str(quant.get("company_name") or "").strip()
        title_subject = company if company and company.upper() != ticker.upper() else ticker
        title = extract_markdown_title(report, fallback=f"{title_subject}({ticker}) 投研卡片")
        push_result = pusher.send(title, report)
    else:
        push_result = {"ok": False, "skipped": True, "message": "未调用推送（批量模式统一汇总或 --no-push）"}

    return {
        "ticker": ticker,
        "quant": quant,
        "news": news,
        "report": report,
        "report_path": str(report_path),
        "push": push_result,
    }


def _print_single_result(result: Dict[str, Any]) -> None:
    print(result["report"])
    print()
    quant = result["quant"]
    news = result["news"]
    push = result["push"]
    vp = quant.get("volume_price") or {}
    alpha = quant.get("alpha") or {}
    master = quant.get("master_radar") or {}
    options = quant.get("options") or {}
    fractal = quant.get("fractal") or {}
    print("=" * 68)
    print("运行结果摘要")
    print("=" * 68)
    company = str(quant.get("company_name") or "").strip()
    subject = f"{company} ({quant.get('ticker')})" if company and company.upper() != str(quant.get("ticker") or "").upper() else str(quant.get("ticker") or "")
    print(f"标的：{subject} | 数据截止：{quant.get('as_of')}")
    print(
        f"收盘：{_opt_number(vp.get('last_close'), '{:.2f}')} ({_opt_number(alpha.get('stock_daily_change_pct'), '{:+.2f}%')}) | "
        f"行业Alpha：{_opt_number(alpha.get('alpha_pct'), '{:+.2f}%')} vs {alpha.get('sector_etf')}"
    )
    print(
        f"ATR14：{_opt_number(vp.get('atr14'), '{:.2f}')} ({_opt_number(vp.get('atr_pct'), '{:.2f}%')}) | "
        f"CMF20：{_opt_number(vp.get('cmf20'), '{:+.4f}')} | 量比：{_opt_number(vp.get('volume_ratio'), '{:.2f}')}"
    )
    print(
        f"大师雷达：{_opt_number(master.get('total_score'), '{:.1f}')}/100（{master.get('rating')}）| "
        f"巴菲特：{_opt_number((master.get('buffett') or {}).get('score'), '{:.1f}')} | "
        f"温斯坦：{(master.get('weinstein') or {}).get('stage_label')} | "
        f"马克斯：{_opt_number((master.get('marks') or {}).get('score'), '{:.1f}')}"
    )
    print(
        f"期权：available={options.get('available')} | Call Wall：{_opt_number((options.get('call_wall') or {}).get('strike'), '{:.2f}')} | "
        f"Put Wall：{_opt_number((options.get('put_wall') or {}).get('strike'), '{:.2f}')} | "
        f"净GEX：{_opt_number(options.get('net_gex_billion'), '{:+.3f}B')}"
    )
    print(f"分形样本：{fractal.get('sample_count')} | 可用：{fractal.get('available')} | 报告：{result['report_path']}")
    print(f"新闻：available={news.get('available')} reason={news.get('reason')} kept={len(news.get('articles') or [])}")
    print(f"推送：{push}")


def _build_services() -> tuple[QuantEngine, NewsFetcher, AIAnalyst, WeChatPusher]:
    engine = QuantEngine()
    news_fetcher = NewsFetcher(api_key=os.getenv("FINNHUB_API_KEY", ""))
    analyst = AIAnalyst(
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        base_url=os.getenv("DEEPSEEK_BASE_URL") or None,
        model=os.getenv("DEEPSEEK_MODEL") or None,
    )
    pusher = WeChatPusher()
    logger.info(
        "服务配置：DeepSeek=%s | Finnhub=%s | PushPlus=%s",
        "已配置" if analyst.enabled else "未配置（规则降级）",
        "已配置" if news_fetcher.enabled else "未配置（跳过新闻）",
        "已配置" if pusher.enabled else "未配置（跳过推送）",
    )
    return engine, news_fetcher, analyst, pusher


def run_single(
    ticker: str,
    args: argparse.Namespace,
    output_dir: Path,
    engine: QuantEngine,
    news_fetcher: NewsFetcher,
    analyst: AIAnalyst,
    pusher: WeChatPusher,
) -> int:
    logger.info("运行模式：single | ticker=%s", ticker)
    try:
        result = process_ticker(
            ticker=ticker,
            engine=engine,
            news_fetcher=news_fetcher,
            analyst=analyst,
            pusher=pusher,
            output_dir=output_dir,
            do_push=not args.no_push,
        )
    except DataUnavailableError as exc:
        logger.error("[%s] 行情数据不可用：%s", ticker, exc)
        return 2
    except Exception:
        logger.exception("[%s] 分析失败（未预期异常）", ticker)
        return 1

    _print_single_result(result)
    return 0


def run_top100(
    args: argparse.Namespace,
    output_dir: Path,
    engine: QuantEngine,
    news_fetcher: NewsFetcher,
    analyst: AIAnalyst,
    pusher: WeChatPusher,
) -> int:
    limit = args.limit if args.limit and args.limit > 0 else len(config.TOP100_TICKERS)
    tickers = list(config.TOP100_TICKERS[: min(limit, len(config.TOP100_TICKERS))])
    max_analyze = args.max_analyze if args.max_analyze and args.max_analyze > 0 else "不限制"
    logger.info(
        "运行模式：top100 | 股票池 %d 只 | 前置漏斗 |Alpha|>=%.1f%% 或 量比>=%.1f | 最多深度分析：%s",
        len(tickers),
        config.FILTER_ALPHA_MIN_PCT,
        config.FILTER_VOLUME_RATIO_MIN,
        max_analyze,
    )

    ticker_etfs = {config.TICKER_SECTOR_ETF.get(ticker, config.BENCHMARK_ETF) for ticker in tickers}
    ticker_etfs.add(config.BENCHMARK_ETF)
    logger.info("预取行情：%d 只股票 + %d 只行业/基准 ETF（6mo，用于前置漏斗）", len(tickers), len(ticker_etfs))
    try:
        engine.prefetch_histories(tickers + sorted(ticker_etfs), period="6mo")
    except Exception as exc:
        logger.warning("批量预取出现异常，将逐只回退：%s", type(exc).__name__)
    _pace()

    selected: List[Dict[str, Any]] = []
    unavailable = 0
    for ticker in tickers:
        try:
            snapshot = engine.quick_screen(ticker)
        except Exception as exc:
            logger.warning("[%s] 快速筛选异常：%s", ticker, type(exc).__name__)
            unavailable += 1
            continue
        if not snapshot.get("available"):
            unavailable += 1
            continue

        alpha = snapshot.get("alpha_pct")
        volume_ratio = snapshot.get("volume_ratio")
        triggers: List[str] = []
        if isinstance(alpha, (int, float)) and abs(float(alpha)) >= config.FILTER_ALPHA_MIN_PCT:
            triggers.append(f"|Alpha|={abs(float(alpha)):.2f}%")
        if isinstance(volume_ratio, (int, float)) and float(volume_ratio) >= config.FILTER_VOLUME_RATIO_MIN:
            triggers.append(f"量比={float(volume_ratio):.2f}")
        if triggers:
            snapshot["triggers"] = triggers
            selected.append(snapshot)

    available_count = len(tickers) - unavailable
    noise_removed_pct = (1.0 - len(selected) / available_count) * 100.0 if available_count > 0 else 0.0
    logger.info(
        "前置漏斗结果：有效行情 %d/%d 只 → 异动入选 %d 只（过滤掉 %.1f%% 噪音；行情缺失 %d 只）",
        available_count,
        len(tickers),
        len(selected),
        noise_removed_pct,
        unavailable,
    )

    def rank_key(item: Dict[str, Any]) -> tuple[float, float]:
        alpha = abs(float(item.get("alpha_pct") or 0.0))
        volume_ratio = float(item.get("volume_ratio") or 0.0)
        return alpha, volume_ratio

    selected.sort(key=rank_key, reverse=True)
    if args.max_analyze and args.max_analyze > 0:
        selected = selected[: args.max_analyze]

    if not selected:
        logger.info("无异动股票达到阈值，跳过新闻抓取与 AI 分析。")
        return 0

    logger.info("进入新闻抓取与 AI 分析的标的（按异动强度排序）：")
    for snapshot in selected:
        logger.info(
            "  %s | 收盘 %s | 日涨跌 %s | Alpha %s | 量比 %s | 触发：%s",
            snapshot.get("ticker"),
            _opt_number(snapshot.get("last_close"), "{:.2f}"),
            _opt_number(snapshot.get("daily_change_pct"), "{:+.2f}%"),
            _opt_number(snapshot.get("alpha_pct"), "{:+.2f}%"),
            _opt_number(snapshot.get("volume_ratio"), "{:.2f}"),
            ", ".join(snapshot.get("triggers") or []),
        )

    results: List[Dict[str, Any]] = []
    failures: List[str] = []
    for index, snapshot in enumerate(selected, start=1):
        ticker = snapshot["ticker"]
        logger.info("[%d/%d] 深度分析 %s", index, len(selected), ticker)
        try:
            result = process_ticker(
                ticker=ticker,
                engine=engine,
                news_fetcher=news_fetcher,
                analyst=analyst,
                pusher=pusher,
                output_dir=output_dir,
                do_push=False,
            )
            results.append(result)
        except DataUnavailableError as exc:
            failures.append(ticker)
            logger.error("[%s] 深度分析跳过（行情不足）：%s", ticker, exc)
        except Exception as exc:
            failures.append(ticker)
            logger.exception("[%s] 深度分析失败：%s", ticker, type(exc).__name__)

    logger.info("Top100 深度分析完成：成功 %d 只，失败 %d 只%s", len(results), len(failures), f"（{', '.join(failures)}）" if failures else "")

    push_result: Dict[str, Any] = {"ok": False, "skipped": True, "message": "无报告可推送"}
    cards = [result["report"] for result in results]
    if cards:
        if args.no_push:
            push_result = {"ok": False, "skipped": True, "message": "命令行 --no-push"}
        else:
            as_of = results[0]["quant"].get("as_of") or datetime.now().strftime("%Y-%m-%d")
            push_result = pusher.send_cards(cards, f"美股Top100异动投研日报｜{as_of}")
            logger.info("汇总推送结果：%s", push_result)

    print(f"Top100 扫描完成：扫描 {len(tickers)} 只 → 异动入选 {len(selected)} 只 → 报告 {len(results)} 份，失败 {len(failures)} 只")
    for result in results:
        print(f"- {result['ticker']}: {result['report_path']}")
    return 0 if results else 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_stdio()
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    if args.ticker:
        if args.mode == "top100":
            parser.error("--ticker 与 --mode top100 不能同时使用")
        mode = "single"
        try:
            ticker = _normalize_ticker(args.ticker)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        if args.mode == "single":
            parser.error("--mode single 需要同时提供 --ticker")
        mode = "top100"
        ticker = ""

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须为正整数")
    if args.max_analyze is not None and args.max_analyze <= 0:
        parser.error("--max-analyze 必须为正整数")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        engine, news_fetcher, analyst, pusher = _build_services()
        if mode == "single":
            return run_single(ticker, args, output_dir, engine, news_fetcher, analyst, pusher)
        return run_top100(args, output_dir, engine, news_fetcher, analyst, pusher)
    except KeyboardInterrupt:
        logger.warning("用户中断执行")
        return 130


if __name__ == "__main__":
    sys.exit(main())
