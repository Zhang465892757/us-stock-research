"""项目静态配置：股票池、行业映射、产业链图谱、过滤阈值与降噪规则。

所有阈值均可按投研偏好调整；本文件不读取任何密钥。
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 1. 美股 Top100 股票池（按市值/流动性筛选的静态示例池，可自行替换）
# ---------------------------------------------------------------------------
TOP100_TICKERS = (
    "NVDA", "MSFT", "AAPL", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "BRK-B", "LLY",
    "JPM", "WMT", "V", "ORCL", "MA", "XOM", "NFLX", "JNJ", "COST", "PG",
    "HD", "ABBV", "BAC", "KO", "CRM", "CVX", "MRK", "AMD", "PEP", "ADBE",
    "TMO", "CSCO", "LIN", "ACN", "MCD", "INTU", "DIS", "ABT", "WFC", "IBM",
    "PM", "QCOM", "NOW", "GE", "ISRG", "TXN", "VZ", "CAT", "AMGN", "MS",
    "RTX", "PFE", "SPGI", "UBER", "UNP", "BKNG", "LOW", "HON", "T", "NEE",
    "AMAT", "COP", "DHR", "SYK", "ETN", "LMT", "VRTX", "TJX", "BLK", "C",
    "PANW", "MU", "ADI", "BSX", "GILD", "MDT", "CB", "PLD", "PLTR", "CRWD",
    "APP", "ABNB", "SHOP", "TSM", "ASML", "SAP", "TMUS", "DE", "BMY", "SCHW",
    "PGR", "ELV", "KLAC", "LRCX", "SPCX", "SBUX", "ANT", "APH", "ANET", "MELI",
)

# ---------------------------------------------------------------------------
# 2. 行业 ETF 映射
# ---------------------------------------------------------------------------
BENCHMARK_ETF = "SPY"

INDUSTRY_ETF_MAP = {
    "半导体": "SOXX",
    "软件与云": "IGV",
    "网络安全": "CIBR",
    "科技硬件与互联网": "XLK",
    "通信与媒体": "XLC",
    "可选消费": "XLY",
    "必选消费": "XLP",
    "金融": "XLF",
    "支付": "IPAY",
    "保险": "KIE",
    "生物科技": "XBI",
    "医疗器械": "IHI",
    "医疗保健": "XLV",
    "能源": "XLE",
    "航空航天与国防": "ITA",
    "交通运输": "IYT",
    "工业": "XLI",
    "材料": "XLB",
    "公用事业": "XLU",
    "房地产": "XLRE",
    "大盘基准": BENCHMARK_ETF,
}

# 这些 ETF 是研究用代理基准，不等同于官方 GICS/行业归属；映射属于启发式分类。
TICKER_SECTOR_ETF_BASIS = "heuristic_sector_proxy_not_official_classification"
TICKER_SECTOR_ETF_NOTE = "Proxy benchmark selected for relative-return comparison; not an official industry classification or pure-play exposure."

# 每只股票对应的行业基准 ETF；用于计算独立超额收益 Alpha = 个股涨跌幅 - 行业ETF涨跌幅
TICKER_SECTOR_ETF = {
    "NVDA": "SOXX", "MSFT": "XLK", "AAPL": "XLK", "AMZN": "XLY", "GOOGL": "XLC",
    "META": "XLC", "AVGO": "SOXX", "TSLA": "XLY", "BRK-B": "XLF", "LLY": "XLV",
    "JPM": "XLF", "WMT": "XLP", "V": "IPAY", "ORCL": "XLK", "MA": "IPAY",
    "XOM": "XLE", "NFLX": "XLC", "JNJ": "XLV", "COST": "XLP", "PG": "XLP",
    "HD": "XLY", "ABBV": "XLV", "BAC": "XLF", "KO": "XLP", "CRM": "IGV",
    "CVX": "XLE", "MRK": "XLV", "AMD": "SOXX", "PEP": "XLP", "ADBE": "IGV",
    "TMO": "XLV", "CSCO": "XLK", "LIN": "XLB", "ACN": "XLK", "MCD": "XLY",
    "INTU": "IGV", "DIS": "XLC", "ABT": "XLV", "WFC": "XLF", "IBM": "XLK",
    "PM": "XLP", "QCOM": "SOXX", "NOW": "IGV", "GE": "XLI", "ISRG": "IHI",
    "TXN": "SOXX", "VZ": "XLC", "CAT": "XLI", "AMGN": "XLV", "MS": "XLF",
    "RTX": "ITA", "PFE": "XLV", "SPGI": "XLF", "UBER": "XLI", "UNP": "IYT",
    "BKNG": "XLY", "LOW": "XLY", "HON": "XLI", "T": "XLC", "NEE": "XLU",
    "AMAT": "SOXX", "COP": "XLE", "DHR": "XLV", "SYK": "IHI", "ETN": "XLI",
    "LMT": "ITA", "VRTX": "XBI", "TJX": "XLY", "BLK": "XLF", "C": "XLF",
    "PANW": "CIBR", "MU": "SOXX", "ADI": "SOXX", "BSX": "IHI", "GILD": "XBI",
    "MDT": "IHI", "CB": "KIE", "PLD": "XLRE", "PLTR": "IGV", "CRWD": "CIBR",
    "APP": "IGV", "ABNB": "XLY", "SHOP": "XLY", "TSM": "SOXX", "ASML": "SOXX",
    "SAP": "XLK", "TMUS": "XLC", "DE": "XLI", "BMY": "XLV", "SCHW": "XLF",
    "PGR": "KIE", "ELV": "XLV", "KLAC": "SOXX", "LRCX": "SOXX", "SPCX": "ITA",  # Aerospace/defense proxy; diversified business mix remains a classification limitation.
    "SBUX": "XLY", "MDLZ": "XLP", "APH": "XLK", "ANET": "XLK", "MELI": "XLY",
    "ANT": "IGV",
}

# ---------------------------------------------------------------------------
# 3. 产业链上下游关联图谱
# 当前图谱缺少逐条可追溯的一手证据；所有关系统一标记为行业推断，不能解读为已核实的直接客户/供应商关系。
SUPPLY_CHAIN_RELATIONSHIP_STATUS = "unverified_industry_inference"

# 仅录入公司一手披露可直接支持的具体边；未列出的边继续按行业推断处理。
# 证据截至日期是本项目最近一次人工核验日期，不代表关系永久有效。
SUPPLY_CHAIN_EDGE_EVIDENCE = {
    ("NVDA", "TSM"): {
        "relationship_type": "wafer_foundry_partner",
        "evidence_status": "verified_company_disclosure",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm",
        "source_title": "NVIDIA FY2026 Form 10-K",
        "source_date": "2026-02-25",
        "last_verified": "2026-12-25",
    },
    ("NVDA", "MU"): {
        "relationship_type": "memory_supplier",
        "evidence_status": "verified_company_disclosure",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm",
        "source_title": "NVIDIA FY2026 Form 10-K",
        "source_date": "2026-02-25",
        "last_verified": "2026-12-25",
    },
}

#    upstream  = 上游供应商/设备材料方；downstream = 下游客户/需求方
# ---------------------------------------------------------------------------
SUPPLY_CHAIN_MAP = {
    "MU": {
        "upstream": ["TSM", "ASML", "AMAT", "LRCX", "KLAC"],
        "downstream": ["NVDA", "AMD", "AAPL", "QCOM"],
    },
    "NVDA": {
        "upstream": ["TSM", "ASML", "AMAT", "LRCX", "KLAC", "MU"],
        "downstream": ["MSFT", "META", "GOOGL", "AMZN", "TSLA", "ORCL"],
    },
    "AMD": {
        "upstream": ["TSM", "ASML", "AMAT", "MU"],
        "downstream": ["MSFT", "META", "GOOGL", "AMZN"],
    },
    "TSM": {
        "upstream": ["ASML", "AMAT", "LRCX", "KLAC", "LIN"],
        "downstream": ["NVDA", "AMD", "AAPL", "AVGO", "QCOM"],
    },
    "ASML": {
        "upstream": [],
        "downstream": ["TSM", "MU", "AMD"],
    },
    "AMAT": {
        "upstream": ["LIN"],
        "downstream": ["TSM", "MU"],
    },
    "LRCX": {
        "upstream": [],
        "downstream": ["TSM", "MU"],
    },
    "KLAC": {
        "upstream": [],
        "downstream": ["TSM", "MU"],
    },
    "AVGO": {
        "upstream": ["TSM", "ASML"],
        "downstream": ["AAPL", "GOOGL", "META", "MSFT"],
    },
    "QCOM": {
        "upstream": ["TSM", "ASML"],
        "downstream": ["AAPL", "TSLA"],
    },
    "AAPL": {
        "upstream": ["TSM", "AVGO", "QCOM"],
        "downstream": [],
    },
    "MSFT": {
        "upstream": ["NVDA", "AMD", "TSM", "AVGO"],
        "downstream": ["PLTR"],
    },
    "AMZN": {
        "upstream": ["NVDA", "AMD", "TSM", "AVGO"],
        "downstream": ["PLTR"],
    },
    "GOOGL": {
        "upstream": ["NVDA", "AVGO", "TSM"],
        "downstream": [],
    },
    "META": {
        "upstream": ["NVDA", "AVGO", "TSM"],
        "downstream": [],
    },
    "TSLA": {
        "upstream": ["TSM", "NVDA", "AMD", "QCOM"],
        "downstream": [],
    },
    "ORCL": {
        "upstream": ["NVDA", "AMD", "TSM"],
        "downstream": ["PLTR"],
    },
    "PLTR": {
        "upstream": ["MSFT", "AMZN"],
        "downstream": ["LMT", "RTX"],
    },
    "CRWD": {
        "upstream": ["MSFT", "AMZN"],
        "downstream": [],
    },
    "PANW": {
        "upstream": ["MSFT", "AMZN"],
        "downstream": [],
    },
    "V": {
        "upstream": [],
        "downstream": ["JPM", "BAC", "WFC", "C"],
    },
    "MA": {
        "upstream": [],
        "downstream": ["JPM", "BAC", "WFC", "C"],
    },
    "JPM": {
        "upstream": ["V", "MA", "MSFT"],
        "downstream": [],
    },
    "LIN": {
        "upstream": [],
        "downstream": ["XOM", "CVX", "MU", "TSM"],
    },
    "XOM": {
        "upstream": ["LIN"],
        "downstream": [],
    },
}

# ---------------------------------------------------------------------------
# 4. 量化引擎与过滤阈值
# ---------------------------------------------------------------------------
# 前置漏斗：|Alpha| >= 2.0% 或 量比 >= 1.5 才进入新闻/AI 环节
FILTER_ALPHA_MIN_PCT = 2.0
FILTER_VOLUME_RATIO_MIN = 1.5

ATR_PERIOD = 14
MIN_HISTORY_DAYS = 15
VPVR_LOOKBACK_DAYS = 60
VPVR_BINS = 30
VPVR_VALUE_AREA_RATIO = 0.70
CMF_PERIOD = 20
VOLUME_RATIO_LOOKBACK = 20
RSI_PERIOD = 14

FRACTAL_WINDOW = 15
FRACTAL_TOP_N = 15
FRACTAL_EXCLUDE_RECENT_DAYS = 30
FRACTAL_HORIZONS = (5, 10)
FRACTAL_MIN_ROWS = 260

OPTION_EXPIRATIONS_COUNT = 2
RISK_FREE_RATE = 0.04
DEFAULT_IMPLIED_VOL = 0.30

# 大师雷达权重：巴菲特 40% + 温斯坦 35% + 马克斯 25%
MASTER_WEIGHTS = {"buffett": 0.40, "weinstein": 0.35, "marks": 0.25}

# 巴菲特安全边际子项权重与打分区间
BUFFETT_WEIGHTS = {
    "fcf_yield": 0.30,
    "roe": 0.20,
    "roic": 0.20,
    "forward_pe": 0.15,
    "peg": 0.15,
}

# ---------------------------------------------------------------------------
# 5. 新闻降噪规则
# ---------------------------------------------------------------------------
NEWS_LOOKBACK_HOURS = 24
NEWS_MAX_ARTICLES = 8
NEWS_MAX_PER_EVENT = 2
NEWS_MAX_EVENTS = 5
NEWS_SUMMARY_MAX_CHARS = 220
NEWS_REQUEST_TIMEOUT = 15

# 仅保留主流权威媒体（小写子串匹配）；数字为排序优先级，1 高于 2
AUTHORITATIVE_MEDIA = {
    "reuters": 1,
    "bloomberg": 1,
    "wall street journal": 1,
    "wsj": 1,
    "financial times": 1,
    "the economist": 1,
    "cnbc": 2,
    "yahoo": 2,
    "barron": 2,
    "marketwatch": 2,
    "associated press": 2,
    "ap news": 2,
    "nikkei": 2,
}

# 软文/荐股/标题党过滤（仅检查标题，大小写不敏感）
SOFT_ARTICLE_PATTERNS = [
    r"\bwhy\b.{0,80}\b(?:stock|shares)\b.{0,40}\b(?:is|are)?\s*(?:moving|jumping|falling|surging|sliding|soaring|plunging|dropping|rising)\b",
    r"\b\d+\s+stocks?\s+to\s+buy\b",
    r"\bstocks?\s+to\s+buy\b",
    r"\bshould\s+you\s+buy\b",
    r"\bbetter\s+buy\b",
    r"\bbuy\s+the\s+dip\b",
    r"\bis\s+it\s+time\s+to\s+buy\b",
    r"\btop\s+(?:\d+\s+)?(?:ai\s+)?stocks?\b",
    r"\b\d+\s+best\s+stocks?\b",
    r"\bstocks?\s+to\s+(?:watch|own|hold)\b",
    r"\bmy\s+top\s+picks?\b",
]

# ---------------------------------------------------------------------------
# 6. 运行参数
# ---------------------------------------------------------------------------
TOP100_MAX_ANALYZE = 5

RATE_LIMIT_SECONDS = 1.2
YFINANCE_CHUNK_SIZE = 20
YFINANCE_TIMEOUT_SECONDS = 20
REPORT_MAX_CHARS = 500
PUSHPLUS_SEND_URL = "https://www.pushplus.plus/send"
PUSHPLUS_MAX_CONTENT_CHARS = 15000
FINNHUB_COMPANY_NEWS_URL = "https://finnhub.io/api/v1/company-news"
DEEPSEEK_DEFAULT_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_DEFAULT_MODEL = "deepseek-chat"
DEEPSEEK_REQUEST_TIMEOUT = 90
DEEPSEEK_MAX_TOKENS = 1400
GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"
GEMINI_REQUEST_TIMEOUT = 150
GEMINI_MAX_TOKENS = 4096
