import logging
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import akshare as ak
import pandas as pd

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_sources import now_bjt

logger = logging.getLogger("market_regime")

INDEX_NAME_MAP = {
    "000300": ("沪深300", "sh000300"),
    "000852": ("中证1000", "sh000852"),
    "000001": ("上证指数", "sh000001"),
    "399001": ("深证成指", "sz399001"),
}


def _fetch_index_hist(symbol: str, lookback_days: int = 60) -> Optional[pd.DataFrame]:
    end_dt = now_bjt()
    start_dt = end_dt - timedelta(days=lookback_days)
    try:
        df = ak.index_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_dt.strftime("%Y%m%d"),
            end_date=end_dt.strftime("%Y%m%d"),
        )
        if isinstance(df, pd.DataFrame) and not df.empty:
            return df.sort_values("日期").reset_index(drop=True)
    except Exception as exc:
        logger.debug("index_zh_a_hist(%s) 失败: %s", symbol, exc)

    em_symbol = INDEX_NAME_MAP.get(symbol, (symbol, f"sh{symbol}"))[1]
    try:
        df = ak.stock_zh_index_daily_em(symbol=em_symbol)
        if isinstance(df, pd.DataFrame) and not df.empty:
            df = df.rename(columns={"date": "日期", "close": "收盘", "amount": "成交额"})
            return df.tail(40).sort_values("日期").reset_index(drop=True)
    except Exception as exc:
        logger.debug("stock_zh_index_daily_em(%s) 失败: %s", symbol, exc)

    try:
        df = ak.stock_zh_index_daily(symbol=em_symbol)
        if isinstance(df, pd.DataFrame) and not df.empty:
            df = df.rename(columns={"date": "日期", "close": "收盘", "volume": "成交量"})
            df["日期"] = df["日期"].astype(str).str[:10]
            return df.tail(40).sort_values("日期").reset_index(drop=True)
    except Exception as exc:
        logger.warning("指数 %s 新浪兜底拉取失败: %s", symbol, exc)
    return None


def _get_total_market_turnover_billion() -> Optional[float]:
    """用上证指数 + 深证成指最近交易日成交额估算两市总成交额（单位：十亿元，800 = 8000亿元）。"""
    total_cny = 0.0
    hits = 0
    for idx_code in ("000001", "399001"):
        df = _fetch_index_hist(idx_code, lookback_days=20)
        if df is not None and "成交额" in df.columns:
            val = pd.to_numeric(df["成交额"].iloc[-1], errors="coerce")
            if pd.notna(val) and val > 0:
                total_cny += float(val)
                hits += 1
    if hits == 2:
        return round(total_cny / 1e9, 2)
    return None


def evaluate_market_regime(config: Dict[str, Any]) -> Dict[str, Any]:
    mr_cfg = config.get("market_regime_switch", {})
    normal_score = int(mr_cfg.get("normal_publish_score", 75))
    weak_score = int(mr_cfg.get("weak_market_publish_score", 85))
    mid_score = (normal_score + weak_score) // 2

    if not mr_cfg.get("enabled", True):
        return {
            "light": "green",
            "label": "开关未启用（默认正常门槛）",
            "effective_publish_score": normal_score,
            "benchmarks": [],
            "market_turnover_billion_cny": None,
            "market_turnover_yi_cny": None,
            "advice": "按默认阈值运行。",
        }

    benchmarks = mr_cfg.get("benchmarks", ["000300", "000852"])
    ma_window = int(mr_cfg.get("ma_window", 20))
    min_turnover_bn = float(mr_cfg.get("min_market_turnover_billion_cny", 800))

    bench_details: List[Dict[str, Any]] = []
    above_count = 0
    valid_count = 0

    for code in benchmarks:
        name = INDEX_NAME_MAP.get(code, (code, ""))[0]
        df = _fetch_index_hist(code, lookback_days=max(60, ma_window * 3))
        if df is None or len(df) < ma_window:
            bench_details.append({"code": code, "name": name, "status": "unavailable"})
            continue

        closes = pd.to_numeric(df["收盘"], errors="coerce").dropna()
        if len(closes) < ma_window:
            continue

        latest_close = float(closes.iloc[-1])
        ma_val = float(closes.tail(ma_window).mean())
        above_ma = latest_close >= ma_val
        diff_pct = round((latest_close / ma_val - 1.0) * 100.0, 2)
        valid_count += 1
        if above_ma:
            above_count += 1

        bench_details.append(
            {
                "code": code,
                "name": name,
                "date": str(df["日期"].iloc[-1]),
                "close": round(latest_close, 2),
                "ma20": round(ma_val, 2),
                "diff_pct": diff_pct,
                "above_ma20": above_ma,
            }
        )

    turnover_bn = _get_total_market_turnover_billion()
    turnover_yi = round(turnover_bn * 10.0, 1) if turnover_bn is not None else None
    turnover_ok = True if turnover_bn is None else (turnover_bn >= min_turnover_bn)

    if valid_count == 0:
        light = "yellow"
        label = "行情暂缺 · 审慎门槛"
        effective_score = mid_score
        advice = "指数数据暂不可用，自动上调发布门槛。"
    elif above_count == valid_count and turnover_ok:
        light = "green"
        label = "大盘正常 · 积极潜伏"
        effective_score = normal_score
        advice = "双指数站上20日线且成交活跃，按标准门槛筛选低位机会。"
    elif above_count == 0 or not turnover_ok:
        light = "red"
        label = "大盘弱势 · 严控仓位"
        effective_score = weak_score
        advice = "双指数跌破20日线或两市极度缩量，门槛已自动升至高标准，宁缺毋滥。"
    else:
        light = "yellow"
        label = "大盘分化 · 精选标的"
        effective_score = mid_score
        advice = "大小盘指数分化，门槛已适度上调，严守5%以内止损。"

    return {
        "light": light,
        "label": label,
        "effective_publish_score": effective_score,
        "benchmarks": bench_details,
        "market_turnover_billion_cny": turnover_bn,
        "market_turnover_yi_cny": turnover_yi,
        "min_turnover_yi_cny": round(min_turnover_bn * 10.0, 1),
        "advice": advice,
    }
