import logging
import sys
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import akshare as ak
import pandas as pd

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_sources import now_bjt

logger = logging.getLogger("calendar_utils")


@lru_cache(maxsize=1)
def get_trade_dates() -> List[str]:
    """拉取 A 股历史与当年交易日历，返回升序 YYYY-MM-DD 列表；失败时按工作日兜底。"""
    try:
        df = ak.tool_trade_date_hist_sina()
        if isinstance(df, pd.DataFrame) and not df.empty:
            col = "trade_date" if "trade_date" in df.columns else df.columns[0]
            dates = sorted(
                pd.to_datetime(df[col]).dt.strftime("%Y-%m-%d").dropna().unique().tolist()
            )
            if dates:
                return dates
    except Exception as exc:
        logger.warning("拉取新浪 A 股交易日历失败，降级为周一至周五判断: %s", exc)

    today = now_bjt().date()
    start = today - timedelta(days=365)
    end = today + timedelta(days=365)
    fallback: List[str] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            fallback.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return fallback


def is_trading_day(date_str: Optional[str] = None) -> bool:
    target = date_str or now_bjt().strftime("%Y-%m-%d")
    trade_dates = get_trade_dates()
    if target <= trade_dates[-1]:
        return target in set(trade_dates)
    dt = datetime.strptime(target, "%Y-%m-%d")
    return dt.weekday() < 5


def get_latest_trading_day(ref_date: Optional[str] = None) -> str:
    """返回不晚于 ref_date 的最近一个交易日。"""
    target = ref_date or now_bjt().strftime("%Y-%m-%d")
    trade_dates = get_trade_dates()
    eligible = [d for d in trade_dates if d <= target]
    return eligible[-1] if eligible else target


def count_trading_days_between(start_date: str, end_date: str) -> int:
    """计算 start_date 之后到 end_date（含）经历的真实交易日天数（T+N 的 N）。"""
    if end_date <= start_date:
        return 0
    trade_dates = get_trade_dates()
    return sum(1 for d in trade_dates if start_date < d <= end_date)
