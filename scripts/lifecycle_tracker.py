import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import akshare as ak
import pandas as pd

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from calendar_utils import count_trading_days_between, get_latest_trading_day
from data_sources import now_bjt

logger = logging.getLogger("lifecycle_tracker")


def _is_convertible_bond(code: str) -> bool:
    return code.startswith(("110", "111", "113", "118", "123", "127", "128"))


def _to_sina_symbol(code: str) -> str:
    if code.startswith(("110", "111", "113", "118", "6", "9")):
        return f"sh{code}"
    if code.startswith(("8", "4")):
        return f"bj{code}"
    return f"sz{code}"


def _fetch_qfq_since(code: str, start_date: str) -> Optional[pd.DataFrame]:
    """拉取从 start_date（含前5日缓冲）至今的前复权日线（兼容A股与可转债）。"""
    dt = datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=5)
    start_str = dt.strftime("%Y%m%d")
    end_str = now_bjt().strftime("%Y%m%d")

    if _is_convertible_bond(code):
        try:
            df = ak.bond_zh_hs_cov_daily(symbol=_to_sina_symbol(code))
            if isinstance(df, pd.DataFrame) and not df.empty:
                df = df.rename(columns={"date": "日期", "close": "收盘"})
                df["日期"] = df["日期"].astype(str).str[:10]
                df = df[df["日期"] >= dt.strftime("%Y-%m-%d")].sort_values("日期").reset_index(drop=True)
                if not df.empty:
                    return df
        except Exception as exc:
            logger.debug("拉取可转债追踪行情失败 %s: %s", code, exc)
        return None

    try:
        df = ak.stock_zh_a_hist(
            symbol=code,
            period="daily",
            start_date=start_str,
            end_date=end_str,
            adjust="qfq",
        )
        if isinstance(df, pd.DataFrame) and not df.empty:
            df = df.sort_values("日期").reset_index(drop=True)
            df["日期"] = df["日期"].astype(str).str[:10]
            return df
    except Exception as exc:
        logger.debug("东财追踪行情失败 %s，尝试新浪兜底: %s", code, exc)

    try:
        df = ak.stock_zh_a_daily(
            symbol=_to_sina_symbol(code),
            start_date=start_str,
            end_date=end_str,
            adjust="qfq",
        )
        if isinstance(df, pd.DataFrame) and not df.empty:
            df = df.rename(columns={"date": "日期", "close": "收盘"})
            df = df.sort_values("日期").reset_index(drop=True)
            df["日期"] = df["日期"].astype(str).str[:10]
            return df
    except Exception as exc:
        logger.debug("拉取追踪行情失败 %s: %s", code, exc)
    return None


def _match_negative_notices(
    code: str,
    market_announcements: List[Dict[str, Any]],
    negative_keywords: List[str],
) -> List[str]:
    hits: List[str] = []
    for item in market_announcements:
        if item.get("code") != code:
            continue
        title = item.get("title", "")
        if any(kw in title for kw in negative_keywords):
            hits.append(title[:80])
    return hits[:3]


def _match_social_hits(name: str, theme_name: str, social_keywords: List[str]) -> List[str]:
    tokens = [t for t in (name, theme_name) if len(t) >= 2]
    return [kw for kw in social_keywords if any(t in kw for t in tokens)][:3]


def update_lifecycle_and_backtest(
    history_picks: List[Dict[str, Any]],
    sources_bundle: Dict[str, Any],
    config: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """
    更新历史潜伏池的15日追踪状态、提取新触发的卖点/止损预警，并计算 T+1/T+5/T+10 回测统计。
    """
    lc_cfg = config.get("lifecycle_tracking", {})
    track_days = int(lc_cfg.get("track_trading_days", 15))
    checkpoints = [int(x) for x in lc_cfg.get("backtest_checkpoints", [1, 5, 10])]
    triggers = lc_cfg.get("exit_triggers", {})
    stop_loss_pct = float(triggers.get("stop_loss_pct", -4.5))
    take_profit_pct = float(triggers.get("take_profit_pct", 12.0))
    pop_top_n = int(triggers.get("popularity_rank_top_n", 10))
    neg_keywords = triggers.get("negative_keywords", [])

    popularity_map = sources_bundle.get("popularity_map", {})
    social_keywords = sources_bundle.get("social_keywords", [])
    announcements = sources_bundle.get("sources", {}).get("announcements", [])

    latest_trade_date = get_latest_trading_day()
    active_tracking: List[Dict[str, Any]] = []
    newly_triggered_alerts: List[Dict[str, Any]] = []

    cp_returns: Dict[int, List[float]] = {cp: [] for cp in checkpoints}

    for pick in history_picks:
        code = pick.get("code", "")
        name = pick.get("name", "")
        locked_at = pick.get("locked_at", "")
        lock_date = pick.get("lock_date") or locked_at[:10]
        if not code or not lock_date:
            continue
        pick["lock_date"] = lock_date

        days_elapsed = count_trading_days_between(lock_date, latest_trade_date)
        pick["trading_days_elapsed"] = days_elapsed

        existing_bt = pick.get("backtest_returns", {})
        all_cp_done = all(f"T+{cp}" in existing_bt for cp in checkpoints)

        if days_elapsed <= track_days or not all_cp_done:
            df = _fetch_qfq_since(code, lock_date)
            if df is not None and not df.empty:
                post_df = df[df["日期"] >= lock_date].reset_index(drop=True)
                if post_df.empty:
                    post_df = df.tail(1).reset_index(drop=True)

                qfq_entry = float(pd.to_numeric(post_df["收盘"].iloc[0], errors="coerce"))
                qfq_latest = float(pd.to_numeric(post_df["收盘"].iloc[-1], errors="coerce"))
                if qfq_entry > 0 and qfq_latest > 0:
                    cum_ret = round((qfq_latest / qfq_entry - 1.0) * 100.0, 2)
                    pick["qfq_entry_price"] = round(qfq_entry, 2)
                    pick["latest_price"] = round(qfq_latest, 2)
                    pick["cum_return_pct"] = cum_ret

                    bt_map = pick.setdefault("backtest_returns", {})
                    for cp in checkpoints:
                        if len(post_df) > cp:
                            cp_close = float(pd.to_numeric(post_df["收盘"].iloc[cp], errors="coerce"))
                            if cp_close > 0:
                                bt_map[f"T+{cp}"] = round((cp_close / qfq_entry - 1.0) * 100.0, 2)

        for cp in checkpoints:
            val = pick.get("backtest_returns", {}).get(f"T+{cp}")
            if isinstance(val, (int, float)):
                cp_returns[cp].append(float(val))

        if days_elapsed <= track_days:
            prev_alert_types = {a.get("type") for a in pick.get("alerts", [])}
            current_alerts: List[Dict[str, str]] = list(pick.get("alerts", []))
            cum_ret = pick.get("cum_return_pct")

            def _append_alert(a_type: str, level: str, message: str) -> None:
                if a_type in prev_alert_types:
                    return
                entry = {
                    "type": a_type,
                    "level": level,
                    "message": message,
                    "triggered_at": now_bjt().strftime("%Y-%m-%d %H:%M"),
                }
                current_alerts.append(entry)
                prev_alert_types.add(a_type)
                newly_triggered_alerts.append(
                    {
                        "code": code,
                        "name": name,
                        "cum_return_pct": cum_ret,
                        "latest_price": pick.get("latest_price"),
                        "alert": entry,
                    }
                )

            if isinstance(cum_ret, (int, float)):
                if cum_ret <= stop_loss_pct:
                    _append_alert(
                        "stop_loss",
                        "danger",
                        f"累计回撤 {cum_ret}%，已触及 {stop_loss_pct}% 硬止损参考线",
                    )
                elif cum_ret >= take_profit_pct:
                    _append_alert(
                        "take_profit",
                        "profit",
                        f"累计涨幅 +{cum_ret}%，已达 +{take_profit_pct}% 波段兑现提示位",
                    )

            pop_info = popularity_map.get(code, {})
            em_rank = pop_info.get("em_rank")
            xq_rank = pop_info.get("xq_rank")
            if (em_rank and em_rank <= pop_top_n) or (xq_rank and xq_rank <= pop_top_n):
                _append_alert(
                    "popularity_hot",
                    "warning",
                    f"进入人气榜前{pop_top_n}（东财:{em_rank or '-'} / 雪球:{xq_rank or '-'}），警惕情绪高潮兑现",
                )

            s_hits = _match_social_hits(name, pick.get("theme_name", ""), social_keywords)
            if s_hits:
                _append_alert(
                    "social_hot",
                    "warning",
                    f"关联词登上社交热搜（{'/'.join(s_hits[:2])}），建议启用回落卖出条件单",
                )

            neg_hits = _match_negative_notices(code, announcements, neg_keywords)
            if neg_hits:
                _append_alert(
                    "negative_notice",
                    "danger",
                    f"突发负面公告关键词：{neg_hits[0]}",
                )

            pick["alerts"] = current_alerts
            if any(a["type"] in ("stop_loss", "negative_notice") for a in current_alerts):
                pick["tracking_status"] = "触发止损/风险预警"
            elif any(a["type"] in ("take_profit", "popularity_hot", "social_hot") for a in current_alerts):
                pick["tracking_status"] = "情绪高潮/止盈提醒"
            else:
                pick["tracking_status"] = "正常跟踪中"

            active_tracking.append(pick)
        else:
            pick["tracking_status"] = "已结束观察"

    summary_metrics: Dict[str, Any] = {}
    for cp in checkpoints:
        vals = cp_returns[cp]
        n = len(vals)
        if n > 0:
            win_rate = round(sum(1 for v in vals if v > 0) / n * 100.0, 1)
            avg_ret = round(sum(vals) / n, 2)
        else:
            win_rate = None
            avg_ret = None
        summary_metrics[f"T+{cp}"] = {
            "samples": n,
            "win_rate_pct": win_rate,
            "avg_return_pct": avg_ret,
        }

    backtest_summary = {
        "updated_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
        "total_history_picks": len(history_picks),
        "checkpoints": summary_metrics,
    }

    active_tracking.sort(
        key=lambda x: (len(x.get("alerts", [])) > 0, x.get("locked_at", "")),
        reverse=True,
    )
    return history_picks, active_tracking, backtest_summary, newly_triggered_alerts
