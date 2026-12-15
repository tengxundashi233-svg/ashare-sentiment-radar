import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from calendar_utils import is_trading_day
from data_sources import (
    collect_all_sources,
    fetch_finance_wires,
    fetch_official_newspapers,
    now_bjt,
)
from funnel_engine import (
    LLMClient,
    _compute_stock_quant_metrics,
    _fetch_security_name,
    detect_board,
    extract_macro_themes,
    full_market_quant_screen,
    score_candidates_with_llm,
)
from data_sources import normalize_stock_code
from lifecycle_tracker import update_lifecycle_and_backtest
from market_regime import evaluate_market_regime
from notify import send_webhook_notification

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("main")

DATA_DIR = ROOT_DIR / "data"


def load_json(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("读取 %s 失败，使用默认值: %s", path, exc)
    return default


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def ensure_curated_file() -> None:
    curated_path = DATA_DIR / "curated.json"
    if not curated_path.exists():
        save_json(
            curated_path,
            {
                "updated_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
                "note": "此处存放你人工复核后推给朋友看的精选标的；推荐使用 python scripts/curate.py 管理。",
                "items": [],
            },
        )


def sync_curated_with_latest(
    history_picks: List[Dict[str, Any]],
    all_evaluated: List[Dict[str, Any]],
) -> None:
    """将最新追踪价格、涨跌幅和预警同步回 data/curated.json，避免精选页行情停滞。"""
    curated_path = DATA_DIR / "curated.json"
    curated = load_json(curated_path, {"updated_at": "", "note": "", "items": []})
    items: List[Dict[str, Any]] = curated.get("items", [])
    if not items:
        return

    latest_map: Dict[str, Dict[str, Any]] = {}
    for src in all_evaluated:
        latest_map[src["code"]] = src
    for src in history_picks:
        latest_map[src["code"]] = src

    updated = False
    for entry in items:
        ref = latest_map.get(entry.get("code", ""))
        if not ref:
            continue
        for field in (
            "latest_price",
            "qfq_entry_price",
            "cum_return_pct",
            "trading_days_elapsed",
            "tracking_status",
            "alerts",
        ):
            if field in ref:
                entry[field] = ref[field]
                updated = True

    if updated:
        curated["updated_at"] = now_bjt().strftime("%Y-%m-%d %H:%M:%S")
        save_json(curated_path, curated)


def run_holiday_evening_brief(config: Dict[str, Any]) -> None:
    logger.info("进入非交易日晚间假期重磅舆情摘要模式...")
    news_items: List[str] = []
    degraded: List[Dict[str, str]] = []

    for label, fn in (
        ("官媒报纸", fetch_official_newspapers),
        ("财经快讯", fetch_finance_wires),
    ):
        try:
            res = fn(15)
            news_items.extend([f"[{x['source']}] {x['title']}" for x in res[:20]])
        except Exception as exc:
            degraded.append({"id": label, "name": label, "error": str(exc)[:120]})

    brief_summary = "今日为A股休市日，暂无重磅催化摘要。"
    if news_items and os.getenv("LLM_API_KEY"):
        try:
            llm = LLMClient()
            out = llm.call_json(
                '你是A股休市日舆情简报助手。请提炼3条对下个交易日最具影响的政策或产业要闻，返回JSON: {"summary": "...", "watch_themes": ["方向1"]}',
                "\n".join(news_items[:35]),
            )
            brief_summary = out.get("summary", brief_summary)
        except Exception as exc:
            logger.warning("假期简报 AI 总结失败: %s", exc)

    status_path = DATA_DIR / "market_status.json"
    prev_status = load_json(status_path, {})
    prev_status.update(
        {
            "updated_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
            "is_trading_day": False,
            "holiday_brief": brief_summary,
            "degraded_sources": degraded,
        }
    )
    save_json(status_path, prev_status)
    logger.info("假期简报已写入 %s", status_path)


def merge_new_picks_into_history(
    history_picks: List[Dict[str, Any]],
    ambush_picks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    active_codes = {
        p["code"]
        for p in history_picks
        if p.get("tracking_status") not in ("已结束观察",)
    }
    newly_added: List[Dict[str, Any]] = []
    for pick in ambush_picks:
        code = pick["code"]
        if code in active_codes:
            continue
        record = dict(pick)
        record["lock_date"] = now_bjt().strftime("%Y-%m-%d")
        record["qfq_entry_price"] = pick["quant"]["latest_close"]
        record["latest_price"] = pick["quant"]["latest_close"]
        record["cum_return_pct"] = 0.0
        record["trading_days_elapsed"] = 0
        record["tracking_status"] = "正常跟踪中"
        record["alerts"] = []
        record["backtest_returns"] = {}
        history_picks.insert(0, record)
        active_codes.add(code)
        newly_added.append(record)
    return newly_added


def apply_env_overrides(config: Dict[str, Any]) -> None:
    """支持通过 GitHub Actions workflow_dispatch 表单临时覆盖策略参数。"""
    ov_cap = os.getenv("OVERRIDE_MAX_CANDIDATES", "").strip()
    if ov_cap.isdigit() and int(ov_cap) > 0:
        cap = min(300, int(ov_cap))
        config.setdefault("funnel_settings", {})["stage2_total_candidates_cap"] = cap
        config["funnel_settings"]["stage2_max_candidates_per_theme"] = max(4, cap // 5)

    ov_ret5 = os.getenv("OVERRIDE_MAX_RETURN_5D", "").strip()
    if ov_ret5:
        try:
            config.setdefault("hard_filters", {})["max_return_5d_pct"] = float(ov_ret5)
        except ValueError:
            pass

    ov_pinned = os.getenv("OVERRIDE_PINNED_WATCHLIST", "").strip()
    if ov_pinned:
        extra = [x.strip() for x in ov_pinned.replace("，", ",").split(",") if x.strip()]
        existing = list(config.get("profile", {}).get("pinned_watchlist", []) or [])
        merged = list(dict.fromkeys(existing + extra))
        config.setdefault("profile", {})["pinned_watchlist"] = merged


def evaluate_holdings_sell_signals(
    config: Dict[str, Any],
    sources_bundle: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """根据用户持仓代码与成本价，结合最新行情、负面公告、人气榜与热搜，输出明确卖点/持有状态。"""
    holdings_cfg = config.get("profile", {}).get("holdings", []) or []
    lc_cfg = config.get("lifecycle_tracking", {})
    triggers = lc_cfg.get("exit_triggers", {})
    stop_loss_pct = float(triggers.get("stop_loss_pct", -4.5))
    take_profit_pct = float(triggers.get("take_profit_pct", 12.0))
    pop_top_n = int(triggers.get("popularity_rank_top_n", 10))
    neg_keywords = triggers.get("negative_keywords", [])

    popularity_map = sources_bundle.get("popularity_map", {})
    social_keywords = sources_bundle.get("social_keywords", [])
    announcements = sources_bundle.get("sources", {}).get("announcements", [])

    evaluated: List[Dict[str, Any]] = []
    holding_alerts_for_push: List[Dict[str, Any]] = []

    for h in holdings_cfg:
        code = normalize_stock_code(h.get("code"))
        cost = float(h.get("cost_price") or 0)
        shares = int(h.get("shares") or 0)
        if not code or cost <= 0:
            continue

        name = str(h.get("name") or "").strip() or _fetch_security_name(code)
        metrics = _compute_stock_quant_metrics(code)
        latest_price = float(metrics["latest_close"]) if metrics else cost
        pnl_pct = round((latest_price / cost - 1.0) * 100.0, 2)
        pnl_amount = round((latest_price - cost) * shares, 2) if shares > 0 else None

        hard_stop_price = round(cost * (1.0 + stop_loss_pct / 100.0), 2)
        take_profit_price = round(cost * (1.0 + take_profit_pct / 100.0), 2)
        trailing_stop_price = round(latest_price * 0.97, 2) if pnl_pct >= 6.0 else None

        alerts: List[Dict[str, str]] = []
        if pnl_pct <= stop_loss_pct:
            alerts.append({
                "type": "stop_loss",
                "level": "danger",
                "message": f"跌破成本 {pnl_pct:.2f}%，已触及 {stop_loss_pct}% 硬止损线（{hard_stop_price}），建议无条件止损离场",
            })
        elif pnl_pct >= take_profit_pct:
            alerts.append({
                "type": "take_profit",
                "level": "warning",
                "message": f"盈利 +{pnl_pct:.2f}%，已达 +{take_profit_pct}% 止盈目标（{take_profit_price}），建议分批兑现或挂回落卖出",
            })
        elif pnl_pct >= 6.0:
            alerts.append({
                "type": "trailing_protect",
                "level": "info",
                "message": f"浮盈 +{pnl_pct:.2f}%，建议把止损上移至保本/移动止盈位 {trailing_stop_price}（回落3%自动卖）",
            })

        pop_info = popularity_map.get(code, {})
        em_rank = pop_info.get("em_rank")
        xq_rank = pop_info.get("xq_rank")
        if (em_rank and em_rank <= pop_top_n) or (xq_rank and xq_rank <= pop_top_n):
            alerts.append({
                "type": "popularity_hot",
                "level": "warning",
                "message": f"冲入人气榜前{pop_top_n}（东财:{em_rank or '-'} / 雪球:{xq_rank or '-'}），警惕情绪高潮兑现",
            })

        s_hits = [kw for kw in social_keywords if len(name) >= 2 and name in kw][:2]
        if s_hits:
            alerts.append({
                "type": "social_hot",
                "level": "warning",
                "message": f"登上社交热搜（{'/'.join(s_hits)}），建议启用回落卖出条件单",
            })

        for item in announcements:
            if item.get("code") == code and any(kw in item.get("title", "") for kw in neg_keywords):
                alerts.append({
                    "type": "negative_notice",
                    "level": "danger",
                    "message": f"突发负面公告：{item.get('title', '')[:70]}",
                })
                break

        if any(a["level"] == "danger" for a in alerts):
            action_signal = "建议立即止损/撤退"
            action_level = "danger"
        elif any(a["level"] == "warning" for a in alerts):
            action_signal = "建议止盈/减仓兑现"
            action_level = "warning"
        elif pnl_pct >= 6.0:
            action_signal = "盈利持有 · 上移止盈"
            action_level = "profit"
        else:
            action_signal = "正常持有 · 挂好止损"
            action_level = "hold"

        for a in alerts:
            if a["level"] in ("danger", "warning"):
                holding_alerts_for_push.append({
                    "code": code,
                    "name": f"[持仓]{name}",
                    "cum_return_pct": pnl_pct,
                    "latest_price": latest_price,
                    "alert": a,
                })

        evaluated.append({
            "code": code,
            "name": name,
            "board": detect_board(code),
            "cost_price": round(cost, 2),
            "shares": shares,
            "latest_price": round(latest_price, 2),
            "pnl_pct": pnl_pct,
            "pnl_amount": pnl_amount,
            "hard_stop_price": hard_stop_price,
            "take_profit_price": take_profit_price,
            "trailing_stop_price": trailing_stop_price,
            "action_signal": action_signal,
            "action_level": action_level,
            "alerts": alerts,
            "quant": metrics or {},
            "note": str(h.get("note", "")),
        })

    payload = {
        "updated_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(evaluated),
        "alert_count": sum(1 for x in evaluated if x["action_level"] in ("danger", "warning")),
        "items": evaluated,
    }
    return payload, holding_alerts_for_push


def main() -> None:
    config = load_json(ROOT_DIR / "config.json", {})
    if not config:
        raise FileNotFoundError("未找到项目根目录的 config.json")
    apply_env_overrides(config)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ensure_curated_file()

    cal_cfg = config.get("trading_calendar", {})
    force_run = os.getenv("FORCE_RUN", "0") == "1"
    today_str = now_bjt().strftime("%Y-%m-%d")
    if cal_cfg.get("check_cn_holidays", True) and not force_run and not is_trading_day(today_str):
        bjt_hour = now_bjt().hour
        brief_hour = int(cal_cfg.get("evening_brief_bjt_hour", 20))
        if cal_cfg.get("non_trading_day_evening_brief_only", True) and bjt_hour >= brief_hour:
            run_holiday_evening_brief(config)
        else:
            logger.info("%s 为A股非交易日（当前 %d 点），跳过行情拉取与回测。", today_str, bjt_hour)
        return

    logger.info("Step 1: 评估大盘天气灯与发布门槛...")
    market_regime = evaluate_market_regime(config)
    effective_score = int(market_regime["effective_publish_score"])
    logger.info("大盘状态: %s | 生效门槛: %d", market_regime["label"], effective_score)

    logger.info("Step 2: 执行 6 大信源单源容错抓取...")
    sources_bundle = collect_all_sources(config)

    logger.info("Step 3: 更新历史标的 15 日追踪与回测...")
    prev_signals = load_json(DATA_DIR / "signals.json", {})
    history_picks: List[Dict[str, Any]] = prev_signals.get("history_picks", [])
    history_picks, active_tracking, backtest_summary, new_alerts = (
        update_lifecycle_and_backtest(history_picks, sources_bundle, config)
    )

    logger.info("Step 4: 执行全市场量化初筛 Top 200 + 媒体/博客共振打分...")
    llm = LLMClient()
    themes = extract_macro_themes(llm, sources_bundle, config)
    candidates, funnel_stats = full_market_quant_screen(themes, sources_bundle, config)
    if candidates:
        funnel_out = score_candidates_with_llm(
            llm=llm,
            candidates=candidates,
            sources_bundle=sources_bundle,
            config=config,
            effective_publish_score=effective_score,
            themes=themes,
        )
    else:
        funnel_out = {
            "generated_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
            "effective_publish_score": effective_score,
            "ambush_picks": [],
            "hot_alerts": [],
            "all_evaluated": [],
        }

    newly_added_picks = merge_new_picks_into_history(
        history_picks, funnel_out["ambush_picks"]
    )
    if newly_added_picks:
        existing_active_codes = {x["code"] for x in active_tracking}
        for item in newly_added_picks:
            if item["code"] not in existing_active_codes:
                active_tracking.insert(0, item)

    sync_curated_with_latest(history_picks, funnel_out["all_evaluated"])

    # 若东财指数成交额暂缺，使用全市场 5500+ 只实时快照求和补齐两市总成交额
    if market_regime.get("market_turnover_yi_cny") is None and funnel_stats.get("total_market_turnover_yi"):
        yi_val = float(funnel_stats["total_market_turnover_yi"])
        market_regime["market_turnover_yi_cny"] = yi_val
        market_regime["market_turnover_billion_cny"] = round(yi_val / 10.0, 2)

    market_status_payload = {
        **market_regime,
        "updated_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
        "is_trading_day": True,
        "holiday_brief": "",
        "degraded_sources": sources_bundle.get("degraded_sources", []),
        "source_counts": {k: len(v) for k, v in sources_bundle.get("sources", {}).items()},
        "watchlist_share_url": config.get("profile", {}).get("watchlist_share_url", ""),
        "market_funnel_stats": funnel_stats,
        "strategy_config": {
            "stage2_total_candidates_cap": config.get("funnel_settings", {}).get("stage2_total_candidates_cap", 200),
            "stage2_max_candidates_per_theme": config.get("funnel_settings", {}).get("stage2_max_candidates_per_theme", 40),
            "max_return_5d_pct": config.get("hard_filters", {}).get("max_return_5d_pct", 10.0),
            "max_return_20d_pct": config.get("hard_filters", {}).get("max_return_20d_pct", 25.0),
            "min_avg_turnover_20d_yi": round(float(config.get("hard_filters", {}).get("min_avg_turnover_20d_cny", 150000000)) / 1e8, 2),
            "pinned_watchlist": config.get("profile", {}).get("pinned_watchlist", []),
            "github_repo": "tengxundashi233-svg/ashare-sentiment-radar",
        },
    }
    signals_payload = {
        "updated_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
        "effective_publish_score": effective_score,
        "themes": themes,
        "ambush_picks": funnel_out["ambush_picks"],
        "hot_alerts": funnel_out["hot_alerts"],
        "all_evaluated": funnel_out["all_evaluated"],
        "history_picks": history_picks[:200],
    }
    tracking_payload = {
        "updated_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
        "track_trading_days": config.get("lifecycle_tracking", {}).get("track_trading_days", 15),
        "active_count": len(active_tracking),
        "alert_count": sum(1 for x in active_tracking if x.get("alerts")),
        "items": active_tracking,
    }

    holdings_payload, holding_push_alerts = evaluate_holdings_sell_signals(
        config=config, sources_bundle=sources_bundle
    )

    save_json(DATA_DIR / "market_status.json", market_status_payload)
    save_json(DATA_DIR / "signals.json", signals_payload)
    save_json(DATA_DIR / "tracking.json", tracking_payload)
    save_json(DATA_DIR / "backtest.json", backtest_summary)
    save_json(DATA_DIR / "holdings.json", holdings_payload)

    logger.info("Step 5: 检查并执行 Webhook 主动推送...")
    send_webhook_notification(
        config=config,
        market_status=market_status_payload,
        new_picks=newly_added_picks,
        new_alerts=holding_push_alerts + new_alerts,
    )
    logger.info(
        "全部流程完成：新入池 %d 只，活跃追踪 %d 只，本次新预警 %d 条。",
        len(newly_added_picks),
        len(active_tracking),
        len(new_alerts),
    )


if __name__ == "__main__":
    main()
