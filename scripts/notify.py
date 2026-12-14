import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import requests

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_sources import now_bjt

logger = logging.getLogger("notify")


def _build_markdown_report(
    market_status: Dict[str, Any],
    new_picks: List[Dict[str, Any]],
    new_alerts: List[Dict[str, Any]],
    dashboard_url: str,
) -> str:
    light_icon = {"green": "🟢", "yellow": "🟡", "red": "🔴"}.get(
        market_status.get("light", "yellow"), "🟡"
    )
    lines: List[str] = [
        f"## A股舆情波段雷达 · {now_bjt().strftime('%m-%d %H:%M')}",
        f"> 大盘天气：{light_icon} **{market_status.get('label', '')}**（发布门槛 {market_status.get('effective_publish_score', 75)} 分）",
    ]

    if new_picks:
        lines.append("\n### 🟢 新入池低位潜伏标的")
        for p in new_picks[:5]:
            refs = p.get("order_refs", {})
            buy_rng = refs.get("low_buy_range", ["-", "-"])
            stop = refs.get("hard_stop_loss", "-")
            score = p.get("score_breakdown", {}).get("total_score", 0)
            lines.append(
                f"- **{p['name']} (`{p['code']}`)** · **{score}分** | {p.get('one_line_verdict', '')}\n"
                f"  低吸参考 `{buy_rng[0]}~{buy_rng[1]}` / 止损参考 `{stop}`"
            )

    if new_alerts:
        lines.append("\n### 🔴 15日追踪池新预警")
        for item in new_alerts[:6]:
            a = item["alert"]
            ret = item.get("cum_return_pct")
            ret_str = f"{ret:+.2f}%" if isinstance(ret, (int, float)) else "--"
            lines.append(
                f"- **{item['name']} (`{item['code']}`)** [{ret_str}]：{a['message']}"
            )

    if dashboard_url and "你的看板域名" not in dashboard_url:
        lines.append(f"\n[查看完整三层证据与复制代码]({dashboard_url})")

    lines.append("\n*注：公开舆情与量化研究记录，不构成投资建议，请独立决策。*")
    return "\n".join(lines)


def send_webhook_notification(
    config: Dict[str, Any],
    market_status: Dict[str, Any],
    new_picks: List[Dict[str, Any]],
    new_alerts: List[Dict[str, Any]],
) -> bool:
    push_cfg = config.get("webhook_push", {})
    if not push_cfg.get("enabled", False):
        return False

    webhook_url = os.getenv("WEBHOOK_URL", "").strip()
    if not webhook_url:
        logger.info("未配置环境变量 WEBHOOK_URL，跳过主动推送。")
        return False

    force_push = os.getenv("FORCE_PUSH", "0") == "1"
    allowed_hours = [int(h) for h in push_cfg.get("push_bjt_hours", [8, 9, 21, 22])]
    cur_hour = now_bjt().hour
    if not force_push and cur_hour not in allowed_hours:
        logger.info("当前北京时间 %d 点不在推送时段 %s，跳过推送。", cur_hour, allowed_hours)
        return False

    if push_cfg.get("push_only_when_actionable", True) and not new_picks and not new_alerts:
        logger.info("本次无新入池潜伏标的且无新追踪预警，按静默策略不推送。")
        return False

    dashboard_url = os.getenv("DASHBOARD_URL", push_cfg.get("dashboard_url", ""))
    md_text = _build_markdown_report(market_status, new_picks, new_alerts, dashboard_url)

    is_feishu = "open.feishu.cn" in webhook_url
    if is_feishu:
        payload: Dict[str, Any] = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {"tag": "plain_text", "content": "A股舆情低位波段雷达"},
                    "template": "red" if new_alerts else "blue",
                },
                "elements": [{"tag": "markdown", "content": md_text}],
            },
        }
    else:
        payload = {"msgtype": "markdown", "markdown": {"content": md_text}}

    try:
        resp = requests.post(webhook_url, json=payload, timeout=10)
        resp.raise_for_status()
        body = resp.json() if resp.text else {}
        err_code = body.get("code", 0) if is_feishu else body.get("errcode", 0)
        if err_code != 0:
            logger.error("Webhook 返回业务错误: %s", body)
            return False
        logger.info("Webhook 推送成功，HTTP %d", resp.status_code)
        return True
    except Exception as exc:
        logger.error("Webhook 推送失败: %s", exc)
        return False
