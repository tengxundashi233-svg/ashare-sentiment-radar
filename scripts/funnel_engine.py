import json
import logging
import os
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import akshare as ak
import pandas as pd
import requests
from openai import OpenAI

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_sources import (
    collect_all_sources,
    fetch_candidate_evidence,
    normalize_stock_code,
    now_bjt,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("funnel_engine")


class LLMClient:
    def __init__(self) -> None:
        api_key = os.getenv("LLM_API_KEY")
        base_url = os.getenv(
            "LLM_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        self.model = os.getenv("LLM_MODEL", "gemini-2.5-flash")
        if not api_key:
            raise EnvironmentError("缺少环境变量 LLM_API_KEY，请先配置后运行。")
        default_headers: Dict[str, str] = {}
        if "opencode.ai/inference/go" in base_url:
            session_id = os.getenv("LLM_SESSION_ID", f"radar-{uuid.uuid4().hex[:12]}")
            default_headers["x-opencode-session"] = session_id
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers=default_headers or None,
        )

    @staticmethod
    def _extract_json(raw_text: str) -> Any:
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        return json.loads(cleaned)

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        retries: int = 2,
    ) -> Any:
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content = resp.choices[0].message.content or ""
                return self._extract_json(content)
            except Exception as exc:
                last_err = exc
                logger.warning("LLM JSON 解析/调用第 %d 次失败: %s", attempt, exc)
                time.sleep(1.5 * attempt)
        raise RuntimeError(f"LLM 调用失败: {last_err}")


def is_convertible_bond(code: str) -> bool:
    return code.startswith(("110", "111", "113", "118", "123", "127", "128"))


def detect_board(code: str) -> str:
    if is_convertible_bond(code):
        return "bond"
    if code.startswith(("600", "601", "603", "605", "000", "001", "002", "003")):
        return "main"
    if code.startswith("30"):
        return "chinext"
    if code.startswith("688"):
        return "star"
    if code.startswith(("8", "4", "92")):
        return "bse"
    return "other"


def is_excluded_name(name: str, exclude_st: bool = True) -> bool:
    upper = (name or "").upper()
    if exclude_st and ("ST" in upper or "退" in upper):
        return True
    if upper.startswith(("N", "C")):
        return True
    return False


def extract_macro_themes(
    llm: LLMClient,
    sources_bundle: Dict[str, Any],
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    max_themes = int(config.get("funnel_settings", {}).get("stage1_max_themes", 5))
    sources = sources_bundle.get("sources", {})

    authority_digest = [
        f"[{x['source']}] {x['title']} | {x['summary'][:100]}"
        for x in sources.get("official_newspapers", [])[:25]
    ]
    wires_digest = [
        f"[{x.get('published_at', '')}] {x['title']} - {x['summary'][:120]}"
        for x in sources.get("finance_wires", [])[:40]
    ]
    kol_digest = [
        f"[{x['source']}] {x['title']}"
        for x in sources.get("vertical_kols", [])[:20]
    ]
    notice_digest = [
        f"{x.get('name', '')}({x.get('code', '')}): {x['title']}"
        for x in sources.get("announcements", [])[:25]
    ]

    system_prompt = (
        "你是A股宏观与产业催化提炼引擎，服务于“1-2周低位波段潜伏”策略。\n"
        "任务：通读官媒报纸、财经电报、重要公告与垂直解读，提炼出今日最具持续性的"
        f" 3 到 {max_themes} 个政策或产业催化方向。\n"
        "严格约束：\n"
        "1. 禁止输出任何具体股票代码或推荐具体个股。\n"
        "2. 过滤纯娱乐、社会八卦和一次性无业绩支撑的短炒噪音。\n"
        "3. concept_keywords 必须是贴近东方财富A股概念板块或行业板块的简短中文关键词（如“低空经济”“算力”“半导体”“电力设备”“医疗器械”）。\n"
        "仅输出合法 JSON 对象，格式：\n"
        '{"themes": [{"theme_name": "方向名称", "concept_keywords": ["关键词1", "关键词2"], '
        '"authority_basis": "官媒/政策依据摘要", "catalyst_summary": "产业或电报催化逻辑"}]}'
    )

    user_prompt = (
        "【官媒与主流报纸】\n" + ("\n".join(authority_digest) or "暂缺") + "\n\n"
        "【财经快讯电报】\n" + ("\n".join(wires_digest) or "暂缺") + "\n\n"
        "【财经深度解读】\n" + ("\n".join(kol_digest) or "暂缺") + "\n\n"
        "【重点公司公告抽样】\n" + ("\n".join(notice_digest) or "暂缺")
    )

    result = llm.call_json(system_prompt, user_prompt)
    themes = result.get("themes", []) if isinstance(result, dict) else []
    logger.info("第一段漏斗提炼出 %d 个核心催化方向: %s", len(themes), [t.get("theme_name") for t in themes])
    return themes[:max_themes]


def _to_sina_symbol(code: str) -> str:
    if code.startswith(("110", "111", "113", "118", "6", "9")):
        return f"sh{code}"
    if code.startswith(("8", "4")):
        return f"bj{code}"
    return f"sz{code}"


def _fetch_security_name(code: str) -> str:
    """通过新浪实时行情头快速解析股票或可转债中文简称。"""
    try:
        sym = _to_sina_symbol(code)
        resp = requests.get(
            f"https://hq.sinajs.cn/list={sym}",
            headers={"Referer": "https://finance.sina.com.cn/"},
            timeout=5,
        )
        resp.encoding = "gbk"
        m = re.search(r'="([^",]+)', resp.text)
        if m:
            return m.group(1).strip()
    except Exception:
        pass
    return f"标的{code}"


def _fetch_board_constituents(
    keywords: List[str],
    concept_df: pd.DataFrame,
    industry_df: pd.DataFrame,
    sina_concept_df: Optional[pd.DataFrame] = None,
    sina_industry_df: Optional[pd.DataFrame] = None,
    spot_map: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[Tuple[str, str, str]]:
    matched_stocks: Dict[str, Tuple[str, str, str]] = {}

    def _match_and_pull_em(board_df: pd.DataFrame, is_concept: bool) -> None:
        if board_df is None or board_df.empty or "板块名称" not in board_df.columns:
            return
        matched_boards: List[str] = []
        for kw in keywords:
            kw_clean = kw.strip()
            if len(kw_clean) < 2:
                continue
            hits = board_df[board_df["板块名称"].astype(str).str.contains(kw_clean, regex=False)]
            for b_name in hits["板块名称"].tolist()[:2]:
                if b_name not in matched_boards:
                    matched_boards.append(b_name)

        for b_name in matched_boards[:3]:
            try:
                cons = (
                    ak.stock_board_concept_cons_em(symbol=b_name)
                    if is_concept
                    else ak.stock_board_industry_cons_em(symbol=b_name)
                )
                if not isinstance(cons, pd.DataFrame) or cons.empty:
                    continue
                code_col = next((c for c in cons.columns if "代码" in c), None)
                name_col = next((c for c in cons.columns if "名称" in c), None)
                for _, row in cons.iterrows():
                    code = normalize_stock_code(row[code_col]) if code_col else ""
                    name = str(row[name_col]).strip() if name_col else ""
                    if code and code not in matched_stocks:
                        matched_stocks[code] = (code, name, b_name)
            except Exception as exc:
                logger.debug("拉取东财板块成分股失败 [%s]: %s", b_name, exc)

    def _match_and_pull_sina(board_df: Optional[pd.DataFrame]) -> None:
        if board_df is None or board_df.empty or "板块" not in board_df.columns or "label" not in board_df.columns:
            return
        matched: List[Tuple[str, str]] = []
        seen_lbl = set()
        for kw in keywords:
            kw_clean = kw.strip()
            if len(kw_clean) < 2:
                continue
            # 支持完整匹配和2字子词模糊匹配
            sub_tokens = [kw_clean]
            if len(kw_clean) >= 4:
                sub_tokens.extend([kw_clean[:2], kw_clean[-2:]])
            for tok in sub_tokens:
                hits = board_df[board_df["板块"].astype(str).str.contains(tok, regex=False)]
                for _, hrow in hits.head(2).iterrows():
                    lbl = str(hrow["label"])
                    b_name = str(hrow["板块"])
                    if lbl not in seen_lbl:
                        seen_lbl.add(lbl)
                        matched.append((lbl, b_name))
                if len(matched) >= 3:
                    break

        for lbl, b_name in matched[:3]:
            try:
                cons = ak.stock_sector_detail(sector=lbl)
                if not isinstance(cons, pd.DataFrame) or cons.empty:
                    continue
                for _, row in cons.iterrows():
                    code = normalize_stock_code(row.get("code"))
                    name = str(row.get("name", "")).strip()
                    if not code:
                        continue
                    if spot_map is not None and code not in spot_map:
                        t_val = pd.to_numeric(row.get("amount"), errors="coerce")
                        p_val = pd.to_numeric(row.get("trade"), errors="coerce")
                        spot_map[code] = {
                            "turnover": float(t_val) if pd.notna(t_val) else 0.0,
                            "price": float(p_val) if pd.notna(p_val) else 0.0,
                        }
                    if code not in matched_stocks:
                        matched_stocks[code] = (code, name, b_name)
            except Exception as exc:
                logger.debug("拉取新浪板块成分股失败 [%s]: %s", b_name, exc)

    _match_and_pull_em(concept_df, is_concept=True)
    if len(matched_stocks) < 15:
        _match_and_pull_em(industry_df, is_concept=False)
    if len(matched_stocks) < 10:
        _match_and_pull_sina(sina_concept_df)
    if len(matched_stocks) < 10:
        _match_and_pull_sina(sina_industry_df)
    return list(matched_stocks.values())


_EM_HIST_FAIL_COUNT = 0


def _compute_stock_quant_metrics(code: str, lookback_days: int = 55) -> Optional[Dict[str, Any]]:
    global _EM_HIST_FAIL_COUNT
    end_dt = now_bjt()
    start_dt = end_dt - timedelta(days=lookback_days)
    start_str = start_dt.strftime("%Y%m%d")
    end_str = end_dt.strftime("%Y%m%d")
    df: Optional[pd.DataFrame] = None

    if is_convertible_bond(code):
        try:
            tmp = ak.bond_zh_hs_cov_daily(symbol=_to_sina_symbol(code))
            if isinstance(tmp, pd.DataFrame) and len(tmp) >= 21:
                tmp = tmp.tail(45).rename(
                    columns={
                        "date": "日期",
                        "open": "开盘",
                        "high": "最高",
                        "low": "最低",
                        "close": "收盘",
                        "volume": "成交量",
                    }
                )
                prev_close = pd.to_numeric(tmp["收盘"], errors="coerce").shift(1)
                high_s = pd.to_numeric(tmp["最高"], errors="coerce")
                low_s = pd.to_numeric(tmp["最低"], errors="coerce")
                close_s = pd.to_numeric(tmp["收盘"], errors="coerce")
                vol_s = pd.to_numeric(tmp["成交量"], errors="coerce")
                tmp["振幅"] = ((high_s - low_s) / prev_close * 100.0).fillna(0.0)
                # 可转债 volume 单位通常为张或手，估算成交额（元）
                tmp["成交额"] = (vol_s * close_s).fillna(0.0)
                df = tmp
        except Exception:
            return None
    else:
        if _EM_HIST_FAIL_COUNT < 2:
            try:
                tmp = ak.stock_zh_a_hist(
                    symbol=code,
                    period="daily",
                    start_date=start_str,
                    end_date=end_str,
                    adjust="qfq",
                )
                if isinstance(tmp, pd.DataFrame) and len(tmp) >= 21:
                    df = tmp
                    _EM_HIST_FAIL_COUNT = 0
            except Exception:
                _EM_HIST_FAIL_COUNT += 1
                df = None

        if df is None:
            try:
                tmp = ak.stock_zh_a_daily(
                    symbol=_to_sina_symbol(code),
                    start_date=start_str,
                    end_date=end_str,
                    adjust="qfq",
                )
                if isinstance(tmp, pd.DataFrame) and len(tmp) >= 21:
                    tmp = tmp.rename(
                        columns={
                            "date": "日期",
                            "open": "开盘",
                            "high": "最高",
                            "low": "最低",
                            "close": "收盘",
                            "volume": "成交量",
                            "amount": "成交额",
                        }
                    )
                    prev_close = pd.to_numeric(tmp["收盘"], errors="coerce").shift(1)
                    high_s = pd.to_numeric(tmp["最高"], errors="coerce")
                    low_s = pd.to_numeric(tmp["最低"], errors="coerce")
                    tmp["振幅"] = ((high_s - low_s) / prev_close * 100.0).fillna(0.0)
                    df = tmp
            except Exception:
                return None

    if not isinstance(df, pd.DataFrame) or len(df) < 21:
        return None

    df = df.sort_values("日期").reset_index(drop=True)
    close = pd.to_numeric(df["收盘"], errors="coerce")
    low = pd.to_numeric(df["最低"], errors="coerce")
    vol = pd.to_numeric(df["成交量"], errors="coerce")
    turnover = pd.to_numeric(df["成交额"], errors="coerce")
    amplitude = pd.to_numeric(df["振幅"], errors="coerce")

    if pd.isna(close.iloc[-1]) or close.iloc[-1] <= 0:
        return None

    latest_close = float(close.iloc[-1])
    close_5d_ago = float(close.iloc[-6])
    close_20d_ago = float(close.iloc[-21])
    return_5d_pct = (latest_close / close_5d_ago - 1.0) * 100.0 if close_5d_ago > 0 else 0.0
    return_20d_pct = (latest_close / close_20d_ago - 1.0) * 100.0 if close_20d_ago > 0 else 0.0

    avg_turnover_20d = float(turnover.tail(20).mean())
    avg_amplitude_5d = float(amplitude.tail(5).mean())
    ma20 = float(close.tail(20).mean())
    ma20_diff_pct = (latest_close / ma20 - 1.0) * 100.0 if ma20 > 0 else 0.0
    avg_vol_5d = float(vol.iloc[-6:-1].mean())
    volume_ratio = float(vol.iloc[-1] / avg_vol_5d) if avg_vol_5d > 0 else 1.0
    low_10d = float(low.tail(10).min())

    return {
        "latest_date": str(df["日期"].iloc[-1]),
        "latest_close": round(latest_close, 2),
        "return_5d_pct": round(return_5d_pct, 2),
        "return_20d_pct": round(return_20d_pct, 2),
        "avg_turnover_20d_cny": round(avg_turnover_20d, 2),
        "avg_amplitude_5d_pct": round(avg_amplitude_5d, 2),
        "ma20": round(ma20, 2),
        "ma20_diff_pct": round(ma20_diff_pct, 2),
        "volume_ratio": round(volume_ratio, 2),
        "low_10d": round(low_10d, 2),
    }


def quant_hard_filter(
    themes: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    allowed_boards = set(config.get("profile", {}).get("allowed_boards", ["main"]))
    hf = config.get("hard_filters", {})
    funnel_cfg = config.get("funnel_settings", {})

    max_per_theme = int(funnel_cfg.get("stage2_max_candidates_per_theme", 4))
    total_cap = int(funnel_cfg.get("stage2_total_candidates_cap", 15))
    min_turnover = float(hf.get("min_avg_turnover_20d_cny", 150_000_000))
    max_ret_5d = float(hf.get("max_return_5d_pct", 10.0))
    max_ret_20d = float(hf.get("max_return_20d_pct", 25.0))
    amp_cfg = hf.get("max_avg_amplitude_5d_pct", {"main": 7.0, "high_beta_boards": 8.0})

    try:
        concept_df = ak.stock_board_concept_name_em()
    except Exception as exc:
        logger.warning("拉取东财概念板块列表失败: %s", exc)
        concept_df = pd.DataFrame()

    try:
        industry_df = ak.stock_board_industry_name_em()
    except Exception as exc:
        logger.warning("拉取东财行业板块列表失败: %s", exc)
        industry_df = pd.DataFrame()

    sina_concept_df = pd.DataFrame()
    sina_industry_df = pd.DataFrame()
    if concept_df.empty or industry_df.empty:
        try:
            sina_concept_df = ak.stock_sector_spot(indicator="概念")
        except Exception as exc:
            logger.warning("拉取新浪概念板块列表失败: %s", exc)
        try:
            sina_industry_df = ak.stock_sector_spot(indicator="新浪行业")
        except Exception as exc:
            logger.warning("拉取新浪行业板块列表失败: %s", exc)

    spot_map: Dict[str, Dict[str, float]] = {}
    try:
        spot_df = ak.stock_zh_a_spot_em()
        if isinstance(spot_df, pd.DataFrame) and not spot_df.empty:
            for _, row in spot_df.iterrows():
                c = normalize_stock_code(row.get("代码"))
                if not c:
                    continue
                t_val = pd.to_numeric(row.get("成交额"), errors="coerce")
                p_val = pd.to_numeric(row.get("最新价"), errors="coerce")
                spot_map[c] = {
                    "turnover": float(t_val) if pd.notna(t_val) else 0.0,
                    "price": float(p_val) if pd.notna(p_val) else 0.0,
                }
    except Exception as exc:
        logger.warning("全市场快照预筛不可用，将使用板块明细或历史K线过滤: %s", exc)

    final_candidates: List[Dict[str, Any]] = []
    global_seen = set()

    for theme in themes:
        theme_name = theme.get("theme_name", "")
        keywords = theme.get("concept_keywords", [])
        raw_members = _fetch_board_constituents(
            keywords,
            concept_df,
            industry_df,
            sina_concept_df=sina_concept_df,
            sina_industry_df=sina_industry_df,
            spot_map=spot_map,
        )
        logger.info("方向 [%s] 映射到 %d 只原始成分股", theme_name, len(raw_members))

        pre_filtered: List[Tuple[str, str, str, float]] = []
        for code, name, board_name in raw_members:
            if code in global_seen:
                continue
            board_type = detect_board(code)
            if board_type not in allowed_boards:
                continue
            if is_excluded_name(name, exclude_st=bool(hf.get("exclude_st", True))):
                continue
            spot = spot_map.get(code)
            if spot is not None:
                if hf.get("exclude_suspended", True) and spot["price"] <= 0:
                    continue
                if spot["turnover"] < min_turnover * 0.5:
                    continue
                est_turnover = spot["turnover"]
            else:
                est_turnover = min_turnover
            pre_filtered.append((code, name, board_name, est_turnover))

        pre_filtered.sort(key=lambda x: x[3], reverse=True)
        theme_survivors: List[Dict[str, Any]] = []
        scan_limit = max(30, min(100, max_per_theme * 2))

        def _eval_one_quant(entry: Tuple[str, str, str, float]) -> Optional[Dict[str, Any]]:
            code, name, board_name, _ = entry
            metrics = _compute_stock_quant_metrics(code)
            if not metrics:
                return None

            board_type = detect_board(code)
            max_amp = float(
                amp_cfg.get("main", 7.0)
                if board_type == "main"
                else amp_cfg.get("high_beta_boards", 8.0)
            )

            if metrics["avg_turnover_20d_cny"] < min_turnover:
                return None
            if metrics["return_5d_pct"] > max_ret_5d:
                return None
            if metrics["return_20d_pct"] > max_ret_20d:
                return None
            if metrics["avg_amplitude_5d_pct"] > max_amp:
                return None

            ma_score = max(0.0, 10.0 - abs(metrics["ma20_diff_pct"] - 1.5))
            vr = metrics["volume_ratio"]
            vol_score = 10.0 if 1.2 <= vr <= 2.5 else max(0.0, 7.0 - abs(vr - 1.5) * 2.0)
            quant_rank_score = round(ma_score * 0.6 + vol_score * 0.4, 2)

            return {
                "code": code,
                "name": name,
                "board": board_type,
                "matched_board": board_name,
                "theme_name": theme_name,
                "theme_authority_basis": theme.get("authority_basis", ""),
                "theme_catalyst_summary": theme.get("catalyst_summary", ""),
                "quant": metrics,
                "quant_rank_score": quant_rank_score,
                "pinned": False,
            }

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_eval_one_quant, item) for item in pre_filtered[:scan_limit]]
            for fut in as_completed(futs):
                res = fut.result()
                if res:
                    theme_survivors.append(res)

        theme_survivors.sort(key=lambda x: x["quant_rank_score"], reverse=True)
        for item in theme_survivors[:max_per_theme]:
            global_seen.add(item["code"])
            final_candidates.append(item)

    final_candidates.sort(key=lambda x: x["quant_rank_score"], reverse=True)
    capped = final_candidates[:total_cap]

    # 强制纳入用户固定关注清单（pinned_watchlist），支持股票与可转债，绕过硬过滤淘汰
    raw_pinned = config.get("profile", {}).get("pinned_watchlist", []) or []
    pinned_items: List[Dict[str, Any]] = []
    capped_codes = {x["code"]: x for x in capped}
    for raw_code in raw_pinned:
        p_code = normalize_stock_code(raw_code)
        if not p_code:
            continue
        if p_code in capped_codes:
            capped_codes[p_code]["pinned"] = True
            continue
        metrics = _compute_stock_quant_metrics(p_code)
        if not metrics:
            logger.warning("固定关注标的 %s 行情暂不可用，跳过。", p_code)
            continue
        p_name = _fetch_security_name(p_code)
        b_type = detect_board(p_code)
        pinned_items.append(
            {
                "code": p_code,
                "name": p_name,
                "board": b_type,
                "matched_board": "可转债" if b_type == "bond" else "固定自选",
                "theme_name": "我的固定关注",
                "theme_authority_basis": "用户手动加入固定关注清单，重点跟踪其量价与舆情变化。",
                "theme_catalyst_summary": "结合最新公告、财经新闻与20日线位置评估低吸与风控参考位。",
                "quant": metrics,
                "quant_rank_score": 99.0,
                "pinned": True,
            }
        )

    result_list = pinned_items + capped
    if len(result_list) > total_cap:
        result_list = pinned_items + capped[: max(0, total_cap - len(pinned_items))]

    logger.info(
        "第二段量化硬过滤完成，幸存候选 %d 只（含固定关注 %d 只）",
        len(result_list),
        len(pinned_items),
    )
    return result_list


def _calc_shanxi_order_refs(quant: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    profile = config.get("profile", {})
    close_price = float(quant["latest_close"])
    low_10d = float(quant["low_10d"])
    low_band = profile.get("low_buy_band_pct", [-1.5, 1.0])
    stop_pct = float(profile.get("reference_stop_loss_pct", 4.5))
    tp_pct = float(profile.get("reference_take_profit_pct", 12.0))

    low_buy_min = round(close_price * (1.0 + low_band[0] / 100.0), 2)
    low_buy_max = round(close_price * (1.0 + low_band[1] / 100.0), 2)

    base_stop = round(close_price * (1.0 - stop_pct / 100.0), 2)
    if base_stop < low_10d <= close_price * 0.985:
        hard_stop = round(low_10d, 2)
    else:
        hard_stop = base_stop

    take_profit = round(close_price * (1.0 + tp_pct / 100.0), 2)
    return {
        "low_buy_range": [low_buy_min, low_buy_max],
        "hard_stop_loss": hard_stop,
        "take_profit_ref": take_profit,
        "stop_loss_pct": round((hard_stop / close_price - 1.0) * 100.0, 2),
    }


def _match_social_hits(
    name: str, theme_name: str, social_keywords: List[str]
) -> List[str]:
    hits = []
    tokens = [t for t in [name, theme_name] if len(t) >= 2]
    for kw in social_keywords:
        if any(t in kw for t in tokens):
            hits.append(kw)
    return hits[:5]


def score_candidates_with_llm(
    llm: LLMClient,
    candidates: List[Dict[str, Any]],
    sources_bundle: Dict[str, Any],
    config: Dict[str, Any],
    effective_publish_score: int = 75,
) -> Dict[str, Any]:
    scoring_cfg = config.get("scoring_rules", {})
    max_crowding_ambush = int(scoring_cfg.get("max_crowding_penalty_for_ambush", -10))
    hot_alert_penalty = int(scoring_cfg.get("hot_alert_trigger_penalty", -15))
    max_daily_picks = int(config.get("funnel_settings", {}).get("stage3_max_daily_picks", 5))

    popularity_map = sources_bundle.get("popularity_map", {})
    social_keywords = sources_bundle.get("social_keywords", [])
    market_announcements = sources_bundle.get("sources", {}).get("announcements", [])

    system_prompt = (
        "你是一名服务于“1-2周低位波段、严守5%止损、极少盯盘”交易者的 A 股舆情研判引擎。\n"
        "严格遵守以下规则：\n"
        "1. 禁止编造任何未在输入中出现的公告、数字或价格。\n"
        "2. 严格按以下分项打分：\n"
        "   - policy_authority (0至40)：官媒/政策定调高度与新意\n"
        "   - industry_catalyst (0至30)：公告/互动易/电报的硬逻辑支撑\n"
        "   - vertical_media (0至20)：财经深度解读刚形成小范围共识(高分)，纯通稿或无解读(低分)\n"
        "   - price_position (0至10)：贴近20日线且温和放量(高分)\n"
        "   - crowding_penalty (0至-35，必须为<=0的整数)：进东财/雪球人气榜前20扣15分，登微博/抖音/小红书热搜扣20分\n"
        "3. 若该股已进人气榜前20或登泛社交热搜，严禁输出“潜伏看多”，必须输出“过热预警”。\n"
        "4. 必须给出一条明确可执行的“逻辑证伪/撤退条件”。\n"
        "仅输出合法 JSON，格式：\n"
        '{"signal": "潜伏看多|发酵跟踪|过热预警|观望过滤", "stage": "潜伏期|发酵期|高潮期", '
        '"score_breakdown": {"policy_authority": 0, "industry_catalyst": 0, '
        '"vertical_media": 0, "price_position": 0, "crowding_penalty": 0}, '
        '"one_line_verdict": "30字以内一句话核心结论", '
        '"evidence_layers": {"authority": "...", "industry": "...", "sentiment": "..."}, '
        '"invalidation_condition": "逻辑证伪或撤退条件", "risk_warning": "最大单一风险点"}'
    )

    all_scored: List[Dict[str, Any]] = []
    max_workers = max(1, int(config.get("funnel_settings", {}).get("llm_max_workers", 8)))

    def _score_one(cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        code = cand["code"]
        name = cand["name"]
        quant = cand["quant"]

        evidence = fetch_candidate_evidence(code, name, market_announcements)
        pop_info = popularity_map.get(code, {})
        social_hits = _match_social_hits(name, cand["theme_name"], social_keywords)

        user_prompt = json.dumps(
            {
                "stock": {"code": code, "name": name, "board": cand["board"], "matched_board": cand["matched_board"], "pinned": bool(cand.get("pinned", False))},
                "theme": {
                    "name": cand["theme_name"],
                    "authority_basis": cand["theme_authority_basis"],
                    "catalyst_summary": cand["theme_catalyst_summary"],
                },
                "quant_metrics": quant,
                "individual_evidence": evidence,
                "crowding_facts": {
                    "eastmoney_popularity_rank": pop_info.get("em_rank"),
                    "xueqiu_popularity_rank": pop_info.get("xq_rank"),
                    "social_hotsearch_hits": social_hits,
                },
            },
            ensure_ascii=False,
            indent=2,
        )

        try:
            llm_out = llm.call_json(system_prompt, user_prompt)
        except Exception as exc:
            logger.error("个股 %s(%s) 大模型打分失败，跳过: %s", name, code, exc)
            return None

        sb = llm_out.get("score_breakdown", {})
        p_auth = max(0, min(40, int(sb.get("policy_authority", 0))))
        i_cat = max(0, min(30, int(sb.get("industry_catalyst", 0))))
        v_med = max(0, min(20, int(sb.get("vertical_media", 0))))
        p_pos = max(0, min(10, int(sb.get("price_position", 0))))
        crowd = max(-35, min(0, int(sb.get("crowding_penalty", 0))))

        em_rank = pop_info.get("em_rank")
        xq_rank = pop_info.get("xq_rank")
        if (em_rank and em_rank <= 20) or (xq_rank and xq_rank <= 20):
            crowd = min(crowd, -15)
        if social_hits:
            crowd = min(crowd, -20)

        total_score = p_auth + i_cat + v_med + p_pos + crowd

        signal = str(llm_out.get("signal", "观望过滤"))
        stage = str(llm_out.get("stage", "发酵期"))
        if crowd <= hot_alert_penalty:
            signal = "过热预警"
            stage = "高潮期"
        elif total_score >= effective_publish_score and crowd >= max_crowding_ambush:
            if signal not in ("潜伏看多", "发酵跟踪"):
                signal = "潜伏看多"
        elif signal == "潜伏看多":
            signal = "观望过滤"

        evidence_links = [
            {"title": x["title"], "url": x["url"]}
            for x in (evidence.get("notices", []) + evidence.get("news", []))
            if x.get("url")
        ][:4]

        return {
            "code": code,
            "name": name,
            "board": cand["board"],
            "matched_board": cand["matched_board"],
            "theme_name": cand["theme_name"],
            "pinned": bool(cand.get("pinned", False)),
            "locked_at": now_bjt().strftime("%Y-%m-%d %H:%M"),
            "signal": signal,
            "stage": stage,
            "score_breakdown": {
                "policy_authority": p_auth,
                "industry_catalyst": i_cat,
                "vertical_media": v_med,
                "price_position": p_pos,
                "crowding_penalty": crowd,
                "total_score": total_score,
            },
            "quant": quant,
            "order_refs": _calc_shanxi_order_refs(quant, config),
            "crowding_facts": {
                "em_rank": em_rank,
                "xq_rank": xq_rank,
                "social_hits": social_hits,
            },
            "one_line_verdict": str(llm_out.get("one_line_verdict", ""))[:60],
            "evidence_layers": llm_out.get("evidence_layers", {}),
            "evidence_links": evidence_links,
            "invalidation_condition": str(llm_out.get("invalidation_condition", "")),
            "risk_warning": str(llm_out.get("risk_warning", "")),
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_score_one, cand) for cand in candidates]
        for fut in as_completed(futs):
            rec = fut.result()
            if rec:
                all_scored.append(rec)

    all_scored.sort(
        key=lambda x: (bool(x.get("pinned", False)), x["score_breakdown"]["total_score"]),
        reverse=True,
    )

    ambush_picks = [
        x
        for x in all_scored
        if x["signal"] == "潜伏看多"
        and x["score_breakdown"]["total_score"] >= effective_publish_score
        and x["score_breakdown"]["crowding_penalty"] >= max_crowding_ambush
    ][:max_daily_picks]

    hot_alerts = [x for x in all_scored if x["signal"] == "过热预警"]

    return {
        "generated_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
        "effective_publish_score": effective_publish_score,
        "ambush_picks": ambush_picks,
        "hot_alerts": hot_alerts,
        "all_evaluated": all_scored,
    }


def run_funnel_pipeline(
    config: Dict[str, Any],
    effective_publish_score: int = 75,
) -> Dict[str, Any]:
    sources_bundle = collect_all_sources(config)
    llm = LLMClient()

    themes = extract_macro_themes(llm, sources_bundle, config)
    if not themes:
        return {
            "generated_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
            "degraded_sources": sources_bundle["degraded_sources"],
            "themes": [],
            "ambush_picks": [],
            "hot_alerts": [],
            "all_evaluated": [],
        }

    candidates = quant_hard_filter(themes, config)
    scored_result = score_candidates_with_llm(
        llm=llm,
        candidates=candidates,
        sources_bundle=sources_bundle,
        config=config,
        effective_publish_score=effective_publish_score,
    )
    scored_result["themes"] = themes
    scored_result["degraded_sources"] = sources_bundle["degraded_sources"]
    return scored_result


if __name__ == "__main__":
    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    output = run_funnel_pipeline(cfg, effective_publish_score=75)
    os.makedirs("data", exist_ok=True)
    with open("data/signals_preview.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(
        f"运行完成：提炼方向 {len(output['themes'])} 个，"
        f"评估候选 {len(output['all_evaluated'])} 只，"
        f"入池潜伏标的 {len(output['ambush_picks'])} 只，"
        f"过热预警 {len(output['hot_alerts'])} 只。"
    )
