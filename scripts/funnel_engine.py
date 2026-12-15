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

_EM_HIST_FAIL_COUNT = 0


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
        for x in sources.get("vertical_kols", [])[:25]
    ]
    notice_digest = [
        f"{x.get('name', '')}({x.get('code', '')}): {x['title']}"
        for x in sources.get("announcements", [])[:25]
    ]

    system_prompt = (
        "你是A股宏观与产业催化提炼引擎，服务于“1-2周低位波段潜伏”策略。\n"
        "任务：通读官媒报纸、财经电报、重要公告与垂直博客/自媒体解读，提炼出今日最具持续性的"
        f" 3 到 {max_themes} 个政策或产业催化方向。\n"
        "严格约束：\n"
        "1. 禁止输出任何具体股票代码或推荐具体个股。\n"
        "2. 过滤纯娱乐、社会八卦和一次性无业绩支撑的短炒噪音。\n"
        "3. concept_keywords 必须是贴近A股概念板块或行业板块的简短中文关键词。\n"
        "仅输出合法 JSON 对象，格式：\n"
        '{"themes": [{"theme_name": "方向名称", "concept_keywords": ["关键词1", "关键词2"], '
        '"authority_basis": "官媒/政策依据摘要", "catalyst_summary": "产业/电报/博客催化逻辑"}]}'
    )

    user_prompt = (
        "【官媒与主流报纸】\n" + ("\n".join(authority_digest) or "暂缺") + "\n\n"
        "【财经快讯电报】\n" + ("\n".join(wires_digest) or "暂缺") + "\n\n"
        "【财经博客与垂直自媒体】\n" + ("\n".join(kol_digest) or "暂缺") + "\n\n"
        "【重点公司公告抽样】\n" + ("\n".join(notice_digest) or "暂缺")
    )

    result = llm.call_json(system_prompt, user_prompt)
    themes = result.get("themes", []) if isinstance(result, dict) else []
    logger.info("宏观媒体/博客催化方向提炼完成 (%d 个): %s", len(themes), [t.get("theme_name") for t in themes])
    return themes[:max_themes]


def _fetch_tencent_qfq_df(code: str, days: int = 45) -> Optional[pd.DataFrame]:
    """腾讯财经前复权日线纯 JSON 接口：原生线程安全、免 V8 引擎、含当日盘中实时 K 线。"""
    sym = _to_sina_symbol(code)
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,,,{days},qfq"
    try:
        resp = requests.get(url, timeout=8)
        resp.raise_for_status()
        payload = resp.json().get("data", {}).get(sym, {})
        rows = payload.get("qfqday") or payload.get("day") or []
        if len(rows) < 21:
            return None
        parsed = []
        for r in rows:
            if len(r) < 6:
                continue
            o, c, h, l, v = float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])
            parsed.append(
                {
                    "日期": str(r[0])[:10],
                    "开盘": o,
                    "收盘": c,
                    "最高": h,
                    "最低": l,
                    "成交量": v * 100.0,
                    "成交额": v * 100.0 * c,
                }
            )
        if len(parsed) < 21:
            return None
        df = pd.DataFrame(parsed)
        prev_close = df["收盘"].shift(1)
        df["振幅"] = ((df["最高"] - df["最低"]) / prev_close * 100.0).fillna(0.0)
        return df
    except Exception:
        return None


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
                tmp["成交额"] = (vol_s * close_s).fillna(0.0)
                df = tmp
        except Exception:
            return None
    else:
        # 优先使用线程安全的腾讯前复权纯 JSON 接口（高并发不死锁）
        df = _fetch_tencent_qfq_df(code, days=45)
        if df is None and _EM_HIST_FAIL_COUNT < 2:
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
        "latest_date": str(df["日期"].iloc[-1])[:10],
        "latest_close": round(latest_close, 2),
        "return_5d_pct": round(return_5d_pct, 2),
        "return_20d_pct": round(return_20d_pct, 2),
        "avg_turnover_20d_cny": round(avg_turnover_20d, 2),
        "avg_amplitude_5d_pct": round(avg_amplitude_5d, 2),
        "ma20": round(ma20, 2),
        "ma20_diff_pct": round(ma20_diff_pct, 2),
        "volume_ratio": round(volume_ratio, 2),
        "low_10d": round(low_10d, 2),
        "close_20d": [round(float(x), 2) for x in close.tail(20).tolist()],
    }


def _fetch_full_market_snapshot() -> pd.DataFrame:
    """拉取全市场 ~5500+ 只 A 股实时行情（优先新浪稳定源，失败回退东财）。"""
    try:
        df = ak.stock_zh_a_spot()
        if isinstance(df, pd.DataFrame) and len(df) > 1000:
            logger.info("新浪全市场 A 股实时快照拉取成功，共 %d 只标的", len(df))
            return df
    except Exception as exc:
        logger.warning("新浪全市场快照失败，尝试东财兜底: %s", exc)

    try:
        df = ak.stock_zh_a_spot_em()
        if isinstance(df, pd.DataFrame) and len(df) > 1000:
            logger.info("东财全市场 A 股实时快照拉取成功，共 %d 只标的", len(df))
            return df
    except Exception as exc:
        logger.error("全市场快照均不可用: %s", exc)

    return pd.DataFrame()


def _build_theme_membership_map(themes: List[Dict[str, Any]]) -> Dict[str, Tuple[str, str]]:
    """可选：将今日 5 大宏观方向对应的新浪板块成分股建立映射，为全市场 200 股标注所属主线。"""
    membership: Dict[str, Tuple[str, str]] = {}
    if not themes:
        return membership
    try:
        sina_concept = ak.stock_sector_spot(indicator="概念")
    except Exception:
        sina_concept = pd.DataFrame()
    try:
        sina_ind = ak.stock_sector_spot(indicator="新浪行业")
    except Exception:
        sina_ind = pd.DataFrame()

    for theme in themes:
        t_name = theme.get("theme_name", "")
        keywords = theme.get("concept_keywords", [])
        matched: List[Tuple[str, str]] = []
        seen_lbl = set()
        for board_df in (sina_concept, sina_ind):
            if board_df is None or board_df.empty:
                continue
            for kw in keywords:
                kw_clean = kw.strip()
                if len(kw_clean) < 2:
                    continue
                toks = [kw_clean] + ([kw_clean[:2], kw_clean[-2:]] if len(kw_clean) >= 4 else [])
                for tok in toks:
                    hits = board_df[board_df["板块"].astype(str).str.contains(tok, regex=False)]
                    for _, hrow in hits.head(2).iterrows():
                        lbl = str(hrow["label"])
                        b_name = str(hrow["板块"])
                        if lbl not in seen_lbl:
                            seen_lbl.add(lbl)
                            matched.append((lbl, b_name))
                    if len(matched) >= 2:
                        break
            if len(matched) >= 2:
                break

        for lbl, b_name in matched[:2]:
            try:
                cons = ak.stock_sector_detail(sector=lbl)
                if isinstance(cons, pd.DataFrame) and not cons.empty:
                    for _, row in cons.iterrows():
                        c = normalize_stock_code(row.get("code"))
                        if c and c not in membership:
                            membership[c] = (t_name, b_name)
            except Exception:
                continue
    logger.info("主线板块成分映射完成，覆盖 %d 只主线关联股", len(membership))
    return membership


def full_market_quant_screen(
    themes: List[Dict[str, Any]],
    sources_bundle: Dict[str, Any],
    config: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    第一步：分析全市场 5500+ 只 A 股，按量价健康度初筛 + 并发历史K线精筛，
    选出最有希望的 Top 200 只（含固定关注清单如 113710）。
    """
    allowed_boards = set(config.get("profile", {}).get("allowed_boards", ["main", "chinext", "star", "bse"]))
    hf = config.get("hard_filters", {})
    funnel_cfg = config.get("funnel_settings", {})

    total_cap = int(funnel_cfg.get("stage2_total_candidates_cap", 200))
    min_turnover = float(hf.get("min_avg_turnover_20d_cny", 150_000_000))
    max_ret_5d = float(hf.get("max_return_5d_pct", 10.0))
    max_ret_20d = float(hf.get("max_return_20d_pct", 25.0))
    amp_cfg = hf.get("max_avg_amplitude_5d_pct", {"main": 7.0, "high_beta_boards": 8.0})

    spot_df = _fetch_full_market_snapshot()
    total_market = len(spot_df)
    total_turnover_cny = 0.0
    if not spot_df.empty and "成交额" in spot_df.columns:
        t_series = pd.to_numeric(spot_df["成交额"], errors="coerce").dropna()
        total_turnover_cny = float(t_series[t_series > 0].sum())
    theme_map = _build_theme_membership_map(themes)
    theme_lookup = {t.get("theme_name", ""): t for t in themes}
    notice_codes = {
        x.get("code") for x in sources_bundle.get("sources", {}).get("announcements", []) if x.get("code")
    }

    # 阶段 1A：全市场 5500+ 只实时快照初筛，过滤 ST/停牌/冷门/暴涨追高，按活跃度+位置初评排序
    pre_pool: List[Dict[str, Any]] = []
    if not spot_df.empty:
        for _, row in spot_df.iterrows():
            code = normalize_stock_code(row.get("代码"))
            name = str(row.get("名称", "")).strip()
            if not code or not name:
                continue
            board_type = detect_board(code)
            if board_type not in allowed_boards:
                continue
            if is_excluded_name(name, exclude_st=bool(hf.get("exclude_st", True))):
                continue

            price = pd.to_numeric(row.get("最新价"), errors="coerce")
            turnover = pd.to_numeric(row.get("成交额"), errors="coerce")
            pct = pd.to_numeric(row.get("涨跌幅"), errors="coerce")
            high = pd.to_numeric(row.get("最高"), errors="coerce")
            low = pd.to_numeric(row.get("最低"), errors="coerce")
            pre_close = pd.to_numeric(row.get("昨收"), errors="coerce")

            if pd.isna(price) or price <= 0 or pd.isna(turnover):
                continue
            # 盘中成交额可能未满全天，放宽至 20日均成交额门槛的 35% 做初筛
            if float(turnover) < min_turnover * 0.35:
                continue

            pct_v = float(pct) if pd.notna(pct) else 0.0
            # 淘汰当日已大幅追高或重挫票
            if pct_v > 8.5 or pct_v < -5.5:
                continue

            day_amp = 0.0
            if pd.notna(high) and pd.notna(low) and pd.notna(pre_close) and float(pre_close) > 0:
                day_amp = (float(high) - float(low)) / float(pre_close) * 100.0
            if day_amp > 9.5:
                continue

            # 全市场初评潜力分：流动性 + 温和走强(-1%~+4.5%) + 命中今日主线/公告加权
            liq_score = min(4.0, (float(turnover) / 1e8) * 0.4)
            mom_score = max(0.0, 4.0 - abs(pct_v - 1.5) * 0.65)
            amp_score = max(0.0, 2.0 - abs(day_amp - 3.2) * 0.3)
            theme_bonus = 2.5 if code in theme_map else 0.0
            notice_bonus = 1.5 if code in notice_codes else 0.0
            prelim_score = round(liq_score + mom_score + amp_score + theme_bonus + notice_bonus, 3)

            pre_pool.append(
                {
                    "code": code,
                    "name": name,
                    "board": board_type,
                    "prelim_score": prelim_score,
                    "spot_turnover": float(turnover),
                    "spot_pct": pct_v,
                }
            )

    pre_pool.sort(key=lambda x: x["prelim_score"], reverse=True)
    liquid_active_count = len(pre_pool)

    # 阶段 1B：取初筛最具潜力的前 K 只并发拉取 55 日前复权历史 K 线精筛，凑足 Top 200
    kline_check_limit = min(len(pre_pool), max(total_cap + 120, int(total_cap * 1.6)))
    logger.info(
        "全市场初筛完成：%d 只 → 活跃低位池 %d 只 → 并发拉取前 %d 只历史K线精筛...",
        total_market,
        liquid_active_count,
        kline_check_limit,
    )

    survivors: List[Dict[str, Any]] = []
    relaxed_backup: List[Dict[str, Any]] = []

    def _check_one_kline(item: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], bool]:
        code = item["code"]
        metrics = _compute_stock_quant_metrics(code)
        if not metrics:
            return None, False

        board_type = item["board"]
        max_amp = float(
            amp_cfg.get("main", 7.0)
            if board_type == "main"
            else amp_cfg.get("high_beta_boards", 8.0)
        )

        # 精确量化潜力评分（0~100 量化基础分）
        ma_score = max(0.0, 10.0 - abs(metrics["ma20_diff_pct"] - 1.5) * 1.1)
        vr = metrics["volume_ratio"]
        vol_score = 10.0 if 1.1 <= vr <= 2.6 else max(0.0, 7.0 - abs(vr - 1.4) * 2.0)
        ret_health = max(0.0, 10.0 - abs(metrics["return_5d_pct"] - 2.0) * 0.7)
        liq_health = min(10.0, (metrics["avg_turnover_20d_cny"] / 1e8) * 1.2)
        in_theme = code in theme_map
        quant_rank_score = round(
            ma_score * 0.35 + vol_score * 0.25 + ret_health * 0.20 + liq_health * 0.20 + (1.8 if in_theme else 0.0),
            2,
        )

        t_name, b_name = theme_map.get(code, ("全市场量化精选", "A股量化池"))
        t_obj = theme_lookup.get(t_name, {})

        record = {
            "code": code,
            "name": item["name"],
            "board": board_type,
            "matched_board": b_name,
            "theme_name": t_name,
            "theme_authority_basis": t_obj.get("authority_basis", "全市场量价初筛优胜，结合最新媒体与博客舆情综合研判。"),
            "theme_catalyst_summary": t_obj.get("catalyst_summary", "贴近20日均线且流动性充沛，具备波段潜伏结构。"),
            "quant": metrics,
            "quant_rank_score": quant_rank_score,
            "pinned": False,
        }

        strict_ok = (
            metrics["avg_turnover_20d_cny"] >= min_turnover
            and metrics["return_5d_pct"] <= max_ret_5d
            and metrics["return_20d_pct"] <= max_ret_20d
            and metrics["avg_amplitude_5d_pct"] <= max_amp
        )
        return record, strict_ok

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_check_one_kline, item) for item in pre_pool[:kline_check_limit]]
        for fut in as_completed(futs):
            rec, is_strict = fut.result()
            if rec is None:
                continue
            if is_strict:
                survivors.append(rec)
            else:
                relaxed_backup.append(rec)

    survivors.sort(key=lambda x: x["quant_rank_score"], reverse=True)
    if len(survivors) < total_cap and relaxed_backup:
        relaxed_backup.sort(key=lambda x: x["quant_rank_score"], reverse=True)
        need = total_cap - len(survivors)
        survivors.extend(relaxed_backup[:need])

    capped = survivors[:total_cap]

    # 强制纳入用户固定关注清单（如 113710 四方转债）
    raw_pinned = config.get("profile", {}).get("pinned_watchlist", []) or []
    pinned_items: List[Dict[str, Any]] = []
    capped_map = {x["code"]: x for x in capped}
    for raw_code in raw_pinned:
        p_code = normalize_stock_code(raw_code)
        if not p_code:
            continue
        if p_code in capped_map:
            capped_map[p_code]["pinned"] = True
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
                "theme_catalyst_summary": "结合最新公告、财经新闻、博客讨论与20日线位置评估低吸与风控参考位。",
                "quant": metrics,
                "quant_rank_score": 99.0,
                "pinned": True,
            }
        )

    result_list = pinned_items + capped
    if len(result_list) > total_cap:
        result_list = pinned_items + capped[: max(0, total_cap - len(pinned_items))]

    funnel_stats = {
        "total_market_stocks": total_market,
        "liquid_active_stocks": liquid_active_count,
        "quant_kline_checked": kline_check_limit,
        "top_promising_selected": len(result_list),
        "total_market_turnover_yi": round(total_turnover_cny / 1e8, 1) if total_turnover_cny > 0 else None,
    }
    logger.info("全市场量化精筛完成：%s", funnel_stats)
    return result_list, funnel_stats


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
    tokens = [t for t in [name, theme_name] if len(t) >= 2 and t not in ("全市场量化精选", "我的固定关注")]
    for kw in social_keywords:
        if any(t in kw for t in tokens):
            hits.append(kw)
    return hits[:5]


def _build_media_blog_digest(sources_bundle: Dict[str, Any], themes: List[Dict[str, Any]]) -> str:
    sources = sources_bundle.get("sources", {})
    lines = ["【今日5大政策与产业主线】"]
    for t in themes:
        lines.append(f"- {t.get('theme_name')}: {t.get('authority_basis', '')[:90]} | {t.get('catalyst_summary', '')[:90]}")
    lines.append("\n【官媒要闻抽样】")
    for x in sources.get("official_newspapers", [])[:15]:
        lines.append(f"- [{x['source']}] {x['title']}")
    lines.append("\n【财经电报快讯】")
    for x in sources.get("finance_wires", [])[:20]:
        lines.append(f"- {x['title']}")
    lines.append("\n【财经博客与垂直自媒体（36Kr/虎嗅/深度解读）】")
    for x in sources.get("vertical_kols", [])[:20]:
        lines.append(f"- [{x['source']}] {x['title']}")
    return "\n".join(lines)


def _assemble_scored_record(
    cand: Dict[str, Any],
    llm_out: Dict[str, Any],
    pop_info: Dict[str, Any],
    social_hits: List[str],
    evidence_links: List[Dict[str, str]],
    config: Dict[str, Any],
    effective_publish_score: int,
) -> Dict[str, Any]:
    scoring_cfg = config.get("scoring_rules", {})
    max_crowding_ambush = int(scoring_cfg.get("max_crowding_penalty_for_ambush", -10))
    hot_alert_penalty = int(scoring_cfg.get("hot_alert_trigger_penalty", -15))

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
    stage = str(llm_out.get("stage", "潜伏期"))
    if crowd <= hot_alert_penalty:
        signal = "过热预警"
        stage = "高潮期"
    elif total_score >= effective_publish_score and crowd >= max_crowding_ambush:
        if signal not in ("潜伏看多", "发酵跟踪"):
            signal = "潜伏看多"
    elif signal == "潜伏看多":
        signal = "观望过滤"

    return {
        "code": cand["code"],
        "name": cand["name"],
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
        "quant": cand["quant"],
        "order_refs": _calc_shanxi_order_refs(cand["quant"], config),
        "crowding_facts": {
            "em_rank": em_rank,
            "xq_rank": xq_rank,
            "social_hits": social_hits,
        },
        "one_line_verdict": str(llm_out.get("one_line_verdict", ""))[:60],
        "evidence_layers": llm_out.get("evidence_layers", {}),
        "evidence_links": evidence_links[:4],
        "invalidation_condition": str(llm_out.get("invalidation_condition", "")),
        "risk_warning": str(llm_out.get("risk_warning", "")),
    }


def score_candidates_with_llm(
    llm: LLMClient,
    candidates: List[Dict[str, Any]],
    sources_bundle: Dict[str, Any],
    config: Dict[str, Any],
    effective_publish_score: int = 75,
    themes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    第二步：对全市场筛选出的 Top 200 标的，结合今日官媒、电报、垂直博客/自媒体、公司公告与热搜，
    采用「Top 25 个股深度抓取新闻 + 全部 200 只分批并发 LLM 打分」模式，兼顾覆盖广度与执行速度。
    """
    scoring_cfg = config.get("scoring_rules", {})
    max_crowding_ambush = int(scoring_cfg.get("max_crowding_penalty_for_ambush", -10))
    max_daily_picks = int(config.get("funnel_settings", {}).get("stage3_max_daily_picks", 10))
    max_workers = max(1, int(config.get("funnel_settings", {}).get("llm_max_workers", 6)))

    popularity_map = sources_bundle.get("popularity_map", {})
    social_keywords = sources_bundle.get("social_keywords", [])
    market_announcements = sources_bundle.get("sources", {}).get("announcements", [])
    media_blog_digest = _build_media_blog_digest(sources_bundle, themes or [])

    # 1. 为前 25 只重点标的（含固定关注 113710 及最高量化分标的）并发拉取个股专属新闻与公告原文
    evidence_map: Dict[str, Dict[str, Any]] = {}
    deep_targets = candidates[:25]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(fetch_candidate_evidence, c["code"], c["name"], market_announcements, 8): c["code"]
            for c in deep_targets
        }
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                evidence_map[code] = fut.result()
            except Exception:
                evidence_map[code] = {"notices": [], "hudongyi": [], "news": []}

    # 其余标的快速匹配全市场公告池
    notice_by_code: Dict[str, List[Dict[str, str]]] = {}
    for n in market_announcements:
        c = n.get("code", "")
        if c:
            notice_by_code.setdefault(c, []).append(n)
    for c in candidates[25:]:
        evidence_map[c["code"]] = {
            "notices": notice_by_code.get(c["code"], [])[:3],
            "hudongyi": [],
            "news": [],
        }

    # 2. 将 200 只分成每批 15 只，并发调用 DeepSeek 结合媒体/博客/公告打分
    batch_size = 15
    batches = [candidates[i : i + batch_size] for i in range(0, len(candidates), batch_size)]
    logger.info("开始对 %d 只标的进行媒体/博客舆情并发打分（共 %d 批，每批 %d 只）...", len(candidates), len(batches), batch_size)

    system_prompt = (
        "你是一名服务于“1-2周低位波段、严守5%止损”交易者的 A 股量化+舆情研判引擎。\n"
        "输入包含：【今日官媒/财经电报/垂直博客与自媒体摘要】以及一组通过全市场量化初筛的候选标的。\n"
        "请逐只结合其主营业务、所属概念、今日媒体/博客催化相关性、个股公告/新闻、量价位置与拥挤度打分：\n"
        "- policy_authority (0-40)：与今日官媒/政策主线契合度与定调高度\n"
        "- industry_catalyst (0-30)：公告/电报/行业订单硬逻辑支撑\n"
        "- vertical_media (0-20)：垂直财经博客/自媒体讨论共识度\n"
        "- price_position (0-10)：贴近20日线且温和放量(高分)\n"
        "- crowding_penalty (0至-35，<=0整数)：进人气榜前20扣15分，登热搜扣20分\n"
        "禁止编造未出现的公告数字；必须对输入中每一只 code 都返回一条记录。\n"
        "仅输出合法 JSON：{\"items\": [{\"code\": \"6位代码\", \"signal\": \"潜伏看多|发酵跟踪|过热预警|观望过滤\", "
        "\"stage\": \"潜伏期|发酵期|高潮期\", \"score_breakdown\": {\"policy_authority\": 0, \"industry_catalyst\": 0, "
        "\"vertical_media\": 0, \"price_position\": 0, \"crowding_penalty\": 0}, "
        "\"one_line_verdict\": \"25字内核心结论\", \"evidence_layers\": {\"authority\": \"...\", \"industry\": \"...\", \"sentiment\": \"...\"}, "
        "\"invalidation_condition\": \"撤退条件\", \"risk_warning\": \"最大风险\"}]}"
    )

    all_scored: List[Dict[str, Any]] = []

    def _score_batch(batch_idx: int, batch_cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        payload_list = []
        for cand in batch_cands:
            code = cand["code"]
            ev = evidence_map.get(code, {})
            pop_info = popularity_map.get(code, {})
            s_hits = _match_social_hits(cand["name"], cand["theme_name"], social_keywords)
            payload_list.append(
                {
                    "code": code,
                    "name": cand["name"],
                    "board": cand["board"],
                    "theme_hint": cand["theme_name"],
                    "matched_board": cand["matched_board"],
                    "quant": {
                        "close": cand["quant"]["latest_close"],
                        "ret5d": cand["quant"]["return_5d_pct"],
                        "ret20d": cand["quant"]["return_20d_pct"],
                        "ma20_diff": cand["quant"]["ma20_diff_pct"],
                        "vol_ratio": cand["quant"]["volume_ratio"],
                        "turnover_20d_yi": round(cand["quant"]["avg_turnover_20d_cny"] / 1e8, 2),
                    },
                    "notices": [n.get("title", "")[:70] for n in ev.get("notices", [])[:3]],
                    "news": [n.get("title", "")[:70] for n in ev.get("news", [])[:3]],
                    "em_rank": pop_info.get("em_rank"),
                    "xq_rank": pop_info.get("xq_rank"),
                    "social_hits": s_hits,
                }
            )

        user_prompt = (
            media_blog_digest
            + "\n\n【待评估候选标的列表】\n"
            + json.dumps(payload_list, ensure_ascii=False)
        )

        out_map: Dict[str, Dict[str, Any]] = {}
        try:
            resp = llm.call_json(system_prompt, user_prompt, temperature=0.2, retries=2)
            for item in resp.get("items", []) if isinstance(resp, dict) else []:
                c = normalize_stock_code(item.get("code"))
                if c:
                    out_map[c] = item
        except Exception as exc:
            logger.error("第 %d 批 LLM 批量打分失败，使用量化兜底分: %s", batch_idx + 1, exc)

        batch_results: List[Dict[str, Any]] = []
        for cand in batch_cands:
            code = cand["code"]
            pop_info = popularity_map.get(code, {})
            s_hits = _match_social_hits(cand["name"], cand["theme_name"], social_keywords)
            ev = evidence_map.get(code, {})
            ev_links = [
                {"title": x["title"], "url": x["url"]}
                for x in (ev.get("notices", []) + ev.get("news", []))
                if x.get("url")
            ][:4]

            llm_item = out_map.get(code)
            if not llm_item:
                # 兜底：若该批个别未返回，按量化位置分生成基础卡片，确保不丢股
                q_pos = max(3, min(9, int(round(cand.get("quant_rank_score", 5.0)))))
                llm_item = {
                    "signal": "观望过滤",
                    "stage": "潜伏期",
                    "score_breakdown": {
                        "policy_authority": 18 if cand["theme_name"] != "全市场量化精选" else 12,
                        "industry_catalyst": 14,
                        "vertical_media": 8,
                        "price_position": q_pos,
                        "crowding_penalty": 0,
                    },
                    "one_line_verdict": "通过全市场量价初筛，贴近20日线企稳，暂缺强媒体催化。",
                    "evidence_layers": {
                        "authority": cand.get("theme_authority_basis", "暂未命中官媒直指催化"),
                        "industry": "量价形态处于低位健康区间，等待公告或订单催化。",
                        "sentiment": "未见明显热搜拥挤，保持低关注度观察。",
                    },
                    "invalidation_condition": "有效跌破硬止损参考位无条件离场。",
                    "risk_warning": "缺少短期强催化可能横盘震荡。",
                }

            batch_results.append(
                _assemble_scored_record(
                    cand=cand,
                    llm_out=llm_item,
                    pop_info=pop_info,
                    social_hits=s_hits,
                    evidence_links=ev_links,
                    config=config,
                    effective_publish_score=effective_publish_score,
                )
            )
        return batch_results

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_score_batch, idx, b) for idx, b in enumerate(batches)]
        for fut in as_completed(futs):
            all_scored.extend(fut.result())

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


def quant_hard_filter(
    themes: List[Dict[str, Any]],
    config: Dict[str, Any],
    sources_bundle: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """兼容旧入口，直接委派至全市场量化初筛 Top 200。"""
    cands, _ = full_market_quant_screen(themes, sources_bundle or {}, config)
    return cands
