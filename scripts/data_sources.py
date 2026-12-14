import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

import akshare as ak
import pandas as pd
import requests
from bs4 import BeautifulSoup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("data_sources")

BJT = timezone(timedelta(hours=8))
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}


def now_bjt() -> datetime:
    return datetime.now(BJT)


def normalize_stock_code(raw: Any) -> str:
    """将 SH600519 / sz000001 / 600519.SH 等格式统一清洗为 6 位纯数字代码。"""
    digits = re.sub(r"\D", "", str(raw or ""))
    return digits[-6:] if len(digits) >= 6 else ""


def _run_with_timeout_and_retry(
    func: Callable[[], Any],
    timeout_sec: int = 15,
    max_retries: int = 2,
    label: str = "task",
) -> Any:
    """非阻塞超时 + 重试封装，避免海外节点访问国内接口时永久挂起。"""
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(func)
        try:
            result = future.result(timeout=timeout_sec)
            executor.shutdown(wait=False)
            return result
        except FuturesTimeoutError:
            last_err = TimeoutError(f"{label} 超时 ({timeout_sec}s)")
            logger.warning("[%s] 第 %d/%d 次尝试超时", label, attempt, max_retries)
            executor.shutdown(wait=False, cancel_futures=True)
        except Exception as exc:
            last_err = exc
            logger.warning(
                "[%s] 第 %d/%d 次尝试失败: %s", label, attempt, max_retries, exc
            )
            executor.shutdown(wait=False, cancel_futures=True)
        if attempt < max_retries:
            time.sleep(1.5 * attempt)
    raise last_err or RuntimeError(f"{label} 抓取失败")


def _safe_ak_call(func_names: List[str], **kwargs) -> pd.DataFrame:
    """兼容不同版本 AkShare 接口改名，依次尝试可用函数。"""
    last_err: Optional[Exception] = None
    for name in func_names:
        fn = getattr(ak, name, None)
        if fn is None:
            continue
        try:
            df = fn(**kwargs)
            if isinstance(df, pd.DataFrame) and not df.empty:
                return df
        except Exception as exc:
            last_err = exc
    if last_err:
        raise last_err
    raise RuntimeError(f"AkShare 均未找到或返回空数据: {func_names}")


def fetch_official_newspapers(timeout_sec: int = 15) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    seen_titles = set()

    def _add(source: str, title: str, url: str = "", summary: str = "") -> None:
        title = re.sub(r"\s+", " ", (title or "")).strip()
        if len(title) < 6 or title in seen_titles:
            return
        seen_titles.add(title)
        items.append(
            {
                "source": source,
                "title": title[:120],
                "summary": (summary or title)[:240],
                "url": url,
                "published_at": now_bjt().strftime("%Y-%m-%d"),
            }
        )

    targets = [
        ("人民日报/人民网", "http://finance.people.com.cn/"),
        ("环球时报/环球网", "https://finance.huanqiu.com/"),
    ]
    for source_name, page_url in targets:
        try:
            resp = requests.get(
                page_url, headers=DEFAULT_HEADERS, timeout=min(timeout_sec, 10)
            )
            resp.encoding = resp.apparent_encoding or "utf-8"
            soup = BeautifulSoup(resp.text, "html.parser")
            count = 0
            for a_tag in soup.find_all("a", href=True):
                text = a_tag.get_text(strip=True)
                href = a_tag["href"]
                if len(text) >= 10 and not any(
                    bad in text for bad in ["版权", "关于我们", "联系", "备案", "举报"]
                ):
                    if href.startswith("//"):
                        href = "https:" + href
                    elif href.startswith("/"):
                        base = "/".join(page_url.split("/")[:3])
                        href = base + href
                    _add(source_name, text, href)
                    count += 1
                    if count >= 18:
                        break
        except Exception as exc:
            logger.debug("抓取 %s 失败: %s", source_name, exc)

    try:
        for delta in (0, 1):
            date_str = (now_bjt() - timedelta(days=delta)).strftime("%Y%m%d")
            df = ak.news_cctv(date=date_str)
            if isinstance(df, pd.DataFrame) and not df.empty:
                for _, row in df.head(15).iterrows():
                    _add(
                        "新闻联播",
                        str(row.get("title", "")),
                        "",
                        str(row.get("content", ""))[:220],
                    )
                break
    except Exception as exc:
        logger.debug("抓取新闻联播失败: %s", exc)

    if not items:
        raise RuntimeError("未能获取到任何官媒报纸要闻")
    return items[:40]


def fetch_finance_wires(timeout_sec: int = 15) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    try:
        df = _safe_ak_call(
            ["stock_info_global_cls", "stock_news_global_cls", "stock_telegraph_cls"],
            symbol="全部",
        )
    except Exception:
        try:
            df = _safe_ak_call(["stock_info_global_cls", "stock_info_global_em"])
        except Exception as exc:
            raise RuntimeError(f"财经快讯接口全部不可用: {exc}") from exc

    title_col = next((c for c in df.columns if "标题" in c or "title" in c.lower()), None)
    content_col = next((c for c in df.columns if "内容" in c or "摘要" in c or "content" in c.lower()), None)
    time_col = next((c for c in df.columns if "时间" in c or "日期" in c), None)

    for _, row in df.head(60).iterrows():
        title = str(row[title_col]).strip() if title_col else ""
        content = str(row[content_col]).strip() if content_col else title
        if not title and content:
            title = content[:50]
        if len(content) < 8:
            continue
        items.append(
            {
                "source": "财联社/东财电报",
                "title": title[:120],
                "summary": content[:280],
                "published_at": str(row[time_col]) if time_col else now_bjt().strftime("%H:%M"),
            }
        )

    if not items:
        raise RuntimeError("财经快讯返回为空")
    return items


def fetch_announcements(timeout_sec: int = 15) -> List[Dict[str, str]]:
    df = pd.DataFrame()
    for delta in (0, 1):
        date_str = (now_bjt() - timedelta(days=delta)).strftime("%Y%m%d")
        try:
            df = ak.stock_notice_report(symbol="全部", date=date_str)
            if isinstance(df, pd.DataFrame) and not df.empty:
                break
        except Exception:
            continue

    if df.empty:
        raise RuntimeError("上市公司公告返回为空")

    code_col = next((c for c in df.columns if "代码" in c), None)
    name_col = next((c for c in df.columns if "简称" in c or "名称" in c), None)
    title_col = next((c for c in df.columns if "标题" in c), None)
    type_col = next((c for c in df.columns if "类型" in c), None)
    url_col = next((c for c in df.columns if "网址" in c or "链接" in c), None)

    catalyst_kw = ("业绩", "预增", "中标", "合同", "订单", "增持", "回购", "重组", "突破", "获批")
    prioritized: List[Dict[str, str]] = []
    others: List[Dict[str, str]] = []

    for _, row in df.head(300).iterrows():
        title = str(row[title_col]).strip() if title_col else ""
        if not title:
            continue
        record = {
            "source": "上市公司公告",
            "code": normalize_stock_code(row[code_col]) if code_col else "",
            "name": str(row[name_col]).strip() if name_col else "",
            "notice_type": str(row[type_col]).strip() if type_col else "",
            "title": title[:140],
            "url": str(row[url_col]).strip() if url_col else "",
        }
        if any(k in title for k in catalyst_kw):
            prioritized.append(record)
        else:
            others.append(record)

    return (prioritized + others)[:60]


def fetch_vertical_kols(timeout_sec: int = 15) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    rss_env = os.getenv("VERTICAL_RSS_URLS", "").strip()
    rss_urls = (
        [u.strip() for u in rss_env.split(",") if u.strip()]
        if rss_env
        else [
            "https://36kr.com/feed",
            "https://www.huxiu.com/rss/0.xml",
        ]
    )

    for rss_url in rss_urls:
        try:
            resp = requests.get(
                rss_url, headers=DEFAULT_HEADERS, timeout=min(timeout_sec, 10)
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            for node in root.findall(".//item")[:15]:
                title = (node.findtext("title") or "").strip()
                link = (node.findtext("link") or "").strip()
                desc = BeautifulSoup(node.findtext("description") or "", "html.parser").get_text(" ", strip=True)
                if len(title) >= 6:
                    items.append(
                        {
                            "source": f"财经深度({rss_url.split('/')[2]})",
                            "title": title[:120],
                            "summary": desc[:220] or title[:120],
                            "url": link,
                        }
                    )
        except Exception as exc:
            logger.debug("RSS 抓取失败 (%s): %s", rss_url, exc)

    if not items:
        try:
            df = _safe_ak_call(["stock_info_cjzc_em", "stock_info_global_em"])
            title_col = next((c for c in df.columns if "标题" in c), df.columns[0])
            summary_col = next((c for c in df.columns if "摘要" in c or "内容" in c), title_col)
            url_col = next((c for c in df.columns if "链接" in c or "url" in c.lower()), None)
            for _, row in df.head(25).iterrows():
                items.append(
                    {
                        "source": "财经垂直解读",
                        "title": str(row[title_col])[:120],
                        "summary": str(row[summary_col])[:220],
                        "url": str(row[url_col]) if url_col else "",
                    }
                )
        except Exception as exc:
            raise RuntimeError(f"垂直财经自媒体/RSS 全部失败: {exc}") from exc

    return items[:40]


def fetch_stock_popularity(timeout_sec: int = 15) -> Dict[str, Any]:
    popularity_map: Dict[str, Dict[str, Any]] = {}
    top_list: List[Dict[str, Any]] = []

    em_ok = False
    try:
        df_em = ak.stock_hot_rank_em()
        if isinstance(df_em, pd.DataFrame) and not df_em.empty:
            em_ok = True
            code_col = next((c for c in df_em.columns if "代码" in c), None)
            name_col = next((c for c in df_em.columns if "名称" in c), None)
            rank_col = next((c for c in df_em.columns if "排名" in c), None)
            for idx, row in df_em.head(100).iterrows():
                code = normalize_stock_code(row[code_col]) if code_col else ""
                if not code:
                    continue
                rank = int(row[rank_col]) if rank_col and pd.notna(row[rank_col]) else idx + 1
                name = str(row[name_col]).strip() if name_col else ""
                popularity_map.setdefault(code, {"code": code, "name": name})["em_rank"] = rank
                if rank <= 30:
                    top_list.append({"platform": "东方财富", "rank": rank, "code": code, "name": name})
    except Exception as exc:
        logger.debug("东财人气榜失败: %s", exc)

    xq_ok = False
    try:
        df_xq = ak.stock_hot_follow_xq(symbol="最热门")
        if isinstance(df_xq, pd.DataFrame) and not df_xq.empty:
            xq_ok = True
            code_col = next((c for c in df_xq.columns if "代码" in c), None)
            name_col = next((c for c in df_xq.columns if "简称" in c or "名称" in c), None)
            for idx, row in df_xq.head(100).iterrows():
                code = normalize_stock_code(row[code_col]) if code_col else ""
                if not code:
                    continue
                rank = idx + 1
                name = str(row[name_col]).strip() if name_col else ""
                popularity_map.setdefault(code, {"code": code, "name": name})["xq_rank"] = rank
                if rank <= 30:
                    top_list.append({"platform": "雪球", "rank": rank, "code": code, "name": name})
    except Exception as exc:
        logger.debug("雪球人气榜失败: %s", exc)

    if not em_ok and not xq_ok:
        raise RuntimeError("东财与雪球人气榜均抓取失败")

    return {"popularity_map": popularity_map, "top_list": top_list}


def fetch_social_hotsearch(timeout_sec: int = 15) -> List[Dict[str, Any]]:
    hot_items: List[Dict[str, Any]] = []
    api_base = os.getenv("HOTSEARCH_API_BASE", "").rstrip("/")

    if api_base:
        endpoints = [
            ("微博热搜", f"{api_base}/weibo"),
            ("抖音热榜", f"{api_base}/douyin"),
            ("小红书热榜", f"{api_base}/xiaohongshu"),
        ]
        for platform, url in endpoints:
            try:
                resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=min(timeout_sec, 10))
                resp.raise_for_status()
                data = resp.json().get("data", [])
                for idx, entry in enumerate(data[:30], start=1):
                    title = str(entry.get("title") or entry.get("word") or "").strip()
                    if title:
                        hot_items.append({"platform": platform, "rank": idx, "keyword": title})
            except Exception as exc:
                logger.debug("聚合热榜 %s 失败: %s", platform, exc)

    if not hot_items:
        try:
            resp = requests.get(
                "https://weibo.com/ajax/side/hotSearch",
                headers={**DEFAULT_HEADERS, "Referer": "https://weibo.com/"},
                timeout=min(timeout_sec, 10),
            )
            resp.raise_for_status()
            realtime = resp.json().get("data", {}).get("realtime", [])
            for idx, entry in enumerate(realtime[:40], start=1):
                word = str(entry.get("word") or entry.get("note") or "").strip()
                if word:
                    hot_items.append({"platform": "微博热搜", "rank": idx, "keyword": word})
        except Exception as exc:
            raise RuntimeError(f"社交热搜接口不可用: {exc}") from exc

    if not hot_items:
        raise RuntimeError("社交热搜返回为空")
    return hot_items


def fetch_candidate_evidence(
    code: str,
    name: str,
    market_announcements: List[Dict[str, str]],
    timeout_sec: int = 12,
) -> Dict[str, Any]:
    """为单只候选股补充硬逻辑证据（个股公告 + 互动易问答 + 个股财经新闻）。"""
    evidence: Dict[str, Any] = {
        "notices": [n for n in market_announcements if n.get("code") == code][:5],
        "hudongyi": [],
        "news": [],
    }

    try:
        df_news = _run_with_timeout_and_retry(
            lambda: ak.stock_news_em(symbol=code),
            timeout_sec=timeout_sec,
            max_retries=1,
            label=f"news_{code}",
        )
        if isinstance(df_news, pd.DataFrame) and not df_news.empty:
            t_col = next((c for c in df_news.columns if "标题" in c), None)
            c_col = next((c for c in df_news.columns if "内容" in c), t_col)
            u_col = next((c for c in df_news.columns if "链接" in c), None)
            d_col = next((c for c in df_news.columns if "时间" in c), None)
            for _, row in df_news.head(5).iterrows():
                evidence["news"].append(
                    {
                        "title": str(row[t_col])[:100] if t_col else "",
                        "summary": str(row[c_col])[:180] if c_col else "",
                        "url": str(row[u_col]) if u_col else "",
                        "time": str(row[d_col]) if d_col else "",
                    }
                )
    except Exception as exc:
        logger.debug("个股新闻抓取失败 %s(%s): %s", name, code, exc)

    try:
        df_irm = _run_with_timeout_and_retry(
            lambda: ak.stock_irm_cninfo(symbol=code),
            timeout_sec=timeout_sec,
            max_retries=1,
            label=f"irm_{code}",
        )
        if isinstance(df_irm, pd.DataFrame) and not df_irm.empty:
            q_col = next((c for c in df_irm.columns if "问题" in c), None)
            a_col = next((c for c in df_irm.columns if "回复" in c or "回答" in c), None)
            for _, row in df_irm.head(3).iterrows():
                q_text = str(row[q_col])[:100] if q_col else ""
                a_text = str(row[a_col])[:160] if a_col else ""
                if a_text and a_text != "nan":
                    evidence["hudongyi"].append({"q": q_text, "a": a_text})
    except Exception as exc:
        logger.debug("互动易抓取失败 %s(%s): %s", name, code, exc)

    return evidence


SOURCE_HANDLERS: Dict[str, Callable[[int], Any]] = {
    "official_newspapers": fetch_official_newspapers,
    "finance_wires": fetch_finance_wires,
    "announcements": fetch_announcements,
    "vertical_kols": fetch_vertical_kols,
    "stock_popularity": fetch_stock_popularity,
    "social_hotsearch": fetch_social_hotsearch,
}


def collect_all_sources(config: Dict[str, Any]) -> Dict[str, Any]:
    ft_cfg = config.get("sources_fault_tolerance", {})
    timeout_sec = int(ft_cfg.get("request_timeout_sec", 15))
    max_retries = int(ft_cfg.get("max_retries", 2))
    continue_on_fail = bool(ft_cfg.get("continue_on_source_failure", True))
    source_defs = ft_cfg.get("sources", [])

    collected: Dict[str, Any] = {
        "collected_at": now_bjt().strftime("%Y-%m-%d %H:%M:%S"),
        "sources": {},
        "degraded_sources": [],
        "popularity_map": {},
        "social_keywords": [],
    }

    for src in source_defs:
        src_id = src["id"]
        src_name = src.get("name", src_id)
        required = bool(src.get("required", False))
        handler = SOURCE_HANDLERS.get(src_id)
        if not handler:
            continue

        logger.info("开始抓取信源: %s (%s)", src_name, src_id)
        try:
            data = _run_with_timeout_and_retry(
                lambda h=handler: h(timeout_sec),
                timeout_sec=timeout_sec,
                max_retries=max_retries,
                label=src_id,
            )
            if src_id == "stock_popularity":
                collected["sources"][src_id] = data.get("top_list", [])
                collected["popularity_map"] = data.get("popularity_map", {})
                logger.info("信源 [%s] 成功，覆盖 %d 只人气股", src_name, len(collected["popularity_map"]))
            elif src_id == "social_hotsearch":
                collected["sources"][src_id] = data
                collected["social_keywords"] = [x["keyword"] for x in data]
                logger.info("信源 [%s] 成功，获取 %d 条热搜", src_name, len(data))
            else:
                collected["sources"][src_id] = data
                logger.info("信源 [%s] 成功，获取 %d 条内容", src_name, len(data))
        except Exception as exc:
            logger.error("信源 [%s] 抓取失败（已降级隔离）: %s", src_name, exc)
            collected["sources"][src_id] = []
            collected["degraded_sources"].append(
                {"id": src_id, "name": src_name, "error": str(exc)[:160]}
            )
            if required and not continue_on_fail:
                raise

    return collected


if __name__ == "__main__":
    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    res = collect_all_sources(cfg)
    print(
        json.dumps(
            {
                "collected_at": res["collected_at"],
                "counts": {k: len(v) for k, v in res["sources"].items()},
                "degraded_sources": res["degraded_sources"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
