import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from data_sources import normalize_stock_code, now_bjt

DATA_DIR = ROOT_DIR / "data"
SIGNALS_PATH = DATA_DIR / "signals.json"
CURATED_PATH = DATA_DIR / "curated.json"


def _load(path: Path, default: Any) -> Any:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def _save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def add_pick(code: str, note: str) -> None:
    norm_code = normalize_stock_code(code)
    if not norm_code:
        raise ValueError(f"无效股票代码: {code}")

    signals = _load(SIGNALS_PATH, {})
    pool: List[Dict[str, Any]] = (
        signals.get("ambush_picks", [])
        + signals.get("all_evaluated", [])
        + signals.get("history_picks", [])
    )
    found = next((x for x in pool if x.get("code") == norm_code), None)
    if not found:
        print(f"未在 data/signals.json 中找到 {norm_code}，请先运行主程序或确认代码。")
        sys.exit(1)

    curated = _load(CURATED_PATH, {"updated_at": "", "note": "", "items": []})
    items: List[Dict[str, Any]] = [x for x in curated.get("items", []) if x.get("code") != norm_code]

    entry = dict(found)
    entry["manual_note"] = note.strip()
    entry["curated_at"] = now_bjt().strftime("%Y-%m-%d %H:%M")
    items.insert(0, entry)

    curated["updated_at"] = now_bjt().strftime("%Y-%m-%d %H:%M:%S")
    curated["items"] = items
    _save(CURATED_PATH, curated)
    print(f"已将 {entry.get('name', '')}({norm_code}) 加入人工复核精选池（共 {len(items)} 只）。")


def remove_pick(code: str) -> None:
    norm_code = normalize_stock_code(code)
    curated = _load(CURATED_PATH, {"updated_at": "", "note": "", "items": []})
    before = len(curated.get("items", []))
    curated["items"] = [x for x in curated.get("items", []) if x.get("code") != norm_code]
    curated["updated_at"] = now_bjt().strftime("%Y-%m-%d %H:%M:%S")
    _save(CURATED_PATH, curated)
    print(f"操作完成：原有 {before} 只，当前 {len(curated['items'])} 只。")


def list_picks() -> None:
    curated = _load(CURATED_PATH, {"items": []})
    items = curated.get("items", [])
    if not items:
        print("人工复核精选池为空。")
        return
    for idx, x in enumerate(items, start=1):
        print(f"{idx}. {x.get('name')}({x.get('code')}) | {x.get('curated_at', '')} | 备注: {x.get('manual_note', '')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="管理人工复核精选池 (data/curated.json)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="将 signals.json 中的标的加入人工精选")
    p_add.add_argument("code", help="6位股票代码")
    p_add.add_argument("note", help="人工复核备注（用引号包裹）")

    p_rm = sub.add_parser("remove", help="从人工精选移除标的")
    p_rm.add_argument("code", help="6位股票代码")

    sub.add_parser("list", help="查看当前人工精选列表")

    args = parser.parse_args()
    if args.cmd == "add":
        add_pick(args.code, args.note)
    elif args.cmd == "remove":
        remove_pick(args.code)
    elif args.cmd == "list":
        list_picks()


if __name__ == "__main__":
    main()
