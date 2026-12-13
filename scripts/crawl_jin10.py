"""金十数据（jin10.com）7x24 快讯与宏观公布值公开接口采集器。

采集最近可用历史窗口（金十公开接口通常保留约 3 天历史），自动解析：
- 普通快讯（type=0）：记录 published_at、is_red（important==1）、raw_text；
- 宏观数据公布（type=1）：额外提取 actual / consensus / previous / importance_star；
并严格按 Phase 1 的 9 列防泄露 Schema 落盘为 Parquet 至 data/raw/jin10_raw/，支持增量去重合并。
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_data_path
from src.ingest.jin10_ingest import validate_jin10_dataframe

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _clean_text(raw: str | None) -> str:
    if not raw:
        return ""
    return _HTML_TAG_RE.sub("", str(raw)).strip()


def _parse_float(val: object) -> float:
    if val is None or val == "":
        return np.nan
    s = str(val).strip().replace("%", "").replace(",", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def crawl_jin10_flash(max_pages: int = 80, sleep_sec: float = 0.2) -> pd.DataFrame:
    """分页爬取金十公开 7x24 快讯接口（直至无更多历史或达到 max_pages）。"""
    sess = requests.Session()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "x-app-id": "bVBF4FyRTn5NJF5n",
        "x-version": "1.0.0",
    }
    url = "https://flash-api.jin10.com/get_flash_list"
    scraped_utc = pd.Timestamp.now(tz="UTC")

    records: list[dict] = []
    seen_ids: set[str] = set()
    max_time: str | None = None

    for _ in range(max_pages):
        params: dict[str, str] = {"channel": "-8200", "vip": "1"}
        if max_time:
            params["max_time"] = max_time
        resp = sess.get(url, params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        items = resp.json().get("data", [])
        if not items:
            break

        new_in_page = 0
        for item in items:
            item_id = str(item.get("id", ""))
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            new_in_page += 1

            t_str = item.get("time")
            if not t_str:
                continue
            # 金十接口返回北京时区（Asia/Shanghai），严格转为 UTC
            pub_utc = pd.Timestamp(t_str).tz_localize("Asia/Shanghai").tz_convert("UTC")
            data_obj = item.get("data") or {}
            item_type = int(item.get("type", 0))
            is_red = bool(int(item.get("important", 0)) == 1)

            if item_type == 1:
                # 宏观数据公布
                star = int(data_obj.get("star") or 0)
                actual = _parse_float(data_obj.get("actual"))
                consensus = _parse_float(data_obj.get("consensus"))
                previous = _parse_float(data_obj.get("previous"))
                name = _clean_text(data_obj.get("name") or data_obj.get("country") or "")
                raw_text = f"[数据] {name} 公布:{data_obj.get('actual')} 预期:{data_obj.get('consensus')} 前值:{data_obj.get('previous')}"
                ev_time = pub_utc  # 历史快讯流未单独提供预定时间时保守对齐公布时刻
            else:
                star = 4 if is_red else 0
                actual = np.nan
                consensus = np.nan
                previous = np.nan
                raw_text = _clean_text(data_obj.get("content") or data_obj.get("title") or "")
                ev_time = pd.NaT

            records.append(
                {
                    "scraped_at": scraped_utc,
                    "event_time": ev_time,
                    "published_at": pub_utc,
                    "importance_star": star,
                    "is_red": is_red,
                    "actual": actual,
                    "consensus": consensus,
                    "previous": previous,
                    "raw_text": raw_text,
                    "jin10_id": item_id,
                }
            )

        last_time = items[-1].get("time")
        if not last_time or last_time == max_time or new_in_page == 0:
            break
        max_time = last_time
        time.sleep(sleep_sec)

    raw_df = pd.DataFrame(records)
    if raw_df.empty:
        return validate_jin10_dataframe(
            pd.DataFrame(
                columns=[
                    "scraped_at", "event_time", "published_at", "importance_star",
                    "is_red", "actual", "consensus", "previous", "raw_text",
                ]
            )
        )
    return validate_jin10_dataframe(raw_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="增量爬取金十 7x24 快讯并落盘至 data/raw/jin10_raw/")
    parser.add_argument("--config", default="configs/default_15m.yaml")
    parser.add_argument("--max-pages", type=int, default=60)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = resolve_data_path(cfg, "raw_jin10")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "jin10_flash_archive.parquet"

    new_df = crawl_jin10_flash(max_pages=args.max_pages)
    if out_path.exists():
        old_df = pd.read_parquet(out_path)
        merged = pd.concat([old_df, new_df], ignore_index=True)
        if "jin10_id" in merged.columns:
            merged = merged.drop_duplicates(subset=["jin10_id"], keep="last")
        else:
            merged = merged.drop_duplicates(subset=["published_at", "raw_text"], keep="last")
        merged = merged.sort_values("published_at").reset_index(drop=True)
    else:
        merged = new_df.sort_values("published_at").reset_index(drop=True)

    merged.to_parquet(out_path, index=False)
    red_cnt = int(merged["is_red"].sum())
    data_cnt = int(merged["actual"].notna().sum())
    print(
        f"[金十采集完成] 累计 {len(merged)} 条 (标红: {red_cnt} | 含宏观数据公布: {data_cnt}) | "
        f"UTC 范围: {merged['published_at'].min()} -> {merged['published_at'].max()} | "
        f"落盘: {out_path}"
    )


if __name__ == "__main__":
    main()
