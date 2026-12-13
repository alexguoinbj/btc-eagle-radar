"""华尔街见闻（Wallstreetcn）双频道 7x24 历史快讯采集器。

采集频道：
1. `blockchain-channel`：BTC、加密货币、SEC 监管、ETF 资金流、涉币重要人物讲话；
2. `global-channel`：美联储/鲍威尔讲话、CPI/非农/利率政策、关税与地缘重磅。

严格按 Phase 1 的 9 列防泄露 Schema 标准化为 UTC 并落盘至 data/raw/jin10_raw/，
支持按天数（默认 60 天 = 过去 2 个月）翻页回溯及增量去重。
"""

from __future__ import annotations

import argparse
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


def crawl_channel(
    channel: str,
    cutoff_unix: int,
    limit: int = 100,
    sleep_sec: float = 0.12,
    max_pages: int = 400,
) -> list[dict]:
    """按 cursor 翻页拉取指定频道直至早于 cutoff_unix。"""
    sess = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    url = "https://api-one-wscn.awtmt.com/apiv1/content/lives"
    scraped_utc = pd.Timestamp.now(tz="UTC")

    rows: list[dict] = []
    seen_ids: set[int] = set()
    cursor: str | None = None

    for page in range(1, max_pages + 1):
        params: dict[str, str | int] = {
            "channel": channel,
            "client": "pc",
            "limit": limit,
        }
        if cursor:
            params["cursor"] = cursor

        resp = sess.get(url, params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") or {}
        items = data.get("items") or []
        if not items:
            break

        reached_cutoff = False
        for it in items:
            item_id = int(it.get("id", 0))
            disp_ts = int(it.get("display_time", 0))
            if disp_ts <= 0:
                continue
            if disp_ts < cutoff_unix:
                reached_cutoff = True
                continue
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)

            score = int(it.get("score") or 1)
            is_red = score >= 2
            star = 5 if score >= 3 else (4 if score == 2 else 1)
            title = (it.get("title") or "").strip()
            body = (it.get("content_text") or "").strip()
            raw_text = f"【{title}】{body}" if title and title not in body else (body or title)

            pub_utc = pd.Timestamp(disp_ts, unit="s", tz="UTC")
            rows.append(
                {
                    "scraped_at": scraped_utc,
                    "event_time": pd.NaT,  # 快讯流无预定日程时间，严格保持与 published_at 分离
                    "published_at": pub_utc,
                    "importance_star": star,
                    "is_red": is_red,
                    "actual": np.nan,
                    "consensus": np.nan,
                    "previous": np.nan,
                    "raw_text": raw_text,
                    "source": f"wscn:{channel}",
                    "wscn_id": item_id,
                    "wscn_score": score,
                }
            )

        if page == 1 or page % 25 == 0 or reached_cutoff:
            oldest = pd.Timestamp(int(items[-1].get("display_time", 0)), unit="s", tz="UTC")
            print(
                f"  [{channel}] Page {page} | 累计 {len(rows)} 条 | 当前页最老: {oldest.strftime('%Y-%m-%d %H:%M')} UTC",
                flush=True,
            )

        if reached_cutoff:
            break

        next_cursor = data.get("next_cursor")
        if not next_cursor or str(next_cursor) == str(cursor):
            break
        cursor = str(next_cursor)
        time.sleep(sleep_sec)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="爬取华尔街见闻过去 N 天国际宏观与区块链/BTC 历史快讯")
    parser.add_argument("--config", default="configs/default_15m.yaml")
    parser.add_argument("--days", type=int, default=60, help="回溯天数（默认 60 天 = 过去 2 个月）")
    parser.add_argument(
        "--channels",
        nargs="+",
        default=["blockchain-channel", "global-channel"],
        help="要采集的频道列表",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = resolve_data_path(cfg, "raw_jin10")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "wscn_macro_crypto_archive.parquet"

    cutoff_unix = int(time.time()) - args.days * 86400
    print(
        f"开始采集华尔街见闻过去 {args.days} 天快讯（截止 {pd.Timestamp(cutoff_unix, unit='s', tz='UTC').strftime('%Y-%m-%d %H:%M')} UTC）...",
        flush=True,
    )

    all_rows: list[dict] = []
    for ch in args.channels:
        all_rows.extend(crawl_channel(ch, cutoff_unix=cutoff_unix))

    if not all_rows:
        print("未采集到任何快讯。")
        return

    df = validate_jin10_dataframe(pd.DataFrame(all_rows))
    if out_path.exists():
        old = pd.read_parquet(out_path)
        df = pd.concat([old, df], ignore_index=True)

    df = df.drop_duplicates(subset=["wscn_id"], keep="last").sort_values("published_at").reset_index(drop=True)
    df.to_parquet(out_path, index=False)

    # 统计关键词命中情况（BTC/加密、美联储/鲍威尔、特朗普/政策/关税/SEC）
    txt = df["raw_text"].fillna("")
    btc_cnt = int(txt.str.contains("比特币|BTC|加密|以太坊|虚拟货币|币安|Coinbase|SEC", regex=True).sum())
    fed_cnt = int(txt.str.contains("美联储|鲍威尔|降息|加息|CPI|非农|通胀", regex=True).sum())
    pol_cnt = int(txt.str.contains("特朗普|关税|白宫|证监会|监管|法案|央行", regex=True).sum())
    red_cnt = int(df["is_red"].sum())

    print(
        f"\n[华尔街见闻采集完成] 总计 {len(df)} 条（标红重磅: {red_cnt}）\n"
        f"  时间范围(UTC): {df['published_at'].min()} -> {df['published_at'].max()}\n"
        f"  主题统计 | BTC/加密相关: {btc_cnt} 条 | 美联储/宏观数据: {fed_cnt} 条 | 政策/重要人物讲话: {pol_cnt} 条\n"
        f"  落盘路径: {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
