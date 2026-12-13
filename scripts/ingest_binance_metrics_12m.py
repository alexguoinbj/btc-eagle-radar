"""批量采集币安永续合约 12 个月（2025-12 至 2026-11）公开 metrics 微观结构数据。

数据源：https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/
包含字段（原始 5m 级别，聚合成 1H/4H 后落盘）：
- sum_open_interest / sum_open_interest_value（未平仓合约量 OI）
- count_toptrader_long_short_ratio（大户持仓账户多空比）
- sum_toptrader_long_short_ratio（大户持仓量多空比）
- count_long_short_ratio（全网多空人数比）
- sum_taker_long_short_vol_ratio（主动吃单买卖量比）

严格防泄露：每条 5m 记录的时间戳均为该 5m 结束快照，聚合为 4H 时只取 <= bar_close_time_utc 的最后一条有效值。
"""

from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "data" / "raw" / "binance_oi" / "metrics_BTCUSDT_12m_1h.parquet"
BASE_URL = "https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT"


def _fetch_one_day(day_str: str) -> pd.DataFrame | None:
    url = f"{BASE_URL}/BTCUSDT-metrics-{day_str}.zip"
    for _ in range(3):
        try:
            resp = requests.get(url, timeout=12)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_name = zf.namelist()[0]
                with zf.open(csv_name) as f:
                    df = pd.read_csv(f)
            if df.empty:
                return None
            df["create_time"] = pd.to_datetime(df["create_time"], utc=True)
            num_cols = [
                "sum_open_interest",
                "sum_open_interest_value",
                "count_toptrader_long_short_ratio",
                "sum_toptrader_long_short_ratio",
                "count_long_short_ratio",
                "sum_taker_long_short_vol_ratio",
            ]
            for c in num_cols:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            # 降采样为 1H（保留每小时末 OI 与大户比，主动买卖比取 1H 均值），显著压缩体积且保持 4H 精度
            df = df.set_index("create_time").sort_index()
            agg = {
                "sum_open_interest": "last",
                "sum_open_interest_value": "last",
                "count_toptrader_long_short_ratio": "last",
                "sum_toptrader_long_short_ratio": "last",
                "count_long_short_ratio": "last",
                "sum_taker_long_short_vol_ratio": "mean",
            }
            hourly = df.resample("1h", label="right", closed="right").agg(agg).dropna(how="all").reset_index()
            hourly = hourly.rename(columns={"create_time": "close_time_utc"})
            return hourly
        except Exception:  # noqa: BLE001
            continue
    return None


def main() -> None:
    days = pd.date_range("2025-12-01", "2026-11-30", freq="D")
    day_strs = [d.strftime("%Y-%m-%d") for d in days]
    print(f"开始并发拉取 Binance BTCUSDT metrics ({len(day_strs)} 天)...", flush=True)

    frames: list[pd.DataFrame] = []
    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(_fetch_one_day, ds): ds for ds in day_strs}
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res is not None and not res.empty:
                frames.append(res)
                ok_cnt += 1
            if idx % 60 == 0 or idx == len(day_strs):
                print(f"  进度: {idx}/{len(day_strs)} 天 | 成功 {ok_cnt} 天", flush=True)

    if not frames:
        raise RuntimeError("未能下载到任何 Binance metrics 数据")

    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values("close_time_utc").drop_duplicates("close_time_utc", keep="last").reset_index(drop=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(OUT_PATH, index=False)
    print(f"完成！共保存 {len(full)} 行 1H 合约指标至 {OUT_PATH}", flush=True)
    print(f"时间覆盖: {full['close_time_utc'].iloc[0]} ~ {full['close_time_utc'].iloc[-1]}", flush=True)


if __name__ == "__main__":
    main()
