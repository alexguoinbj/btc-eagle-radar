"""实时拉取截至此刻最新 4096 根 BTC-USDT 15m 闭合 K 线，并用 Chronos-3 预测未来 4 小时逐 15m 价格与 1h/4h 极值。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chronos_runner.runner import select_torch_dtype


def fetch_okx_candles(inst_id: str, total_bars: int = 4120, bar: str = "15m") -> pd.DataFrame:
    """分页拉取 OKX 最新已闭合（confirm == '1'）15m K 线。"""
    session = requests.Session()
    rows: list[list[str]] = []
    seen_ts: set[int] = set()
    after: str | None = None

    # 第一页从 /market/candles 拿最新实时数据，后续页从 /market/history-candles 往前翻
    for page in range(60):
        if page == 0:
            url = "https://www.okx.com/api/v5/market/candles"
            params = {"instId": inst_id, "bar": bar, "limit": "100"}
        else:
            url = "https://www.okx.com/api/v5/market/history-candles"
            params = {"instId": inst_id, "bar": bar, "limit": "100", "after": after}

        resp = session.get(url, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data", [])
        if not data:
            break

        for item in data:
            ts_ms = int(item[0])
            confirm = str(item[8])
            if confirm != "1":
                continue  # 严格跳过尚未闭合的当根 K 线
            if ts_ms not in seen_ts:
                seen_ts.add(ts_ms)
                rows.append(item)

        after = data[-1][0]
        if len(rows) >= total_bars:
            break
        time.sleep(0.08)

    df = pd.DataFrame(
        rows,
        columns=["open_ts_ms", "open", "high", "low", "close", "vol", "vol_ccy", "vol_quote", "confirm"],
    )
    df["open_ts_ms"] = df["open_ts_ms"].astype("int64")
    for c in ["open", "high", "low", "close", "vol", "vol_quote"]:
        df[c] = df[c].astype("float64")
    df["timestamp"] = pd.to_datetime(df["open_ts_ms"], unit="ms", utc=True) + pd.Timedelta(minutes=15)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    return df


def fetch_okx_funding_history(inst_id: str = "BTC-USDT-SWAP", pages: int = 3) -> pd.DataFrame:
    session = requests.Session()
    rows: list[dict] = []
    after: str | None = None
    for _ in range(pages):
        params = {"instId": inst_id, "limit": "100"}
        if after:
            params["after"] = after
        r = session.get("https://www.okx.com/api/v5/public/funding-rate-history", params=params, timeout=15)
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            break
        rows.extend(data)
        after = data[-1]["fundingTime"]
        time.sleep(0.08)
    if not rows:
        return pd.DataFrame(columns=["funding_ts", "funding_rate"])
    df = pd.DataFrame(rows)
    df["funding_ts"] = pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms", utc=True)
    df["funding_rate"] = df["fundingRate"].astype("float64")
    return df[["funding_ts", "funding_rate"]].sort_values("funding_ts").drop_duplicates("funding_ts")


def _build_time_covs(ts_index: pd.DatetimeIndex) -> pd.DataFrame:
    mins_of_day = ts_index.hour * 60 + ts_index.minute
    is_us = ((mins_of_day >= 13 * 60 + 30) & (mins_of_day <= 20 * 60)).astype("float64")
    is_wknd = (ts_index.dayofweek >= 5).astype("float64")
    arr = mins_of_day.to_numpy(dtype="float64")
    m2f = np.full(len(arr), np.inf, dtype="float64")
    for sm in [0.0, 480.0, 960.0, 1440.0]:
        diff = sm - arr
        m2f = np.minimum(m2f, np.where(diff >= 0.0, diff, np.inf))
    return pd.DataFrame(
        {
            "is_us_session": is_us,
            "is_weekend": is_wknd,
            "mins_to_funding": m2f,
        },
        index=ts_index,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="实时预测未来 4 小时每 15m BTC 价格与 1h/4h 极值")
    parser.add_argument("--model-name", default="amazon/chronos-3-base")
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--out-json", default="data/reports/live_forecast_4h.json")
    args = parser.parse_args()

    print(f"拉取 OKX 最新 {args.context_length} 根已闭合 15m BTC-USDT-SWAP 与现货 K 线...", flush=True)
    perp = fetch_okx_candles("BTC-USDT-SWAP", total_bars=args.context_length + 32)
    spot = fetch_okx_candles("BTC-USDT", total_bars=args.context_length + 32)
    funding = fetch_okx_funding_history("BTC-USDT-SWAP", pages=2)

    grid = pd.date_range(end=perp["timestamp"].max(), periods=args.context_length, freq="15min", tz="UTC")
    p_aligned = perp.set_index("timestamp").reindex(grid).ffill()
    s_aligned = spot.set_index("timestamp").reindex(grid).ffill()

    ctx = pd.DataFrame(index=grid)
    ctx.index.name = "timestamp"
    ctx["close"] = p_aligned["close"]
    ctx["hl_range_pct"] = (p_aligned["high"] - p_aligned["low"]) / p_aligned["open"]
    ctx["perp_spot_basis"] = (p_aligned["close"] - s_aligned["close"]) / s_aligned["close"]

    # 对齐资金费率（严格 backward）
    f_merged = pd.merge_asof(
        pd.DataFrame({"timestamp": grid}),
        funding,
        left_on="timestamp",
        right_on="funding_ts",
        direction="backward",
    )
    ctx["funding_rate"] = f_merged["funding_rate"].ffill().fillna(0.0).to_numpy(dtype="float64")

    time_covs = _build_time_covs(grid)
    ctx = pd.concat([ctx, time_covs], axis=1).reset_index()
    ctx.insert(0, "item_id", "BTCUSDT_LIVE")
    for c in ["hl_range_pct", "perp_spot_basis", "funding_rate"]:
        ctx[c] = ctx[c].ffill().fillna(0.0)

    cutoff_ts = pd.Timestamp(ctx["timestamp"].iloc[-1])
    cutoff_close = float(ctx["close"].iloc[-1])
    recent_high_1h = float(p_aligned["high"].iloc[-4:].max())
    recent_low_1h = float(p_aligned["low"].iloc[-4:].min())
    recent_rv_16 = float(np.sqrt((np.log(p_aligned["close"] / p_aligned["close"].shift(1)) ** 2).iloc[-16:].sum()))

    # 构造未来 16 步（4 小时）与未来 4 步（1 小时）确定性 future_df
    fut_grid_16 = pd.date_range(start=cutoff_ts + pd.Timedelta(minutes=15), periods=16, freq="15min", tz="UTC")
    fut_16 = _build_time_covs(fut_grid_16).reset_index().rename(columns={"index": "timestamp"})
    fut_16.insert(0, "item_id", "BTCUSDT_LIVE")

    # Chronos-3 要求 tz-naive UTC
    ctx_naive = ctx.copy()
    ctx_naive["timestamp"] = ctx_naive["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    fut_16_naive = fut_16.copy()
    fut_16_naive["timestamp"] = fut_16_naive["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    fut_4_naive = fut_16_naive.iloc[:4].copy()

    device, dtype = select_torch_dtype()
    print(f"加载模型 {args.model_name} | device={device} | dtype={dtype} ...", flush=True)
    from chronos import Chronos3Pipeline

    pipeline = Chronos3Pipeline.from_pretrained(args.model_name, device_map=device, dtype=dtype)

    q_levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    agg_q = [0.10, 0.25, 0.50, 0.75, 0.90]

    t0 = time.perf_counter()
    path_16 = pipeline.predict_df(
        df=ctx_naive, future_df=fut_16_naive, prediction_length=16,
        quantile_levels=q_levels, id_column="item_id", timestamp_column="timestamp",
        target="close", cross_learning=False,
    )
    max_16 = pipeline.predict_df(
        df=ctx_naive, future_df=fut_16_naive, prediction_length=16,
        quantile_levels=agg_q, id_column="item_id", timestamp_column="timestamp",
        target="close", aggregation="max", cross_learning=False,
    )
    min_16 = pipeline.predict_df(
        df=ctx_naive, future_df=fut_16_naive, prediction_length=16,
        quantile_levels=agg_q, id_column="item_id", timestamp_column="timestamp",
        target="close", aggregation="min", cross_learning=False,
    )
    max_4 = pipeline.predict_df(
        df=ctx_naive, future_df=fut_4_naive, prediction_length=4,
        quantile_levels=agg_q, id_column="item_id", timestamp_column="timestamp",
        target="close", aggregation="max", cross_learning=False,
    )
    min_4 = pipeline.predict_df(
        df=ctx_naive, future_df=fut_4_naive, prediction_length=4,
        quantile_levels=agg_q, id_column="item_id", timestamp_column="timestamp",
        target="close", aggregation="min", cross_learning=False,
    )
    elapsed = time.perf_counter() - t0

    def _q(df_in: pd.DataFrame, val: float) -> float:
        for k in [str(val), f"{val:.2f}", f"{val:.1f}"]:
            if k in df_in.columns:
                return float(df_in[k].iloc[0])
        raise KeyError(val)

    path_16 = path_16.sort_values("timestamp").reset_index(drop=True)
    steps = []
    for i, row in path_16.iterrows():
        ts_utc = pd.Timestamp(row["timestamp"]).tz_localize("UTC")
        ts_bjt = ts_utc.tz_convert("Asia/Shanghai")
        q10 = float(row["0.1"])
        q25 = float(row["0.25"])
        q50 = float(row["0.5"])
        q75 = float(row["0.75"])
        q90 = float(row["0.9"])
        steps.append(
            {
                "step": i + 1,
                "horizon_min": (i + 1) * 15,
                "time_utc": ts_utc.strftime("%Y-%m-%d %H:%M"),
                "time_bjt": ts_bjt.strftime("%Y-%m-%d %H:%M"),
                "q10": round(q10, 2),
                "q25": round(q25, 2),
                "q50": round(q50, 2),
                "q75": round(q75, 2),
                "q90": round(q90, 2),
                "q50_chg_pct": round((q50 - cutoff_close) / cutoff_close * 100.0, 3),
                "band80_pct": round((q90 - q10) / cutoff_close * 100.0, 3),
            }
        )

    result = {
        "model_name": args.model_name,
        "device": device,
        "dtype": str(dtype),
        "infer_seconds": round(elapsed, 2),
        "cutoff_utc": cutoff_ts.strftime("%Y-%m-%d %H:%M"),
        "cutoff_bjt": cutoff_ts.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M"),
        "cutoff_close": round(cutoff_close, 2),
        "recent_1h_high": round(recent_high_1h, 2),
        "recent_1h_low": round(recent_low_1h, 2),
        "recent_rv_16_pct": round(recent_rv_16 * 100.0, 3),
        "latest_funding_rate": round(float(ctx["funding_rate"].iloc[-1]), 6),
        "latest_perp_spot_basis_pct": round(float(ctx["perp_spot_basis"].iloc[-1]) * 100.0, 4),
        "agg_1h": {
            "max_q50": round(_q(max_4, 0.5), 2),
            "max_q90": round(_q(max_4, 0.9), 2),
            "min_q50": round(_q(min_4, 0.5), 2),
            "min_q10": round(_q(min_4, 0.1), 2),
        },
        "agg_4h": {
            "max_q50": round(_q(max_16, 0.5), 2),
            "max_q90": round(_q(max_16, 0.9), 2),
            "min_q50": round(_q(min_16, 0.5), 2),
            "min_q10": round(_q(min_16, 0.1), 2),
        },
        "steps_16": steps,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("LIVE_FORECAST_JSON_BEGIN")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("LIVE_FORECAST_JSON_END")


if __name__ == "__main__":
    main()
