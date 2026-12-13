"""实时多周期（15m / 1h / 2h / 4h / 12h / 24h）做多与做空扣费盈利概率预测脚本。

完全在本地运行（无需 GPU）：
1. 读取本地过去 12 个月历史 15m 永续 K 线 + 资金费率；
2. 从 OKX 公开接口拉取截至此刻最新已闭合 15m K 线并拼接至最新时刻；
3. 对每个未来时间窗口 h，分别训练扣费后做多盈利（net_long > 0）与做空盈利（net_short > 0）的概率模型，
   并用最近 30 天样本外数据验证校准；
4. 输出此时此刻（当前时间点）做多 / 做空在未来各时间段内的扣费盈利概率。
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fetch_okx_latest_15m(total_bars: int = 1200) -> tuple[pd.DataFrame, float, pd.Timestamp]:
    """拉取 OKX 最新 BTC-USDT-SWAP 15m K 线（返回已闭合历史表 + 当前实时最新价）。"""
    sess = requests.Session()
    rows: list[list[str]] = []
    seen: set[int] = set()
    after: str | None = None
    live_price = np.nan
    live_ts = pd.Timestamp.now(tz="UTC")

    for page in range(20):
        if page == 0:
            url = "https://www.okx.com/api/v5/market/candles"
            params = {"instId": "BTC-USDT-SWAP", "bar": "15m", "limit": "100"}
        else:
            url = "https://www.okx.com/api/v5/market/history-candles"
            params = {"instId": "BTC-USDT-SWAP", "bar": "15m", "limit": "100", "after": after}
        r = sess.get(url, params=params, timeout=15)
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            break
        for idx, item in enumerate(data):
            ts_ms = int(item[0])
            confirm = str(item[8])
            if page == 0 and idx == 0:
                live_price = float(item[4])
                live_ts = pd.Timestamp.now(tz="UTC")
            if confirm != "1":
                continue
            if ts_ms not in seen:
                seen.add(ts_ms)
                rows.append(item)
        after = data[-1][0]
        if len(rows) >= total_bars:
            break
        time.sleep(0.06)

    df = pd.DataFrame(
        rows,
        columns=["open_ts_ms", "open", "high", "low", "close", "volume", "vol_ccy", "quote_volume", "confirm"],
    )
    df["open_ts_ms"] = df["open_ts_ms"].astype("int64")
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[c] = df[c].astype("float64")
    df["timestamp"] = pd.to_datetime(df["open_ts_ms"], unit="ms", utc=True) + pd.Timedelta(minutes=15)
    df = df[["timestamp", "open", "high", "low", "close", "volume", "quote_volume"]].sort_values("timestamp").reset_index(drop=True)
    return df, live_price, live_ts


def load_combined_15m_history(raw_klines_dir: Path, live_df: pd.DataFrame) -> pd.DataFrame:
    """拼接本地过去 12 个月历史 15m K 线与最新实时 K 线（严格去重排序）。"""
    files = sorted(raw_klines_dir.glob("perp_BTCUSDT_15m_202*.parquet"))
    frames = []
    for f in files:
        d = pd.read_parquet(f)
        d["timestamp"] = pd.to_datetime(d["open_time_utc"], utc=True) + pd.Timedelta(minutes=15)
        frames.append(d[["timestamp", "open", "high", "low", "close", "volume", "quote_volume"]])
    frames.append(live_df)
    full = pd.concat(frames, ignore_index=True)
    full["timestamp"] = pd.to_datetime(full["timestamp"], utc=True)
    full = full.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    return full


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """构造严格因果多周期技术与波动率特征（全部使用 <= t 数据）。"""
    w = df.copy()
    close = w["close"]
    w["hl_range_pct"] = (w["high"] - w["low"]) / w["open"].replace(0, np.nan)
    w["body_pct"] = (w["close"] - w["open"]) / w["open"].replace(0, np.nan)
    w["log_ret_1"] = np.log(close / close.shift(1))
    w["log_ret_4"] = np.log(close / close.shift(4))
    w["log_ret_16"] = np.log(close / close.shift(16))
    w["log_ret_48"] = np.log(close / close.shift(48))
    w["log_ret_96"] = np.log(close / close.shift(96))

    # 波动率与压缩度
    w["rv_16"] = np.sqrt((w["log_ret_1"] ** 2).rolling(16, min_periods=16).sum())
    w["rv_96"] = np.sqrt((w["log_ret_1"] ** 2).rolling(96, min_periods=96).sum())
    w["rv_ratio_16_96"] = w["rv_16"] / w["rv_96"].replace(0, np.nan)
    w["rv_16_pctrank_7d"] = w["rv_16"].rolling(672, min_periods=96).rank(pct=True)

    # 均线偏离与趋势
    for span in [16, 48, 192, 480]:
        ema = close.ewm(span=span, adjust=False).mean()
        w[f"dist_ema_{span}"] = (close - ema) / ema

    # RSI(14) on 15m and 1h-equiv (56)
    for n in [14, 56]:
        d = close.diff()
        up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
        rs = up / dn.replace(0, np.nan)
        w[f"rsi_{n}"] = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)

    # 相对高低点位置（24h=96, 6.7d=640）
    for win in [96, 640]:
        hh = w["high"].rolling(win, min_periods=win).max()
        ll = w["low"].rolling(win, min_periods=win).min()
        w[f"pos_in_range_{win}"] = (close - ll) / (hh - ll).replace(0, np.nan)
        w[f"dist_high_{win}"] = (close - hh) / close
        w[f"dist_low_{win}"] = (close - ll) / close

    # 成交量异动
    v_mean = w["volume"].rolling(32, min_periods=32).mean()
    v_std = w["volume"].rolling(32, min_periods=32).std(ddof=0)
    w["vol_z_32"] = ((w["volume"] - v_mean) / v_std.replace(0, np.nan)).fillna(0.0)

    # 时段周期特征
    w["hour_utc"] = w["timestamp"].dt.hour.astype("float64")
    w["is_us_session"] = ((w["hour_utc"] >= 13) & (w["hour_utc"] <= 20)).astype("float64")
    w["is_weekend"] = (w["timestamp"].dt.dayofweek >= 5).astype("float64")

    feat_cols = [
        "hl_range_pct", "body_pct",
        "log_ret_1", "log_ret_4", "log_ret_16", "log_ret_48", "log_ret_96",
        "rv_16", "rv_96", "rv_ratio_16_96", "rv_16_pctrank_7d",
        "dist_ema_16", "dist_ema_48", "dist_ema_192", "dist_ema_480",
        "rsi_14", "rsi_56",
        "pos_in_range_96", "dist_high_96", "dist_low_96",
        "pos_in_range_640", "dist_high_640", "dist_low_640",
        "vol_z_32", "hour_utc", "is_us_session", "is_weekend",
    ]
    return w, feat_cols


def main() -> None:
    parser = argparse.ArgumentParser(description="实时预测此刻做多/做空在未来各时间段内的扣费盈利概率")
    parser.add_argument("--friction", type=float, default=0.0016, help="双边总摩擦成本（默认 Taker 0.16%）")
    args = parser.parse_args()

    live_df, live_price, live_ts = fetch_okx_latest_15m(total_bars=1200)
    full = load_combined_15m_history(PROJECT_ROOT / "data" / "raw" / "binance_klines", live_df)
    feat_df, feat_cols = build_features(full)

    latest_row = feat_df.iloc[-1:]
    cutoff_ts = pd.Timestamp(latest_row["timestamp"].iloc[0])
    cutoff_close = float(latest_row["close"].iloc[0])

    # 4H 唐奇安 40/20 状态
    df4h = full.set_index("timestamp").resample("4h", label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()
    hh40 = float(df4h["high"].iloc[-41:-1].max())
    ll40 = float(df4h["low"].iloc[-41:-1].min())
    hh20 = float(df4h["high"].iloc[-21:-1].max())
    ll20 = float(df4h["low"].iloc[-21:-1].min())

    horizons = [
        ("15m", 1),
        ("1h", 4),
        ("2h", 8),
        ("4h", 16),
        ("12h", 48),
        ("24h", 96),
    ]

    x_live = latest_row[feat_cols].astype("float64")
    horizon_outputs = []

    for h_name, h_bars in horizons:
        # 严格 t+1 open 入场 -> t+h close 结算
        entry_open = feat_df["open"].shift(-1)
        exit_close = feat_df["close"].shift(-h_bars)
        fwd_ret = (exit_close - entry_open) / entry_open

        y_long = (fwd_ret > args.friction).astype("float64")
        y_short = (-fwd_ret > args.friction).astype("float64")

        # 去掉开头冷启动 672 行与尾部无标签行
        valid = fwd_ret.notna() & (feat_df.index >= 672)
        sub_x = feat_df.loc[valid, feat_cols].astype("float64").reset_index(drop=True)
        yl = y_long.loc[valid].to_numpy()
        ys = y_short.loc[valid].to_numpy()
        r_vals = fwd_ret.loc[valid].to_numpy()

        # 严格时间切分：最后 30 天（2880 根）做验证与早停（留 h_bars 隔离带）
        val_len = 2880
        tr_end = len(sub_x) - val_len - max(h_bars, 16)
        va_start = tr_end + max(h_bars, 16)

        params = dict(
            objective="binary",
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=100,
            subsample=0.8,
            colsample_bytree=0.8,
            n_estimators=400,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

        # 做多盈利概率模型
        ml = lgb.LGBMClassifier(**params)
        ml.fit(
            sub_x.iloc[:tr_end], yl[:tr_end].astype(int),
            eval_set=[(sub_x.iloc[va_start:], yl[va_start:].astype(int))],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
        )
        p_long_now = float(ml.predict_proba(x_live)[0, 1])
        val_pl = ml.predict_proba(sub_x.iloc[va_start:])[:, 1]
        brier_l = float(np.mean((val_pl - yl[va_start:]) ** 2))

        # 做空盈利概率模型
        ms = lgb.LGBMClassifier(**params)
        ms.fit(
            sub_x.iloc[:tr_end], ys[:tr_end].astype(int),
            eval_set=[(sub_x.iloc[va_start:], ys[va_start:].astype(int))],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
        )
        p_short_now = float(ms.predict_proba(x_live)[0, 1])
        val_ps = ms.predict_proba(sub_x.iloc[va_start:])[:, 1]
        brier_s = float(np.mean((val_ps - ys[va_start:]) ** 2))

        # 同时计算近 1 年同类历史样本中，纯方向涨/跌基准概率与平均波动幅度
        base_long_win = float(yl.mean())
        base_short_win = float(ys.mean())
        avg_abs_move = float(np.mean(np.abs(r_vals)))

        horizon_outputs.append(
            {
                "horizon": h_name,
                "long_win_prob_pct": round(p_long_now * 100.0, 1),
                "short_win_prob_pct": round(p_short_now * 100.0, 1),
                "no_profit_zone_pct": round(max(0.0, (1.0 - p_long_now - p_short_now) * 100.0), 1),
                "base_long_win_pct": round(base_long_win * 100.0, 1),
                "base_short_win_pct": round(base_short_win * 100.0, 1),
                "avg_abs_move_pct": round(avg_abs_move * 100.0, 2),
                "val_brier_long": round(brier_l, 4),
                "val_brier_short": round(brier_s, 4),
            }
        )

    report = {
        "query_time_bjt": live_ts.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M:%S"),
        "latest_closed_15m_bjt": cutoff_ts.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M"),
        "live_price": round(live_price, 2),
        "latest_closed_close": round(cutoff_close, 2),
        "friction_assumption_pct": round(args.friction * 100.0, 2),
        "donchian_4h_40_20": {
            "breakout_long_above": round(hh40, 2),
            "breakout_short_below": round(ll40, 2),
            "exit_long_below_20": round(ll20, 2),
            "exit_short_above_20": round(hh20, 2),
        },
        "probabilities": horizon_outputs,
    }
    print("LIVE_WIN_PROB_BEGIN")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("LIVE_WIN_PROB_END")


if __name__ == "__main__":
    main()
