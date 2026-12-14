"""多宽度波动率超越概率估计 CLI（支持实时 1h/4h 概率预测 + 严格样本外校准回测）。"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.etl.schema import PRIMARY_KEY
from src.ingest.binance_ingest import iter_year_months
from src.volatility.vol_diagnostics import evaluate_probability_calibration
from src.volatility.vol_prob_model import VolatilityProbForecaster


def _fetch_okx_recent_candles(inst_id: str, total_bars: int = 8640, bar: str = "15m") -> pd.DataFrame:
    """分页拉取 OKX 最新已闭合（confirm == '1'）15m K 线。"""
    session = requests.Session()
    rows: list[list[str]] = []
    seen: set[int] = set()
    after: str | None = None
    max_pages = (total_bars // 100) + 10

    for page in range(max_pages):
        if page == 0:
            url = "https://www.okx.com/api/v5/market/candles"
            params = {"instId": inst_id, "bar": bar, "limit": "100"}
        else:
            url = "https://www.okx.com/api/v5/market/history-candles"
            params = {"instId": inst_id, "bar": bar, "limit": "100", "after": after}

        r = session.get(url, params=params, timeout=15)
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            break
        for item in data:
            if str(item[8]) != "1":
                continue
            ts_ms = int(item[0])
            if ts_ms not in seen:
                seen.add(ts_ms)
                rows.append(item)
        after = data[-1][0]
        if len(rows) >= total_bars:
            break
        time.sleep(0.05)

    df = pd.DataFrame(
        rows,
        columns=["open_ts_ms", "open", "high", "low", "close", "vol", "vol_ccy", "vol_quote", "confirm"],
    )
    df["open_ts_ms"] = df["open_ts_ms"].astype("int64")
    for c in ["open", "high", "low", "close", "vol", "vol_quote"]:
        df[c] = df[c].astype("float64")
    df[PRIMARY_KEY] = pd.to_datetime(df["open_ts_ms"], unit="ms", utc=True) + pd.Timedelta(minutes=15)
    return df.sort_values(PRIMARY_KEY).drop_duplicates(PRIMARY_KEY).reset_index(drop=True)


def _fetch_okx_funding(inst_id: str = "BTC-USDT-SWAP", pages: int = 4) -> pd.DataFrame:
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
        time.sleep(0.05)
    if not rows:
        return pd.DataFrame(columns=["funding_ts", "funding_rate"])
    df = pd.DataFrame(rows)
    df["funding_ts"] = pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms", utc=True)
    df["funding_rate"] = df["fundingRate"].astype("float64")
    return df[["funding_ts", "funding_rate"]].sort_values("funding_ts").drop_duplicates("funding_ts")


def build_live_master_df(days: int = 85) -> pd.DataFrame:
    """从 OKX 实时拉取最近 N 天 15m 永续+现货+资金费率并构建因果特征表。"""
    total_bars = days * 96 + 128
    print(f"正在拉取 OKX 最近 {days} 天（约 {total_bars} 根）BTC-USDT 15m 闭合 K 线...", flush=True)
    perp = _fetch_okx_recent_candles("BTC-USDT-SWAP", total_bars=total_bars)
    spot = _fetch_okx_recent_candles("BTC-USDT", total_bars=total_bars)
    funding = _fetch_okx_funding("BTC-USDT-SWAP", pages=4)

    grid = pd.date_range(start=perp[PRIMARY_KEY].min(), end=perp[PRIMARY_KEY].max(), freq="15min", tz="UTC")
    p = perp.set_index(PRIMARY_KEY).reindex(grid).ffill(limit=8)
    s = spot.set_index(PRIMARY_KEY).reindex(grid).ffill(limit=8)

    df = pd.DataFrame(index=grid)
    df.index.name = PRIMARY_KEY
    for c in ["open", "high", "low", "close"]:
        df[c] = p[c].astype("float64")
    df["volume"] = p["vol"].fillna(0.0).astype("float64")
    df["quote_volume"] = p["vol_quote"].fillna(0.0).astype("float64")

    close_safe = df["close"].where(df["close"] > 0.0)
    df["hl_range_pct"] = (df["high"] - df["low"]) / df["open"].where(df["open"] > 0.0)
    df["log_return_1"] = np.log(close_safe / close_safe.shift(1))
    df["log_return_4"] = np.log(close_safe / close_safe.shift(4))
    df["log_return_16"] = np.log(close_safe / close_safe.shift(16))

    vol_mean = df["volume"].rolling(32, min_periods=32).mean()
    vol_std = df["volume"].rolling(32, min_periods=32).std(ddof=0)
    df["vol_zscore_32"] = ((df["volume"] - vol_mean) / vol_std).mask(vol_std <= 1e-12, 0.0)

    spot_c = s["close"].where(s["close"] > 0.0)
    df["perp_spot_basis"] = (df["close"] - spot_c) / spot_c
    b_mean = df["perp_spot_basis"].rolling(96, min_periods=96).mean()
    b_std = df["perp_spot_basis"].rolling(96, min_periods=96).std(ddof=0)
    df["basis_zscore_96"] = ((df["perp_spot_basis"] - b_mean) / b_std).mask(b_std <= 1e-12, 0.0)

    f_aligned = pd.merge_asof(
        pd.DataFrame({PRIMARY_KEY: grid}),
        funding,
        left_on=PRIMARY_KEY,
        right_on="funding_ts",
        direction="backward",
    )
    df["funding_rate"] = f_aligned["funding_rate"].ffill().fillna(0.0).to_numpy(dtype="float64")

    prev_c = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    df["atr_14_pct"] = tr.rolling(14, min_periods=14).mean() / close_safe
    df["rv_16"] = np.sqrt((df["log_return_1"] ** 2).rolling(16, min_periods=16).sum())
    df["dist_to_high_96"] = (df["close"] - df["high"].rolling(96, min_periods=96).max()) / close_safe
    df["dist_to_low_96"] = (df["close"] - df["low"].rolling(96, min_periods=96).min()) / close_safe

    mins = grid.hour * 60 + grid.minute
    df["is_us_session"] = ((mins >= 13 * 60 + 30) & (mins <= 20 * 60)).astype("int8")
    df["is_weekend"] = (grid.dayofweek >= 5).astype("int8")
    m_arr = mins.to_numpy(dtype="float64")
    m2f = np.full(len(m_arr), np.inf)
    for sm in [0.0, 480.0, 960.0, 1440.0]:
        diff = sm - m_arr
        m2f = np.minimum(m2f, np.where(diff >= 0.0, diff, np.inf))
    df["mins_to_funding"] = m2f
    return df.reset_index()


def _render_report_md(
    live_outputs: dict[str, dict[str, Any]],
    diag_outputs: dict[str, dict[str, Any]],
) -> str:
    lines: list[str] = [
        "# BTC 超短线（1h / 4h）多宽度波动率超越概率报告",
        "",
    ]

    if live_outputs:
        first = next(iter(live_outputs.values()))
        lines.extend(
            [
                f"- **最新闭合时间（北京时间）**：`{first['timestamp_bjt']}`（UTC `{first['timestamp_utc']}`）",
                f"- **基准收盘价**：`{first['close']:.2f} USDT`",
                "",
                "## 一、此刻实时未来波动宽度概率表",
                "",
            ]
        )
        for h_name, info in live_outputs.items():
            lines.append(f"### 未来 {h_name}（{info['horizon_bars']} 根 15m K 线）")
            lines.append("")
            lines.append("| 波动宽度 ≥ | 对应上下目标价 | 高低总振幅概率 (`Range`) | 单边最大偏离概率 (`Excursion`) | 向上触碰 (`Up`) | 向下触碰 (`Down`) | 近期历史平均 (`Range` / `Exc`) |")
            lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for row in info["curve"]:
                lines.append(
                    f"| **{row['threshold_pct']:g}%** | `{row['down_price']:.0f}` ~ `{row['up_price']:.0f}` | "
                    f"**{row['prob_range']*100:.1f}%** | **{row['prob_excursion']*100:.1f}%** | "
                    f"{row['prob_up']*100:.1f}% | {row['prob_down']*100:.1f}% | "
                    f"{row['base_range']*100:.1f}% / {row['base_excursion']*100:.1f}% |"
                )
            lines.append("")

    if diag_outputs:
        lines.extend(["## 二、样本外概率校准回测验收（Purged Walk-Forward）", ""])
        for h_name, diag in diag_outputs.items():
            lines.append(f"### 未来 {h_name} 样本外校准指标（OOF 样本数：`{diag['n_oof_rows']}`）")
            lines.append("")
            lines.append("| 波动定义 | 宽度 ≥ | 实际发生率 | 平均预测概率 | ROC-AUC | Brier Skill (BSS) | 校准误差 (ECE) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for r in diag["summary"]:
                auc_s = f"{r['roc_auc']:.3f}" if r["roc_auc"] is not None else "N/A"
                lines.append(
                    f"| {r['metric']} | {r['threshold_pct']:g}% | {r['actual_base_rate']*100:.1f}% | "
                    f"{r['pred_mean']*100:.1f}% | **{auc_s}** | {r['brier_skill_score']:+.3f} | {r['ece']*100:.2f}% |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def cmd_live(args: argparse.Namespace) -> None:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    fetch_days = args.days if args.with_backtest else max(50, int(cfg["modeling"].get("train_days", 45)) + 5)
    master = build_live_master_df(days=fetch_days)
    forecaster = VolatilityProbForecaster(cfg)

    live_outputs: dict[str, dict[str, Any]] = {}
    diag_outputs: dict[str, dict[str, Any]] = {}

    for h_name, h_bars in cfg["volatility"]["horizons"].items():
        if args.with_backtest:
            print(f">>> 计算未来 {h_name} ({h_bars} bars) 样本外校准回测与实时概率...", flush=True)
            oof_df, _ = forecaster.fit_predict_oof(master, horizon_bars=int(h_bars))
            diag_outputs[h_name] = evaluate_probability_calibration(
                oof_df, cfg["volatility"]["metrics"], cfg["volatility"]["thresholds"]
            )
        else:
            print(f">>> 计算此刻未来 {h_name} ({h_bars} bars) 实时上升/下降/振幅概率...", flush=True)
        live_outputs[h_name] = forecaster.predict_latest(master, horizon_bars=int(h_bars))

    report_md = _render_report_md(live_outputs, diag_outputs)
    out_dir = Path(cfg["project"]["base_dir"]) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "vol_prob_live_report.md"
    json_path = out_dir / "vol_prob_live_report.json"
    md_path.write_text(report_md, encoding="utf-8")
    json_path.write_text(
        json.dumps({"live": live_outputs, "diagnostics": diag_outputs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[OK] 报告已保存至: {md_path}")
    print("\n" + report_md)


def cmd_backtest(args: argparse.Namespace) -> None:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    fs_dir = Path(args.base_dir or cfg["project"]["base_dir"]) / "feature_store"
    interval = cfg["time"]["interval"]
    months = iter_year_months(args.start_month, args.end_month)
    frames = [pd.read_parquet(fs_dir / f"master_{interval}_{ym}.parquet") for ym in months]
    master = pd.concat(frames, ignore_index=True).sort_values(PRIMARY_KEY).reset_index(drop=True)

    forecaster = VolatilityProbForecaster(cfg)
    diag_outputs: dict[str, dict[str, Any]] = {}
    for h_name, h_bars in cfg["volatility"]["horizons"].items():
        oof_df, _ = forecaster.fit_predict_oof(master, horizon_bars=int(h_bars))
        diag_outputs[h_name] = evaluate_probability_calibration(
            oof_df, cfg["volatility"]["metrics"], cfg["volatility"]["thresholds"]
        )

    report_md = _render_report_md({}, diag_outputs)
    out_dir = Path(args.base_dir or cfg["project"]["base_dir"]) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"vol_prob_backtest_{args.start_month}_to_{args.end_month}.md"
    md_path.write_text(report_md, encoding="utf-8")
    print(f"[OK] 校准回测报告已保存至: {md_path}")
    print("\n" + report_md)


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC 多宽度波动率超越概率估计 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_live = sub.add_parser("live", help="拉取 OKX 最新行情并输出实时 1h/4h 上升/下降/振幅概率表")
    p_live.add_argument("--config", default="configs/volatility_prob.yaml")
    p_live.add_argument("--days", type=int, default=85, help="开启 --with-backtest 时拉取的历史天数（默认 85 天）")
    p_live.add_argument("--with-backtest", action="store_true", help="同时重跑样本外校准回测（耗时更长）")
    p_live.set_defaults(func=cmd_live)

    p_bt = sub.add_parser("backtest", help="基于本地 feature_store 宽表运行波动率概率校准回测")
    p_bt.add_argument("--config", default="configs/volatility_prob.yaml")
    p_bt.add_argument("--base-dir", default=None)
    p_bt.add_argument("--start-month", required=True)
    p_bt.add_argument("--end-month", required=True)
    p_bt.set_defaults(func=cmd_backtest)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
