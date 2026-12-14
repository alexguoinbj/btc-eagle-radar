"""过去 1 年（2025-12 至 2026-12）多宽度波动率超越概率 Purged Walk-Forward 样本外校准回测。"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingest.binance_ingest import iter_year_months
from src.volatility.vol_diagnostics import evaluate_probability_calibration
from src.volatility.vol_prob_model import VolatilityProbForecaster


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "volatility_prob.yaml").read_text(encoding="utf-8"))
    cfg["modeling"]["train_days"] = 60
    cfg["modeling"]["test_days"] = 14
    cfg["modeling"]["purge_gap_bars"] = 16

    months = iter_year_months("2025-12", "2026-12")
    frames = [pd.read_parquet(PROJECT_ROOT / f"data/feature_store/master_15m_{ym}.parquet") for ym in months]
    master = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    print(
        f"1年宽表加载完成: {len(master)} 行 | 价格区间: {master.low.min():.1f} ~ {master.high.max():.1f}",
        flush=True,
    )

    forecaster = VolatilityProbForecaster(cfg)
    ths = cfg["volatility"]["thresholds"]
    metrics = cfg["volatility"]["metrics"]

    all_diag: dict = {}
    monthly_tables: dict = {}

    for h_name, h_bars in [("1h", 4), ("4h", 16)]:
        print(f">>> 正在运行 {h_name} 过去 1 年 Purged Walk-Forward 校准回测...", flush=True)
        oof_df, _ = forecaster.fit_predict_oof(master, horizon_bars=h_bars)
        diag = evaluate_probability_calibration(oof_df, metrics, ths, n_bins=5)
        all_diag[h_name] = diag

        key_col = ("y_range_ge_1pct", "prob_range_ge_1pct") if h_name == "1h" else ("y_range_ge_2pct", "prob_range_ge_2pct")
        tmp = oof_df[["timestamp", key_col[0], key_col[1]]].dropna().copy()
        tmp["month"] = pd.to_datetime(tmp["timestamp"], utc=True).dt.strftime("%Y-%m")
        m_rows = []
        for ym, g in tmp.groupby("month", sort=True):
            y = g[key_col[0]].to_numpy()
            p = g[key_col[1]].to_numpy()
            auc = round(float(roc_auc_score(y, p)), 3) if len(np.unique(y)) >= 2 else None
            m_rows.append(
                {
                    "month": ym,
                    "samples": int(len(g)),
                    "actual_rate": round(float(y.mean() * 100), 1),
                    "pred_mean": round(float(p.mean() * 100), 1),
                    "auc": auc,
                }
            )
        monthly_tables[h_name] = m_rows
        print(
            f"    {h_name} 完成 | OOF 样本数: {len(oof_df)} | 覆盖: {oof_df.timestamp.min()} -> {oof_df.timestamp.max()}",
            flush=True,
        )

    low_min = f"{master.low.min():,.0f}"
    high_max = f"{master.high.max():,.0f}"
    lines = [
        "# BTC 过去 1 年（2025-12 至 2026-12）多宽度波动率超越概率样本外校准回测报告",
        "",
        f"- **全量数据**：`{len(master)}` 根 15m K 线（`2025-12-01` ~ `2026-12-12`，BTC 价格跨度 `\\${low_min}` ~ `\\${high_max}`）",
        "- **验证方式**：Purged Walk-Forward（60 天滚动训练 → 16 根 Purge Gap 隔离带 → 14 天样本外测试，共 22 折滚动，约 **30,400 个样本外切点**）",
        f"- **总耗时**：`{time.perf_counter() - t0:.1f}s`",
        "",
    ]

    for h_name in ["1h", "4h"]:
        diag = all_diag[h_name]
        lines.append(f"## {h_name} 过去 1 年样本外概率校准总表（OOF 样本数：`{diag['n_oof_rows']}`）")
        lines.append("")
        lines.append("| 波动定义 | 宽度 ≥ | 1年实际发生率 | 平均预测概率 | ROC-AUC | Brier Skill (BSS) | 校准误差 (ECE) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in diag["summary"]:
            auc_s = f"{r['roc_auc']:.3f}" if r["roc_auc"] is not None else "N/A"
            lines.append(
                f"| {r['metric']} | {r['threshold_pct']:g}% | {r['actual_base_rate']*100:.1f}% | "
                f"{r['pred_mean']*100:.1f}% | **{auc_s}** | {r['brier_skill_score']:+.3f} | {r['ece']*100:.2f}% |"
            )
        lines.append("")

    lines.append("## 核心档位校准可靠性分桶表（模型说 X% 时，过去 1 年实际发生了多少？）")
    lines.append("")
    for h_name, key, title in [
        ("1h", "range_ge_1pct", "未来 1h 总振幅 ≥ 1%"),
        ("1h", "excursion_ge_1pct", "未来 1h 单边偏离 ≥ 1%"),
        ("4h", "range_ge_2pct", "未来 4h 总振幅 ≥ 2%"),
        ("4h", "excursion_ge_2pct", "未来 4h 单边偏离 ≥ 2%"),
    ]:
        lines.append(f"### {title}")
        lines.append("| 模型预测概率分桶 | 样本数 | 模型平均预测 | 1年实际发生率 | 校准偏差 |")
        lines.append("| :---: | :---: | :---: | :---: | :---: |")
        for b in all_diag[h_name]["reliability_tables"][key]:
            lines.append(
                f"| {b['bin']} | {b['count']} | {b['pred_mean']*100:.1f}% | "
                f"**{b['actual_rate']*100:.1f}%** | {b['gap']*100:+.1f}% |"
            )
        lines.append("")

    lines.append("## 按月稳定性拆解（2026-01 ~ 2026-12）")
    lines.append("")
    lines.append("| 月份 | 1h≥1% 实际率 / 预测均值 / AUC | 4h≥2% 实际率 / 预测均值 / AUC |")
    lines.append("| :---: | :---: | :---: |")
    m1 = {x["month"]: x for x in monthly_tables["1h"]}
    m4 = {x["month"]: x for x in monthly_tables["4h"]}
    for ym in sorted(set(m1) | set(m4)):
        a = m1.get(ym, {})
        b = m4.get(ym, {})
        s1 = f"{a.get('actual_rate', '-')}% / {a.get('pred_mean', '-')}% / **{a.get('auc', '-')}**"
        s4 = f"{b.get('actual_rate', '-')}% / {b.get('pred_mean', '-')}% / **{b.get('auc', '-')}**"
        lines.append(f"| {ym} | {s1} | {s4} |")

    out_md = PROJECT_ROOT / "data" / "reports" / "vol_prob_backtest_1y.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] 1年校准回测报告已保存: {out_md}", flush=True)


if __name__ == "__main__":
    main()
