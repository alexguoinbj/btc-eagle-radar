"""多宽度波动率超越概率的样本外校准质量诊断（Brier Score、BSS、AUC、ECE 与可靠性分桶表）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.volatility.vol_labels import threshold_tag


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> tuple[float, list[dict[str, Any]]]:
    """计算预期校准误差 ECE 及分桶可靠性表（预测概率 vs 实际发生率）。"""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    buckets: list[dict[str, Any]] = []

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        avg_p = float(y_prob[mask].mean())
        emp_rate = float(y_true[mask].mean())
        ece += (cnt / n) * abs(avg_p - emp_rate)
        buckets.append(
            {
                "bin": f"{int(lo*100)}%-{int(hi*100)}%",
                "count": cnt,
                "pred_mean": round(avg_p, 4),
                "actual_rate": round(emp_rate, 4),
                "gap": round(avg_p - emp_rate, 4),
            }
        )
    return float(ece), buckets


def evaluate_probability_calibration(
    oof_df: pd.DataFrame,
    metrics: list[str],
    thresholds: list[float],
    n_bins: int = 5,
) -> dict[str, Any]:
    """对 OOF 多宽度波动率预测结果执行全面概率校准评估。"""
    sorted_ths = sorted(float(x) for x in thresholds)
    summary_rows: list[dict[str, Any]] = []
    reliability_tables: dict[str, list[dict[str, Any]]] = {}

    for m_name in metrics:
        for tau in sorted_ths:
            tag = threshold_tag(tau)
            y_col = f"y_{m_name}_ge_{tag}"
            p_col = f"prob_{m_name}_ge_{tag}"
            if y_col not in oof_df.columns or p_col not in oof_df.columns:
                continue

            sub = oof_df[[y_col, p_col]].dropna()
            if sub.empty:
                continue
            y = sub[y_col].to_numpy(dtype="float64")
            p = np.clip(sub[p_col].to_numpy(dtype="float64"), 0.0, 1.0)

            base_rate = float(y.mean())
            brier = float(brier_score_loss(y, p))
            brier_clim = float(np.mean((y - base_rate) ** 2))
            bss = 1.0 - (brier / brier_clim) if brier_clim > 1e-12 else 0.0

            auc: float | None = None
            if len(np.unique(y)) >= 2:
                auc = round(float(roc_auc_score(y, p)), 4)

            ece, buckets = _compute_ece(y, p, n_bins=n_bins)
            key = f"{m_name}_ge_{tag}"
            reliability_tables[key] = buckets
            summary_rows.append(
                {
                    "metric": m_name,
                    "threshold_pct": round(tau * 100.0, 2),
                    "n_samples": int(len(y)),
                    "actual_base_rate": round(base_rate, 4),
                    "pred_mean": round(float(p.mean()), 4),
                    "roc_auc": auc,
                    "brier_score": round(brier, 5),
                    "brier_skill_score": round(bss, 4),
                    "ece": round(ece, 4),
                }
            )

    return {
        "n_oof_rows": int(len(oof_df)),
        "summary": summary_rows,
        "reliability_tables": reliability_tables,
    }
