"""Chronos-3 样本外校准诊断评估：WQL、80%/90% 分位带覆盖率与极值不被击穿率。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.chronos_runner.runner import InferenceStats
from src.etl.schema import PRIMARY_KEY


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> np.ndarray:
    diff = y_true - y_pred
    return np.maximum(q * diff, (q - 1.0) * diff)


def evaluate_chronos_calibration(
    master_df: pd.DataFrame,
    c3_df: pd.DataFrame,
    horizon: int = 16,
    stats: InferenceStats | None = None,
) -> dict[str, Any]:
    """基于未来真实路径（仅用于事后评估）计算 Chronos-3 样本外校准指标。

    指标包括：
    - WQL（Weighted Quantile Loss，基于 step16 可用分位点）
    - 80% 分位带实际覆盖率：P(q10 <= close_{t+16} <= q90)
    - 90% 分位带实际覆盖率：P(q05 <= close_{t+16} <= q95)
    - c3_agg_min_q10 实盘不被击穿率：P(min_{k=1..horizon}(low_{t+k}) >= c3_agg_min_q10)
    - c3_agg_max_q90 实盘不被突破率：P(max_{k=1..horizon}(high_{t+k}) <= c3_agg_max_q90)
    """
    m = master_df[[PRIMARY_KEY, "high", "low", "close"]].copy()
    m[PRIMARY_KEY] = pd.to_datetime(m[PRIMARY_KEY], utc=True)
    m = m.sort_values(PRIMARY_KEY).reset_index(drop=True)

    # 事后诊断真值（仅评估使用，不进入任何特征）
    m["future_close_h"] = m["close"].shift(-horizon)
    # 未来 [t+1, t+horizon] 的真实最低价与最高价
    low_rev = m["low"].iloc[::-1]
    high_rev = m["high"].iloc[::-1]
    m["future_min_low_h"] = low_rev.rolling(window=horizon, min_periods=horizon).min().iloc[::-1].shift(-1)
    m["future_max_high_h"] = high_rev.rolling(window=horizon, min_periods=horizon).max().iloc[::-1].shift(-1)

    c3 = c3_df.copy()
    c3[PRIMARY_KEY] = pd.to_datetime(c3[PRIMARY_KEY], utc=True)
    joined = m.merge(c3, on=PRIMARY_KEY, how="inner")
    joined = joined.dropna(
        subset=[
            "future_close_h",
            "future_min_low_h",
            "future_max_high_h",
            "c3_step16_q10",
            "c3_step16_q50",
            "c3_step16_q90",
            "c3_agg_min_q10",
            "c3_agg_max_q90",
        ]
    )

    if joined.empty:
        return {
            "n_samples": 0,
            "wql_step16": None,
            "coverage_80_pct": None,
            "coverage_90_pct": None,
            "agg_min_q10_survival_rate": None,
            "agg_max_q90_survival_rate": None,
        }

    y_true = joined["future_close_h"].to_numpy(dtype="float64")
    denom = float(np.sum(np.abs(y_true)))

    quantile_col_map: list[tuple[float, str]] = [
        (0.10, "c3_step16_q10"),
        (0.50, "c3_step16_q50"),
        (0.90, "c3_step16_q90"),
    ]
    if "c3_step16_q05" in joined.columns and "c3_step16_q95" in joined.columns:
        if joined["c3_step16_q05"].notna().all() and joined["c3_step16_q95"].notna().all():
            quantile_col_map = [
                (0.05, "c3_step16_q05"),
                (0.10, "c3_step16_q10"),
                (0.50, "c3_step16_q50"),
                (0.90, "c3_step16_q90"),
                (0.95, "c3_step16_q95"),
            ]

    wql_per_q: list[float] = []
    for q, col in quantile_col_map:
        pred = joined[col].to_numpy(dtype="float64")
        loss = 2.0 * float(np.sum(_pinball_loss(y_true, pred, q))) / max(denom, 1e-12)
        wql_per_q.append(loss)
    wql_step16 = float(np.mean(wql_per_q))

    q10 = joined["c3_step16_q10"].to_numpy(dtype="float64")
    q90 = joined["c3_step16_q90"].to_numpy(dtype="float64")
    cov_80 = float(np.mean((y_true >= q10) & (y_true <= q90)))

    cov_90: float | None = None
    if "c3_step16_q05" in joined.columns and "c3_step16_q95" in joined.columns:
        valid90 = joined.dropna(subset=["c3_step16_q05", "c3_step16_q95"])
        if not valid90.empty:
            y90 = valid90["future_close_h"].to_numpy(dtype="float64")
            q05 = valid90["c3_step16_q05"].to_numpy(dtype="float64")
            q95 = valid90["c3_step16_q95"].to_numpy(dtype="float64")
            cov_90 = float(np.mean((y90 >= q05) & (y90 <= q95)))

    min_low = joined["future_min_low_h"].to_numpy(dtype="float64")
    max_high = joined["future_max_high_h"].to_numpy(dtype="float64")
    agg_min_q10 = joined["c3_agg_min_q10"].to_numpy(dtype="float64")
    agg_max_q90 = joined["c3_agg_max_q90"].to_numpy(dtype="float64")

    min_q10_survival = float(np.mean(min_low >= agg_min_q10))
    max_q90_survival = float(np.mean(max_high <= agg_max_q90))

    report: dict[str, Any] = {
        "n_samples": int(len(joined)),
        "wql_step16": round(wql_step16, 6),
        "coverage_80_pct": round(cov_80, 6),
        "coverage_90_pct": round(cov_90, 6) if cov_90 is not None else None,
        "agg_min_q10_survival_rate": round(min_q10_survival, 6),
        "agg_max_q90_survival_rate": round(max_q90_survival, 6),
    }

    if stats is not None:
        report["inference_perf"] = {
            "total_requested": stats.total_requested,
            "skipped_from_checkpoint": stats.skipped_from_checkpoint,
            "newly_inferred": stats.newly_inferred,
            "num_batches": stats.num_batches,
            "total_infer_seconds": round(stats.total_infer_seconds, 4),
            "avg_ms_per_sample": round(stats.avg_ms_per_sample, 2),
            "avg_sec_per_batch": round(stats.avg_sec_per_batch, 4),
            "peak_vram_mb": round(stats.peak_vram_mb, 2),
        }
    return report
