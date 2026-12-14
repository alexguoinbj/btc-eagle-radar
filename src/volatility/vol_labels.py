"""未来 H 窗口多定义波动宽度（总振幅、单边最大偏离、向上/向下触碰）标签生成器。"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.etl.schema import PRIMARY_KEY


def threshold_tag(tau: float) -> str:
    """将浮点阈值转为规范列名后缀，如 0.005 -> '0p5pct', 0.02 -> '2pct'。"""
    pct = tau * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"{int(round(pct))}pct"
    return f"{pct:g}".replace(".", "p") + "pct"


def build_volatility_labels(
    df: pd.DataFrame,
    horizon_bars: int,
    thresholds: Iterable[float],
) -> pd.DataFrame:
    """为宽表每一行 t 计算未来 [t+1, t+horizon_bars] 的连续波动幅度与多阈值二值事件标签。

    防泄露保证：
    - 严格使用 [t+1, t+horizon_bars] 的 high/low 相对于第 t 根收盘价 close[t] 计算；
    - 尾部不足 horizon_bars 的行全部置为 NaN，严禁参与训练或评估。
    """
    if horizon_bars <= 0:
        raise ValueError(f"horizon_bars 必须大于 0，实际: {horizon_bars}")

    n = len(df)
    highs = df["high"].to_numpy(dtype="float64")
    lows = df["low"].to_numpy(dtype="float64")
    closes = df["close"].to_numpy(dtype="float64")

    fut_range = np.full(n, np.nan, dtype="float64")
    fut_up = np.full(n, np.nan, dtype="float64")
    fut_down = np.full(n, np.nan, dtype="float64")
    fut_exc = np.full(n, np.nan, dtype="float64")

    max_t = n - horizon_bars
    if max_t > 0:
        # 向量化构造未来 [t+1, t+horizon_bars] 的 rolling max(high) 与 min(low)
        h_s = pd.Series(highs)
        l_s = pd.Series(lows)
        max_h = h_s.iloc[::-1].rolling(window=horizon_bars, min_periods=horizon_bars).max().iloc[::-1].shift(-1).to_numpy()
        min_l = l_s.iloc[::-1].rolling(window=horizon_bars, min_periods=horizon_bars).min().iloc[::-1].shift(-1).to_numpy()

        valid = np.isfinite(closes) & (closes > 0.0) & np.isfinite(max_h) & np.isfinite(min_l)
        fut_range[valid] = np.maximum(0.0, (max_h[valid] - min_l[valid]) / closes[valid])
        fut_up[valid] = np.maximum(0.0, (max_h[valid] - closes[valid]) / closes[valid])
        fut_down[valid] = np.maximum(0.0, (closes[valid] - min_l[valid]) / closes[valid])
        fut_exc[valid] = np.maximum(fut_up[valid], fut_down[valid])

    out: dict[str, object] = {
        PRIMARY_KEY: pd.to_datetime(df[PRIMARY_KEY], utc=True).reset_index(drop=True),
        "fut_range_pct": fut_range,
        "fut_excursion_pct": fut_exc,
        "fut_up_pct": fut_up,
        "fut_down_pct": fut_down,
    }

    metric_arrays = {
        "range": fut_range,
        "excursion": fut_exc,
        "up": fut_up,
        "down": fut_down,
    }

    for tau in sorted(float(x) for x in thresholds):
        tag = threshold_tag(tau)
        for m_name, arr in metric_arrays.items():
            lbl = np.full(n, np.nan, dtype="float64")
            ok = np.isfinite(arr)
            lbl[ok] = (arr[ok] >= tau).astype("float64")
            out[f"y_{m_name}_ge_{tag}"] = lbl

    return pd.DataFrame(out)
