"""Chronos-3 窄表切片器（严格 <= 10 个业务特征列，防泄露对齐）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.etl.build_feature_store import interval_to_timedelta
from src.etl.schema import PRIMARY_KEY

MAX_NARROW_FEATURE_COLS = 10


@dataclass(frozen=True)
class NarrowSlice:
    """单个推理切点 t 的窄表输入包。"""

    item_id: str
    cutoff_timestamp: pd.Timestamp
    cutoff_close: float
    context_df: pd.DataFrame
    future_df: pd.DataFrame


def get_narrow_column_contract(cfg: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    """读取并校验 Chronos-3 窄表列契约（目标 1 + 历史协变量 5 + 未来已知协变量 4 <= 10 列）。"""
    c3_cfg = cfg["chronos3"]
    if c3_cfg.get("use_text", False):
        raise ValueError("契约违规：Chronos-3 必须强制关闭 text 引导。")

    target_col = str(c3_cfg["target_column"])
    hist_covs = list(c3_cfg["historical_covariates"])
    future_covs = list(c3_cfg["future_covariates"])

    all_feature_cols = [target_col] + hist_covs + future_covs
    if len(set(all_feature_cols)) != len(all_feature_cols):
        raise ValueError(f"窄表特征列存在重复: {all_feature_cols}")
    if len(all_feature_cols) > MAX_NARROW_FEATURE_COLS:
        raise ValueError(
            f"窄表特征列数 ({len(all_feature_cols)}) 超过上限 {MAX_NARROW_FEATURE_COLS}，严禁喂入宽表！"
        )
    if len(future_covs) != 4:
        raise ValueError(f"future_df 必须严格包含 4 列确定性未来已知特征，实际: {future_covs}")
    return target_col, hist_covs, future_covs


def build_narrow_slice(
    master_df: pd.DataFrame,
    cutoff_idx: int,
    cfg: dict[str, Any],
    item_id: str | None = None,
) -> NarrowSlice:
    """为宽表中第 cutoff_idx 行（时刻 t）构造严格因果的 context_df 与 future_df。

    契约保证：
    - context_df 覆盖 [t - context_length + 1, t]，最大时间戳严格等于 t。
    - future_df 覆盖 [t + 1, t + prediction_length]，严格仅含 item_id, timestamp + 4 列未来已知特征。
    """
    target_col, hist_covs, future_covs = get_narrow_column_contract(cfg)
    context_len = int(cfg["time"]["context_length"])
    pred_len = int(cfg["time"]["prediction_length"])
    bar_delta = interval_to_timedelta(cfg["time"]["interval"])

    if cutoff_idx < context_len - 1:
        raise ValueError(
            f"切点索引 {cutoff_idx} 历史长度不足 context_length={context_len}。"
        )
    if cutoff_idx + pred_len >= len(master_df):
        raise ValueError(
            f"切点索引 {cutoff_idx} 缺少后续 {pred_len} 根 K 线用于构造回测 future_df。"
        )

    ctx_start = cutoff_idx - context_len + 1
    ctx_slice = master_df.iloc[ctx_start : cutoff_idx + 1]
    fut_slice = master_df.iloc[cutoff_idx + 1 : cutoff_idx + 1 + pred_len]

    cutoff_ts = pd.Timestamp(ctx_slice[PRIMARY_KEY].iloc[-1])
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    else:
        cutoff_ts = cutoff_ts.tz_convert("UTC")

    expected_fut_start = cutoff_ts + bar_delta
    expected_fut_end = cutoff_ts + bar_delta * pred_len
    actual_fut_start = pd.Timestamp(fut_slice[PRIMARY_KEY].iloc[0]).tz_convert("UTC")
    actual_fut_end = pd.Timestamp(fut_slice[PRIMARY_KEY].iloc[-1]).tz_convert("UTC")
    if actual_fut_start != expected_fut_start or actual_fut_end != expected_fut_end:
        raise ValueError(
            f"future_df 时间轴不连续: 期望 [{expected_fut_start}, {expected_fut_end}], "
            f"实际 [{actual_fut_start}, {actual_fut_end}]"
        )

    uid = item_id or cutoff_ts.strftime("%Y%m%dT%H%M%SZ")

    ctx_cols = [PRIMARY_KEY, target_col] + hist_covs + future_covs
    context_df = ctx_slice[ctx_cols].copy()
    context_df.insert(0, "item_id", uid)
    # Chronos 输入不允许极端 NaN 阻断前向，仅对上下文内做有限前向填充（严禁 bfill），首部残留冷启动 NaN 填 0
    for c in hist_covs + future_covs:
        context_df[c] = pd.to_numeric(context_df[c], errors="coerce").ffill().fillna(0.0)
    context_df[target_col] = pd.to_numeric(context_df[target_col], errors="coerce").ffill()
    if context_df[target_col].isna().any():
        raise ValueError(f"切点 {cutoff_ts} 的目标列 {target_col} 在上下文开头存在 NaN。")

    fut_cols = [PRIMARY_KEY] + future_covs
    future_df = fut_slice[fut_cols].copy()
    future_df.insert(0, "item_id", uid)
    for c in future_covs:
        future_df[c] = pd.to_numeric(future_df[c], errors="coerce").ffill().fillna(0.0)

    cutoff_close = float(ctx_slice["close"].iloc[-1])
    return NarrowSlice(
        item_id=uid,
        cutoff_timestamp=cutoff_ts,
        cutoff_close=cutoff_close,
        context_df=context_df.reset_index(drop=True),
        future_df=future_df.reset_index(drop=True),
    )


def build_batch_slices(
    master_df: pd.DataFrame,
    cutoff_indices: list[int],
    cfg: dict[str, Any],
) -> tuple[list[NarrowSlice], pd.DataFrame, pd.DataFrame]:
    """将多个切点打包为单次批量推理所需的合并 context_df 与 future_df。"""
    slices = [build_narrow_slice(master_df, idx, cfg) for idx in cutoff_indices]
    batch_ctx = pd.concat([s.context_df for s in slices], ignore_index=True)
    batch_fut = pd.concat([s.future_df for s in slices], ignore_index=True)
    return slices, batch_ctx, batch_fut
