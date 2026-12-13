"""Chronos-3 三头并行极值推理引擎（精度自适应 + 断点续跑 + D 区特征提炼）。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch

from src.chronos_runner.slicer import NarrowSlice, build_batch_slices
from src.config import resolve_data_path
from src.etl.schema import PRIMARY_KEY, SECTION_D_COLUMNS

logger = logging.getLogger(__name__)


def select_torch_dtype() -> tuple[str, torch.dtype]:
    """Colab 友好型设备与精度自适应：L4/A100 (SM>=8.0) -> bfloat16, T4 (SM 7.5) -> float16, CPU -> float32。"""
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return "cuda", torch.bfloat16
        return "cuda", torch.float16
    return "cpu", torch.float32


class ChronosBackend(Protocol):
    """Chronos-3 预测后端协议，便于生产推理与单元测试 Mock 解耦。"""

    def predict_df(
        self,
        context_df: pd.DataFrame,
        future_df: pd.DataFrame,
        prediction_length: int,
        quantile_levels: list[float],
        target: str,
        aggregation: str | None = None,
    ) -> pd.DataFrame:
        ...


class Chronos3PipelineBackend:
    """封装官方 chronos-forecasting Pipeline（兼容 Chronos3Pipeline / Chronos2Pipeline）。"""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.device, self.dtype = select_torch_dtype()
        logger.info("加载 Chronos 模型: %s | device=%s | dtype=%s", model_name, self.device, self.dtype)

        import chronos  # 延迟导入，避免无 chronos 环境阻断单元测试

        pipeline_cls = getattr(chronos, "Chronos3Pipeline", None) or getattr(
            chronos, "Chronos2Pipeline", None
        )
        if pipeline_cls is None:
            raise ImportError(
                "当前 chronos-forecasting 版本未提供 Chronos3Pipeline 或 Chronos2Pipeline，请升级依赖。"
            )
        self.pipeline = pipeline_cls.from_pretrained(
            model_name,
            device_map=self.device,
            dtype=self.dtype,
        )

    def predict_df(
        self,
        context_df: pd.DataFrame,
        future_df: pd.DataFrame,
        prediction_length: int,
        quantile_levels: list[float],
        target: str,
        aggregation: str | None = None,
    ) -> pd.DataFrame:
        # chronos-forecasting 3.0.0 df_utils.normalize_df 对带时区 timestamp 会触发 object ndarray view 报错，
        # 因此在喂入 pipeline 前将 UTC 时间戳转为 tz-naive UTC datetime64[ns]，返回后再恢复 UTC。
        ctx = context_df.copy()
        fut = future_df.copy()
        if pd.api.types.is_datetime64tz_dtype(ctx[PRIMARY_KEY]):
            ctx[PRIMARY_KEY] = ctx[PRIMARY_KEY].dt.tz_convert("UTC").dt.tz_localize(None)
        if pd.api.types.is_datetime64tz_dtype(fut[PRIMARY_KEY]):
            fut[PRIMARY_KEY] = fut[PRIMARY_KEY].dt.tz_convert("UTC").dt.tz_localize(None)

        kwargs: dict[str, Any] = {
            "df": ctx,
            "future_df": fut,
            "prediction_length": prediction_length,
            "quantile_levels": quantile_levels,
            "id_column": "item_id",
            "timestamp_column": PRIMARY_KEY,
            "target": target,
            # 严禁批内跨不同时间切点 item_id 做 cross-learning，防止未来切点上下文泄露到早期切点
            "cross_learning": False,
        }
        # 强制不传 text 参数
        if aggregation is not None:
            kwargs["aggregation"] = aggregation
        out = self.pipeline.predict_df(**kwargs)
        if PRIMARY_KEY in out.columns:
            out[PRIMARY_KEY] = pd.to_datetime(out[PRIMARY_KEY], utc=True)
        return out


@dataclass
class InferenceStats:
    """记录推理耗时、处理样本数与显存峰值。"""

    total_requested: int = 0
    skipped_from_checkpoint: int = 0
    newly_inferred: int = 0
    num_batches: int = 0
    total_infer_seconds: float = 0.0
    peak_vram_mb: float = 0.0

    @property
    def avg_ms_per_sample(self) -> float:
        if self.newly_inferred <= 0:
            return 0.0
        return (self.total_infer_seconds / self.newly_inferred) * 1000.0

    @property
    def avg_sec_per_batch(self) -> float:
        if self.num_batches <= 0:
            return 0.0
        return self.total_infer_seconds / self.num_batches


def _get_quantile_col(df: pd.DataFrame, q: float) -> str:
    """兼容 chronos predict_df 返回的分位列名格式（如 '0.5' / '0.50' / 0.5）。"""
    candidates = [str(q), f"{q:.2f}", f"{q:.1f}", q]
    for c in candidates:
        if c in df.columns:
            return c
    # 兜底按浮点近似匹配
    for col in df.columns:
        try:
            if abs(float(col) - q) < 1e-6:
                return col
        except (TypeError, ValueError):
            continue
    raise KeyError(f"预测结果中未找到分位数 {q} 对应列，现有列: {list(df.columns)}")


def extract_d_section_features(
    slice_obj: NarrowSlice,
    path_pred: pd.DataFrame,
    max_pred: pd.DataFrame,
    min_pred: pd.DataFrame,
) -> dict[str, Any]:
    """从三头推理输出中提炼 D 区 15 个核心特征及诊断所需分位数。"""
    close = slice_obj.cutoff_close
    if close <= 0.0:
        raise ValueError(f"切点 {slice_obj.cutoff_timestamp} 的收盘价非法: {close}")

    path_sorted = path_pred.sort_values(PRIMARY_KEY).reset_index(drop=True)
    if len(path_sorted) < 16:
        raise ValueError(f"常规路径预测步数不足 16: 实际 {len(path_sorted)}")

    q05_col = _get_quantile_col(path_sorted, 0.05)
    q10_col = _get_quantile_col(path_sorted, 0.10)
    q50_col = _get_quantile_col(path_sorted, 0.50)
    q90_col = _get_quantile_col(path_sorted, 0.90)
    q95_col = _get_quantile_col(path_sorted, 0.95)

    step4_q50 = float(path_sorted.iloc[3][q50_col])
    step16_q05 = float(path_sorted.iloc[15][q05_col])
    step16_q10 = float(path_sorted.iloc[15][q10_col])
    step16_q50 = float(path_sorted.iloc[15][q50_col])
    step16_q90 = float(path_sorted.iloc[15][q90_col])
    step16_q95 = float(path_sorted.iloc[15][q95_col])

    # max/min 聚合头通常返回单行汇总；若返回多行则取全局 max/min 保守聚合
    max_q50 = float(max_pred[_get_quantile_col(max_pred, 0.50)].max())
    max_q90 = float(max_pred[_get_quantile_col(max_pred, 0.90)].max())
    min_q10 = float(min_pred[_get_quantile_col(min_pred, 0.10)].min())
    min_q50 = float(min_pred[_get_quantile_col(min_pred, 0.50)].min())

    upside_q50 = (max_q50 - close) / close
    downside_q10 = (close - min_q10) / close
    long_rr = upside_q50 / max(downside_q10, 1e-4)
    short_rr = ((close - min_q50) / close) / max((max_q90 - close) / close, 1e-4)
    band_width_16 = (step16_q90 - step16_q10) / close
    skew_16 = (step16_q90 - step16_q50) / max(step16_q50 - step16_q10, 1e-6)
    drift_4 = (step4_q50 - close) / close
    drift_16 = (step16_q50 - close) / close

    return {
        PRIMARY_KEY: slice_obj.cutoff_timestamp,
        "c3_step16_q10": step16_q10,
        "c3_step16_q50": step16_q50,
        "c3_step16_q90": step16_q90,
        "c3_agg_max_q50": max_q50,
        "c3_agg_max_q90": max_q90,
        "c3_agg_min_q10": min_q10,
        "c3_agg_min_q50": min_q50,
        "c3_upside_q50": upside_q50,
        "c3_downside_q10": downside_q10,
        "c3_long_rr": long_rr,
        "c3_short_rr": short_rr,
        "c3_band_width_16": band_width_16,
        "c3_skew_16": skew_16,
        "c3_drift_4": drift_4,
        "c3_drift_16": drift_16,
        # 额外保留 q05/q95 供 90% 覆盖率校准诊断使用
        "c3_step16_q05": step16_q05,
        "c3_step16_q95": step16_q95,
    }


class Chronos3Runner:
    """支持分批三头推理、断点续跑与宽表 D 区回写的推理调度器。"""

    def __init__(
        self,
        cfg: dict[str, Any],
        backend: ChronosBackend | None = None,
    ) -> None:
        self.cfg = cfg
        c3_cfg = cfg["chronos3"]
        if c3_cfg.get("use_text", False):
            raise ValueError("契约违规：chronos3.use_text 必须强制为 false。")

        self.model_name: str = c3_cfg["model_name"]
        self.target_col: str = c3_cfg["target_column"]
        self.batch_size: int = int(c3_cfg.get("batch_size", 16))
        self.checkpoint_every_n: int = int(c3_cfg.get("checkpoint_every_n", 500))
        self.prediction_length: int = int(cfg["time"]["prediction_length"])
        self.context_length: int = int(cfg["time"]["context_length"])
        self.quantile_levels: list[float] = [float(q) for q in c3_cfg["quantile_levels"]]
        self.agg_quantile_levels: list[float] = [float(q) for q in c3_cfg["agg_quantile_levels"]]

        self.checkpoint_dir: Path = resolve_data_path(cfg, "checkpoints_chronos3")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._backend = backend

    @property
    def backend(self) -> ChronosBackend:
        if self._backend is None:
            self._backend = Chronos3PipelineBackend(self.model_name)
        return self._backend

    def load_existing_checkpoints(self) -> pd.DataFrame:
        """读取 checkpoint 目录下所有已完成的推理分片并按时间戳去重。"""
        files = sorted(self.checkpoint_dir.glob("c3_ckpt_*.parquet"))
        if not files:
            return pd.DataFrame(columns=[PRIMARY_KEY] + SECTION_D_COLUMNS)
        frames = [pd.read_parquet(f) for f in files]
        merged = pd.concat(frames, ignore_index=True)
        merged[PRIMARY_KEY] = pd.to_datetime(merged[PRIMARY_KEY], utc=True)
        merged = merged.sort_values(PRIMARY_KEY).drop_duplicates(subset=[PRIMARY_KEY], keep="last")
        return merged.reset_index(drop=True)

    def _flush_checkpoint(self, rows: list[dict[str, Any]]) -> Path | None:
        if not rows:
            return None
        df = pd.DataFrame(rows)
        df[PRIMARY_KEY] = pd.to_datetime(df[PRIMARY_KEY], utc=True)
        ts_min = df[PRIMARY_KEY].min().strftime("%Y%m%dT%H%M%S")
        ts_max = df[PRIMARY_KEY].max().strftime("%Y%m%dT%H%M%S")
        existing = list(self.checkpoint_dir.glob("c3_ckpt_*.parquet"))
        seq = len(existing) + 1
        out_path = self.checkpoint_dir / f"c3_ckpt_{seq:05d}_{ts_min}_{ts_max}.parquet"
        tmp_path = out_path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(out_path)
        logger.info("[Checkpoint] 写入 %d 条推理结果 -> %s", len(df), out_path)
        return out_path

    def run_inference(
        self,
        master_df: pd.DataFrame,
        cutoff_indices: list[int] | None = None,
        stride: int = 1,
    ) -> tuple[pd.DataFrame, InferenceStats]:
        """对指定切点执行三头批量推理（自动跳过已完成 Checkpoint 切点）。"""
        if cutoff_indices is None:
            start_idx = self.context_length - 1
            end_idx = len(master_df) - self.prediction_length
            cutoff_indices = list(range(start_idx, end_idx, stride))

        stats = InferenceStats(total_requested=len(cutoff_indices))
        existing_df = self.load_existing_checkpoints()
        done_ts: set[pd.Timestamp] = set()
        if not existing_df.empty:
            done_ts = set(pd.to_datetime(existing_df[PRIMARY_KEY], utc=True))

        pending_indices: list[int] = []
        for idx in cutoff_indices:
            ts = pd.Timestamp(master_df[PRIMARY_KEY].iloc[idx]).tz_convert("UTC")
            if ts in done_ts:
                stats.skipped_from_checkpoint += 1
            else:
                pending_indices.append(idx)

        logger.info(
            "Chronos-3 推理调度 | 总切点: %d | Checkpoint跳过: %d | 待推理: %d",
            stats.total_requested,
            stats.skipped_from_checkpoint,
            len(pending_indices),
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        buffer_rows: list[dict[str, Any]] = []
        for b_start in range(0, len(pending_indices), self.batch_size):
            batch_idx = pending_indices[b_start : b_start + self.batch_size]
            slices, batch_ctx, batch_fut = build_batch_slices(master_df, batch_idx, self.cfg)

            t0 = time.perf_counter()
            path_preds = self.backend.predict_df(
                context_df=batch_ctx,
                future_df=batch_fut,
                prediction_length=self.prediction_length,
                quantile_levels=self.quantile_levels,
                target=self.target_col,
                aggregation=None,
            )
            max_preds = self.backend.predict_df(
                context_df=batch_ctx,
                future_df=batch_fut,
                prediction_length=self.prediction_length,
                quantile_levels=self.agg_quantile_levels,
                target=self.target_col,
                aggregation="max",
            )
            min_preds = self.backend.predict_df(
                context_df=batch_ctx,
                future_df=batch_fut,
                prediction_length=self.prediction_length,
                quantile_levels=self.agg_quantile_levels,
                target=self.target_col,
                aggregation="min",
            )
            elapsed = time.perf_counter() - t0
            stats.total_infer_seconds += elapsed
            stats.num_batches += 1

            path_groups = {uid: g for uid, g in path_preds.groupby("item_id", sort=False)}
            max_groups = {uid: g for uid, g in max_preds.groupby("item_id", sort=False)}
            min_groups = {uid: g for uid, g in min_preds.groupby("item_id", sort=False)}

            for s in slices:
                row = extract_d_section_features(
                    slice_obj=s,
                    path_pred=path_groups[s.item_id],
                    max_pred=max_groups[s.item_id],
                    min_pred=min_groups[s.item_id],
                )
                buffer_rows.append(row)
                stats.newly_inferred += 1

            if len(buffer_rows) >= self.checkpoint_every_n:
                self._flush_checkpoint(buffer_rows)
                buffer_rows.clear()

            if stats.num_batches == 1 or stats.num_batches % 5 == 0 or (b_start + self.batch_size) >= len(pending_indices):
                vram_mb = (
                    torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                    if torch.cuda.is_available()
                    else 0.0
                )
                logger.info(
                    "[Batch %d] 进度 %d/%d | 本批 %.2fs (%.1f ms/sample) | 峰值显存 %.0f MB",
                    stats.num_batches,
                    stats.newly_inferred,
                    len(pending_indices),
                    elapsed,
                    (elapsed / max(len(batch_idx), 1)) * 1000.0,
                    vram_mb,
                )

        if buffer_rows:
            self._flush_checkpoint(buffer_rows)
            buffer_rows.clear()

        if torch.cuda.is_available():
            stats.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

        all_preds = self.load_existing_checkpoints()
        requested_ts = {
            pd.Timestamp(master_df[PRIMARY_KEY].iloc[i]).tz_convert("UTC") for i in cutoff_indices
        }
        result = all_preds[all_preds[PRIMARY_KEY].isin(requested_ts)].sort_values(PRIMARY_KEY).reset_index(drop=True)
        return result, stats


def merge_d_section_to_master(master_df: pd.DataFrame, c3_df: pd.DataFrame) -> pd.DataFrame:
    """将 Chronos-3 推理出的 D 区特征按 timestamp 安全左连接回写至宽表。"""
    drop_existing = [c for c in c3_df.columns if c != PRIMARY_KEY and c in master_df.columns]
    base = master_df.drop(columns=drop_existing)
    merged = base.merge(c3_df, on=PRIMARY_KEY, how="left")
    return merged
