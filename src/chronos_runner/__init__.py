"""Chronos-3 窄表切片、三头并行推理与校准诊断模块。"""

from .diagnostics import evaluate_chronos_calibration
from .runner import Chronos3Runner, InferenceStats, select_torch_dtype
from .slicer import NarrowSlice, build_batch_slices, build_narrow_slice

__all__ = [
    "Chronos3Runner",
    "InferenceStats",
    "NarrowSlice",
    "build_batch_slices",
    "build_narrow_slice",
    "evaluate_chronos_calibration",
    "select_torch_dtype",
]
