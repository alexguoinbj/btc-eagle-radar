"""金十财经日历与 7x24 快讯离线导入与 Schema 校验模块。

防泄露契约：
- 强制记录并物理分离 `event_time`（预定发布时间）与 `published_at`（实际落地时间）。
- 当金十目录无文件时，支持优雅降级返回空标准表，不阻断 Exp 1 ~ Exp 3。
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

JIN10_REQUIRED_COLUMNS: list[str] = [
    "scraped_at",
    "event_time",
    "published_at",
    "importance_star",
    "is_red",
    "actual",
    "consensus",
    "previous",
    "raw_text",
]

JIN10_TIME_COLUMNS: list[str] = ["scraped_at", "event_time", "published_at"]
JIN10_NUMERIC_COLUMNS: list[str] = ["actual", "consensus", "previous"]


def empty_jin10_dataframe() -> pd.DataFrame:
    """构造符合金十标准 Schema 的空 DataFrame，用于无文件时的优雅降级。"""
    return pd.DataFrame(
        {
            "scraped_at": pd.Series(dtype="datetime64[ns, UTC]"),
            "event_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "published_at": pd.Series(dtype="datetime64[ns, UTC]"),
            "importance_star": pd.Series(dtype="Int64"),
            "is_red": pd.Series(dtype="bool"),
            "actual": pd.Series(dtype="float64"),
            "consensus": pd.Series(dtype="float64"),
            "previous": pd.Series(dtype="float64"),
            "raw_text": pd.Series(dtype="string"),
        }
    )


def _to_utc_series(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype="datetime64[ns, UTC]")
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True)
    # 兼容混合空值、ISO8601 字符串或数字时间戳
    non_null = series.dropna()
    if not non_null.empty and not pd.api.types.is_string_dtype(non_null):
        numeric = pd.to_numeric(non_null, errors="coerce")
        if numeric.notna().all():
            max_abs = float(numeric.abs().max())
            if max_abs >= 1e17:
                unit = "ns"
            elif max_abs >= 1e14:
                unit = "us"
            elif max_abs >= 1e11:
                unit = "ms"
            else:
                unit = "s"
            return pd.to_datetime(pd.to_numeric(series, errors="coerce"), unit=unit, utc=True)
    return pd.to_datetime(series, utc=True, errors="coerce")


def _to_bool_series(series: pd.Series) -> pd.Series:
    def _parse(val: object) -> bool:
        if isinstance(val, bool):
            return val
        if pd.isna(val):
            return False
        if isinstance(val, (int, float)):
            return bool(val)
        s = str(val).strip().lower()
        return s in {"1", "true", "yes", "y", "red"}

    return series.map(_parse).astype("bool")


def validate_jin10_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """校验并标准化金十原始记录 DataFrame。

    强制校验：
    1. 必须包含全部 9 个标准字段。
    2. `scraped_at` / `event_time` / `published_at` 统一转为 UTC 时间戳。
    3. `published_at` 与 `event_time` 独立保留；每行至少需有 `published_at` 或 `event_time`。
    4. `importance_star` 必须在 [0, 5] 范围内（允许缺失值填充为 0）。
    """
    missing = [col for col in JIN10_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"金十数据缺少必填字段: {missing}")

    if df.empty:
        return empty_jin10_dataframe()

    out = df.copy()
    for col in JIN10_TIME_COLUMNS:
        out[col] = _to_utc_series(out[col])

    both_nat = out["event_time"].isna() & out["published_at"].isna()
    if both_nat.any():
        bad_idx = out.index[both_nat].tolist()[:5]
        raise ValueError(f"金十数据存在 event_time 与 published_at 同时为空的记录，行索引: {bad_idx}")

    out["importance_star"] = (
        pd.to_numeric(out["importance_star"], errors="coerce").fillna(0).astype("Int64")
    )
    if ((out["importance_star"] < 0) | (out["importance_star"] > 5)).any():
        raise ValueError("importance_star 必须位于 [0, 5] 区间内。")

    out["is_red"] = _to_bool_series(out["is_red"])

    for col in JIN10_NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    out["raw_text"] = out["raw_text"].fillna("").astype("string")

    # 保证核心标准列排在最前，额外可选列保留在后
    extra_cols = [c for c in out.columns if c not in JIN10_REQUIRED_COLUMNS]
    return out[JIN10_REQUIRED_COLUMNS + extra_cols]


def import_jin10_file(input_path: str | Path, output_path: str | Path | None = None) -> pd.DataFrame:
    """读取本地 JSONL 或 Parquet 金十离线文件，校验后可选落盘为标准化 Parquet。"""
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"金十输入文件不存在: {src}")

    suffix = src.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        df = pd.read_json(src, lines=True)
    elif suffix == ".parquet":
        df = pd.read_parquet(src)
    else:
        raise ValueError(f"不支持的金十离线文件格式: {suffix}（仅支持 .jsonl / .parquet）")

    validated = validate_jin10_dataframe(df)
    if output_path is not None:
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        validated.to_parquet(dst, index=False)
        logger.info("[OK] 金十离线数据校验并落盘: %s (%d 条)", dst, len(validated))
    return validated


def load_jin10_raw(
    raw_jin10_dir: str | Path,
    graceful_degrade: bool = True,
) -> tuple[pd.DataFrame, bool]:
    """从 raw/jin10_raw 目录加载并合并所有金十离线文件。

    Returns:
        (dataframe, is_available)
        当目录无文件且 graceful_degrade=True 时，返回 (empty_jin10_dataframe(), False)。
    """
    directory = Path(raw_jin10_dir)
    if not directory.exists():
        if graceful_degrade:
            logger.warning("金十目录不存在 (%s)，已启用优雅降级（跳过金十特征）。", directory)
            return empty_jin10_dataframe(), False
        raise FileNotFoundError(f"金十目录不存在: {directory}")

    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".parquet", ".jsonl", ".ndjson"}
    )
    if not files:
        if graceful_degrade:
            logger.warning("金十目录无可用离线文件 (%s)，已启用优雅降级。", directory)
            return empty_jin10_dataframe(), False
        raise FileNotFoundError(f"金十目录中未找到 .parquet 或 .jsonl 文件: {directory}")

    frames = [import_jin10_file(f) for f in files]
    merged = pd.concat(frames, ignore_index=True)
    return merged, True
