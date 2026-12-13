"""配置中心加载与时空/模型契约校验。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path, base_dir_override: str | None = None) -> dict[str, Any]:
    """加载 YAML 配置并校验核心时空与防泄露契约。"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    if base_dir_override:
        cfg["project"]["base_dir"] = base_dir_override

    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    """校验周期、patch_size 对齐及禁止实时文本引导等强制契约。"""
    time_cfg = cfg.get("time", {})
    interval = time_cfg.get("interval")
    allowed = time_cfg.get("allowed_intervals", ["15m", "5m"])
    if interval == "1m" or interval not in allowed:
        raise ValueError(f"非法 K 线周期 '{interval}'，仅允许 {allowed}，禁止下探 1m。")

    context_length = int(time_cfg.get("context_length", 0))
    patch_size = int(time_cfg.get("patch_size", 16))
    if context_length <= 0 or context_length % patch_size != 0:
        raise ValueError(
            f"context_length ({context_length}) 必须为大于 0 且为 patch_size ({patch_size}) 的整数倍。"
        )

    prediction_length = int(time_cfg.get("prediction_length", 0))
    if prediction_length <= 0:
        raise ValueError(f"prediction_length ({prediction_length}) 必须大于 0。")

    c3_cfg = cfg.get("chronos3", {})
    if c3_cfg.get("use_text", False):
        raise ValueError("契约违规：chronos3.use_text 必须强制为 false。")


def resolve_data_path(cfg: dict[str, Any], path_key: str) -> Path:
    """基于 base_dir 解析配置中 paths.<path_key> 的完整路径。"""
    base_dir = Path(cfg["project"]["base_dir"])
    rel = cfg["paths"][path_key]
    return base_dir / rel
