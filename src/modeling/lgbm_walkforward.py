"""Purged Walk-Forward LightGBM 双模型训练器（做多/做空独立建模 + 动态阈值校准）。

严格禁止随机 K-Fold：
- 滚动窗口：train_days -> 强制 >= purge_gap_bars(16) 隔离带 -> test_days。
- 内部验证子集同样留出 >= purge_gap_bars(16) 隔离带，按扣费后净收益/盈亏比校准最优开仓阈值。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import resolve_data_path
from src.etl.build_feature_store import interval_to_timedelta
from src.etl.schema import PRIMARY_KEY, SECTION_C_FUTURE_COLUMNS, SECTION_C_POST_COLUMNS, SECTION_D_COLUMNS

logger = logging.getLogger(__name__)

_NON_FEATURE_COLUMNS = {
    PRIMARY_KEY,
    "y_long",
    "y_short",
    "net_ret_long",
    "net_ret_short",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "c3_step16_q05",
    "c3_step16_q95",
}


@dataclass(frozen=True)
class WalkForwardSplit:
    """单个滚动折索引边界（所有区间均为左闭右开 [start, end)）。"""

    fold_id: int
    train_start: int
    train_end: int
    inner_train_start: int
    inner_train_end: int
    inner_val_start: int
    inner_val_end: int
    test_start: int
    test_end: int


def generate_purged_walkforward_splits(
    n_samples: int,
    train_bars: int,
    test_bars: int,
    purge_gap_bars: int = 16,
    val_ratio: float = 0.2,
) -> list[WalkForwardSplit]:
    """生成严格带 Purge Gap 隔离带的滚动 Walk-Forward 切分。"""
    if purge_gap_bars < 16:
        raise ValueError(f"防泄露违规：purge_gap_bars ({purge_gap_bars}) 不得小于 16。")
    if train_bars <= purge_gap_bars + 20:
        raise ValueError(f"train_bars ({train_bars}) 过小，无法容纳内部验证集与 Purge Gap。")
    if test_bars <= 0:
        raise ValueError(f"test_bars ({test_bars}) 必须大于 0。")

    splits: list[WalkForwardSplit] = []
    fold_id = 0
    cursor = 0

    while True:
        train_start = cursor
        train_end = train_start + train_bars
        test_start = train_end + purge_gap_bars
        test_end = min(test_start + test_bars, n_samples)
        if test_start >= n_samples or (test_end - test_start) < max(1, test_bars // 4):
            break

        val_size = max(10, int(train_bars * val_ratio))
        inner_val_end = train_end
        inner_val_start = inner_val_end - val_size
        inner_train_end = inner_val_start - purge_gap_bars
        inner_train_start = train_start

        if inner_train_end - inner_train_start < 10:
            raise ValueError(
                f"Fold {fold_id} 内部训练集样本不足: inner_train=[{inner_train_start}, {inner_train_end})"
            )

        # 强制双层 Purge Gap 断言
        assert inner_val_start - inner_train_end >= purge_gap_bars
        assert test_start - train_end >= purge_gap_bars

        splits.append(
            WalkForwardSplit(
                fold_id=fold_id,
                train_start=train_start,
                train_end=train_end,
                inner_train_start=inner_train_start,
                inner_train_end=inner_train_end,
                inner_val_start=inner_val_start,
                inner_val_end=inner_val_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        fold_id += 1
        cursor += test_bars

    return splits


def calibrate_probability_threshold(
    probs: np.ndarray,
    net_rets: np.ndarray,
    min_signals: int = 5,
    default_threshold: float = 0.55,
) -> float:
    """在内部验证集上按扣费后净收益与盈亏比搜索最优开仓概率阈值（严禁硬编码 0.5）。"""
    valid = np.isfinite(probs) & np.isfinite(net_rets)
    p = probs[valid]
    r = net_rets[valid]
    if len(p) < min_signals:
        return default_threshold

    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.35, 0.85, 21),
                np.quantile(p, [0.5, 0.65, 0.75, 0.85, 0.90]),
            ]
        )
    )
    grid = grid[(grid >= 0.30) & (grid <= 0.92)]

    best_th = default_threshold
    best_score = -np.inf

    for th in grid:
        mask = p >= th
        cnt = int(mask.sum())
        if cnt < min_signals:
            continue
        sel = r[mask]
        total_ret = float(sel.sum())
        pos_sum = float(sel[sel > 0].sum())
        neg_sum = float(np.abs(sel[sel < 0].sum()))
        pf = pos_sum / neg_sum if neg_sum > 1e-12 else (5.0 if pos_sum > 0 else 0.0)
        # 综合考量扣费后总净收益与盈亏比（偏重净收益为正且盈亏比稳健）
        score = total_ret * min(pf, 5.0) if total_ret > 0 else total_ret
        if score > best_score:
            best_score = score
            best_th = float(th)

    return round(best_th, 4)


def select_feature_columns(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    include_chronos3: bool = True,
    include_jin10: bool = True,
) -> list[str]:
    """根据配置与实验开关筛选入模特征列。"""
    include_liq = bool(cfg.get("features", {}).get("include_liquidation_features", False))
    c3_set = set(SECTION_D_COLUMNS)
    jin10_set = {
        "mins_to_jin10_5star",
        "is_jin10_5star_bar",
        "jin10_5star_count_next_4h",
    } | set(SECTION_C_POST_COLUMNS)

    selected: list[str] = []
    for col in df.columns:
        if col in _NON_FEATURE_COLUMNS:
            continue
        if not include_liq and col in {"liq_long_usd", "liq_short_usd"}:
            continue
        if not include_chronos3 and col in c3_set:
            continue
        if not include_jin10 and col in jin10_set:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            selected.append(col)
    return selected


def _fit_binary_lgbm(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    lgbm_params: dict[str, Any],
    early_stopping_rounds: int,
) -> tuple[lgb.LGBMClassifier | None, float]:
    """训练单个二分类 LightGBM；若训练集类别单一则返回常数基线概率。"""
    unique_classes = np.unique(y_train[np.isfinite(y_train)])
    if len(unique_classes) < 2:
        const_prob = float(unique_classes[0]) if len(unique_classes) == 1 else 0.0
        return None, const_prob

    params = dict(lgbm_params)
    model = lgb.LGBMClassifier(**params)

    val_unique = np.unique(y_val[np.isfinite(y_val)])
    callbacks = [lgb.log_evaluation(period=0)]
    if len(val_unique) >= 2 and early_stopping_rounds > 0:
        callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False))
        model.fit(
            x_train,
            y_train.astype(int),
            eval_set=[(x_val, y_val.astype(int))],
            callbacks=callbacks,
        )
    else:
        model.fit(x_train, y_train.astype(int), callbacks=callbacks)

    return model, 0.5


def _predict_proba_pos(
    model: lgb.LGBMClassifier | None,
    const_prob: float,
    x: pd.DataFrame,
) -> np.ndarray:
    if model is None:
        return np.full(len(x), const_prob, dtype="float64")
    return model.predict_proba(x)[:, 1].astype("float64")


def _extract_top_importance(
    model: lgb.LGBMClassifier | None,
    feature_cols: list[str],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    if model is None:
        return []
    booster = model.booster_
    gains = booster.feature_importance(importance_type="gain")
    splits = booster.feature_importance(importance_type="split")
    rows = [
        {"feature": f, "gain": round(float(g), 4), "split": int(s)}
        for f, g, s in zip(feature_cols, gains, splits)
    ]
    rows.sort(key=lambda r: (-r["gain"], -r["split"]))
    return rows[:top_k]


class PurgedWalkForwardTrainer:
    """Purged Walk-Forward 双独立 LightGBM（做多/做空）训练与样本外预测器。"""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        mod_cfg = cfg["modeling"]
        bar_delta = interval_to_timedelta(cfg["time"]["interval"])
        bars_per_day = int(pd.Timedelta(days=1) // bar_delta)

        self.train_bars: int = int(mod_cfg.get("train_days", 90) * bars_per_day)
        self.test_bars: int = int(mod_cfg.get("test_days", 14) * bars_per_day)
        self.purge_gap_bars: int = int(mod_cfg.get("purge_gap_bars", 16))
        self.val_ratio: float = float(mod_cfg.get("val_ratio", 0.2))
        self.lgbm_params: dict[str, Any] = dict(mod_cfg.get("lgbm_params", {}))
        self.early_stopping_rounds: int = int(mod_cfg.get("early_stopping_rounds", 50))

    def fit_predict_oof(
        self,
        master_df: pd.DataFrame,
        labels_df: pd.DataFrame,
        feature_cols: list[str] | None = None,
        include_chronos3: bool = True,
        include_jin10: bool = True,
        save_outputs: bool = True,
        oof_filename: str | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """执行完整 Purged Walk-Forward 训练与样本外预测。"""
        m_copy = master_df.copy()
        l_copy = labels_df.copy()
        m_copy[PRIMARY_KEY] = pd.to_datetime(m_copy[PRIMARY_KEY], utc=True)
        l_copy[PRIMARY_KEY] = pd.to_datetime(l_copy[PRIMARY_KEY], utc=True)
        merged = m_copy.merge(l_copy, on=PRIMARY_KEY, how="inner")
        merged = merged.sort_values(PRIMARY_KEY).reset_index(drop=True)
        # 剔除尾部无标签行
        merged = merged.dropna(subset=["y_long", "y_short", "net_ret_long", "net_ret_short"]).reset_index(drop=True)

        cols = feature_cols or select_feature_columns(
            merged,
            self.cfg,
            include_chronos3=include_chronos3,
            include_jin10=include_jin10,
        )
        if not cols:
            raise ValueError("未筛选出任何有效数值特征列。")

        splits = generate_purged_walkforward_splits(
            n_samples=len(merged),
            train_bars=self.train_bars,
            test_bars=self.test_bars,
            purge_gap_bars=self.purge_gap_bars,
            val_ratio=self.val_ratio,
        )
        if not splits:
            raise ValueError(
                f"样本量 ({len(merged)}) 不足以按 train_bars={self.train_bars}, "
                f"purge_gap={self.purge_gap_bars}, test_bars={self.test_bars} 生成滚动折。"
            )

        x_all = merged[cols].astype("float64")
        y_long_all = merged["y_long"].to_numpy(dtype="float64")
        y_short_all = merged["y_short"].to_numpy(dtype="float64")
        ret_long_all = merged["net_ret_long"].to_numpy(dtype="float64")
        ret_short_all = merged["net_ret_short"].to_numpy(dtype="float64")

        oof_frames: list[pd.DataFrame] = []
        fold_importances: list[dict[str, Any]] = []

        for sp in splits:
            x_itr = x_all.iloc[sp.inner_train_start : sp.inner_train_end]
            x_iva = x_all.iloc[sp.inner_val_start : sp.inner_val_end]
            x_te = x_all.iloc[sp.test_start : sp.test_end]

            # 做多模型
            m_long, c_long = _fit_binary_lgbm(
                x_itr,
                y_long_all[sp.inner_train_start : sp.inner_train_end],
                x_iva,
                y_long_all[sp.inner_val_start : sp.inner_val_end],
                self.lgbm_params,
                self.early_stopping_rounds,
            )
            val_prob_long = _predict_proba_pos(m_long, c_long, x_iva)
            th_long = calibrate_probability_threshold(
                val_prob_long, ret_long_all[sp.inner_val_start : sp.inner_val_end]
            )
            te_prob_long = _predict_proba_pos(m_long, c_long, x_te)

            # 做空模型
            m_short, c_short = _fit_binary_lgbm(
                x_itr,
                y_short_all[sp.inner_train_start : sp.inner_train_end],
                x_iva,
                y_short_all[sp.inner_val_start : sp.inner_val_end],
                self.lgbm_params,
                self.early_stopping_rounds,
            )
            val_prob_short = _predict_proba_pos(m_short, c_short, x_iva)
            th_short = calibrate_probability_threshold(
                val_prob_short, ret_short_all[sp.inner_val_start : sp.inner_val_end]
            )
            te_prob_short = _predict_proba_pos(m_short, c_short, x_te)

            fold_df = pd.DataFrame(
                {
                    PRIMARY_KEY: merged[PRIMARY_KEY].iloc[sp.test_start : sp.test_end].reset_index(drop=True),
                    "fold_id": sp.fold_id,
                    "prob_long": te_prob_long,
                    "prob_short": te_prob_short,
                    "threshold_long": th_long,
                    "threshold_short": th_short,
                    "y_long": y_long_all[sp.test_start : sp.test_end],
                    "y_short": y_short_all[sp.test_start : sp.test_end],
                    "net_ret_long": ret_long_all[sp.test_start : sp.test_end],
                    "net_ret_short": ret_short_all[sp.test_start : sp.test_end],
                }
            )
            oof_frames.append(fold_df)

            fold_importances.append(
                {
                    "fold_id": sp.fold_id,
                    "train_range": [
                        str(merged[PRIMARY_KEY].iloc[sp.train_start]),
                        str(merged[PRIMARY_KEY].iloc[sp.train_end - 1]),
                    ],
                    "test_range": [
                        str(merged[PRIMARY_KEY].iloc[sp.test_start]),
                        str(merged[PRIMARY_KEY].iloc[sp.test_end - 1]),
                    ],
                    "purge_gap_bars": sp.test_start - sp.train_end,
                    "threshold_long": th_long,
                    "threshold_short": th_short,
                    "top20_long": _extract_top_importance(m_long, cols, top_k=20),
                    "top20_short": _extract_top_importance(m_short, cols, top_k=20),
                }
            )

        oof_df = pd.concat(oof_frames, ignore_index=True)
        summary = {
            "num_folds": len(splits),
            "oof_rows": int(len(oof_df)),
            "num_features": len(cols),
            "feature_columns": cols,
            "folds": fold_importances,
        }

        if save_outputs:
            oof_path = (
                Path(self.cfg["project"]["base_dir"]) / (oof_filename or self.cfg["paths"]["oof_predictions"])
            )
            oof_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_oof = oof_path.with_suffix(".parquet.tmp")
            oof_df.to_parquet(tmp_oof, index=False)
            tmp_oof.replace(oof_path)

            reports_dir = resolve_data_path(self.cfg, "reports")
            reports_dir.mkdir(parents=True, exist_ok=True)
            imp_path = reports_dir / "feature_importance_top20.json"
            imp_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("[OK] OOF 预测落盘: %s (%d 行, %d 折)", oof_path, len(oof_df), len(splits))

        return oof_df, summary
