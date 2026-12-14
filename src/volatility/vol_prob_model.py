"""多宽度波动率超越概率模型（Purged Walk-Forward LightGBM + Isotonic 校准 + 单调性投影）。"""

from __future__ import annotations

import logging
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.etl.build_feature_store import interval_to_timedelta
from src.etl.schema import PRIMARY_KEY
from src.modeling.lgbm_walkforward import generate_purged_walkforward_splits
from src.volatility.vol_labels import build_volatility_labels, threshold_tag

logger = logging.getLogger(__name__)

_EXCLUDE_COLS = {
    PRIMARY_KEY,
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "liq_long_usd",
    "liq_short_usd",
    "c3_step16_q10",
    "c3_step16_q50",
    "c3_step16_q90",
    "c3_step16_q05",
    "c3_step16_q95",
    "c3_agg_max_q50",
    "c3_agg_max_q90",
    "c3_agg_min_q10",
    "c3_agg_min_q50",
}


def add_volatility_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """严格因果地补充多尺度波动率聚集、挤压比与日内周期特征（仅使用 <= t 信息）。"""
    out = df.copy()
    close_safe = out["close"].where(out["close"] > 0.0)
    log_r1 = (
        out["log_return_1"]
        if "log_return_1" in out.columns
        else np.log(close_safe / close_safe.shift(1))
    )

    for w in (4, 16, 96):
        hi_w = out["high"].rolling(window=w, min_periods=w).max()
        lo_w = out["low"].rolling(window=w, min_periods=w).min()
        out[f"past_range_{w}"] = (hi_w - lo_w) / close_safe
        out[f"rv_{w}_calc"] = np.sqrt((log_r1 ** 2).rolling(window=w, min_periods=w).sum())

    out["rv_ratio_4_16"] = out["rv_4_calc"] / np.maximum(out["rv_16_calc"], 1e-6)
    out["rv_ratio_16_96"] = out["rv_16_calc"] / np.maximum(out["rv_96_calc"], 1e-6)
    out["range_ratio_4_96"] = out["past_range_4"] / np.maximum(out["past_range_96"], 1e-6)

    if "volume" in out.columns:
        v4 = out["volume"].rolling(4, min_periods=4).mean()
        v32 = out["volume"].rolling(32, min_periods=32).mean()
        out["vol_ratio_4_32"] = v4 / np.maximum(v32, 1e-6)

    ts = pd.to_datetime(out[PRIMARY_KEY], utc=True)
    hour_frac = ts.dt.hour + ts.dt.minute / 60.0
    out["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0)
    return out


def select_volatility_features(df: pd.DataFrame) -> list[str]:
    """筛选波动率概率模型可用的全部纯数值特征列（自动排除绝对价格锚点与标签列）。"""
    cols: list[str] = []
    for col in df.columns:
        if col in _EXCLUDE_COLS:
            continue
        if col.startswith(("y_", "fut_", "prob_", "net_ret_")):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def enforce_decreasing_monotonicity(prob_matrix: np.ndarray) -> np.ndarray:
    """对每一行按升序阈值对应的概率施加等渗（PAVA）非递增约束，确保 P(>=τ1) >= P(>=τ2) >= ..."""
    arr = np.asarray(prob_matrix, dtype="float64")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_rows, n_cols = arr.shape
    out = np.empty_like(arr)
    x_idx = np.arange(n_cols, dtype="float64")
    iso = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0, out_of_bounds="clip")
    for i in range(n_rows):
        row = np.clip(np.nan_to_num(arr[i], nan=0.0), 0.0, 1.0)
        if n_cols <= 1 or np.all(np.diff(row) <= 1e-12):
            out[i] = row
        else:
            out[i] = iso.fit_transform(x_idx, row)
    return out


def _fit_calibrated_binary_model(
    x_tr: pd.DataFrame,
    y_tr: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    lgbm_params: dict[str, Any],
    early_stopping_rounds: int,
    min_pos: int,
    calibration_method: str,
) -> tuple[lgb.LGBMClassifier | None, IsotonicRegression | None, float]:
    """在内部训练集训练 LightGBM，并在内部验证集拟合 Isotonic 概率校准器。"""
    tr_ok = np.isfinite(y_tr)
    val_ok = np.isfinite(y_val)
    y_tr_clean = y_tr[tr_ok].astype(int)
    y_val_clean = y_val[val_ok].astype(int)

    pos_cnt = int(y_tr_clean.sum())
    neg_cnt = int(len(y_tr_clean) - pos_cnt)
    # 极端稀疏事件使用温和 Laplace 平滑后的历史基准概率，防止过拟合
    base_rate = float((pos_cnt + 0.5) / max(len(y_tr_clean) + 1.0, 1.0))
    if pos_cnt < min_pos or neg_cnt < min_pos:
        return None, None, base_rate

    model = lgb.LGBMClassifier(**dict(lgbm_params))
    callbacks = [lgb.log_evaluation(period=0)]
    val_has_both = len(np.unique(y_val_clean)) >= 2
    if val_has_both and early_stopping_rounds > 0:
        callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False))
        model.fit(
            x_tr.iloc[tr_ok],
            y_tr_clean,
            eval_set=[(x_val.iloc[val_ok], y_val_clean)],
            callbacks=callbacks,
        )
    else:
        model.fit(x_tr.iloc[tr_ok], y_tr_clean, callbacks=callbacks)

    calibrator: IsotonicRegression | None = None
    if calibration_method == "isotonic" and val_has_both and int(y_val_clean.sum()) >= 5:
        raw_val = model.predict_proba(x_val.iloc[val_ok])[:, 1]
        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        calibrator.fit(raw_val, y_val_clean)

    return model, calibrator, base_rate


def _predict_calibrated(
    model: lgb.LGBMClassifier | None,
    calibrator: IsotonicRegression | None,
    base_rate: float,
    x: pd.DataFrame,
) -> np.ndarray:
    if model is None:
        return np.full(len(x), base_rate, dtype="float64")
    raw = model.predict_proba(x)[:, 1].astype("float64")
    if calibrator is not None:
        return np.clip(calibrator.predict(raw), 0.0, 1.0)
    return np.clip(raw, 0.0, 1.0)


def _apply_structural_and_monotonic_constraints(
    df_probs: pd.DataFrame,
    metrics: list[str],
    thresholds: list[float],
    enforce_monotonicity: bool,
) -> pd.DataFrame:
    """施加两层概率一致性约束：
    1) 跨阈值单调非递增：P(>=τ1) >= P(>=τ2) >= ...
    2) 同阈值物理包含关系：P(range >= τ) >= P(excursion >= τ) >= max(P(up >= τ), P(down >= τ))
    """
    out = df_probs.copy()
    sorted_ths = sorted(thresholds)
    tags = [threshold_tag(t) for t in sorted_ths]

    if enforce_monotonicity and len(sorted_ths) > 1:
        for m in metrics:
            cols = [f"prob_{m}_ge_{tag}" for tag in tags]
            mat = out[cols].to_numpy(dtype="float64")
            out[cols] = enforce_decreasing_monotonicity(mat)

    # 物理包含约束
    for tag in tags:
        up_c = f"prob_up_ge_{tag}"
        dn_c = f"prob_down_ge_{tag}"
        exc_c = f"prob_excursion_ge_{tag}"
        rng_c = f"prob_range_ge_{tag}"
        if exc_c in out.columns:
            lower = np.zeros(len(out), dtype="float64")
            if up_c in out.columns:
                lower = np.maximum(lower, out[up_c].to_numpy(dtype="float64"))
            if dn_c in out.columns:
                lower = np.maximum(lower, out[dn_c].to_numpy(dtype="float64"))
            out[exc_c] = np.maximum(out[exc_c].to_numpy(dtype="float64"), lower)
        if rng_c in out.columns and exc_c in out.columns:
            out[rng_c] = np.maximum(
                out[rng_c].to_numpy(dtype="float64"),
                out[exc_c].to_numpy(dtype="float64"),
            )

    # 二次单调清理，保证物理修正后依然严格单调
    if enforce_monotonicity and len(sorted_ths) > 1:
        for m in metrics:
            cols = [f"prob_{m}_ge_{tag}" for tag in tags]
            out[cols] = enforce_decreasing_monotonicity(out[cols].to_numpy(dtype="float64"))

    return out


class VolatilityProbForecaster:
    """Purged Walk-Forward 多宽度波动率超越概率预测与校准引擎。"""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        vol_cfg = cfg["volatility"]
        mod_cfg = cfg["modeling"]

        self.thresholds: list[float] = sorted(float(x) for x in vol_cfg["thresholds"])
        self.metrics: list[str] = list(vol_cfg.get("metrics", ["range", "excursion", "up", "down"]))
        self.calibration_method: str = str(vol_cfg.get("calibration_method", "isotonic"))
        self.enforce_monotonicity: bool = bool(vol_cfg.get("enforce_monotonicity", True))

        bar_delta = interval_to_timedelta(cfg["time"]["interval"])
        bars_per_day = int(pd.Timedelta(days=1) // bar_delta)
        self.train_bars: int = int(mod_cfg.get("train_days", 45) * bars_per_day)
        self.test_bars: int = int(mod_cfg.get("test_days", 7) * bars_per_day)
        self.purge_gap_bars: int = int(mod_cfg.get("purge_gap_bars", 16))
        self.val_ratio: float = float(mod_cfg.get("val_ratio", 0.25))
        self.min_positive_samples: int = int(mod_cfg.get("min_positive_samples", 15))
        self.lgbm_params: dict[str, Any] = dict(mod_cfg.get("lgbm_params", {}))
        self.early_stopping_rounds: int = int(mod_cfg.get("early_stopping_rounds", 30))

    def fit_predict_oof(
        self,
        master_df: pd.DataFrame,
        horizon_bars: int,
        feature_cols: list[str] | None = None,
    ) -> tuple[pd.DataFrame, list[str]]:
        """在历史宽表上运行 Purged Walk-Forward 样本外概率预测（严格零泄露）。"""
        enriched = add_volatility_regime_features(master_df)
        labels_df = build_volatility_labels(enriched, horizon_bars=horizon_bars, thresholds=self.thresholds)

        merged = enriched.merge(labels_df, on=PRIMARY_KEY, how="inner")
        merged = merged.sort_values(PRIMARY_KEY).reset_index(drop=True)
        merged = merged.dropna(subset=["fut_range_pct"]).reset_index(drop=True)

        cols = feature_cols or select_volatility_features(merged)
        effective_gap = max(self.purge_gap_bars, horizon_bars)
        splits = generate_purged_walkforward_splits(
            n_samples=len(merged),
            train_bars=self.train_bars,
            test_bars=self.test_bars,
            purge_gap_bars=effective_gap,
            val_ratio=self.val_ratio,
        )
        if not splits:
            raise ValueError(
                f"样本量 ({len(merged)}) 不足以按 train_bars={self.train_bars}, "
                f"purge_gap={effective_gap}, test_bars={self.test_bars} 生成滚动折。"
            )

        x_all = merged[cols].astype("float64")
        oof_frames: list[pd.DataFrame] = []

        for sp in splits:
            x_itr = x_all.iloc[sp.inner_train_start : sp.inner_train_end]
            x_iva = x_all.iloc[sp.inner_val_start : sp.inner_val_end]
            x_te = x_all.iloc[sp.test_start : sp.test_end]

            fold_data: dict[str, Any] = {
                PRIMARY_KEY: merged[PRIMARY_KEY].iloc[sp.test_start : sp.test_end].reset_index(drop=True),
                "fold_id": sp.fold_id,
                "fut_range_pct": merged["fut_range_pct"].iloc[sp.test_start : sp.test_end].to_numpy(dtype="float64"),
                "fut_excursion_pct": merged["fut_excursion_pct"].iloc[sp.test_start : sp.test_end].to_numpy(dtype="float64"),
                "fut_up_pct": merged["fut_up_pct"].iloc[sp.test_start : sp.test_end].to_numpy(dtype="float64"),
                "fut_down_pct": merged["fut_down_pct"].iloc[sp.test_start : sp.test_end].to_numpy(dtype="float64"),
            }

            for m_name in self.metrics:
                for tau in self.thresholds:
                    tag = threshold_tag(tau)
                    y_col = f"y_{m_name}_ge_{tag}"
                    y_all = merged[y_col].to_numpy(dtype="float64")
                    model, cal, base_rate = _fit_calibrated_binary_model(
                        x_tr=x_itr,
                        y_tr=y_all[sp.inner_train_start : sp.inner_train_end],
                        x_val=x_iva,
                        y_val=y_all[sp.inner_val_start : sp.inner_val_end],
                        lgbm_params=self.lgbm_params,
                        early_stopping_rounds=self.early_stopping_rounds,
                        min_pos=self.min_positive_samples,
                        calibration_method=self.calibration_method,
                    )
                    fold_data[y_col] = y_all[sp.test_start : sp.test_end]
                    fold_data[f"prob_{m_name}_ge_{tag}"] = _predict_calibrated(model, cal, base_rate, x_te)

            fold_df = pd.DataFrame(fold_data)
            fold_df = _apply_structural_and_monotonic_constraints(
                fold_df,
                metrics=self.metrics,
                thresholds=self.thresholds,
                enforce_monotonicity=self.enforce_monotonicity,
            )
            oof_frames.append(fold_df)

        return pd.concat(oof_frames, ignore_index=True), cols

    def predict_latest(
        self,
        master_df: pd.DataFrame,
        horizon_bars: int,
        feature_cols: list[str] | None = None,
    ) -> dict[str, Any]:
        """使用全部已闭合历史训练并校准模型，预测最新一根 K 线之后 horizon_bars 的多宽度波动概率。"""
        enriched = add_volatility_regime_features(master_df).sort_values(PRIMARY_KEY).reset_index(drop=True)
        labels_df = build_volatility_labels(enriched, horizon_bars=horizon_bars, thresholds=self.thresholds)

        cols = feature_cols or select_volatility_features(enriched)
        x_latest = enriched[cols].iloc[[-1]].astype("float64")
        latest_ts = pd.Timestamp(enriched[PRIMARY_KEY].iloc[-1]).tz_convert("UTC")
        latest_close = float(enriched["close"].iloc[-1])

        train_full = enriched.merge(labels_df, on=PRIMARY_KEY, how="inner").dropna(subset=["fut_range_pct"]).reset_index(drop=True)
        if len(train_full) > self.train_bars:
            train_full = train_full.iloc[-self.train_bars :].reset_index(drop=True)

        effective_gap = max(self.purge_gap_bars, horizon_bars)
        val_size = max(20, int(len(train_full) * self.val_ratio))
        val_start = len(train_full) - val_size
        tr_end = val_start - effective_gap
        if tr_end < 30:
            raise ValueError(f"可用于实时训练的历史样本不足: len={len(train_full)}, tr_end={tr_end}")

        x_tr = train_full[cols].iloc[:tr_end].astype("float64")
        x_va = train_full[cols].iloc[val_start:].astype("float64")

        prob_row: dict[str, Any] = {}
        base_rates: dict[str, float] = {}
        for m_name in self.metrics:
            for tau in self.thresholds:
                tag = threshold_tag(tau)
                y_col = f"y_{m_name}_ge_{tag}"
                y_all = train_full[y_col].to_numpy(dtype="float64")
                model, cal, base_rate = _fit_calibrated_binary_model(
                    x_tr=x_tr,
                    y_tr=y_all[:tr_end],
                    x_val=x_va,
                    y_val=y_all[val_start:],
                    lgbm_params=self.lgbm_params,
                    early_stopping_rounds=self.early_stopping_rounds,
                    min_pos=self.min_positive_samples,
                    calibration_method=self.calibration_method,
                )
                prob_row[f"prob_{m_name}_ge_{tag}"] = float(_predict_calibrated(model, cal, base_rate, x_latest)[0])
                base_rates[f"{m_name}_{tag}"] = round(base_rate, 4)

        prob_df = pd.DataFrame([prob_row])
        prob_df = _apply_structural_and_monotonic_constraints(
            prob_df,
            metrics=self.metrics,
            thresholds=self.thresholds,
            enforce_monotonicity=self.enforce_monotonicity,
        )
        final_row = prob_df.iloc[0].to_dict()

        curve: list[dict[str, Any]] = []
        for tau in self.thresholds:
            tag = threshold_tag(tau)
            rec: dict[str, Any] = {
                "threshold_pct": round(tau * 100.0, 2),
                "up_price": round(latest_close * (1.0 + tau), 2),
                "down_price": round(latest_close * (1.0 - tau), 2),
            }
            for m_name in self.metrics:
                rec[f"prob_{m_name}"] = round(float(final_row[f"prob_{m_name}_ge_{tag}"]), 4)
                rec[f"base_{m_name}"] = base_rates[f"{m_name}_{tag}"]
            curve.append(rec)

        return {
            "timestamp_utc": latest_ts.strftime("%Y-%m-%d %H:%M"),
            "timestamp_bjt": latest_ts.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M"),
            "close": round(latest_close, 2),
            "horizon_bars": horizon_bars,
            "train_samples": int(len(train_full)),
            "curve": curve,
        }
