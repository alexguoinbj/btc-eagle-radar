"""波动率超越概率研究线单元测试：标签无泄露、跨阈值单调性、结构一致性与校准评估。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.etl.schema import PRIMARY_KEY
from src.volatility.vol_diagnostics import evaluate_probability_calibration
from src.volatility.vol_labels import build_volatility_labels, threshold_tag
from src.volatility.vol_prob_model import (
    VolatilityProbForecaster,
    enforce_decreasing_monotonicity,
)


def _load_vol_cfg() -> dict:
    p = Path(__file__).resolve().parents[1] / "configs" / "volatility_prob.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _make_synthetic_df(n: int = 750, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-09-01 00:15:00+00:00", periods=n, freq="15min", tz="UTC")
    # 制造明显的高低波动聚集区（GARCH-like），检验模型能否识别高波动状态
    vol_regime = np.where((np.arange(n) // 80) % 2 == 0, 0.0025, 0.011)
    rets = rng.normal(0.0, vol_regime)
    close = 60000.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[60000.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.2, 1.2, size=n) * vol_regime)
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.2, 1.2, size=n) * vol_regime)
    vol = rng.uniform(50, 300, size=n) * (vol_regime / 0.003)
    return pd.DataFrame(
        {
            PRIMARY_KEY: ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "quote_volume": vol * close,
            "hl_range_pct": (high - low) / open_,
            "log_return_1": pd.Series(np.log(close)).diff().fillna(0.0),
            "taker_buy_ratio": rng.uniform(0.4, 0.6, size=n),
            "oi_pct_change_1": rng.normal(0.0, 0.005, size=n),
            "perp_spot_basis": rng.normal(0.0, 0.0005, size=n),
            "funding_rate": np.full(n, 0.0001),
            "atr_14_pct": pd.Series((high - low) / close).rolling(14, min_periods=1).mean(),
            "rv_16": pd.Series(rets ** 2).rolling(16, min_periods=1).sum().pow(0.5),
            "is_us_session": ((ts.hour >= 13) & (ts.hour < 20)).astype("int8"),
            "is_weekend": (ts.dayofweek >= 5).astype("int8"),
            "mins_to_funding": np.full(n, 120.0),
        }
    )


def test_volatility_labels_exact_values_and_tail_nan() -> None:
    ts = pd.date_range("2026-12-01 00:15:00+00:00", periods=6, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            PRIMARY_KEY: ts,
            "open": [100.0, 100.0, 101.0, 102.0, 100.0, 99.0],
            "high": [100.5, 103.0, 104.0, 102.5, 101.0, 100.0],
            "low": [99.5, 99.0, 98.0, 99.5, 98.5, 98.0],
            "close": [100.0, 101.0, 102.0, 100.0, 99.0, 99.5],
        }
    )
    lbl = build_volatility_labels(df, horizon_bars=3, thresholds=[0.02, 0.05])

    # t=0 的未来 [t+1..t+3] high max=104.0, low min=98.0, close[0]=100.0
    # range = (104-98)/100 = 0.06, up = 0.04, down = 0.02, excursion = 0.04
    assert lbl["fut_range_pct"].iloc[0] == pytest.approx(0.06)
    assert lbl["fut_up_pct"].iloc[0] == pytest.approx(0.04)
    assert lbl["fut_down_pct"].iloc[0] == pytest.approx(0.02)
    assert lbl["fut_excursion_pct"].iloc[0] == pytest.approx(0.04)
    assert lbl["y_range_ge_5pct"].iloc[0] == 1.0
    assert lbl["y_excursion_ge_5pct"].iloc[0] == 0.0
    assert lbl["y_excursion_ge_2pct"].iloc[0] == 1.0

    # 尾部不足 horizon=3 的行（索引 3,4,5）必须为 NaN
    assert lbl["fut_range_pct"].iloc[3:].isna().all()
    assert lbl["y_range_ge_2pct"].iloc[3:].isna().all()


def test_enforce_decreasing_monotonicity() -> None:
    raw = np.array([[0.70, 0.80, 0.40, 0.50, 0.10]])
    fixed = enforce_decreasing_monotonicity(raw)
    assert fixed.shape == raw.shape
    assert np.all(np.diff(fixed[0]) <= 1e-12)
    assert np.all((fixed >= 0.0) & (fixed <= 1.0))


def test_forecaster_oof_monotonicity_structural_consistency_and_live() -> None:
    cfg = _load_vol_cfg()
    cfg["modeling"]["train_days"] = 3
    cfg["modeling"]["test_days"] = 1
    cfg["modeling"]["purge_gap_bars"] = 16
    cfg["modeling"]["lgbm_params"]["n_estimators"] = 25
    cfg["modeling"]["lgbm_params"]["min_child_samples"] = 15
    cfg["volatility"]["thresholds"] = [0.005, 0.01, 0.02, 0.03]

    df = _make_synthetic_df(n=650)
    forecaster = VolatilityProbForecaster(cfg)
    oof_df, feat_cols = forecaster.fit_predict_oof(df, horizon_bars=4)

    assert len(feat_cols) >= 10
    assert len(oof_df) > 100

    # 1) 验证跨阈值严格单调非递增
    ths = cfg["volatility"]["thresholds"]
    tags = [threshold_tag(t) for t in ths]
    for m in cfg["volatility"]["metrics"]:
        mat = oof_df[[f"prob_{m}_ge_{tag}" for tag in tags]].to_numpy()
        assert np.all(np.diff(mat, axis=1) <= 1e-12), f"{m} 存在跨阈值概率反转！"

    # 2) 验证物理结构一致性：P(range) >= P(excursion) >= max(P(up), P(down))
    for tag in tags:
        p_rng = oof_df[f"prob_range_ge_{tag}"].to_numpy()
        p_exc = oof_df[f"prob_excursion_ge_{tag}"].to_numpy()
        p_up = oof_df[f"prob_up_ge_{tag}"].to_numpy()
        p_dn = oof_df[f"prob_down_ge_{tag}"].to_numpy()
        assert np.all(p_rng + 1e-12 >= p_exc)
        assert np.all(p_exc + 1e-12 >= np.maximum(p_up, p_dn))

    # 3) 验证校准诊断评估（在有波动率聚集的数据上 AUC 应显著 > 0.60）
    diag = evaluate_probability_calibration(oof_df, cfg["volatility"]["metrics"], ths)
    assert diag["n_oof_rows"] == len(oof_df)
    exc_1pct = [r for r in diag["summary"] if r["metric"] == "excursion" and r["threshold_pct"] == 1.0][0]
    assert exc_1pct["roc_auc"] is not None and exc_1pct["roc_auc"] > 0.60
    assert 0.0 <= exc_1pct["ece"] <= 1.0

    # 4) 验证实时单点预测输出结构
    live = forecaster.predict_latest(df, horizon_bars=4)
    assert len(live["curve"]) == len(ths)
    assert live["curve"][0]["prob_range"] >= live["curve"][-1]["prob_range"]
