"""Phase 4 单元测试：三重障碍路径标签器（同根止损优先、扣费逻辑）与 Purged Walk-Forward CV。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.etl.schema import PRIMARY_KEY
from src.labeling.triple_barrier import generate_triple_barrier_labels
from src.modeling.lgbm_walkforward import (
    PurgedWalkForwardTrainer,
    calibrate_probability_threshold,
    generate_purged_walkforward_splits,
)


def _base_cfg(tmp_path: Path | None = None) -> dict:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default_15m.yaml"
    return load_config(cfg_path, base_dir_override=str(tmp_path) if tmp_path else None)


def _make_ohlc(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01 00:15:00+00:00", periods=len(rows), freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            PRIMARY_KEY: ts,
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
        }
    )


def test_same_bar_stop_loss_takes_priority_over_activation() -> None:
    """核心规则：同根 K 线同时触及硬止损（-2.5%）与盈利激活（+1.5%）时，一律保守按先止损处理。"""
    cfg = _base_cfg()
    cfg["labeling"]["horizon_bars"] = 4
    cfg["backtest"]["taker_fee_rate"] = 0.0005
    cfg["backtest"]["slippage_rate"] = 0.0

    # t=0 的信号在 t=1 open=100 入场；t=1 同根 K 线 high=105(+5% 触及激活) 且 low=97(-3% 触及硬止损)
    rows = [
        (100.0, 100.5, 99.5, 100.0),  # t=0
        (100.0, 105.0, 97.0, 104.0),  # t=1: 同根双向剧烈插针
        (104.0, 106.0, 103.5, 105.0),
        (105.0, 106.0, 104.0, 105.5),
        (105.5, 106.0, 105.0, 106.0),
    ]
    df = _make_ohlc(rows)
    labels = generate_triple_barrier_labels(df, cfg)

    # 做多：必须按硬止损 -2.5% 出场，而非按激活后获利，y_long == 0 且净收益约 -2.6%
    assert labels["y_long"].iloc[0] == 0.0
    assert labels["net_ret_long"].iloc[0] < -0.025

    # 做空：t=1 high=105(+5% 触及做空硬止损 +2.5%) 且 low=97(-3% 触及做空激活 -1.5%)，同样按硬止损出场
    assert labels["y_short"].iloc[0] == 0.0
    assert labels["net_ret_short"].iloc[0] < -0.025


def test_trailing_stop_activation_and_fee_deduction() -> None:
    """验证盈利激活 + 回调平仓以及双边手续费/滑点扣除后微利转负的标签归零。"""
    cfg = _base_cfg()
    cfg["labeling"]["horizon_bars"] = 4
    cfg["labeling"]["hard_stop_pct"] = 0.025
    cfg["labeling"]["trailing_activation_pct"] = 0.015
    cfg["labeling"]["trailing_callback_rate"] = 0.008
    cfg["backtest"]["taker_fee_rate"] = 0.0005
    cfg["backtest"]["slippage_rate"] = 0.0003

    # 场景 1：做多 t=1 open=100 -> t=2 涨至 103 激活 -> t=3 回落触及 103*(1-0.008)=102.176 平仓 -> 扣费净赚 -> y_long=1
    rows_win = [
        (100.0, 100.2, 99.8, 100.0),
        (100.0, 101.0, 99.5, 100.8),
        (100.8, 103.0, 100.8, 102.8),  # 激活且 peak=103.0
        (102.8, 102.9, 101.5, 101.8),  # 触发 102.176 移动止盈
        (101.8, 101.9, 101.0, 101.2),
    ]
    lbl_win = generate_triple_barrier_labels(_make_ohlc(rows_win), cfg)
    assert lbl_win["y_long"].iloc[0] == 1.0
    assert lbl_win["net_ret_long"].iloc[0] > 0.015

    # 场景 2：手续费与滑点吞噬净利测试（设极高费率 2% 使毛利 +1.5% 扣费后为负 -> y_long 必须为 0）
    cfg_high_fee = _base_cfg()
    cfg_high_fee["labeling"]["horizon_bars"] = 4
    cfg_high_fee["backtest"]["taker_fee_rate"] = 0.02
    cfg_high_fee["backtest"]["slippage_rate"] = 0.005
    lbl_fee = generate_triple_barrier_labels(_make_ohlc(rows_win), cfg_high_fee)
    assert lbl_fee["net_ret_long"].iloc[0] < 0.0
    assert lbl_fee["y_long"].iloc[0] == 0.0

    # 尾部不足 horizon 的行标签必须为 NaN
    assert lbl_win["y_long"].iloc[1:].isna().all()


def test_purged_walkforward_splits_strict_gap() -> None:
    """严格校验训练集末尾与测试集开头、以及内部训练与内部验证之间均存在 >= 16 根 Purge Gap。"""
    splits = generate_purged_walkforward_splits(
        n_samples=1000,
        train_bars=300,
        test_bars=100,
        purge_gap_bars=16,
        val_ratio=0.2,
    )
    assert len(splits) >= 5
    for i, sp in enumerate(splits):
        # 训练集最后索引为 train_end - 1，测试集首个索引为 test_start，中间间隔严格 >= 16 根未使用 K 线
        assert sp.test_start - sp.train_end >= 16
        assert sp.inner_val_start - sp.inner_train_end >= 16
        assert sp.inner_train_start == sp.train_start
        assert sp.inner_val_end == sp.train_end
        if i > 0:
            # 测试集按时间严格单调前推且不重叠
            assert sp.test_start == splits[i - 1].test_end

    # 企图把 purge_gap_bars 设小于 16 必须报错
    with pytest.raises(ValueError, match="purge_gap_bars"):
        generate_purged_walkforward_splits(n_samples=1000, train_bars=300, test_bars=100, purge_gap_bars=8)


def test_trainer_end_to_end_oof_and_threshold_calibration(tmp_path: Path) -> None:
    """端到端测试 PurgedWalkForwardTrainer 输出 oof_predictions.parquet 与 Feature Importance Top-20。"""
    cfg = _base_cfg(tmp_path)
    cfg["modeling"]["train_days"] = 3  # 3 * 96 = 288 bars
    cfg["modeling"]["test_days"] = 1   # 1 * 96 = 96 bars
    cfg["modeling"]["lgbm_params"]["n_estimators"] = 30
    cfg["modeling"]["lgbm_params"]["min_child_samples"] = 10

    rng = np.random.default_rng(123)
    n = 650
    ts = pd.date_range("2025-01-01 00:15:00+00:00", periods=n, freq="15min", tz="UTC")
    signal = rng.normal(0.0, 1.0, size=n)
    # 构造带一定趋势波幅的价格序列，保证正负例均存在
    step_ret = 0.004 * signal + rng.normal(0.0, 0.008, size=n)
    close = 95000.0 * np.exp(np.cumsum(step_ret))
    open_ = np.r_[95000.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.012, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.012, size=n))

    master = pd.DataFrame(
        {
            PRIMARY_KEY: ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(50, 300, size=n),
            "quote_volume": rng.uniform(50, 300, size=n) * close,
            "taker_buy_ratio": np.clip(0.5 + 0.1 * signal, 0.0, 1.0),
            "oi_pct_change_1": rng.normal(0.0, 0.01, size=n),
            "perp_spot_basis": rng.normal(0.0, 0.001, size=n),
            "c3_upside_q50": np.clip(0.015 + 0.005 * signal, 0.0, 0.05),
            "c3_long_rr": np.clip(1.5 + 0.4 * signal, 0.2, 5.0),
        }
    )

    labels = generate_triple_barrier_labels(master, cfg)
    trainer = PurgedWalkForwardTrainer(cfg)
    oof_df, summary = trainer.fit_predict_oof(master, labels, save_outputs=True)

    assert summary["num_folds"] >= 2
    assert len(oof_df) == summary["oof_rows"]
    assert {"prob_long", "prob_short", "threshold_long", "threshold_short", "fold_id"}.issubset(oof_df.columns)
    assert (tmp_path / "oof_predictions.parquet").exists()
    assert (tmp_path / "reports" / "feature_importance_top20.json").exists()

    # 单独测试阈值校准确实能选出高净收益阈值而非固定 0.5
    p_synth = np.linspace(0.1, 0.9, 100)
    r_synth = np.where(p_synth >= 0.72, 0.02, -0.01)
    best_th = calibrate_probability_threshold(p_synth, r_synth, min_signals=5)
    assert best_th >= 0.65
