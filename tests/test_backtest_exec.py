"""Phase 5 单元测试：三层门控 JSON 信号契约、保守撮合回测与四组消融对比报告。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest.ablation import run_ablation_suite
from src.backtest.engine import ConservativeBacktestEngine
from src.backtest.signal_composer import compose_signal_for_row
from src.config import load_config
from src.etl.schema import PRIMARY_KEY


def _load_cfg(tmp_path: Path | None = None) -> dict:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default_15m.yaml"
    return load_config(cfg_path, base_dir_override=str(tmp_path) if tmp_path else None)


def test_three_layer_gating_and_json_contract() -> None:
    cfg = _load_cfg()
    base_row = {
        PRIMARY_KEY: pd.Timestamp("2025-01-10 14:00:00+00:00"),
        "close": 100000.0,
        "jin10_cooldown_flag": 0,
        "mins_to_jin10_5star": 120.0,
        "c3_band_width_16": 0.030,
        "c3_upside_q50": 0.025,
        "c3_downside_q10": 0.015,
        "c3_long_rr": 1.8,
        "c3_short_rr": 0.7,
        "c3_agg_max_q90": 103000.0,
        "c3_agg_min_q50": 99000.0,
        "prob_long": 0.72,
        "prob_short": 0.25,
        "threshold_long": 0.60,
        "threshold_short": 0.60,
    }

    # 1) 三关全过 -> LONG，且验证 JSON 契约与动态风控公式
    sig = compose_signal_for_row(base_row, cfg)
    assert set(sig.keys()) == {
        "timestamp",
        "current_close",
        "stage1_chronos3_output",
        "stage2_lgbm_output",
        "final_trade_signal",
    }
    fts = sig["final_trade_signal"]
    assert fts["action"] == "LONG"
    assert fts["entry_type"] == "NEXT_BAR_OPEN_MARKET"
    # stop_pct = min(0.025, max(0.012, 0.015 * 1.1)) = 0.0165 -> hard_stop = 98350.0
    assert fts["hard_stop_price"] == pytest.approx(100000.0 * (1.0 - 0.0165), rel=1e-6)
    # act_pct = max(0.015, 0.8 * 0.025) = 0.020 -> trailing_act = 102000.0
    assert fts["trailing_activation_price"] == pytest.approx(102000.0, rel=1e-6)
    assert fts["trailing_callback_rate"] == pytest.approx(0.008)

    # 2) 金十熔断关拦截（冷却=1 或距 5 星 <= 15 分钟）
    r_cd = dict(base_row, jin10_cooldown_flag=1)
    assert compose_signal_for_row(r_cd, cfg)["final_trade_signal"]["action"] == "FLAT"
    r_soon = dict(base_row, mins_to_jin10_5star=15.0)
    assert compose_signal_for_row(r_soon, cfg)["final_trade_signal"]["action"] == "FLAT"

    # 3) Chronos-3 带宽过窄或赔率不足拦截
    r_narrow = dict(base_row, c3_band_width_16=0.010)
    assert compose_signal_for_row(r_narrow, cfg)["final_trade_signal"]["action"] == "FLAT"
    r_low_rr = dict(base_row, c3_long_rr=1.2)
    assert compose_signal_for_row(r_low_rr, cfg)["final_trade_signal"]["action"] == "FLAT"

    # 4) LightGBM 概率差不足 min_prob_margin 拦截
    r_margin = dict(base_row, prob_long=0.62, prob_short=0.59)
    assert compose_signal_for_row(r_margin, cfg)["final_trade_signal"]["action"] == "FLAT"


def test_backtest_engine_next_open_stop_priority_and_funding() -> None:
    """验证严格 t+1 open 入场、同根止损优先以及 UTC 08:00 资金费率准确结算。"""
    cfg = _load_cfg()
    cfg["backtest"]["taker_fee_rate"] = 0.0005
    cfg["backtest"]["slippage_rate"] = 0.0003
    cfg["labeling"]["horizon_bars"] = 4

    # 构造 5 根 15m K 线，覆盖 07:45 -> 08:45 UTC（08:00 触发一次资金费结算）
    ts = pd.date_range("2025-01-01 07:45:00+00:00", periods=5, freq="15min", tz="UTC")
    market = pd.DataFrame(
        {
            PRIMARY_KEY: ts,
            "open": [100.0, 102.0, 102.5, 102.5, 102.5],
            "high": [101.0, 103.0, 103.0, 103.0, 103.0],
            "low": [99.5, 101.5, 102.0, 102.0, 102.0],
            "close": [100.5, 102.5, 102.5, 102.5, 102.5],
            "funding_rate": [0.0001, 0.0010, 0.0001, 0.0001, 0.0001],  # 08:00 结算费率 0.1%
            "rv_16": [0.01, 0.01, 0.01, 0.01, 0.01],
        }
    )
    # 在 t=0 (07:45) 发出 LONG 信号 -> 必须按 t=1 (08:00) 的 open=102.0 叠加滑点成交，严禁用 t=0 close=100.5
    signals = pd.DataFrame(
        {
            PRIMARY_KEY: ts,
            "action": ["LONG", "FLAT", "FLAT", "FLAT", "FLAT"],
            "hard_stop_price": [95.0, np.nan, np.nan, np.nan, np.nan],
            "trailing_activation_price": [110.0, np.nan, np.nan, np.nan, np.nan],
            "trailing_callback_rate": [0.008] * 5,
        }
    )

    engine = ConservativeBacktestEngine(cfg)
    res = engine.run(market, signals)
    assert len(res.trades_df) == 1
    tr = res.trades_df.iloc[0]
    assert tr["entry_time"] == pd.Timestamp("2025-01-01 08:00:00+00:00")
    assert tr["entry_raw_price"] == pytest.approx(102.0)
    assert tr["entry_exec_price"] == pytest.approx(102.0 * 1.0003, rel=1e-5)
    # 08:00 整点持多单支付 0.0010 资金费
    assert tr["funding_pnl_pct"] == pytest.approx(-0.0010, abs=1e-6)
    assert tr["fee_cost_pct"] > 0.0009
    assert tr["slippage_cost_pct"] > 0.0005

    # 同根 K 线同时触及硬止损（99.0）与激活价（105.0），必须按先止损退出
    market_pin = market.copy()
    market_pin.loc[1, "high"] = 106.0
    market_pin.loc[1, "low"] = 98.0
    signals_pin = signals.copy()
    signals_pin.loc[0, "hard_stop_price"] = 99.0
    signals_pin.loc[0, "trailing_activation_price"] = 105.0
    res_pin = engine.run(market_pin, signals_pin)
    assert res_pin.trades_df.iloc[0]["exit_reason"] == "hard_stop"
    assert res_pin.trades_df.iloc[0]["net_pnl_pct"] < -0.02


def test_ablation_suite_auto_skip_exp4_and_full_report(tmp_path: Path) -> None:
    """端到端测试四组消融：无金十自动跳过 Exp 4，有金十全跑 4 组并生成 ablation_report.md。"""
    cfg = _load_cfg(tmp_path)
    cfg["modeling"]["train_days"] = 3
    cfg["modeling"]["test_days"] = 1
    cfg["modeling"]["lgbm_params"]["n_estimators"] = 25
    cfg["modeling"]["lgbm_params"]["min_child_samples"] = 10

    rng = np.random.default_rng(99)
    n = 650
    ts = pd.date_range("2025-01-01 00:15:00+00:00", periods=n, freq="15min", tz="UTC")
    sig = rng.normal(0.0, 1.0, size=n)
    close = 95000.0 * np.exp(np.cumsum(0.003 * sig + rng.normal(0.0, 0.007, size=n)))
    open_ = np.r_[95000.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.012, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.012, size=n))

    master = pd.DataFrame(
        {
            PRIMARY_KEY: ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(80, 300, size=n),
            "quote_volume": rng.uniform(80, 300, size=n) * close,
            "hl_range_pct": (high - low) / open_,
            "log_return_1": pd.Series(np.log(close)).diff().fillna(0.0),
            "taker_buy_ratio": np.clip(0.5 + 0.08 * sig, 0.0, 1.0),
            "oi_pct_change_1": rng.normal(0.0, 0.01, size=n),
            "perp_spot_basis": rng.normal(0.0002, 0.0005, size=n),
            "funding_rate": np.full(n, 0.0001),
            "rv_16": rng.uniform(0.005, 0.03, size=n),
            "mins_to_jin10_5star": np.full(n, 240.0),
            "is_jin10_5star_bar": np.zeros(n, dtype="int8"),
            "jin10_5star_count_next_4h": np.zeros(n, dtype="int32"),
            "jin10_flash_cnt_15m": np.zeros(n, dtype="int32"),
            "jin10_red_cnt_15m": np.zeros(n, dtype="int32"),
            "macro_surprise_z": np.zeros(n, dtype="float64"),
            "jin10_cooldown_flag": np.zeros(n, dtype="int8"),
            # Chronos-3 D 区特征
            "c3_step16_q10": close * 0.982,
            "c3_step16_q50": close * (1.0 + 0.005 * sig),
            "c3_step16_q90": close * 1.022,
            "c3_agg_max_q50": close * np.where(sig >= 0, 1.022, 1.008),
            "c3_agg_max_q90": close * 1.025,
            "c3_agg_min_q10": close * 0.987,
            "c3_agg_min_q50": close * np.where(sig < 0, 0.978, 0.992),
            "c3_upside_q50": np.where(sig >= 0, 0.022, 0.008),
            "c3_downside_q10": np.full(n, 0.013),
            "c3_long_rr": np.where(sig >= 0, 1.7, 0.6),
            "c3_short_rr": np.where(sig < 0, 1.7, 0.6),
            "c3_band_width_16": np.full(n, 0.04),
            "c3_skew_16": np.full(n, 1.0),
            "c3_drift_4": 0.002 * sig,
            "c3_drift_16": 0.005 * sig,
        }
    )

    # 1) 无金十数据：Exp 1~3 运行，Exp 4 自动跳过
    res_no_j10, report_path = run_ablation_suite(master, cfg)
    assert res_no_j10["Exp1"]["skipped"] is False
    assert res_no_j10["Exp2"]["skipped"] is False
    assert res_no_j10["Exp3"]["skipped"] is False
    assert res_no_j10["Exp4"]["skipped"] is True
    assert report_path.exists()
    md_text = report_path.read_text(encoding="utf-8")
    assert "Profit Factor" in md_text
    assert "c3_agg_min_q10" in md_text
    assert (tmp_path / "reports" / "equity_exp1.csv").exists()
    assert (tmp_path / "reports" / "equity_exp3.csv").exists()

    # 2) 注入金十数据：Exp 1~4 全部运行
    master_j10 = master.copy()
    master_j10.loc[100:110, "mins_to_jin10_5star"] = 10.0
    master_j10.loc[111, "jin10_cooldown_flag"] = 1
    res_with_j10, _ = run_ablation_suite(master_j10, cfg)
    assert res_with_j10["Exp4"]["skipped"] is False
