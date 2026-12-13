"""Phase 3 单元测试：窄表切片契约、精度自适应、三头推理、断点续跑一致性与校准诊断。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.chronos_runner.diagnostics import evaluate_chronos_calibration
from src.chronos_runner.runner import Chronos3Runner, merge_d_section_to_master, select_torch_dtype
from src.chronos_runner.slicer import build_narrow_slice, get_narrow_column_contract
from src.config import load_config
from src.etl.schema import PRIMARY_KEY, SECTION_D_COLUMNS


def _make_master_df(n_bars: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    ts = pd.date_range("2025-01-01 00:15:00+00:00", periods=n_bars, freq="15min", tz="UTC")
    close = 95000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n_bars)))
    high = close * 1.003
    low = close * 0.997
    return pd.DataFrame(
        {
            PRIMARY_KEY: ts,
            "open": close,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(50, 200, size=n_bars),
            "quote_volume": rng.uniform(50, 200, size=n_bars) * close,
            "hl_range_pct": (high - low) / close,
            "log_return_1": pd.Series(np.log(close)).diff().fillna(0.0),
            "taker_buy_ratio": rng.uniform(0.4, 0.6, size=n_bars),
            "oi_pct_change_1": rng.normal(0.0, 0.005, size=n_bars),
            "perp_spot_basis": rng.normal(0.0002, 0.0001, size=n_bars),
            "funding_rate": np.full(n_bars, 0.0001),
            "is_us_session": ((ts.hour >= 13) & (ts.hour < 20)).astype("int8"),
            "is_weekend": (ts.dayofweek >= 5).astype("int8"),
            "mins_to_funding": np.full(n_bars, 120.0),
            "mins_to_jin10_5star": np.full(n_bars, 240.0),
            "jin10_cooldown_flag": np.zeros(n_bars, dtype="int8"),
            "macro_surprise_z": np.zeros(n_bars, dtype="float64"),
        }
    )


class DeterministicMockChronosBackend:
    """确定性三头 Mock 后端，支持在指定调用次数后抛出异常以模拟 Colab 断连。"""

    def __init__(self, fail_after_batches: int | None = None) -> None:
        self.fail_after_batches = fail_after_batches
        self.path_calls = 0
        self.seen_aggregations: list[str | None] = []

    def predict_df(
        self,
        context_df: pd.DataFrame,
        future_df: pd.DataFrame,
        prediction_length: int,
        quantile_levels: list[float],
        target: str,
        aggregation: str | None = None,
    ) -> pd.DataFrame:
        self.seen_aggregations.append(aggregation)
        if aggregation is None:
            self.path_calls += 1
            if self.fail_after_batches is not None and self.path_calls > self.fail_after_batches:
                raise ConnectionError("模拟 Colab Runtime 断连中断！")

        rows: list[dict] = []
        for uid, ctx_g in context_df.groupby("item_id", sort=False):
            fut_g = future_df[future_df["item_id"] == uid].sort_values(PRIMARY_KEY)
            last_close = float(ctx_g[target].iloc[-1])

            if aggregation is None:
                for step_i, ts_val in enumerate(fut_g[PRIMARY_KEY].tolist(), start=1):
                    rec: dict = {"item_id": uid, PRIMARY_KEY: ts_val}
                    drift = 0.0005 * step_i
                    spread = 0.001 * step_i
                    for q in quantile_levels:
                        rec[str(q)] = last_close * (1.0 + drift + (q - 0.5) * 2.0 * spread)
                    rows.append(rec)
            elif aggregation == "max":
                rec = {"item_id": uid, PRIMARY_KEY: fut_g[PRIMARY_KEY].iloc[-1]}
                for q in quantile_levels:
                    # 10% -> +1.0%, 50% -> +2.0%, 90% -> +3.0%
                    rec[str(q)] = last_close * (1.0 + 0.01 + (q - 0.1) * 0.025)
                rows.append(rec)
            elif aggregation == "min":
                rec = {"item_id": uid, PRIMARY_KEY: fut_g[PRIMARY_KEY].iloc[-1]}
                for q in quantile_levels:
                    # 10% -> -1.2%, 50% -> -0.8%, 90% -> -0.4%
                    rec[str(q)] = last_close * (1.0 - 0.012 + (q - 0.1) * 0.01)
                rows.append(rec)
            else:
                raise ValueError(f"未知 aggregation: {aggregation}")
        return pd.DataFrame(rows)


def _load_small_ctx_cfg(tmp_path: Path) -> dict:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default_15m.yaml"
    cfg = load_config(cfg_path, base_dir_override=str(tmp_path))
    cfg["time"]["context_length"] = 32  # 16 的整数倍，加速单元测试
    cfg["chronos3"]["batch_size"] = 3
    cfg["chronos3"]["checkpoint_every_n"] = 3
    return cfg


def test_narrow_slice_contract_and_timestamps(tmp_path: Path) -> None:
    cfg = _load_small_ctx_cfg(tmp_path)
    master = _make_master_df(100)
    cutoff_idx = 50
    sl = build_narrow_slice(master, cutoff_idx, cfg)

    expected_t = master[PRIMARY_KEY].iloc[cutoff_idx]
    assert sl.cutoff_timestamp == expected_t
    assert len(sl.context_df) == 32
    assert sl.context_df[PRIMARY_KEY].max() == expected_t

    # context_df 业务特征列必须严格 <= 10 列
    ctx_feat_cols = [c for c in sl.context_df.columns if c not in {"item_id", PRIMARY_KEY}]
    assert len(ctx_feat_cols) == 10
    assert "macro_surprise_z" not in ctx_feat_cols
    assert "jin10_cooldown_flag" not in ctx_feat_cols

    # future_df 必须严格仅含 4 列未来已知特征，且时间轴为 [t+1, t+16]
    fut_feat_cols = [c for c in sl.future_df.columns if c not in {"item_id", PRIMARY_KEY}]
    assert fut_feat_cols == ["is_us_session", "is_weekend", "mins_to_funding", "mins_to_jin10_5star"]
    assert len(sl.future_df) == 16
    assert sl.future_df[PRIMARY_KEY].iloc[0] == expected_t + pd.Timedelta(minutes=15)
    assert sl.future_df[PRIMARY_KEY].iloc[-1] == expected_t + pd.Timedelta(minutes=15 * 16)

    # 超出 10 列或开启 text 必须拒绝
    bad_cfg = _load_small_ctx_cfg(tmp_path)
    bad_cfg["chronos3"]["historical_covariates"].append("volume")
    with pytest.raises(ValueError, match="超过上限"):
        get_narrow_column_contract(bad_cfg)


def test_select_torch_dtype_adaptive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert select_torch_dtype() == ("cuda", torch.bfloat16)

    # T4 (SM 7.5) 即使 is_bf16_supported 返回 True 也应强制切换 float16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (7, 5))
    assert select_torch_dtype() == ("cuda", torch.float16)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_torch_dtype() == ("cpu", torch.float32)


def test_three_head_inference_and_checkpoint_resume_equivalence(tmp_path: Path) -> None:
    master = _make_master_df(120)
    cutoffs = list(range(40, 52))  # 12 个切点，batch_size=3 -> 4 个 batch

    # A 路：完整连续运行
    cfg_cont = _load_small_ctx_cfg(tmp_path / "continuous")
    backend_cont = DeterministicMockChronosBackend()
    runner_cont = Chronos3Runner(cfg_cont, backend=backend_cont)
    df_cont, stats_cont = runner_cont.run_inference(master, cutoff_indices=cutoffs)

    assert len(df_cont) == 12
    assert stats_cont.newly_inferred == 12
    assert stats_cont.skipped_from_checkpoint == 0
    assert set(SECTION_D_COLUMNS).issubset(df_cont.columns)
    assert backend_cont.seen_aggregations[:3] == [None, "max", "min"]

    # 校验关键 D 区比率公式（与 Mock 定义精确对应）
    # upside_q50 = +2.0%, downside_q10 = +1.2% -> long_rr = 0.02 / 0.012
    assert df_cont["c3_upside_q50"].iloc[0] == pytest.approx(0.02, rel=1e-6)
    assert df_cont["c3_downside_q10"].iloc[0] == pytest.approx(0.012, rel=1e-6)
    assert df_cont["c3_long_rr"].iloc[0] == pytest.approx(0.02 / 0.012, rel=1e-6)

    # B 路：前 2 个 batch 后模拟断连，随后重启续跑
    cfg_resume = _load_small_ctx_cfg(tmp_path / "resumed")
    runner_part1 = Chronos3Runner(cfg_resume, backend=DeterministicMockChronosBackend(fail_after_batches=2))
    with pytest.raises(ConnectionError, match="断连"):
        runner_part1.run_inference(master, cutoff_indices=cutoffs)

    # 重启续跑
    runner_part2 = Chronos3Runner(cfg_resume, backend=DeterministicMockChronosBackend())
    df_resumed, stats_resumed = runner_part2.run_inference(master, cutoff_indices=cutoffs)

    assert stats_resumed.skipped_from_checkpoint == 6
    assert stats_resumed.newly_inferred == 6
    assert len(df_resumed) == 12
    pd.testing.assert_frame_equal(df_cont, df_resumed, rtol=0.0, atol=1e-12)

    # 合并回写宽表校验
    merged = merge_d_section_to_master(master, df_resumed)
    assert len(merged) == len(master)
    assert merged["c3_long_rr"].notna().sum() == 12


def test_calibration_diagnostics(tmp_path: Path) -> None:
    cfg = _load_small_ctx_cfg(tmp_path)
    master = _make_master_df(120)
    cutoffs = list(range(40, 80))
    runner = Chronos3Runner(cfg, backend=DeterministicMockChronosBackend())
    c3_df, stats = runner.run_inference(master, cutoff_indices=cutoffs)

    diag = evaluate_chronos_calibration(master, c3_df, horizon=16, stats=stats)
    assert diag["n_samples"] == 40
    assert diag["wql_step16"] is not None and diag["wql_step16"] >= 0.0
    assert 0.0 <= diag["coverage_80_pct"] <= 1.0
    assert 0.0 <= diag["coverage_90_pct"] <= 1.0
    assert 0.0 <= diag["agg_min_q10_survival_rate"] <= 1.0
    assert diag["inference_perf"]["newly_inferred"] == 40
