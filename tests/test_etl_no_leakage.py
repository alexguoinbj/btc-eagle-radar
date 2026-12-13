"""Phase 2 核心防泄露自动化测试：截断一致性、金十双轨物理隔离、有限 ffill 与审计校验。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.etl.build_feature_store import audit_master_table, build_master_table
from src.etl.schema import (
    ALL_ETL_COLUMNS,
    PRIMARY_KEY,
    SECTION_A_COLUMNS,
    SECTION_B_COLUMNS,
    SECTION_C_FUTURE_COLUMNS,
    SECTION_C_POST_COLUMNS,
)


def _load_default_cfg() -> dict:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default_15m.yaml"
    return load_config(cfg_path)


def _make_synthetic_market_data(n_bars: int = 300, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """构造含跨源缺口的合成 15m 永续/现货 K 线、8h 资金费率与 5m metrics 数据。"""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-01 00:00:00+00:00")
    open_times = pd.date_range(start=start, periods=n_bars, freq="15min", tz="UTC")
    close_times = open_times + pd.Timedelta(minutes=15) - pd.Timedelta(milliseconds=1)

    returns = rng.normal(0.0, 0.003, size=n_bars)
    close = 95000.0 * np.exp(np.cumsum(returns))
    open_ = np.r_[95000.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0005, 0.004, size=n_bars))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0005, 0.004, size=n_bars))
    volume = rng.uniform(50.0, 500.0, size=n_bars)
    taker_buy_vol = volume * rng.uniform(0.3, 0.7, size=n_bars)

    perp = pd.DataFrame(
        {
            "open_time_utc": open_times,
            "close_time_utc": close_times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "taker_buy_volume": taker_buy_vol,
        }
    )
    # 制造永续交易所维护断档（删除索引 60, 61）
    perp = perp.drop(index=[60, 61]).reset_index(drop=True)

    spot = perp.copy()
    spot["close"] = spot["close"] * (1.0 - rng.uniform(-0.0005, 0.001, size=len(spot)))
    spot["open"] = spot["open"] * 0.9998
    spot["high"] = np.maximum(spot["open"], spot["close"]) * 1.001
    spot["low"] = np.minimum(spot["open"], spot["close"]) * 0.999
    # 制造跨源现货缺口（删除索引 80, 81, 82）
    spot = spot.drop(index=[80, 81, 82]).reset_index(drop=True)

    # 8h 资金费率
    fund_times = pd.date_range(start=start, end=open_times[-1], freq="8h", tz="UTC")
    funding = pd.DataFrame(
        {
            "calc_time_utc": fund_times + pd.Timedelta(milliseconds=10),
            "last_funding_rate": rng.normal(0.0001, 0.00005, size=len(fund_times)),
        }
    )

    # 5m 级 OI metrics（含部分断档）
    m_times = pd.date_range(start=start, end=open_times[-1] + pd.Timedelta(minutes=15), freq="5min", tz="UTC")
    oi = 80000.0 + np.cumsum(rng.normal(0.0, 100.0, size=len(m_times)))
    metrics = pd.DataFrame(
        {
            "create_time_utc": m_times,
            "sum_open_interest": oi,
        }
    )
    metrics = metrics.drop(index=[120, 121, 122, 123]).reset_index(drop=True)
    return perp, spot, funding, metrics


def test_truncation_zero_leakage() -> None:
    """核心防泄露截断测试：完整区间 [0, T+100] 与截断区间 [0, T] 在 <= T 处数值差异必须 < 1e-12。"""
    cfg = _load_default_cfg()
    t_idx = 180
    perp_full, spot_full, funding_full, metrics_full = _make_synthetic_market_data(n_bars=t_idx + 101)

    # 构造覆盖截断点前后的金十事件
    bar_0_close = pd.Timestamp("2025-01-01 00:15:00+00:00")
    t_close_ts = bar_0_close + pd.Timedelta(minutes=15 * t_idx)
    jin10_rows = []
    for k, offset_bars in enumerate([30, 70, 110, 140, 165, 175, 195, 220]):
        ev_t = bar_0_close + pd.Timedelta(minutes=15 * offset_bars)
        pub_t = ev_t + pd.Timedelta(seconds=5)
        jin10_rows.append(
            {
                "scraped_at": pub_t + pd.Timedelta(seconds=1),
                "event_time": ev_t,
                "published_at": pub_t,
                "importance_star": 5 if k % 2 == 0 else 4,
                "is_red": (k % 2 == 0),
                "actual": 200.0 + k * 15.0,
                "consensus": 195.0 + k * 10.0,
                "previous": 190.0 + k * 10.0,
                "raw_text": f"macro event {k}",
            }
        )
    jin10_full = pd.DataFrame(jin10_rows)

    # 1) 完整区间 [0, T+100]
    master_full = build_master_table(
        perp_klines=perp_full,
        spot_klines=spot_full,
        funding_df=funding_full,
        metrics_df=metrics_full,
        jin10_df=jin10_full,
        cfg=cfg,
    )

    # 2) 截断区间 [0, T]：行情/衍生品严格截断至 <= t_close_ts；
    #    金十事前日程（event_time）属于已知日历保留，但 T 之后尚未发生的公布值 published_at 全部置空
    bar_delta = pd.Timedelta(minutes=15)
    perp_trunc = perp_full[perp_full["open_time_utc"] + bar_delta <= t_close_ts].copy()
    spot_trunc = spot_full[spot_full["open_time_utc"] + bar_delta <= t_close_ts].copy()
    funding_trunc = funding_full[funding_full["calc_time_utc"] <= t_close_ts].copy()
    metrics_trunc = metrics_full[metrics_full["create_time_utc"] <= t_close_ts].copy()

    jin10_trunc = jin10_full.copy()
    future_pub_mask = jin10_trunc["published_at"] >= t_close_ts
    jin10_trunc.loc[future_pub_mask, ["published_at", "actual", "is_red"]] = [pd.NaT, np.nan, False]

    master_trunc = build_master_table(
        perp_klines=perp_trunc,
        spot_klines=spot_trunc,
        funding_df=funding_trunc,
        metrics_df=metrics_trunc,
        jin10_df=jin10_trunc,
        cfg=cfg,
    )

    # 3) 逐列断言在所有 <= T 处，NaN 掩码一致且数值最大绝对差 < 1e-12
    full_slice = master_full[master_full[PRIMARY_KEY] <= t_close_ts].reset_index(drop=True)
    assert len(full_slice) == len(master_trunc)
    assert (full_slice[PRIMARY_KEY] == master_trunc[PRIMARY_KEY]).all()

    feature_cols = SECTION_A_COLUMNS + SECTION_B_COLUMNS + SECTION_C_FUTURE_COLUMNS + SECTION_C_POST_COLUMNS
    assert list(master_full.columns) == ALL_ETL_COLUMNS

    for col in feature_cols:
        s1 = full_slice[col].to_numpy(dtype="float64")
        s2 = master_trunc[col].to_numpy(dtype="float64")
        nan1 = np.isnan(s1)
        nan2 = np.isnan(s2)
        assert np.array_equal(nan1, nan2), f"列 {col} 在截断前后 NaN 位置不一致！"
        valid = ~nan1
        if np.any(valid):
            max_diff = float(np.max(np.abs(s1[valid] - s2[valid])))
            assert max_diff < 1e-12, f"列 {col} 疑似存在未来信息泄露，最大差异: {max_diff}"


def test_jin10_event_time_vs_published_at_isolation() -> None:
    """专项防泄露测试：event_time=13:30, published_at=13:30:05 时，公布值严禁出现在 13:30 收盘行。"""
    cfg = _load_default_cfg()
    start = pd.Timestamp("2025-01-10 12:00:00+00:00")
    open_times = pd.date_range(start=start, periods=16, freq="15min", tz="UTC")
    perp = pd.DataFrame(
        {
            "open_time_utc": open_times,
            "close_time_utc": open_times + pd.Timedelta(minutes=15) - pd.Timedelta(milliseconds=1),
            "open": 95000.0,
            "high": 95200.0,
            "low": 94800.0,
            "close": 95100.0,
            "volume": 100.0,
            "quote_volume": 9510000.0,
            "taker_buy_volume": 55.0,
        }
    )
    spot = perp.copy()
    funding = pd.DataFrame(columns=["calc_time_utc", "last_funding_rate"])
    metrics = pd.DataFrame(columns=["create_time_utc", "sum_open_interest"])

    jin10 = pd.DataFrame(
        [
            {
                "scraped_at": pd.Timestamp("2025-01-10 13:30:06+00:00"),
                "event_time": pd.Timestamp("2025-01-10 13:30:00+00:00"),
                "published_at": pd.Timestamp("2025-01-10 13:30:05+00:00"),
                "importance_star": 5,
                "is_red": True,
                "actual": 256.0,
                "consensus": 160.0,
                "previous": 212.0,
                "raw_text": "美国非农就业人口超预期",
            }
        ]
    )

    master = build_master_table(perp, spot, funding, metrics, jin10, cfg)
    row_1315 = master.loc[master[PRIMARY_KEY] == pd.Timestamp("2025-01-10 13:15:00+00:00")].iloc[0]
    row_1330 = master.loc[master[PRIMARY_KEY] == pd.Timestamp("2025-01-10 13:30:00+00:00")].iloc[0]
    row_1345 = master.loc[master[PRIMARY_KEY] == pd.Timestamp("2025-01-10 13:45:00+00:00")].iloc[0]

    # 13:15 收盘行：距离 13:30 还有 15 分钟，无事后冲击
    assert row_1315["mins_to_jin10_5star"] == pytest.approx(15.0)
    assert row_1315["jin10_5star_count_next_4h"] == 1
    assert row_1315["macro_surprise_z"] == pytest.approx(0.0)
    assert row_1315["jin10_cooldown_flag"] == 0

    # 13:30 收盘行：可见事前倒计时=0 且 is_jin10_5star_bar=1，但严禁看到 13:30:05 的公布值
    assert row_1330["mins_to_jin10_5star"] == pytest.approx(0.0)
    assert row_1330["is_jin10_5star_bar"] == 1
    assert row_1330["macro_surprise_z"] == pytest.approx(0.0)
    assert row_1330["jin10_flash_cnt_15m"] == 0
    assert row_1330["jin10_red_cnt_15m"] == 0
    assert row_1330["jin10_cooldown_flag"] == 0

    # 13:45 收盘行：13:30:05 已经严格落地，事后冲击与熔断冷却标志生效
    assert row_1345["macro_surprise_z"] > 0.0
    assert row_1345["jin10_flash_cnt_15m"] == 1
    assert row_1345["jin10_red_cnt_15m"] == 1
    assert row_1345["jin10_cooldown_flag"] == 1


def test_jin10_graceful_degrade_defaults_and_no_bfill_and_audit() -> None:
    cfg = _load_default_cfg()
    perp, spot, funding, metrics = _make_synthetic_market_data(n_bars=120)

    # 删除现货前 3 根，验证严禁 bfill（前 3 根 perp_spot_basis 必须仍为 NaN）
    spot_head_missing = spot.iloc[3:].reset_index(drop=True)
    master = build_master_table(perp, spot_head_missing, funding, metrics, jin10_df=None, cfg=cfg)

    assert master["perp_spot_basis"].iloc[:3].isna().all()
    assert (master["mins_to_jin10_5star"] == 240.0).all()
    assert (master["is_jin10_5star_bar"] == 0).all()
    assert (master["jin10_5star_count_next_4h"] == 0).all()
    assert (master["jin10_flash_cnt_15m"] == 0).all()
    assert (master["jin10_red_cnt_15m"] == 0).all()
    assert (master["macro_surprise_z"] == 0.0).all()
    assert (master["jin10_cooldown_flag"] == 0).all()

    audit = audit_master_table(master, interval="15m")
    assert audit["duplicate_timestamps"] == 0
    assert audit["time_gaps"] == 0
    assert audit["total_inf_values"] == 0
