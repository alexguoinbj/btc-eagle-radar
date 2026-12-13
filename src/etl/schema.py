"""Master Wide Table 四大分区 Schema 定义。"""

from __future__ import annotations

PRIMARY_KEY = "timestamp"

# A 区：基础行情
SECTION_A_COLUMNS: list[str] = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "hl_range_pct",
    "log_return_1",
    "log_return_4",
    "log_return_16",
]

# B 区：盘口与衍生品微结构（全量留给 LightGBM）
SECTION_B_COLUMNS: list[str] = [
    "taker_buy_ratio",
    "cvd_4",
    "cvd_16",
    "cvd_64",
    "vol_zscore_32",
    "oi",
    "oi_pct_change_1",
    "oi_pct_change_4",
    "oi_pct_change_16",
    "perp_spot_basis",
    "basis_zscore_96",
    "funding_rate",
    "liq_long_usd",
    "liq_short_usd",
    "atr_14_pct",
    "rv_16",
    "dist_to_high_96",
    "dist_to_low_96",
]

# C 区（事前已知，可进入 Chronos-3 future_df）
SECTION_C_FUTURE_COLUMNS: list[str] = [
    "is_us_session",
    "is_weekend",
    "mins_to_funding",
    "mins_to_jin10_5star",
    "is_jin10_5star_bar",
    "jin10_5star_count_next_4h",
]

# C 区（事后冲击，严格按 timestamp > published_at 关联）
SECTION_C_POST_COLUMNS: list[str] = [
    "jin10_flash_cnt_15m",
    "jin10_red_cnt_15m",
    "macro_surprise_z",
    "jin10_cooldown_flag",
]

# D 区（Phase 3 Chronos-3 推理回写特征清单）
SECTION_D_COLUMNS: list[str] = [
    "c3_step16_q10",
    "c3_step16_q50",
    "c3_step16_q90",
    "c3_agg_max_q50",
    "c3_agg_max_q90",
    "c3_agg_min_q10",
    "c3_agg_min_q50",
    "c3_upside_q50",
    "c3_downside_q10",
    "c3_long_rr",
    "c3_short_rr",
    "c3_band_width_16",
    "c3_skew_16",
    "c3_drift_4",
    "c3_drift_16",
]

ALL_ETL_COLUMNS: list[str] = (
    [PRIMARY_KEY]
    + SECTION_A_COLUMNS
    + SECTION_B_COLUMNS
    + SECTION_C_FUTURE_COLUMNS
    + SECTION_C_POST_COLUMNS
)
