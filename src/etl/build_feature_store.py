"""防泄露 ETL 引擎与超级大宽表（Master Wide Table）构建器。

严格遵循四条防泄露铁律：
1. 闭区间时间戳对齐：第 t 行（收盘 UTC 时间戳）仅使用 <= t 闭合数据。
2. 金十日程与公布值物理拆表：事前列基于 event_time，事后冲击列严格按 timestamp > published_at。
3. 缺失值处理红线：仅允许有限前向填充 ffill(limit=ffill_limit_bars)，严禁 bfill/interpolate。
4. 滚动标准化红线：所有 Z-score 与极值距离仅基于过去固定滚动窗口计算，严禁全表统计。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import resolve_data_path
from src.etl.schema import ALL_ETL_COLUMNS, PRIMARY_KEY
from src.ingest.binance_ingest import iter_year_months
from src.ingest.jin10_ingest import empty_jin10_dataframe, load_jin10_raw

logger = logging.getLogger(__name__)

_INTERVAL_TO_TIMEDELTA: dict[str, pd.Timedelta] = {
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
}


def interval_to_timedelta(interval: str) -> pd.Timedelta:
    if interval not in _INTERVAL_TO_TIMEDELTA:
        raise ValueError(f"不支持的周期 '{interval}'，允许值: {list(_INTERVAL_TO_TIMEDELTA)}")
    return _INTERVAL_TO_TIMEDELTA[interval]


def _parse_hhmm_to_minutes(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    return h * 60 + m


def _safe_rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std(ddof=0)
    z = (series - mean) / std
    # 当窗口已满但方差极小（常量序列）时置 0，避免 inf
    zero_std_mask = mean.notna() & (std.isna() | (std <= 1e-12))
    z = z.mask(zero_std_mask, 0.0)
    return z.astype("float64")


def _align_klines_to_close_grid(
    df: pd.DataFrame,
    bar_delta: pd.Timedelta,
    grid: pd.DatetimeIndex,
    ffill_limit: int,
    prefix: str = "",
) -> pd.DataFrame:
    """将原始 K 线按收盘整点 UTC 时间戳（open_time_utc + bar_delta）对齐到连续时间轴。"""
    work = df.copy()
    if "open_time_utc" not in work.columns:
        raise ValueError("K 线数据缺少 open_time_utc 列。")
    work[PRIMARY_KEY] = pd.to_datetime(work["open_time_utc"], utc=True) + bar_delta
    work = work.sort_values(PRIMARY_KEY).drop_duplicates(subset=[PRIMARY_KEY], keep="last")
    work = work.set_index(PRIMARY_KEY).reindex(grid)

    # 价格列有限前向填充（严禁 bfill / interpolate）
    price_cols = ["open", "high", "low", "close"]
    is_missing_bar = work["close"].isna()
    for col in price_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce").ffill(limit=ffill_limit)

    # 断档 bar（在有限 ffill 范围内）：用前一根收盘价作为静态 OHLC，成交量记 0
    filled_gap = is_missing_bar & work["close"].notna()
    if filled_gap.any():
        work.loc[filled_gap, "open"] = work.loc[filled_gap, "close"]
        work.loc[filled_gap, "high"] = work.loc[filled_gap, "close"]
        work.loc[filled_gap, "low"] = work.loc[filled_gap, "close"]

    for vcol in ["volume", "quote_volume", "taker_buy_volume"]:
        if vcol in work.columns:
            work[vcol] = pd.to_numeric(work[vcol], errors="coerce")
            work.loc[filled_gap, vcol] = 0.0

    keep_cols = [c for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume"] if c in work.columns]
    out = work[keep_cols].copy()
    if prefix:
        out = out.add_prefix(prefix)
    return out


def _compute_session_and_funding_countdown(
    grid: pd.DatetimeIndex,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """计算确定性时段列（事前已知）。"""
    feat_cfg = cfg["features"]
    us_start_min = _parse_hhmm_to_minutes(feat_cfg.get("us_session_utc_start", "13:30"))
    us_end_min = _parse_hhmm_to_minutes(feat_cfg.get("us_session_utc_end", "20:00"))
    settlement_hours = sorted(int(h) for h in feat_cfg.get("funding_settlement_hours_utc", [0, 8, 16]))

    minutes_of_day = grid.hour * 60 + grid.minute + grid.second / 60.0
    is_us_session = ((minutes_of_day >= us_start_min) & (minutes_of_day <= us_end_min)).astype("int8")
    is_weekend = (grid.dayofweek >= 5).astype("int8")

    # 计算距下一次资金费率结算的分钟数（结算时刻本身为 0.0）
    settlement_mins = [h * 60.0 for h in settlement_hours] + [settlement_hours[0] * 60.0 + 1440.0]
    mins_arr = minutes_of_day.to_numpy(dtype="float64")
    mins_to_funding = np.full(len(mins_arr), np.inf, dtype="float64")
    for sm in settlement_mins:
        diff = sm - mins_arr
        diff = np.where(diff >= 0.0, diff, np.inf)
        mins_to_funding = np.minimum(mins_to_funding, diff)

    return pd.DataFrame(
        {
            "is_us_session": is_us_session,
            "is_weekend": is_weekend,
            "mins_to_funding": mins_to_funding,
        },
        index=grid,
    )


def _compute_jin10_features(
    grid: pd.DatetimeIndex,
    bar_delta: pd.Timedelta,
    jin10_df: pd.DataFrame | None,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """物理双轨计算金十事前日程特征与事后冲击特征（严格零泄露）。

    - 事前轨道：仅使用 event_time（日程预定发布时间）。
    - 事后轨道：严格按 published_at < timestamp 关联，杜绝同 bar 未来泄露。
    """
    feat_cfg = cfg["features"]
    cap_mins = float(feat_cfg.get("jin10_countdown_cap_mins", 240))
    high_star = int(feat_cfg.get("jin10_high_star_threshold", 4))
    cooldown_mins = float(feat_cfg.get("jin10_cooldown_mins", 15))
    surprise_z_thresh = float(feat_cfg.get("jin10_surprise_z_threshold", 2.0))

    n = len(grid)
    out = pd.DataFrame(
        {
            "mins_to_jin10_5star": np.full(n, cap_mins, dtype="float64"),
            "is_jin10_5star_bar": np.zeros(n, dtype="int8"),
            "jin10_5star_count_next_4h": np.zeros(n, dtype="int32"),
            "jin10_flash_cnt_15m": np.zeros(n, dtype="int32"),
            "jin10_red_cnt_15m": np.zeros(n, dtype="int32"),
            "macro_surprise_z": np.zeros(n, dtype="float64"),
            "jin10_cooldown_flag": np.zeros(n, dtype="int8"),
        },
        index=grid,
    )

    if jin10_df is None or jin10_df.empty:
        return out

    grid_ns = grid.asi8  # int64 nanoseconds (UTC)
    bar_ns = int(bar_delta.value)
    four_h_ns = int(pd.Timedelta(hours=4).value)
    window_15m_ns = int(pd.Timedelta(minutes=15).value)
    cooldown_ns = int(pd.Timedelta(minutes=cooldown_mins).value)

    # ---------- 轨道 1：事前日程表（仅用 event_time） ----------
    cal = jin10_df.dropna(subset=["event_time"]).copy()
    if not cal.empty:
        cal["importance_star"] = pd.to_numeric(cal["importance_star"], errors="coerce").fillna(0)
        high_cal = cal[cal["importance_star"] >= high_star]
        if not high_cal.empty:
            ev_ns = np.sort(pd.to_datetime(high_cal["event_time"], utc=True).astype("int64").to_numpy())
            # 1) 距下次高星事件分钟数（event_time >= timestamp）
            idx_next = np.searchsorted(ev_ns, grid_ns, side="left")
            has_next = idx_next < len(ev_ns)
            mins_next = np.full(n, cap_mins, dtype="float64")
            if np.any(has_next):
                diff_mins = (ev_ns[idx_next[has_next]] - grid_ns[has_next]) / 60e9
                mins_next[has_next] = np.minimum(diff_mins, cap_mins)
            out["mins_to_jin10_5star"] = mins_next

            # 2) 当前 K 线区间 (timestamp - bar_delta, timestamp] 内是否有高星事件
            left_bar = np.searchsorted(ev_ns, grid_ns - bar_ns, side="right")
            right_bar = np.searchsorted(ev_ns, grid_ns, side="right")
            out["is_jin10_5star_bar"] = (right_bar > left_bar).astype("int8")

            # 3) 未来 4h (timestamp, timestamp + 4h] 内高星事件个数
            left_4h = np.searchsorted(ev_ns, grid_ns, side="right")
            right_4h = np.searchsorted(ev_ns, grid_ns + four_h_ns, side="right")
            out["jin10_5star_count_next_4h"] = (right_4h - left_4h).astype("int32")

    # ---------- 轨道 2：事后公布表（严格 timestamp > published_at） ----------
    pub = jin10_df.dropna(subset=["published_at"]).copy()
    if not pub.empty:
        pub["published_at"] = pd.to_datetime(pub["published_at"], utc=True)
        pub = pub.sort_values("published_at").reset_index(drop=True)
        pub_ns = pub["published_at"].astype("int64").to_numpy()
        is_red = pub["is_red"].fillna(False).astype(bool).to_numpy()

        # 因果计算每条公布记录的 macro_surprise_z（仅使用严格早于该条记录的历史已公布样本）
        actual = pd.to_numeric(pub["actual"], errors="coerce").to_numpy(dtype="float64")
        consensus = pd.to_numeric(pub["consensus"], errors="coerce").to_numpy(dtype="float64")
        previous = pd.to_numeric(pub["previous"], errors="coerce").to_numpy(dtype="float64")

        has_surprise = np.isfinite(actual) & np.isfinite(consensus)
        denom = np.maximum(
            np.maximum(np.abs(consensus), np.where(np.isfinite(previous), np.abs(previous), 0.0)),
            1e-6,
        )
        raw_surprise = np.where(has_surprise, (actual - consensus) / denom, np.nan)

        # 因果滚动标准化（过去最多 50 条有效公布记录的均值与标准差；不足 5 条时用稳健缩放）
        ev_surprise_z = np.zeros(len(pub), dtype="float64")
        history_vals: list[float] = []
        for i in range(len(pub)):
            if not has_surprise[i]:
                continue
            val = float(raw_surprise[i])
            if len(history_vals) >= 5:
                hist_arr = np.asarray(history_vals[-50:], dtype="float64")
                mu = float(np.mean(hist_arr))
                sd = float(np.std(hist_arr))
                z = (val - mu) / sd if sd > 1e-12 else (val - mu)
            else:
                z = val
            ev_surprise_z[i] = float(np.clip(z, -10.0, 10.0))
            history_vals.append(val)

        # 对每个收盘时间戳 t，严格仅可见 published_at < t 的记录
        # 15m 窗口为 [t - 15m, t)
        left_15m = np.searchsorted(pub_ns, grid_ns - window_15m_ns, side="left")
        right_strict = np.searchsorted(pub_ns, grid_ns, side="left")  # 严格 < t
        out["jin10_flash_cnt_15m"] = (right_strict - left_15m).astype("int32")

        red_prefix = np.concatenate([[0], np.cumsum(is_red.astype("int32"))])
        out["jin10_red_cnt_15m"] = (red_prefix[right_strict] - red_prefix[left_15m]).astype("int32")

        # 窗口内绝对值最大的 macro_surprise_z
        surprise_arr = np.zeros(n, dtype="float64")
        for idx in range(n):
            l_i, r_i = int(left_15m[idx]), int(right_strict[idx])
            if r_i > l_i:
                seg = ev_surprise_z[l_i:r_i]
                best = seg[int(np.argmax(np.abs(seg)))]
                surprise_arr[idx] = best
        out["macro_surprise_z"] = surprise_arr

        # 熔断冷却标志：过去 cooldown_mins 分钟内 [t - cooldown, t) 存在标红或重大预期差
        trigger_events = is_red | (np.abs(ev_surprise_z) >= surprise_z_thresh)
        trig_prefix = np.concatenate([[0], np.cumsum(trigger_events.astype("int32"))])
        left_cd = np.searchsorted(pub_ns, grid_ns - cooldown_ns, side="left")
        out["jin10_cooldown_flag"] = ((trig_prefix[right_strict] - trig_prefix[left_cd]) > 0).astype("int8")

    return out


def build_master_table(
    perp_klines: pd.DataFrame,
    spot_klines: pd.DataFrame,
    funding_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    jin10_df: pd.DataFrame | None,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """在严格连续等间隔 UTC 收盘时间轴上构建防泄露 Master Wide Table（A/B/C 区）。"""
    if perp_klines.empty:
        raise ValueError("perp_klines 不能为空。")

    interval = cfg["time"]["interval"]
    bar_delta = interval_to_timedelta(interval)
    feat_cfg = cfg["features"]
    ffill_limit = int(feat_cfg.get("ffill_limit_bars", 8))

    perp_close_ts = pd.to_datetime(perp_klines["open_time_utc"], utc=True) + bar_delta
    grid = pd.date_range(start=perp_close_ts.min(), end=perp_close_ts.max(), freq=bar_delta, tz="UTC")

    # 1. 对齐永续与现货 K 线
    perp = _align_klines_to_close_grid(perp_klines, bar_delta, grid, ffill_limit=ffill_limit)
    spot = _align_klines_to_close_grid(spot_klines, bar_delta, grid, ffill_limit=ffill_limit, prefix="spot_")

    df = pd.DataFrame(index=grid)
    df.index.name = PRIMARY_KEY

    # ---------- A 区：基础行情 ----------
    for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[col] = perp[col].astype("float64")

    df["hl_range_pct"] = np.where(df["open"] > 0.0, (df["high"] - df["low"]) / df["open"], np.nan)
    close_safe = df["close"].where(df["close"] > 0.0)
    df["log_return_1"] = np.log(close_safe / close_safe.shift(1))
    df["log_return_4"] = np.log(close_safe / close_safe.shift(4))
    df["log_return_16"] = np.log(close_safe / close_safe.shift(16))

    # ---------- B 区：盘口与衍生品微结构 ----------
    taker_buy_vol = perp["taker_buy_volume"].astype("float64")
    vol = df["volume"]
    df["taker_buy_ratio"] = np.where(vol > 0.0, np.clip(taker_buy_vol / vol, 0.0, 1.0), 0.5)

    bar_delta_vol = 2.0 * taker_buy_vol - vol
    cvd_windows = [int(w) for w in feat_cfg.get("cvd_windows", [4, 16, 64])]
    for w in cvd_windows:
        df[f"cvd_{w}"] = bar_delta_vol.rolling(window=w, min_periods=w).sum()

    vol_z_win = int(feat_cfg.get("vol_zscore_window", 32))
    df["vol_zscore_32"] = _safe_rolling_zscore(vol, vol_z_win)

    # 杠杆结构：OI（5m metrics 严格 backward 对齐 <= timestamp）
    grid_frame = pd.DataFrame({PRIMARY_KEY: grid})
    if metrics_df is not None and not metrics_df.empty:
        m = metrics_df[["create_time_utc", "sum_open_interest"]].copy()
        m["create_time_utc"] = pd.to_datetime(m["create_time_utc"], utc=True)
        m["sum_open_interest"] = pd.to_numeric(m["sum_open_interest"], errors="coerce")
        m = m.dropna(subset=["create_time_utc"]).sort_values("create_time_utc").drop_duplicates(
            subset=["create_time_utc"], keep="last"
        )
        oi_aligned = pd.merge_asof(
            grid_frame,
            m,
            left_on=PRIMARY_KEY,
            right_on="create_time_utc",
            direction="backward",
            tolerance=bar_delta * max(ffill_limit, 1),
        )
        df["oi"] = oi_aligned["sum_open_interest"].to_numpy(dtype="float64")
    else:
        df["oi"] = np.nan

    oi_safe = df["oi"].where(df["oi"] > 0.0)
    for w in [int(x) for x in feat_cfg.get("oi_pct_change_windows", [1, 4, 16])]:
        df[f"oi_pct_change_{w}"] = oi_safe.pct_change(periods=w, fill_method=None)

    # 永续-现货基差与滚动 Z-score
    spot_close = spot["spot_close"].where(spot["spot_close"] > 0.0)
    df["perp_spot_basis"] = (df["close"] - spot_close) / spot_close
    basis_z_win = int(feat_cfg.get("basis_zscore_window", 96))
    df["basis_zscore_96"] = _safe_rolling_zscore(df["perp_spot_basis"], basis_z_win)

    # 资金费率（严格 backward 对齐 <= timestamp，结算周期 8h，允许前向保持至多 12h）
    if funding_df is not None and not funding_df.empty:
        f = funding_df[["calc_time_utc", "last_funding_rate"]].copy()
        f["calc_time_utc"] = pd.to_datetime(f["calc_time_utc"], utc=True)
        f["last_funding_rate"] = pd.to_numeric(f["last_funding_rate"], errors="coerce")
        f = f.dropna(subset=["calc_time_utc"]).sort_values("calc_time_utc").drop_duplicates(
            subset=["calc_time_utc"], keep="last"
        )
        f_aligned = pd.merge_asof(
            grid_frame,
            f,
            left_on=PRIMARY_KEY,
            right_on="calc_time_utc",
            direction="backward",
            tolerance=pd.Timedelta(hours=12),
        )
        df["funding_rate"] = f_aligned["last_funding_rate"].to_numpy(dtype="float64")
    else:
        df["funding_rate"] = np.nan

    # 强平数据预留列（无数据源时保留 NaN，由 features.include_liquidation_features 控制是否入模）
    df["liq_long_usd"] = np.nan
    df["liq_short_usd"] = np.nan

    # 波动与位置
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_win = int(feat_cfg.get("atr_window", 14))
    df["atr_14_pct"] = tr.rolling(window=atr_win, min_periods=atr_win).mean() / close_safe

    rv_win = int(feat_cfg.get("rv_window", 16))
    df["rv_16"] = np.sqrt((df["log_return_1"] ** 2).rolling(window=rv_win, min_periods=rv_win).sum())

    ext_win = int(feat_cfg.get("extreme_dist_window", 96))
    rolling_high = df["high"].rolling(window=ext_win, min_periods=ext_win).max()
    rolling_low = df["low"].rolling(window=ext_win, min_periods=ext_win).min()
    df["dist_to_high_96"] = (df["close"] - rolling_high) / close_safe
    df["dist_to_low_96"] = (df["close"] - rolling_low) / close_safe

    # ---------- C 区：确定性时段 + 金十双轨 ----------
    c_session = _compute_session_and_funding_countdown(grid, cfg)
    c_jin10 = _compute_jin10_features(grid, bar_delta, jin10_df, cfg)
    df = pd.concat([df, c_session, c_jin10], axis=1)

    df = df.reset_index()
    # 保证列顺序严格对齐 Schema
    return df[ALL_ETL_COLUMNS]


def audit_master_table(df: pd.DataFrame, interval: str) -> dict[str, Any]:
    """对生成的宽表执行完整性、连续性、无 inf 与各列缺失率审计。"""
    bar_delta = interval_to_timedelta(interval)
    ts = pd.to_datetime(df[PRIMARY_KEY], utc=True)

    duplicate_count = int(ts.duplicated().sum())
    diffs = ts.diff().dropna()
    gap_count = int((diffs != bar_delta).sum()) if not diffs.empty else 0

    numeric_df = df.select_dtypes(include=[np.number])
    inf_counts = {
        col: int(np.isinf(numeric_df[col].to_numpy(dtype="float64")).sum())
        for col in numeric_df.columns
    }
    total_inf = sum(inf_counts.values())

    missing_rate = {col: round(float(df[col].isna().mean()), 6) for col in df.columns}
    return {
        "rows": int(len(df)),
        "start_utc": str(ts.min()) if len(ts) else None,
        "end_utc": str(ts.max()) if len(ts) else None,
        "duplicate_timestamps": duplicate_count,
        "time_gaps": gap_count,
        "total_inf_values": total_inf,
        "inf_columns": {k: v for k, v in inf_counts.items() if v > 0},
        "missing_rate": missing_rate,
    }


def _load_monthly_parquets(directory: Path, pattern_template: str, months: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for ym in months:
        p = directory / pattern_template.format(ym=ym)
        if p.exists():
            frames.append(pd.read_parquet(p))
        else:
            logger.warning("原始文件不存在，已跳过: %s", p)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def run_etl_pipeline(
    cfg: dict[str, Any],
    start_month: str,
    end_month: str,
) -> tuple[list[Path], dict[str, Any]]:
    """读取 raw 数据、构建防泄露宽表并按月输出至 feature_store/。"""
    symbol = cfg["project"]["symbol"]
    interval = cfg["time"]["interval"]
    months = iter_year_months(start_month, end_month)

    klines_dir = resolve_data_path(cfg, "raw_binance_klines")
    oi_dir = resolve_data_path(cfg, "raw_binance_oi")
    jin10_dir = resolve_data_path(cfg, "raw_jin10")
    fs_dir = resolve_data_path(cfg, "feature_store")
    fs_dir.mkdir(parents=True, exist_ok=True)

    perp_df = _load_monthly_parquets(klines_dir, f"perp_{symbol}_{interval}_{{ym}}.parquet", months)
    if perp_df.empty:
        raise FileNotFoundError(f"未在 {klines_dir} 找到 {start_month}..{end_month} 的永续 K 线文件。")

    spot_df = _load_monthly_parquets(klines_dir, f"spot_{symbol}_{interval}_{{ym}}.parquet", months)
    funding_df = _load_monthly_parquets(oi_dir, f"funding_{symbol}_{{ym}}.parquet", months)
    metrics_df = _load_monthly_parquets(oi_dir, f"metrics_{symbol}_{{ym}}.parquet", months)

    jin10_enabled = bool(cfg.get("ingest", {}).get("jin10", {}).get("enabled", True))
    graceful = bool(cfg.get("ingest", {}).get("jin10", {}).get("graceful_degrade_if_missing", True))
    if jin10_enabled:
        jin10_df, jin10_available = load_jin10_raw(jin10_dir, graceful_degrade=graceful)
    else:
        jin10_df, jin10_available = empty_jin10_dataframe(), False

    master = build_master_table(
        perp_klines=perp_df,
        spot_klines=spot_df,
        funding_df=funding_df,
        metrics_df=metrics_df,
        jin10_df=jin10_df,
        cfg=cfg,
    )

    audit = audit_master_table(master, interval=interval)
    audit["jin10_available"] = jin10_available
    if audit["duplicate_timestamps"] > 0 or audit["time_gaps"] > 0 or audit["total_inf_values"] > 0:
        raise RuntimeError(f"宽表审计不通过: {audit}")

    written_paths: list[Path] = []
    ym_series = master[PRIMARY_KEY].dt.strftime("%Y-%m")
    for ym in months:
        sub = master[ym_series == ym].reset_index(drop=True)
        if sub.empty:
            continue
        out_path = fs_dir / f"master_{interval}_{ym}.parquet"
        tmp_path = out_path.with_suffix(".parquet.tmp")
        sub.to_parquet(tmp_path, index=False)
        tmp_path.replace(out_path)
        written_paths.append(out_path)
        logger.info("[OK] 宽表落盘: %s (%d 行)", out_path, len(sub))

    audit_path = fs_dir / f"audit_{interval}_{start_month}_to_{end_month}.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return written_paths, audit
