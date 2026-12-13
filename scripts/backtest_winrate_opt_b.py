"""方案 B：币安 12 个月合约微观结构（OI / 大户比 / 散户比 / 主动买卖比 / 资金费率拥挤度）
单因子 IC 体检 + 联合方案 A 最优高胜率双引擎回测对比。
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backtest_winrate_opt_a import Trade, load_12m_4h_dataset, summarize

METRICS_PATH = PROJECT_ROOT / "data" / "raw" / "binance_oi" / "metrics_BTCUSDT_12m_1h.parquet"


def load_full_dataset_with_metrics() -> pd.DataFrame:
    df4 = load_12m_4h_dataset()
    met = pd.read_parquet(METRICS_PATH).sort_values("close_time_utc").reset_index(drop=True)
    met["close_time_utc"] = pd.to_datetime(met["close_time_utc"], utc=True)

    # 在 1H 序列上严格因果计算 4H / 24H OI 变化和 4H 主动买卖均值
    met["oi_chg_4h"] = met["sum_open_interest"].pct_change(4)
    met["oi_chg_24h"] = met["sum_open_interest"].pct_change(24)
    met["taker_bs_4h"] = met["sum_taker_long_short_vol_ratio"].rolling(4, min_periods=2).mean()
    met["top_ls_pos"] = met["sum_toptrader_long_short_ratio"]
    met["top_ls_cnt"] = met["count_toptrader_long_short_ratio"]
    met["global_ls_cnt"] = met["count_long_short_ratio"]

    # 30 天（720 小时）滚动 Z-score（严格只用历史）
    for col, zcol in [
        ("global_ls_cnt", "global_ls_z"),
        ("top_ls_pos", "top_ls_z"),
        ("sum_open_interest", "oi_level_z"),
    ]:
        mu = met[col].rolling(720, min_periods=120).mean()
        sd = met[col].rolling(720, min_periods=120).std().replace(0, np.nan)
        met[zcol] = (met[col] - mu) / sd

    cols = [
        "close_time_utc",
        "oi_chg_4h",
        "oi_chg_24h",
        "taker_bs_4h",
        "top_ls_pos",
        "top_ls_cnt",
        "global_ls_cnt",
        "global_ls_z",
        "top_ls_z",
        "oi_level_z",
    ]
    df = pd.merge_asof(df4.sort_values("close_time_utc"), met[cols], on="close_time_utc", direction="backward")

    # 资金费率 30 天（180 根 4H）滚动 Z-score
    f_mu = df["funding_rate"].rolling(180, min_periods=30).mean()
    f_sd = df["funding_rate"].rolling(180, min_periods=30).std().replace(0, np.nan)
    df["funding_z"] = (df["funding_rate"] - f_mu) / f_sd
    return df.reset_index(drop=True)


def run_ic_audit(df: pd.DataFrame) -> None:
    print("=" * 84)
    print("一、币安合约微观结构 12 个月单因子 IC 体检（Spearman Rank IC）")
    print("=" * 84)
    tmp = df.copy()
    tmp["fwd_4h"] = tmp["close"].shift(-1) / tmp["close"] - 1.0
    tmp["fwd_12h"] = tmp["close"].shift(-3) / tmp["close"] - 1.0
    tmp["fwd_24h"] = tmp["close"].shift(-6) / tmp["close"] - 1.0

    factors = [
        ("global_ls_cnt", "全网散户多空人数比 (Global L/S)"),
        ("global_ls_z", "全网散户多空比 30d Z-Score"),
        ("top_ls_cnt", "大户账户多空比 (Top Trader Cnt)"),
        ("top_ls_pos", "大户持仓量多空比 (Top Trader Pos)"),
        ("top_ls_z", "大户持仓量多空比 30d Z-Score"),
        ("oi_chg_4h", "未平仓合约量 OI 4H 增速"),
        ("oi_chg_24h", "未平仓合约量 OI 24H 增速"),
        ("taker_bs_4h", "主动吃单买卖量比 (4H均值)"),
        ("funding_z", "资金费率 30d Z-Score"),
    ]
    print(f"{'因子名称':<16} | {'含义':<32} | {'4H IC':>8} | {'12H IC':>8} | {'24H IC':>8}")
    print("-" * 84)
    for col, desc in factors:
        ics = []
        for h in ["fwd_4h", "fwd_12h", "fwd_24h"]:
            sub = tmp[[col, h]].dropna()
            r, _ = spearmanr(sub[col], sub[h])
            ics.append(r)
        print(f"{col:<16} | {desc:<32} | {ics[0]:>+8.4f} | {ics[1]:>+8.4f} | {ics[2]:>+8.4f}")
    print()


def run_s1_b(
    df: pd.DataFrame,
    use_nq24_guard: bool = True,
    limit_retest_pct: float = 0.0,
    use_retail_ls_guard: bool = False,
    use_funding_guard: bool = False,
    use_taker_confirm: bool = False,
) -> list[Trade]:
    """引擎 S1 + 方案 B 合约微观结构过滤。"""
    trades: list[Trade] = []
    n = len(df)
    i = 45
    taker_fee = 0.0008
    maker_fee = 0.0002

    while i < n - 8:
        row = df.iloc[i]
        if row["nq_age_h"] > 6.0 or pd.isna(row["nq_ret_4h"]) or pd.isna(row["tech_ret_4h"]):
            i += 1
            continue

        nq4 = float(row["nq_ret_4h"])
        tech4 = float(row["tech_ret_4h"])
        btc4 = float(row["btc_ret_4h"])
        nq24 = float(row["nq_ret_24h"]) if pd.notna(row["nq_ret_24h"]) else 0.0
        gls_z = float(row["global_ls_z"]) if pd.notna(row["global_ls_z"]) else 0.0
        fz = float(row["funding_z"]) if pd.notna(row["funding_z"]) else 0.0
        tbs = float(row["taker_bs_4h"]) if pd.notna(row["taker_bs_4h"]) else 1.0

        direction = 0
        if nq4 >= 0.01 and tech4 >= 0.01 and btc4 < nq4 - 0.002:
            ok = True
            if use_nq24_guard and nq24 > 0.025:
                ok = False
            if use_retail_ls_guard and gls_z > 1.5:  # 散户极度扎堆做多时防收割
                ok = False
            if use_funding_guard and fz > 1.5:
                ok = False
            if use_taker_confirm and tbs < 0.95:
                ok = False
            if ok:
                direction = 1
        elif nq4 <= -0.01 and tech4 <= -0.01 and btc4 > nq4 + 0.002:
            ok = True
            if use_nq24_guard and nq24 < -0.025:
                ok = False
            if use_retail_ls_guard and gls_z < -1.5:
                ok = False
            if use_funding_guard and fz < -1.5:
                ok = False
            if use_taker_confirm and tbs > 1.05:
                ok = False
            if ok:
                direction = -1

        if direction == 0:
            i += 1
            continue

        entry_idx = i
        entry_price = float(row["close"])
        entry_fee = taker_fee
        if limit_retest_pct > 0:
            limit_px = entry_price * (1.0 - limit_retest_pct) if direction == 1 else entry_price * (1.0 + limit_retest_pct)
            filled = False
            for k in range(1, 3):
                if i + k >= n - 2:
                    break
                b = df.iloc[i + k]
                if (direction == 1 and b["low"] <= limit_px) or (direction == -1 and b["high"] >= limit_px):
                    entry_idx = i + k
                    entry_price = limit_px
                    entry_fee = maker_fee
                    filled = True
                    break
            if not filled:
                i += 1
                continue

        sl_pct = min(0.025, max(0.018, 1.5 * float(df.iloc[entry_idx]["atr_pct"])))
        sl_px = entry_price * (1.0 - sl_pct) if direction == 1 else entry_price * (1.0 + sl_pct)
        tp2_px = entry_price * 1.045 if direction == 1 else entry_price * 0.955

        exit_idx = min(entry_idx + 6, n - 1)
        exit_price = float(df.iloc[exit_idx]["close"])
        reason = "TIME_24H"
        funding_cost = 0.0

        for j in range(entry_idx + 1, min(entry_idx + 7, n)):
            bar = df.iloc[j]
            if (j - entry_idx) % 2 == 0:
                funding_cost += direction * float(bar["funding_rate"])
            if (direction == 1 and bar["low"] <= sl_px) or (direction == -1 and bar["high"] >= sl_px):
                exit_idx = j
                exit_price = sl_px
                reason = "SL"
                break
            if (direction == 1 and bar["high"] >= tp2_px) or (direction == -1 and bar["low"] <= tp2_px):
                exit_idx = j
                exit_price = tp2_px
                reason = "TP2"
                break

        net_ret = direction * (exit_price / entry_price - 1.0) - entry_fee - taker_fee - funding_cost
        trades.append(Trade("S1", direction, df.iloc[entry_idx]["close_time_utc"], df.iloc[exit_idx]["close_time_utc"], net_ret, reason))
        i = exit_idx + 1

    return trades


def run_s4_b(
    df: pd.DataFrame,
    use_daily_ema50: bool = True,
    limit_retest_pct: float = 0.0035,
    use_oi_confirm: bool = False,
    use_retail_ls_guard: bool = False,
    use_funding_guard: bool = False,
    use_taker_confirm: bool = False,
) -> list[Trade]:
    """引擎 S4（A方案胜出底座：日线EMA50 + Maker回踩）+ 方案 B 合约微观结构过滤。"""
    trades: list[Trade] = []
    n = len(df)
    i = 45
    taker_fee = 0.0008
    maker_fee = 0.0002

    while i < n - 3:
        row = df.iloc[i]
        if pd.isna(row["dc40_high"]) or pd.isna(row["atr14"]):
            i += 1
            continue

        c = float(row["close"])
        stb7 = float(row["stb_chg_7d"])
        vix24 = float(row["vix_ret_24h"]) if pd.notna(row["vix_ret_24h"]) else 0.0
        dxy24 = float(row["dxy_ret_24h"]) if pd.notna(row["dxy_ret_24h"]) else 0.0
        oi4 = float(row["oi_chg_4h"]) if pd.notna(row["oi_chg_4h"]) else 0.0
        gls_z = float(row["global_ls_z"]) if pd.notna(row["global_ls_z"]) else 0.0
        fz = float(row["funding_z"]) if pd.notna(row["funding_z"]) else 0.0
        tbs = float(row["taker_bs_4h"]) if pd.notna(row["taker_bs_4h"]) else 1.0

        direction = 0
        if c > float(row["dc40_high"]):
            ok = (stb7 >= -0.005) and (vix24 < 0.15) and (dxy24 < 0.008)
            if use_daily_ema50 and c < float(row["ema50_1d"]):
                ok = False
            if use_oi_confirm and oi4 <= 0.0:
                ok = False
            if use_retail_ls_guard and gls_z > 1.2:
                ok = False
            if use_funding_guard and fz > 1.5:
                ok = False
            if use_taker_confirm and tbs < 1.0:
                ok = False
            if ok:
                direction = 1
        elif c < float(row["dc40_low"]):
            ok = (stb7 <= 0.012) or (vix24 > 0.0)
            if use_daily_ema50 and c > float(row["ema50_1d"]):
                ok = False
            if use_oi_confirm and oi4 <= 0.0:
                ok = False
            if use_retail_ls_guard and gls_z < -1.2:
                ok = False
            if use_funding_guard and fz < -1.5:
                ok = False
            if use_taker_confirm and tbs > 1.0:
                ok = False
            if ok:
                direction = -1

        if direction == 0:
            i += 1
            continue

        entry_idx = i
        entry_price = c
        entry_fee = taker_fee
        if limit_retest_pct > 0:
            limit_px = entry_price * (1.0 - limit_retest_pct) if direction == 1 else entry_price * (1.0 + limit_retest_pct)
            filled = False
            for k in range(1, 3):
                if i + k >= n - 2:
                    break
                b = df.iloc[i + k]
                if (direction == 1 and b["low"] <= limit_px) or (direction == -1 and b["high"] >= limit_px):
                    entry_idx = i + k
                    entry_price = limit_px
                    entry_fee = maker_fee
                    filled = True
                    break
            if not filled:
                i += 1
                continue

        atr = float(df.iloc[entry_idx]["atr14"])
        sl_dist = min(2.5 * atr, entry_price * 0.04)
        sl_px = entry_price - sl_dist if direction == 1 else entry_price + sl_dist
        tp1_px = entry_price + 1.5 * atr if direction == 1 else entry_price - 1.5 * atr

        half_closed = False
        half_pnl = 0.0
        exit_idx = n - 1
        exit_price = float(df.iloc[exit_idx]["close"])
        reason = "EOD"
        funding_cost = 0.0

        for j in range(entry_idx + 1, n):
            bar = df.iloc[j]
            if (j - entry_idx) % 2 == 0:
                rem_w = 0.5 if half_closed else 1.0
                funding_cost += rem_w * direction * float(bar["funding_rate"])
            if (direction == 1 and bar["low"] <= sl_px) or (direction == -1 and bar["high"] >= sl_px):
                exit_idx = j
                exit_price = sl_px
                reason = "BE_STOP" if half_closed else "SL"
                break
            if not half_closed:
                if (direction == 1 and bar["high"] >= tp1_px) or (direction == -1 and bar["low"] <= tp1_px):
                    half_closed = True
                    half_pnl = 0.5 * (direction * (tp1_px / entry_price - 1.0) - entry_fee - taker_fee)
                    sl_px = entry_price * (1.0 + 0.0012 * direction)
            if (direction == 1 and bar["close"] < bar["dc20_low"]) or (direction == -1 and bar["close"] > bar["dc20_high"]):
                exit_idx = j
                exit_price = float(bar["close"])
                reason = "DC20_TRAIL"
                break

        rem_w = 0.5 if half_closed else 1.0
        rem_pnl = rem_w * (direction * (exit_price / entry_price - 1.0) - entry_fee - taker_fee)
        net_ret = half_pnl + rem_pnl - funding_cost
        trades.append(Trade("S4", direction, df.iloc[entry_idx]["close_time_utc"], df.iloc[exit_idx]["close_time_utc"], net_ret, reason))
        i = exit_idx + 1

    return trades


def main() -> None:
    df = load_full_dataset_with_metrics()
    run_ic_audit(df)

    print("=" * 90)
    print("二、方案 A + B 合约微观结构消融回测对比（12个月，全额费率+滑点+资金费率）")
    print("=" * 90)

    # S1（以 A2 纳指24H防接盘为底座）
    s1_a2 = run_s1_b(df, use_nq24_guard=True)
    s1_b1 = run_s1_b(df, use_nq24_guard=True, use_retail_ls_guard=True)
    s1_b3 = run_s1_b(df, use_nq24_guard=True, use_funding_guard=True)
    s1_b4 = run_s1_b(df, use_nq24_guard=True, use_taker_confirm=True)
    s1_a2_maker = run_s1_b(df, use_nq24_guard=True, limit_retest_pct=0.0035)

    # S4（以 A方案胜出的 EMA50 + Maker 回踩为底座）
    s4_ab0 = run_s4_b(df, use_daily_ema50=True, limit_retest_pct=0.0035)
    s4_b1 = run_s4_b(df, use_daily_ema50=True, limit_retest_pct=0.0035, use_retail_ls_guard=True)
    s4_b2 = run_s4_b(df, use_daily_ema50=True, limit_retest_pct=0.0035, use_oi_confirm=True)
    s4_b3 = run_s4_b(df, use_daily_ema50=True, limit_retest_pct=0.0035, use_funding_guard=True)
    s4_b4 = run_s4_b(df, use_daily_ema50=True, limit_retest_pct=0.0035, use_taker_confirm=True)
    s4_b_all = run_s4_b(
        df,
        use_daily_ema50=True,
        limit_retest_pct=0.0035,
        use_oi_confirm=True,
        use_retail_ls_guard=True,
        use_funding_guard=True,
    )

    rows = [
        summarize(s1_a2, 1.0, "S1-A2 (纳指24H防接盘底座)"),
        summarize(s1_b1, 1.0, "S1-B1 (+散户多空比防拥挤)"),
        summarize(s1_b3, 1.0, "S1-B3 (+资金费率Z防拥挤)"),
        summarize(s1_b4, 1.0, "S1-B4 (+主动买卖比确认)"),
        summarize(s1_a2_maker, 1.0, "S1-A2+Maker(0.35%回踩)"),
        {"sep": True},
        summarize(s4_ab0, 1.0, "S4-A胜出底座 (EMA50+Maker)"),
        summarize(s4_b1, 1.0, "S4-B1 (+散户多空比防拥挤)"),
        summarize(s4_b2, 1.0, "S4-B2 (+OI同步增仓确认)"),
        summarize(s4_b3, 1.0, "S4-B3 (+资金费率Z防拥挤)"),
        summarize(s4_b4, 1.0, "S4-B4 (+主动买卖比确认)"),
        summarize(s4_b_all, 1.0, "S4-B_Combo (OI+散户+费率)"),
        {"sep": True},
        summarize(s1_a2 + s4_ab0, 0.5, "双引擎 A最优 (50%S1-A2 + 50%S4-A)"),
        summarize(s1_b1 + s4_b1, 0.5, "双引擎 AB-1 (+散户拥挤过滤)"),
        summarize(s1_a2 + s4_b2, 0.5, "双引擎 AB-2 (S1-A2 + S4-OI增仓)"),
        summarize(s1_b1 + s4_b_all, 0.5, "双引擎 AB-All (全微观过滤)"),
    ]

    header = f"{'方案':<34} | {'笔数':>4} | {'胜率':>6} | {'PF':>5} | {'1x收益':>8} | {'3x收益':>8} | {'3x回撤':>8}"
    print(header)
    print("-" * len(header))
    for r in rows:
        if r.get("sep"):
            print("-" * len(header))
            continue
        print(
            f"{r['name']:<34} | {r['n']:>4d} | {r['wr']:>5.1f}% | {r['pf']:>5.2f} | "
            f"{r['ret1x']:>+7.2f}% | {r['ret3x']:>+7.2f}% | {r['dd3x']:>+7.2f}%"
        )


if __name__ == "__main__":
    main()
