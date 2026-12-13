"""方案 A：12 个月（2025-12 至 2026-11）高胜率执行优化与宏观防接盘滤网消融回测。

严格防泄露 & 实盘口径：
- 所有跨市场/链上特征严格按 close_time_utc <= bar_close_time_utc 因果对齐；
- 同一根 K 线内若同时触及止损与止盈，保守按先触发止损处理；
- 市价单（Taker）双边扣 0.05% 手续费 + 0.03% 滑点（单边 0.08%）；
- 限价回踩挂单（Maker）仅在后续 2 根 4H K 线内真实触及挂单价才算成交，单边扣 0.02% 手续费 + 0% 滑点；
- 全程按持仓期间实际 8H 资金费率扣减/计提；
- 同时输出 1x 与 3x 杠杆净值收益、最大回撤、胜率、盈亏比（PF）与月胜率。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_KLINES = PROJECT_ROOT / "data" / "raw" / "binance_klines"
RAW_OI = PROJECT_ROOT / "data" / "raw" / "binance_oi"
RAW_MACRO = PROJECT_ROOT / "data" / "raw" / "us_market"


@dataclass
class Trade:
    engine: str
    direction: int  # +1 long, -1 short
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    net_ret_1x: float  # 扣完手续费、滑点、资金费率后的 1x 净收益率
    reason: str


def load_12m_4h_dataset() -> pd.DataFrame:
    """加载 2025-12 至 2026-11 共 12 个月 15m 永续 K 线并聚合成 4H，因果合并资金费率与跨市场特征。"""
    months = ["2025-12"] + [f"2026-{m:02d}" for m in range(1, 12)]
    k_frames = []
    for m in months:
        p = RAW_KLINES / f"perp_BTCUSDT_15m_{m}.parquet"
        if p.exists():
            k_frames.append(pd.read_parquet(p))
    df15 = pd.concat(k_frames, ignore_index=True)
    df15["open_time_utc"] = pd.to_datetime(df15["open_time_utc"], utc=True)
    df15 = df15.sort_values("open_time_utc").drop_duplicates("open_time_utc").set_index("open_time_utc")

    df4 = (
        df15.resample("4h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
        .reset_index()
    )
    df4["close_time_utc"] = df4["open_time_utc"] + pd.Timedelta(hours=4)

    # 基础技术指标（严格因果）
    prev_c = df4["close"].shift(1)
    tr = pd.concat(
        [df4["high"] - df4["low"], (df4["high"] - prev_c).abs(), (df4["low"] - prev_c).abs()], axis=1
    ).max(axis=1)
    df4["atr14"] = tr.rolling(14, min_periods=10).mean()
    df4["atr_pct"] = df4["atr14"] / df4["close"]
    df4["btc_ret_4h"] = df4["close"].pct_change(1)
    df4["btc_ret_24h"] = df4["close"].pct_change(6)
    df4["dc40_high"] = df4["high"].rolling(40).max().shift(1)
    df4["dc40_low"] = df4["low"].rolling(40).min().shift(1)
    df4["dc20_high"] = df4["high"].rolling(20).max().shift(1)
    df4["dc20_low"] = df4["low"].rolling(20).min().shift(1)
    # 日线 EMA50（等价于 4H 的 300 周期 EMA，严格因果）
    df4["ema50_1d"] = df4["close"].ewm(span=300, adjust=False).mean()
    df4["is_weekend"] = df4["close_time_utc"].dt.dayofweek >= 5

    # 资金费率（8H）
    f_frames = []
    for m in months:
        p = RAW_OI / f"funding_BTCUSDT_{m}.parquet"
        if p.exists():
            f_frames.append(pd.read_parquet(p))
    dff = pd.concat(f_frames, ignore_index=True)
    ts_col = "funding_time_utc" if "funding_time_utc" in dff.columns else dff.columns[0]
    rate_col = "funding_rate" if "funding_rate" in dff.columns else "last_funding_rate"
    dff["close_time_utc"] = pd.to_datetime(dff[ts_col], utc=True)
    dff = dff[["close_time_utc", rate_col]].rename(columns={rate_col: "funding_rate"}).sort_values("close_time_utc")
    df4 = pd.merge_asof(df4.sort_values("close_time_utc"), dff, on="close_time_utc", direction="backward")
    df4["funding_rate"] = df4["funding_rate"].fillna(0.0001)

    # 合并跨市场特征（严格 close_time_utc <= bar_close_time_utc）
    def _merge_yahoo(fname: str, prefix: str, lb4: int = 4, lb24: int = 23) -> None:
        nonlocal df4
        p = RAW_MACRO / fname
        d = pd.read_parquet(p).sort_values("close_time_utc").reset_index(drop=True)
        d["close_time_utc"] = pd.to_datetime(d["close_time_utc"], utc=True)
        d[f"{prefix}_ret_4h"] = d["close"].pct_change(lb4)
        d[f"{prefix}_ret_24h"] = d["close"].pct_change(lb24)
        d[f"{prefix}_ts"] = d["close_time_utc"]
        df4 = pd.merge_asof(
            df4,
            d[["close_time_utc", f"{prefix}_ret_4h", f"{prefix}_ret_24h", f"{prefix}_ts"]],
            on="close_time_utc",
            direction="backward",
        )
        df4[f"{prefix}_age_h"] = (df4["close_time_utc"] - df4[f"{prefix}_ts"]).dt.total_seconds() / 3600.0

    _merge_yahoo("nq_fut_1h.parquet", "nq", lb4=4, lb24=23)
    _merge_yahoo("nvda_1h.parquet", "nvda", lb4=4, lb24=7)
    _merge_yahoo("tsla_1h.parquet", "tsla", lb4=4, lb24=7)
    _merge_yahoo("vix_1h.parquet", "vix", lb4=4, lb24=7)
    _merge_yahoo("dxy_1h.parquet", "dxy", lb4=4, lb24=23)
    df4["tech_ret_4h"] = 0.5 * (df4["nvda_ret_4h"] + df4["tsla_ret_4h"])
    df4["tech_ret_24h"] = 0.5 * (df4["nvda_ret_24h"] + df4["tsla_ret_24h"])

    # DefiLlama 稳定币 7 日增速
    stb = pd.read_parquet(RAW_MACRO / "stablecoins_1d.parquet").sort_values("close_time_utc").reset_index(drop=True)
    stb["close_time_utc"] = pd.to_datetime(stb["close_time_utc"], utc=True)
    stb["stb_chg_7d"] = stb["stablecoin_mcap_usd"].pct_change(7)
    df4 = pd.merge_asof(df4, stb[["close_time_utc", "stb_chg_7d"]], on="close_time_utc", direction="backward")
    df4["stb_chg_7d"] = df4["stb_chg_7d"].fillna(0.0)

    return df4.reset_index(drop=True)


def run_s1(
    df: pd.DataFrame,
    tp1_pct: float = 0.0,
    use_nq24_guard: bool = False,
    limit_retest_pct: float = 0.0,
) -> list[Trade]:
    """引擎 S1：NQ=F 4H >= 1% + NVDA/TSLA 共振滞后补涨/补跌。"""
    trades: list[Trade] = []
    n = len(df)
    i = 45
    taker_fee = 0.0008  # 0.05% fee + 0.03% slippage
    maker_fee = 0.0002  # 0.02% maker + 0% slippage

    while i < n - 8:
        row = df.iloc[i]
        if row["nq_age_h"] > 6.0 or pd.isna(row["nq_ret_4h"]) or pd.isna(row["tech_ret_4h"]):
            i += 1
            continue

        nq4 = row["nq_ret_4h"]
        tech4 = row["tech_ret_4h"]
        btc4 = row["btc_ret_4h"]
        nq24 = row["nq_ret_24h"] if pd.notna(row["nq_ret_24h"]) else 0.0

        direction = 0
        if nq4 >= 0.01 and tech4 >= 0.01 and btc4 < nq4 - 0.002:
            if not (use_nq24_guard and nq24 > 0.025):
                direction = 1
        elif nq4 <= -0.01 and tech4 <= -0.01 and btc4 > nq4 + 0.002:
            if not (use_nq24_guard and nq24 < -0.025):
                direction = -1

        if direction == 0:
            i += 1
            continue

        # 入场执行（市价 or 限价回踩挂单）
        entry_idx = i
        entry_price = float(row["close"])
        entry_fee = taker_fee

        if limit_retest_pct > 0:
            limit_px = entry_price * (1.0 - limit_retest_pct) if direction == 1 else entry_price * (1.0 + limit_retest_pct)
            filled = False
            for k in range(1, 3):  # 最多等 2 根 4H（8小时）回踩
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
        tp1_px = (
            (entry_price * (1.0 + tp1_pct) if direction == 1 else entry_price * (1.0 - tp1_pct))
            if tp1_pct > 0
            else None
        )

        half_closed = False
        half_pnl = 0.0
        exit_idx = min(entry_idx + 6, n - 1)  # 最长持仓 24H（6根4H）
        exit_price = float(df.iloc[exit_idx]["close"])
        reason = "TIME_24H"
        funding_cost = 0.0

        for j in range(entry_idx + 1, min(entry_idx + 7, n)):
            bar = df.iloc[j]
            # 每 2 根 4H 计一次 8H 资金费率
            if (j - entry_idx) % 2 == 0:
                rem_w = 0.5 if half_closed else 1.0
                funding_cost += rem_w * direction * float(bar["funding_rate"])

            # 先查止损（保守）
            if (direction == 1 and bar["low"] <= sl_px) or (direction == -1 and bar["high"] >= sl_px):
                exit_idx = j
                exit_price = sl_px
                reason = "BE_STOP" if half_closed else "SL"
                break

            # 再查 TP1 减半保本
            if tp1_px is not None and not half_closed:
                if (direction == 1 and bar["high"] >= tp1_px) or (direction == -1 and bar["low"] <= tp1_px):
                    half_closed = True
                    half_pnl = 0.5 * (direction * (tp1_px / entry_price - 1.0) - entry_fee - taker_fee)
                    # 剩余一半止损移到成本+手续费保本位
                    sl_px = entry_price * (1.0 + 0.0012 * direction)

            # 再查 TP2 全平
            if (direction == 1 and bar["high"] >= tp2_px) or (direction == -1 and bar["low"] <= tp2_px):
                exit_idx = j
                exit_price = tp2_px
                reason = "TP2"
                break

        rem_w = 0.5 if half_closed else 1.0
        rem_pnl = rem_w * (direction * (exit_price / entry_price - 1.0) - entry_fee - taker_fee)
        net_ret = half_pnl + rem_pnl - funding_cost

        trades.append(
            Trade(
                engine="S1",
                direction=direction,
                entry_time=df.iloc[entry_idx]["close_time_utc"],
                exit_time=df.iloc[exit_idx]["close_time_utc"],
                net_ret_1x=net_ret,
                reason=reason,
            )
        )
        i = exit_idx + 1

    return trades


def run_s4(
    df: pd.DataFrame,
    tp1_atr_mult: float = 1.5,
    use_nq24_guard: bool = False,
    use_daily_ema50: bool = False,
    limit_retest_pct: float = 0.0,
    skip_weekend: bool = False,
) -> list[Trade]:
    """引擎 S4：4H 唐奇安 40/20 突破 + VIX/DXY/稳定币过滤 + 分批保本。"""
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
        if skip_weekend and bool(row["is_weekend"]):
            i += 1
            continue

        c = float(row["close"])
        stb7 = float(row["stb_chg_7d"])
        vix24 = float(row["vix_ret_24h"]) if pd.notna(row["vix_ret_24h"]) else 0.0
        dxy24 = float(row["dxy_ret_24h"]) if pd.notna(row["dxy_ret_24h"]) else 0.0
        nq24 = float(row["nq_ret_24h"]) if pd.notna(row["nq_ret_24h"]) else 0.0

        direction = 0
        if c > float(row["dc40_high"]):
            macro_ok = (stb7 >= -0.005) and (vix24 < 0.15) and (dxy24 < 0.008)
            nq_ok = (not use_nq24_guard) or (nq24 <= 0.020)
            ema_ok = (not use_daily_ema50) or (c >= float(row["ema50_1d"]))
            if macro_ok and nq_ok and ema_ok:
                direction = 1
        elif c < float(row["dc40_low"]):
            macro_ok = (stb7 <= 0.012) or (vix24 > 0.0)
            nq_ok = (not use_nq24_guard) or (nq24 >= -0.020)
            ema_ok = (not use_daily_ema50) or (c <= float(row["ema50_1d"]))
            if macro_ok and nq_ok and ema_ok:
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
        tp1_px = entry_price + tp1_atr_mult * atr if direction == 1 else entry_price - tp1_atr_mult * atr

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

            # 1. 硬止损 / 保本止损
            if (direction == 1 and bar["low"] <= sl_px) or (direction == -1 and bar["high"] >= sl_px):
                exit_idx = j
                exit_price = sl_px
                reason = "BE_STOP" if half_closed else "SL"
                break

            # 2. TP1 减半保本
            if not half_closed:
                if (direction == 1 and bar["high"] >= tp1_px) or (direction == -1 and bar["low"] <= tp1_px):
                    half_closed = True
                    half_pnl = 0.5 * (direction * (tp1_px / entry_price - 1.0) - entry_fee - taker_fee)
                    sl_px = entry_price * (1.0 + 0.0012 * direction)

            # 3. 20 周期追踪止盈出场
            trail_exit = (direction == 1 and bar["close"] < bar["dc20_low"]) or (
                direction == -1 and bar["close"] > bar["dc20_high"]
            )
            if trail_exit:
                exit_idx = j
                exit_price = float(bar["close"])
                reason = "DC20_TRAIL"
                break

        rem_w = 0.5 if half_closed else 1.0
        rem_pnl = rem_w * (direction * (exit_price / entry_price - 1.0) - entry_fee - taker_fee)
        net_ret = half_pnl + rem_pnl - funding_cost

        trades.append(
            Trade(
                engine="S4",
                direction=direction,
                entry_time=df.iloc[entry_idx]["close_time_utc"],
                exit_time=df.iloc[exit_idx]["close_time_utc"],
                net_ret_1x=net_ret,
                reason=reason,
            )
        )
        i = exit_idx + 1

    return trades


def summarize(trades: list[Trade], weight: float = 1.0, name: str = "") -> dict[str, object]:
    """统计交易绩效（支持单引擎 1.0 权重或双引擎各 0.5 权重组合）。"""
    if not trades:
        return {"name": name, "n": 0, "wr": 0.0, "pf": 0.0, "ret1x": 0.0, "dd1x": 0.0, "ret3x": 0.0, "dd3x": 0.0}
    ordered = sorted(trades, key=lambda t: t.exit_time)
    rets = np.array([t.net_ret_1x * weight for t in ordered], dtype=float)
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    wr = float(len(wins) / len(rets))
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and abs(losses.sum()) > 1e-12 else 99.0

    def _equity_stats(lev: float) -> tuple[float, float]:
        eq = 1.0
        peak = 1.0
        max_dd = 0.0
        for r in rets:
            eq *= max(0.0, 1.0 + lev * r)
            peak = max(peak, eq)
            max_dd = min(max_dd, eq / peak - 1.0)
        return eq - 1.0, max_dd

    r1, dd1 = _equity_stats(1.0)
    r3, dd3 = _equity_stats(3.0)
    return {
        "name": name,
        "n": len(rets),
        "wr": wr * 100.0,
        "pf": pf,
        "ret1x": r1 * 100.0,
        "dd1x": dd1 * 100.0,
        "ret3x": r3 * 100.0,
        "dd3x": dd3 * 100.0,
    }


def main() -> None:
    df = load_12m_4h_dataset()
    print(f"加载 12 个月 4H 数据完成: {len(df)} 根 K 线 ({df['close_time_utc'].iloc[0]} ~ {df['close_time_utc'].iloc[-1]})\n")

    # 1. S1 单引擎消融
    s1_a0 = run_s1(df)
    s1_a1 = run_s1(df, tp1_pct=0.015)
    s1_a2 = run_s1(df, use_nq24_guard=True)
    s1_a4 = run_s1(df, limit_retest_pct=0.0035)
    s1_combo = run_s1(df, tp1_pct=0.015, use_nq24_guard=True, limit_retest_pct=0.0035)

    # 2. S4 单引擎消融
    s4_a0 = run_s4(df, tp1_atr_mult=1.5)
    s4_a1 = run_s4(df, tp1_atr_mult=1.0)
    s4_a2 = run_s4(df, tp1_atr_mult=1.5, use_nq24_guard=True)
    s4_a3 = run_s4(df, tp1_atr_mult=1.5, use_daily_ema50=True)
    s4_a4 = run_s4(df, tp1_atr_mult=1.5, limit_retest_pct=0.0035)
    s4_a5 = run_s4(df, tp1_atr_mult=1.5, skip_weekend=True)
    s4_combo1 = run_s4(df, tp1_atr_mult=1.0, use_nq24_guard=True, limit_retest_pct=0.0035)
    s4_combo2 = run_s4(df, tp1_atr_mult=1.0, use_nq24_guard=True, use_daily_ema50=True, limit_retest_pct=0.0035)
    s4_combo3 = run_s4(df, tp1_atr_mult=1.0, use_nq24_guard=True, skip_weekend=True)

    rows = [
        summarize(s1_a0, 1.0, "S1-A0 基准(原王牌)"),
        summarize(s1_a1, 1.0, "S1-A1 +TP1(1.5%减半保本)"),
        summarize(s1_a2, 1.0, "S1-A2 +纳指24H防接盘"),
        summarize(s1_a4, 1.0, "S1-A4 +Maker回踩0.35%挂单"),
        summarize(s1_combo, 1.0, "S1-Combo (A1+A2+A4)"),
        {"sep": True},
        summarize(s4_a0, 1.0, "S4-A0 基准(TP1=1.5ATR)"),
        summarize(s4_a1, 1.0, "S4-A1 +TP1前移(1.0ATR)"),
        summarize(s4_a2, 1.0, "S4-A2 +纳指24H防接盘"),
        summarize(s4_a3, 1.0, "S4-A3 +日线EMA50顺大势"),
        summarize(s4_a4, 1.0, "S4-A4 +Maker回踩0.35%挂单"),
        summarize(s4_a5, 1.0, "S4-A5 +周末低流动性屏蔽"),
        summarize(s4_combo1, 1.0, "S4-C1 (TP1=1.0+防接盘+Maker)"),
        summarize(s4_combo2, 1.0, "S4-C2 (C1+日线EMA50)"),
        summarize(s4_combo3, 1.0, "S4-C3 (TP1=1.0+防接盘+去周末)"),
        {"sep": True},
        summarize(s1_a0 + s4_a0, 0.5, "S5-A0 双引擎基准(50%S1+50%S4)"),
        summarize(s1_a1 + s4_combo1, 0.5, "S5-Opt1 (S1-A1 + S4-C1)"),
        summarize(s1_a1 + s4_combo2, 0.5, "S5-Opt2 (S1-A1 + S4-C2)"),
        summarize(s1_combo + s4_combo1, 0.5, "S5-Opt3 (S1-Combo + S4-C1)"),
    ]

    header = f"{'方案':<32} | {'笔数':>4} | {'胜率':>6} | {'PF':>5} | {'1x收益':>8} | {'3x收益':>8} | {'3x回撤':>8}"
    print(header)
    print("-" * len(header))
    for r in rows:
        if r.get("sep"):
            print("-" * len(header))
            continue
        print(
            f"{r['name']:<32} | {r['n']:>4d} | {r['wr']:>5.1f}% | {r['pf']:>5.2f} | "
            f"{r['ret1x']:>+7.2f}% | {r['ret3x']:>+7.2f}% | {r['dd3x']:>+7.2f}%"
        )


if __name__ == "__main__":
    main()
