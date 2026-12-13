"""三重障碍移动止盈路径标签器（严格保守撮合与手续费/滑点扣除）。

核心规则：
1. 入场价为第 t+1 根 K 线 open 叠加单边滑点，严禁用第 t 根 close 成交。
2. 逐根扫描 t+1 .. t+horizon 的 high/low；同根 K 线既触及硬止损又触及激活线时，
   一律保守按先触发硬止损处理。
3. 触发激活线后启动移动止盈追踪；回调达到 callback_rate 按回调价平仓，
   窗口到期未回调按 t+horizon 收盘价平仓。
4. 扣除双边 Taker 手续费与双边滑点后净收益 > 0 且曾触发盈利保护，记 1，否则 0。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.etl.schema import PRIMARY_KEY


def _simulate_long_path(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    start_idx: int,
    horizon: int,
    hard_stop_pct: float,
    activation_pct: float,
    callback_rate: float,
    fee_rate: float,
    slippage_rate: float,
    conservative_stop_first: bool = True,
) -> tuple[int, float]:
    """模拟单笔做多路径，返回 (y_long, net_ret_long)。"""
    entry_raw = opens[start_idx]
    if not np.isfinite(entry_raw) or entry_raw <= 0.0:
        return 0, np.nan

    entry_price = entry_raw * (1.0 + slippage_rate)
    hard_stop_price = entry_price * (1.0 - hard_stop_pct)
    activation_price = entry_price * (1.0 + activation_pct)

    activated = False
    peak_price = entry_price
    exit_raw = closes[start_idx + horizon - 1]

    for k in range(start_idx, start_idx + horizon):
        hi = highs[k]
        lo = lows[k]
        if not activated:
            hit_stop = lo <= hard_stop_price
            hit_act = hi >= activation_price
            if hit_stop and (conservative_stop_first or not hit_act):
                exit_raw = hard_stop_price
                break
            if hit_act:
                activated = True
                peak_price = hi
                # 若同一根 K 线冲高激活后又大幅回撤触发回调线，保守平仓
                trail_stop = peak_price * (1.0 - callback_rate)
                if lo <= trail_stop:
                    exit_raw = trail_stop
                    break
        else:
            # 保守处理：先检验既有高点的回调止盈线是否被本根 low 击穿
            trail_stop = peak_price * (1.0 - callback_rate)
            if lo <= trail_stop:
                exit_raw = trail_stop
                break
            if hi > peak_price:
                peak_price = hi
                new_trail_stop = peak_price * (1.0 - callback_rate)
                if lo <= new_trail_stop:
                    exit_raw = new_trail_stop
                    break

    exec_exit = exit_raw * (1.0 - slippage_rate)
    gross_ret = (exec_exit - entry_price) / entry_price
    fee_cost = fee_rate * (1.0 + exec_exit / entry_price)
    net_ret = float(gross_ret - fee_cost)
    label = 1 if (activated and net_ret > 0.0) else 0
    return label, net_ret


def _simulate_short_path(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    start_idx: int,
    horizon: int,
    hard_stop_pct: float,
    activation_pct: float,
    callback_rate: float,
    fee_rate: float,
    slippage_rate: float,
    conservative_stop_first: bool = True,
) -> tuple[int, float]:
    """模拟单笔做空路径（与做多完全对称），返回 (y_short, net_ret_short)。"""
    entry_raw = opens[start_idx]
    if not np.isfinite(entry_raw) or entry_raw <= 0.0:
        return 0, np.nan

    entry_price = entry_raw * (1.0 - slippage_rate)
    hard_stop_price = entry_price * (1.0 + hard_stop_pct)
    activation_price = entry_price * (1.0 - activation_pct)

    activated = False
    trough_price = entry_price
    exit_raw = closes[start_idx + horizon - 1]

    for k in range(start_idx, start_idx + horizon):
        hi = highs[k]
        lo = lows[k]
        if not activated:
            hit_stop = hi >= hard_stop_price
            hit_act = lo <= activation_price
            if hit_stop and (conservative_stop_first or not hit_act):
                exit_raw = hard_stop_price
                break
            if hit_act:
                activated = True
                trough_price = lo
                trail_stop = trough_price * (1.0 + callback_rate)
                if hi >= trail_stop:
                    exit_raw = trail_stop
                    break
        else:
            trail_stop = trough_price * (1.0 + callback_rate)
            if hi >= trail_stop:
                exit_raw = trail_stop
                break
            if lo < trough_price:
                trough_price = lo
                new_trail_stop = trough_price * (1.0 + callback_rate)
                if hi >= new_trail_stop:
                    exit_raw = new_trail_stop
                    break

    exec_exit = exit_raw * (1.0 + slippage_rate)
    gross_ret = (entry_price - exec_exit) / entry_price
    fee_cost = fee_rate * (1.0 + exec_exit / entry_price)
    net_ret = float(gross_ret - fee_cost)
    label = 1 if (activated and net_ret > 0.0) else 0
    return label, net_ret


def generate_triple_barrier_labels(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """为宽表每一行 t 生成做多/做空三重障碍标签及扣费净收益。

    尾部不足 horizon 根 K 线的行对应标签为 NaN，严禁用于训练。
    """
    lbl_cfg = cfg["labeling"]
    bt_cfg = cfg["backtest"]

    horizon = int(lbl_cfg.get("horizon_bars", cfg["time"]["prediction_length"]))
    hard_stop_pct = float(lbl_cfg.get("hard_stop_pct", 0.025))
    activation_pct = float(lbl_cfg.get("trailing_activation_pct", 0.015))
    callback_rate = float(lbl_cfg.get("trailing_callback_rate", 0.008))
    conservative_stop_first = bool(lbl_cfg.get("conservative_stop_first", True))

    fee_rate = float(bt_cfg.get("taker_fee_rate", 0.0005))
    slippage_rate = float(bt_cfg.get("slippage_rate", 0.0003))

    n = len(df)
    opens = df["open"].to_numpy(dtype="float64")
    highs = df["high"].to_numpy(dtype="float64")
    lows = df["low"].to_numpy(dtype="float64")
    closes = df["close"].to_numpy(dtype="float64")

    y_long = np.full(n, np.nan, dtype="float64")
    y_short = np.full(n, np.nan, dtype="float64")
    net_ret_long = np.full(n, np.nan, dtype="float64")
    net_ret_short = np.full(n, np.nan, dtype="float64")

    # 第 t 行在 t+1 open 入场，扫描 [t+1, t+horizon]
    max_t = n - horizon
    for t in range(max_t):
        start_idx = t + 1
        yl, rl = _simulate_long_path(
            opens, highs, lows, closes, start_idx, horizon,
            hard_stop_pct, activation_pct, callback_rate,
            fee_rate, slippage_rate, conservative_stop_first,
        )
        ys, rs = _simulate_short_path(
            opens, highs, lows, closes, start_idx, horizon,
            hard_stop_pct, activation_pct, callback_rate,
            fee_rate, slippage_rate, conservative_stop_first,
        )
        y_long[t] = float(yl)
        y_short[t] = float(ys)
        net_ret_long[t] = rl
        net_ret_short[t] = rs

    out = pd.DataFrame(
        {
            PRIMARY_KEY: pd.to_datetime(df[PRIMARY_KEY], utc=True).reset_index(drop=True),
            "y_long": y_long,
            "y_short": y_short,
            "net_ret_long": net_ret_long,
            "net_ret_short": net_ret_short,
        }
    )
    return out
