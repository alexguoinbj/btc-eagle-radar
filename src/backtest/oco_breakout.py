"""OCO（二选一）双向突破挂单保守回测引擎（做多波动率 / 变盘爆发策略）。

严格防泄露与保守撮合原则：
1. t 根收盘确认变盘雷达后，在 t+1 .. t+wait_bars 期间挂出 Buy Stop（上方突破多单）与 Sell Stop（下方跌破空单）。
2. 若同一根 K 线同时触及 Buy Stop 与 Sell Stop（双向画门插针），保守记为一笔直接打硬止损的亏损单。
3. 突破触发后按 Taker 手续费 + 滑点成交，另一侧挂单立即撤销；持仓中同根 K 线同时触及止损与止盈/激活时严格先止损。
4. 持仓跨越 UTC 00:00 / 08:00 / 16:00 时按历史真实 funding_rate 结算资金费。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.etl.schema import PRIMARY_KEY


@dataclass
class OCOConfig:
    trigger_pct: float = 0.005       # 突破挂单距离（±0.5%）
    wait_bars: int = 4               # 挂单有效等待窗口（4 根 15m = 1h）
    hold_bars: int = 8               # 成交后最长持仓窗口（8 根 15m = 2h）
    stop_pct: float = 0.008          # 硬止损幅度（0.8%）
    take_profit_pct: float | None = None  # 若设置则用固定止盈（如 1.6% = 1:2 盈亏比），否则用移动止盈
    trail_act_pct: float = 0.010     # 移动止盈激活涨幅（1.0%）
    trail_cb_rate: float = 0.004     # 移动止盈回调率（0.4%）
    fee_rate: float = 0.0005         # 单边 Taker 手续费 0.05%
    slippage_rate: float = 0.0003    # 单边滑点 0.03%
    initial_capital: float = 100000.0


def run_oco_breakout_backtest(
    df: pd.DataFrame,
    trigger_mask: pd.Series | np.ndarray,
    oco_cfg: OCOConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """在行情宽表上执行严格保守的 OCO 双向突破回测。"""
    work = df.sort_values(PRIMARY_KEY).reset_index(drop=True)
    n = len(work)
    timestamps = pd.to_datetime(work[PRIMARY_KEY], utc=True).tolist()
    opens = work["open"].to_numpy(dtype="float64")
    highs = work["high"].to_numpy(dtype="float64")
    lows = work["low"].to_numpy(dtype="float64")
    closes = work["close"].to_numpy(dtype="float64")
    fundings = (
        work["funding_rate"].fillna(0.0).to_numpy(dtype="float64")
        if "funding_rate" in work.columns
        else np.zeros(n, dtype="float64")
    )
    triggers = np.asarray(trigger_mask, dtype=bool)
    settlement_hours = {0, 8, 16}

    equity = oco_cfg.initial_capital
    eq_curve = np.full(n, equity, dtype="float64")
    trades: list[dict[str, Any]] = []

    i = 0
    while i < n - 2:
        eq_curve[i] = equity
        if not triggers[i]:
            i += 1
            continue

        ref_price = closes[i]
        buy_stop = ref_price * (1.0 + oco_cfg.trigger_pct)
        sell_stop = ref_price * (1.0 - oco_cfg.trigger_pct)

        # 阶段 1：在 [i+1, min(i + wait_bars, n - 1)] 内等待突破成交
        entry_idx = -1
        side = 0
        entry_raw = 0.0
        whipsaw_loss = False

        wait_end = min(i + oco_cfg.wait_bars, n - 1)
        for j in range(i + 1, wait_end + 1):
            eq_curve[j] = equity
            hit_up = highs[j] >= buy_stop
            hit_dn = lows[j] <= sell_stop
            if hit_up and hit_dn:
                # 极端双向画门：保守视为一侧触发后同根直接打硬止损
                entry_idx = j
                side = 1
                entry_raw = buy_stop
                whipsaw_loss = True
                break
            if hit_up:
                entry_idx = j
                side = 1
                entry_raw = max(opens[j], buy_stop)
                break
            if hit_dn:
                entry_idx = j
                side = -1
                entry_raw = min(opens[j], sell_stop)
                break

        if entry_idx == -1:
            # 挂单超时未触发，自动撤销
            i = wait_end + 1
            continue

        entry_exec = (
            entry_raw * (1.0 + oco_cfg.slippage_rate)
            if side == 1
            else entry_raw * (1.0 - oco_cfg.slippage_rate)
        )
        hard_stop = entry_exec * (1.0 - oco_cfg.stop_pct) if side == 1 else entry_exec * (1.0 + oco_cfg.stop_pct)
        tp_price = None
        if oco_cfg.take_profit_pct is not None:
            tp_price = (
                entry_exec * (1.0 + oco_cfg.take_profit_pct)
                if side == 1
                else entry_exec * (1.0 - oco_cfg.take_profit_pct)
            )
        trail_act = (
            entry_exec * (1.0 + oco_cfg.trail_act_pct)
            if side == 1
            else entry_exec * (1.0 - oco_cfg.trail_act_pct)
        )

        # 阶段 2：持仓撮合
        exit_idx = entry_idx
        exit_raw = hard_stop
        exit_reason = "whipsaw_stop"
        funding_pnl = 0.0

        if not whipsaw_loss:
            activated = False
            extreme = entry_exec
            hold_end = min(entry_idx + oco_cfg.hold_bars - 1, n - 1)
            exit_idx = hold_end
            exit_raw = closes[hold_end]
            exit_reason = "timeout"

            for k in range(entry_idx, hold_end + 1):
                ts_k = timestamps[k]
                if k > entry_idx and ts_k.hour in settlement_hours and ts_k.minute == 0:
                    funding_pnl += (-fundings[k] if side == 1 else fundings[k])

                hi, lo, op, cl = highs[k], lows[k], opens[k], closes[k]
                if side == 1:
                    if not activated:
                        if lo <= hard_stop:
                            exit_idx, exit_raw, exit_reason = k, (min(op, hard_stop) if k > entry_idx and op < hard_stop else hard_stop), "hard_stop"
                            break
                        if tp_price is not None and hi >= tp_price:
                            exit_idx, exit_raw, exit_reason = k, tp_price, "take_profit"
                            break
                        if tp_price is None and hi >= trail_act:
                            activated = True
                            extreme = hi
                            t_stop = extreme * (1.0 - oco_cfg.trail_cb_rate)
                            if lo <= t_stop:
                                exit_idx, exit_raw, exit_reason = k, t_stop, "trailing_stop"
                                break
                    else:
                        t_stop = extreme * (1.0 - oco_cfg.trail_cb_rate)
                        if lo <= t_stop:
                            exit_idx, exit_raw, exit_reason = k, (min(op, t_stop) if op < t_stop else t_stop), "trailing_stop"
                            break
                        if hi > extreme:
                            extreme = hi
                            t_stop = extreme * (1.0 - oco_cfg.trail_cb_rate)
                            if lo <= t_stop:
                                exit_idx, exit_raw, exit_reason = k, t_stop, "trailing_stop"
                                break
                else:
                    if not activated:
                        if hi >= hard_stop:
                            exit_idx, exit_raw, exit_reason = k, (max(op, hard_stop) if k > entry_idx and op > hard_stop else hard_stop), "hard_stop"
                            break
                        if tp_price is not None and lo <= tp_price:
                            exit_idx, exit_raw, exit_reason = k, tp_price, "take_profit"
                            break
                        if tp_price is None and lo <= trail_act:
                            activated = True
                            extreme = lo
                            t_stop = extreme * (1.0 + oco_cfg.trail_cb_rate)
                            if hi >= t_stop:
                                exit_idx, exit_raw, exit_reason = k, t_stop, "trailing_stop"
                                break
                    else:
                        t_stop = extreme * (1.0 + oco_cfg.trail_cb_rate)
                        if hi >= t_stop:
                            exit_idx, exit_raw, exit_reason = k, (max(op, t_stop) if op > t_stop else t_stop), "trailing_stop"
                            break
                        if lo < extreme:
                            extreme = lo
                            t_stop = extreme * (1.0 + oco_cfg.trail_cb_rate)
                            if hi >= t_stop:
                                exit_idx, exit_raw, exit_reason = k, t_stop, "trailing_stop"
                                break

        exit_exec = (
            exit_raw * (1.0 - oco_cfg.slippage_rate)
            if side == 1
            else exit_raw * (1.0 + oco_cfg.slippage_rate)
        )
        gross_with_slip = (
            (exit_exec - entry_exec) / entry_exec
            if side == 1
            else (entry_exec - exit_exec) / entry_exec
        )
        fee_cost = oco_cfg.fee_rate * (1.0 + exit_exec / entry_exec)
        net_ret = float(gross_with_slip - fee_cost + funding_pnl)
        equity *= (1.0 + net_ret)
        eq_curve[entry_idx : exit_idx + 1] = equity

        trades.append(
            {
                "signal_time": timestamps[i],
                "entry_time": timestamps[entry_idx],
                "exit_time": timestamps[exit_idx],
                "side": "LONG" if side == 1 else "SHORT",
                "entry_exec": round(entry_exec, 2),
                "exit_exec": round(exit_exec, 2),
                "net_pnl_pct": round(net_ret, 6),
                "exit_reason": exit_reason,
                "equity_after": round(equity, 2),
            }
        )
        i = exit_idx + 1

    # 填充尾部权益
    eq_curve[i:] = equity
    trades_df = pd.DataFrame(trades)
    run_max = np.maximum.accumulate(eq_curve)
    max_dd = float(((eq_curve - run_max) / run_max).min())
    bar_rets = pd.Series(eq_curve).pct_change().fillna(0.0).to_numpy()
    std_r = float(np.std(bar_rets))
    ann_sharpe = (float(np.mean(bar_rets)) / std_r) * np.sqrt(365 * 96) if std_r > 1e-12 else 0.0

    if trades_df.empty:
        metrics = {
            "signals": int(triggers.sum()),
            "total_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "annualized_sharpe": 0.0,
            "max_drawdown": 0.0,
            "total_return": 0.0,
            "avg_net_pnl_pct": 0.0,
            "whipsaw_hits": 0,
        }
    else:
        net = trades_df["net_pnl_pct"].to_numpy()
        pos = float(net[net > 0].sum())
        neg = float(np.abs(net[net < 0].sum()))
        pf = pos / neg if neg > 1e-12 else (999.0 if pos > 0 else 0.0)
        metrics = {
            "signals": int(triggers.sum()),
            "total_trades": int(len(trades_df)),
            "long_trades": int((trades_df["side"] == "LONG").sum()),
            "short_trades": int((trades_df["side"] == "SHORT").sum()),
            "win_rate": round(float((net > 0).mean()), 4),
            "profit_factor": round(pf, 4),
            "annualized_sharpe": round(ann_sharpe, 4),
            "max_drawdown": round(max_dd, 6),
            "total_return": round(float(equity / oco_cfg.initial_capital - 1.0), 6),
            "avg_net_pnl_pct": round(float(net.mean()), 6),
            "whipsaw_hits": int((trades_df["exit_reason"] == "whipsaw_stop").sum()),
        }
    return trades_df, metrics
