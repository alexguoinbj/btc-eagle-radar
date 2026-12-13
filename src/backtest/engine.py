"""保守回测撮合引擎（严格 t+1 open 入场、同根止损优先、双边 Taker/滑点与 8h 资金费结算）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.etl.build_feature_store import interval_to_timedelta
from src.etl.schema import PRIMARY_KEY


@dataclass
class BacktestResult:
    """单次回测完整产出：交易明细、逐 bar 资金曲线与汇总统计指标。"""

    trades_df: pd.DataFrame
    equity_df: pd.DataFrame
    metrics: dict[str, Any]


def _compute_breakdown_stats(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_net_ret": 0.0, "avg_net_ret": 0.0}
    net = trades["net_pnl_pct"].to_numpy(dtype="float64")
    wins = net[net > 0]
    losses = net[net < 0]
    pos_sum = float(wins.sum())
    neg_sum = float(np.abs(losses.sum()))
    pf = pos_sum / neg_sum if neg_sum > 1e-12 else (999.0 if pos_sum > 0 else 0.0)
    return {
        "trades": int(len(trades)),
        "win_rate": round(float((net > 0).mean()), 4),
        "profit_factor": round(pf, 4),
        "total_net_ret": round(float(net.sum()), 6),
        "avg_net_ret": round(float(net.mean()), 6),
    }


class ConservativeBacktestEngine:
    """逐 bar 保守撮合引擎。"""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        bt_cfg = cfg["backtest"]
        self.initial_capital: float = float(bt_cfg.get("initial_capital", 100000.0))
        self.fee_rate: float = float(bt_cfg.get("taker_fee_rate", 0.0005))
        self.slippage_rate: float = float(bt_cfg.get("slippage_rate", 0.0003))
        self.close_on_reverse: bool = bool(bt_cfg.get("close_on_reverse_signal", False))
        self.horizon_bars: int = int(cfg["labeling"].get("horizon_bars", cfg["time"]["prediction_length"]))
        self.settlement_hours: set[int] = set(
            int(h) for h in cfg["features"].get("funding_settlement_hours_utc", [0, 8, 16])
        )
        bar_delta = interval_to_timedelta(cfg["time"]["interval"])
        self.bars_per_year: float = float(pd.Timedelta(days=365) / bar_delta)

    def run(
        self,
        market_df: pd.DataFrame,
        signals_df: pd.DataFrame,
    ) -> BacktestResult:
        """基于行情宽表与信号表执行严格因果的保守回测。"""
        m = market_df.copy()
        s = signals_df.copy()
        m[PRIMARY_KEY] = pd.to_datetime(m[PRIMARY_KEY], utc=True)
        s[PRIMARY_KEY] = pd.to_datetime(s[PRIMARY_KEY], utc=True)

        df = m.merge(
            s[[PRIMARY_KEY, "action", "hard_stop_price", "trailing_activation_price", "trailing_callback_rate"]],
            on=PRIMARY_KEY,
            how="inner",
        ).sort_values(PRIMARY_KEY).reset_index(drop=True)

        n = len(df)
        if n < 2:
            empty_trades = pd.DataFrame()
            empty_eq = pd.DataFrame(columns=[PRIMARY_KEY, "equity", "drawdown", "position"])
            return BacktestResult(empty_trades, empty_eq, self._summarize_metrics(empty_trades, empty_eq))

        timestamps = df[PRIMARY_KEY].tolist()
        opens = df["open"].to_numpy(dtype="float64")
        highs = df["high"].to_numpy(dtype="float64")
        lows = df["low"].to_numpy(dtype="float64")
        closes = df["close"].to_numpy(dtype="float64")
        fundings = (
            df["funding_rate"].fillna(0.0).to_numpy(dtype="float64")
            if "funding_rate" in df.columns
            else np.zeros(n, dtype="float64")
        )
        rv_vals = (
            df["rv_16"].to_numpy(dtype="float64")
            if "rv_16" in df.columns
            else np.full(n, np.nan, dtype="float64")
        )
        actions = df["action"].fillna("FLAT").astype(str).tolist()
        stop_prices = df["hard_stop_price"].to_numpy(dtype="float64")
        act_prices = df["trailing_activation_price"].to_numpy(dtype="float64")
        cb_rates = df["trailing_callback_rate"].fillna(0.008).to_numpy(dtype="float64")

        equity = self.initial_capital
        equity_curve = np.full(n, equity, dtype="float64")
        pos_series = np.zeros(n, dtype="int8")

        # 持仓状态
        in_pos = False
        side = 0  # +1 LONG, -1 SHORT
        entry_idx = -1
        entry_ts: pd.Timestamp | None = None
        entry_raw = 0.0
        entry_exec = 0.0
        entry_rv = np.nan
        hard_stop = 0.0
        trail_act = 0.0
        cb_rate = 0.008
        activated = False
        extreme_price = 0.0
        funding_pnl_pct = 0.0
        pending_reverse_close = False

        # 待下一根 K 线 open 执行的新开仓指令
        pending_entry: dict[str, Any] | None = None

        trades: list[dict[str, Any]] = []

        for i in range(n):
            ts_i = timestamps[i]
            o_i, h_i, l_i, c_i = opens[i], highs[i], lows[i], closes[i]

            # 1) 若上一根收盘触发了反向平仓指令，在本根 open 平仓
            if in_pos and pending_reverse_close:
                exit_raw = o_i
                trade_rec, equity = self._close_position(
                    equity, side, entry_ts, ts_i, entry_raw, entry_exec, exit_raw,
                    funding_pnl_pct, "reverse_signal_open", entry_rv,
                )
                trades.append(trade_rec)
                in_pos = False
                pending_reverse_close = False

            # 2) 若上一根收盘产生了新开仓信号且当前空仓，在本根 open 严格叠加滑点成交
            if (not in_pos) and (pending_entry is not None):
                side = int(pending_entry["side"])
                entry_idx = i
                entry_ts = ts_i
                entry_raw = o_i
                entry_exec = o_i * (1.0 + self.slippage_rate) if side == 1 else o_i * (1.0 - self.slippage_rate)
                entry_rv = pending_entry["rv"]
                hard_stop = float(pending_entry["hard_stop"])
                trail_act = float(pending_entry["trail_act"])
                cb_rate = float(pending_entry["cb_rate"])
                activated = False
                extreme_price = entry_exec
                funding_pnl_pct = 0.0
                in_pos = True
                pending_entry = None

            # 3) 若当前持仓，检查资金费结算、硬止损（优先）、移动止盈与到期平仓
            if in_pos:
                pos_series[i] = side
                # 8h 整点资金费率结算（UTC 00:00 / 08:00 / 16:00）
                if ts_i.hour in self.settlement_hours and ts_i.minute == 0:
                    fr = fundings[i]
                    funding_pnl_pct += (-fr if side == 1 else fr)

                exited = False
                exit_raw = c_i
                exit_reason = ""

                if side == 1:
                    if not activated:
                        hit_stop = l_i <= hard_stop
                        hit_act = h_i >= trail_act
                        if hit_stop:
                            # 同根 K 线同时触及止损与激活，严格保守按先止损
                            exit_raw = min(o_i, hard_stop) if o_i < hard_stop else hard_stop
                            exit_reason = "hard_stop"
                            exited = True
                        elif hit_act:
                            activated = True
                            extreme_price = h_i
                            trail_stop = extreme_price * (1.0 - cb_rate)
                            if l_i <= trail_stop:
                                exit_raw = trail_stop
                                exit_reason = "trailing_stop"
                                exited = True
                    else:
                        trail_stop = extreme_price * (1.0 - cb_rate)
                        if l_i <= trail_stop:
                            exit_raw = min(o_i, trail_stop) if o_i < trail_stop else trail_stop
                            exit_reason = "trailing_stop"
                            exited = True
                        elif h_i > extreme_price:
                            extreme_price = h_i
                            new_trail = extreme_price * (1.0 - cb_rate)
                            if l_i <= new_trail:
                                exit_raw = new_trail
                                exit_reason = "trailing_stop"
                                exited = True
                else:
                    if not activated:
                        hit_stop = h_i >= hard_stop
                        hit_act = l_i <= trail_act
                        if hit_stop:
                            exit_raw = max(o_i, hard_stop) if o_i > hard_stop else hard_stop
                            exit_reason = "hard_stop"
                            exited = True
                        elif hit_act:
                            activated = True
                            extreme_price = l_i
                            trail_stop = extreme_price * (1.0 + cb_rate)
                            if h_i >= trail_stop:
                                exit_raw = trail_stop
                                exit_reason = "trailing_stop"
                                exited = True
                    else:
                        trail_stop = extreme_price * (1.0 + cb_rate)
                        if h_i >= trail_stop:
                            exit_raw = max(o_i, trail_stop) if o_i > trail_stop else trail_stop
                            exit_reason = "trailing_stop"
                            exited = True
                        elif l_i < extreme_price:
                            extreme_price = l_i
                            new_trail = extreme_price * (1.0 + cb_rate)
                            if h_i >= new_trail:
                                exit_raw = new_trail
                                exit_reason = "trailing_stop"
                                exited = True

                # 持仓达到 horizon_bars 到期平仓（或最后一根 bar 强制平仓）
                bars_held = i - entry_idx + 1
                if (not exited) and (bars_held >= self.horizon_bars or i == n - 1):
                    exit_raw = c_i
                    exit_reason = "horizon_timeout" if bars_held >= self.horizon_bars else "end_of_data"
                    exited = True

                if exited:
                    trade_rec, equity = self._close_position(
                        equity, side, entry_ts, ts_i, entry_raw, entry_exec, exit_raw,
                        funding_pnl_pct, exit_reason, entry_rv,
                    )
                    trades.append(trade_rec)
                    in_pos = False

            # 记录逐 bar 权益（持仓中按收盘盯市）
            if in_pos:
                mtm_ret = (
                    (c_i - entry_exec) / entry_exec if side == 1 else (entry_exec - c_i) / entry_exec
                ) + funding_pnl_pct
                equity_curve[i] = equity * (1.0 + mtm_ret)
            else:
                equity_curve[i] = equity

            # 4) 根据第 i 根 K 线收盘信号安排第 i+1 根 open 动作（严禁当根 close 成交）
            if i < n - 1:
                act = actions[i]
                if not in_pos:
                    if act in {"LONG", "SHORT"} and np.isfinite(stop_prices[i]) and np.isfinite(act_prices[i]):
                        pending_entry = {
                            "side": 1 if act == "LONG" else -1,
                            "hard_stop": stop_prices[i],
                            "trail_act": act_prices[i],
                            "cb_rate": cb_rates[i],
                            "rv": rv_vals[i],
                        }
                    else:
                        pending_entry = None
                elif self.close_on_reverse:
                    if (side == 1 and act == "SHORT") or (side == -1 and act == "LONG"):
                        pending_reverse_close = True

        trades_df = pd.DataFrame(trades)
        eq_df = pd.DataFrame(
            {
                PRIMARY_KEY: timestamps,
                "equity": equity_curve,
                "position": pos_series,
            }
        )
        running_max = eq_df["equity"].cummax()
        eq_df["drawdown"] = (eq_df["equity"] - running_max) / running_max

        metrics = self._summarize_metrics(trades_df, eq_df)
        return BacktestResult(trades_df=trades_df, equity_df=eq_df, metrics=metrics)

    def _close_position(
        self,
        equity_before: float,
        side: int,
        entry_ts: pd.Timestamp | None,
        exit_ts: pd.Timestamp,
        entry_raw: float,
        entry_exec: float,
        exit_raw: float,
        funding_pnl_pct: float,
        exit_reason: str,
        entry_rv: float,
    ) -> tuple[dict[str, Any], float]:
        exit_exec = exit_raw * (1.0 - self.slippage_rate) if side == 1 else exit_raw * (1.0 + self.slippage_rate)

        if side == 1:
            gross_no_slip = (exit_raw - entry_raw) / entry_raw
            gross_with_slip = (exit_exec - entry_exec) / entry_exec
        else:
            gross_no_slip = (entry_raw - exit_raw) / entry_raw
            gross_with_slip = (entry_exec - exit_exec) / entry_exec

        slippage_cost_pct = gross_no_slip - gross_with_slip
        fee_cost_pct = self.fee_rate * (1.0 + exit_exec / entry_exec)
        net_pnl_pct = gross_with_slip - fee_cost_pct + funding_pnl_pct
        friction_cost_pct = fee_cost_pct + slippage_cost_pct - funding_pnl_pct

        equity_after = equity_before * (1.0 + net_pnl_pct)
        rec = {
            "entry_time": entry_ts,
            "exit_time": exit_ts,
            "side": "LONG" if side == 1 else "SHORT",
            "entry_raw_price": round(entry_raw, 4),
            "entry_exec_price": round(entry_exec, 4),
            "exit_raw_price": round(exit_raw, 4),
            "exit_exec_price": round(exit_exec, 4),
            "gross_pnl_pct": round(float(gross_no_slip), 6),
            "fee_cost_pct": round(float(fee_cost_pct), 6),
            "slippage_cost_pct": round(float(slippage_cost_pct), 6),
            "funding_pnl_pct": round(float(funding_pnl_pct), 6),
            "friction_cost_pct": round(float(friction_cost_pct), 6),
            "net_pnl_pct": round(float(net_pnl_pct), 6),
            "exit_reason": exit_reason,
            "entry_rv_16": entry_rv,
            "equity_after": round(float(equity_after), 2),
        }
        return rec, float(equity_after)

    def _summarize_metrics(self, trades_df: pd.DataFrame, equity_df: pd.DataFrame) -> dict[str, Any]:
        if equity_df.empty:
            return {
                "total_trades": 0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "annualized_sharpe": 0.0,
                "max_drawdown": 0.0,
                "total_return": 0.0,
                "avg_net_pnl_pct": 0.0,
                "avg_friction_cost_pct": 0.0,
                "monthly_breakdown": {},
                "volatility_breakdown": {},
            }

        bar_rets = equity_df["equity"].pct_change().fillna(0.0).to_numpy(dtype="float64")
        std_r = float(np.std(bar_rets))
        ann_sharpe = (float(np.mean(bar_rets)) / std_r) * np.sqrt(self.bars_per_year) if std_r > 1e-12 else 0.0
        max_dd = float(equity_df["drawdown"].min())
        total_return = float(equity_df["equity"].iloc[-1] / self.initial_capital - 1.0)

        if trades_df.empty:
            return {
                "total_trades": 0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "annualized_sharpe": round(ann_sharpe, 4),
                "max_drawdown": round(max_dd, 6),
                "total_return": round(total_return, 6),
                "avg_net_pnl_pct": 0.0,
                "avg_friction_cost_pct": 0.0,
                "monthly_breakdown": {},
                "volatility_breakdown": {},
            }

        base = _compute_breakdown_stats(trades_df)
        avg_friction = float(trades_df["friction_cost_pct"].mean())

        # 按月稳定性拆解
        t_copy = trades_df.copy()
        t_copy["month"] = pd.to_datetime(t_copy["entry_time"], utc=True).dt.strftime("%Y-%m")
        monthly_breakdown = {
            ym: _compute_breakdown_stats(grp)
            for ym, grp in t_copy.groupby("month", sort=True)
        }

        # 按波动率（entry_rv_16）三分位拆解
        vol_breakdown: dict[str, Any] = {}
        valid_rv = t_copy.dropna(subset=["entry_rv_16"])
        if len(valid_rv) >= 3 and valid_rv["entry_rv_16"].nunique() >= 3:
            buckets = pd.qcut(valid_rv["entry_rv_16"], q=3, labels=["low_vol", "mid_vol", "high_vol"], duplicates="drop")
            for bname, grp in valid_rv.groupby(buckets, observed=True):
                vol_breakdown[str(bname)] = _compute_breakdown_stats(grp)
        elif not valid_rv.empty:
            vol_breakdown["all"] = _compute_breakdown_stats(valid_rv)

        return {
            "total_trades": base["trades"],
            "win_rate": base["win_rate"],
            "profit_factor": base["profit_factor"],
            "annualized_sharpe": round(ann_sharpe, 4),
            "max_drawdown": round(max_dd, 6),
            "total_return": round(total_return, 6),
            "avg_net_pnl_pct": base["avg_net_ret"],
            "avg_friction_cost_pct": round(avg_friction, 6),
            "monthly_breakdown": monthly_breakdown,
            "volatility_breakdown": vol_breakdown,
        }
