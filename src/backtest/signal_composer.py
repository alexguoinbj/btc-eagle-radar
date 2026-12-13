"""三层门控交易信号合成器与标准 JSON 信号契约。

按顺序通过三关才输出 LONG / SHORT，否则输出 FLAT：
1. 风控熔断关：jin10_cooldown_flag == 0 且 mins_to_jin10_5star > 15
2. Chronos-3 极值赔率关：c3_band_width_16 >= 0.015；做多要求 c3_upside_q50 >= 0.012 且 c3_long_rr >= 1.5（做空对称）
3. LightGBM 概率关：prob_long > threshold_long 且 prob_long - prob_short >= min_prob_margin（做空对称）
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.etl.schema import PRIMARY_KEY


def _safe_float(val: Any, default: float = np.nan) -> float:
    if val is None or pd.isna(val):
        return default
    return float(val)


def compose_signal_for_row(
    row: dict[str, Any] | pd.Series,
    cfg: dict[str, Any],
    use_jin10_gate: bool = True,
    use_chronos3_gate: bool = True,
    use_lgbm_gate: bool = True,
) -> dict[str, Any]:
    """为单个 K 线收盘切点 t 生成符合标准 JSON 契约的交易信号。"""
    gate_cfg = cfg["signal_gating"]
    lbl_cfg = cfg["labeling"]

    min_mins_jin10 = float(gate_cfg.get("min_mins_to_jin10_5star", 15))
    min_band_w = float(gate_cfg.get("min_band_width_16", 0.015))
    min_up_q50 = float(gate_cfg.get("min_upside_q50", 0.012))
    min_dn_q50 = float(gate_cfg.get("min_downside_q50", 0.012))
    min_long_rr = float(gate_cfg.get("min_long_rr", 1.5))
    min_short_rr = float(gate_cfg.get("min_short_rr", 1.5))
    min_prob_margin = float(gate_cfg.get("min_prob_margin", 0.05))

    dyn_stop = gate_cfg.get("dynamic_stop", {})
    min_stop_pct = float(dyn_stop.get("min_stop_pct", 0.012))
    max_stop_pct = float(dyn_stop.get("max_stop_pct", 0.025))
    q10_mult = float(dyn_stop.get("q10_multiplier", 1.1))

    dyn_trail = gate_cfg.get("dynamic_trailing", {})
    min_act_pct = float(dyn_trail.get("min_activation_pct", 0.015))
    up_mult = float(dyn_trail.get("upside_multiplier", 0.8))
    callback_rate = float(dyn_trail.get("callback_rate", lbl_cfg.get("trailing_callback_rate", 0.008)))

    default_stop_pct = float(lbl_cfg.get("hard_stop_pct", 0.025))
    default_act_pct = float(lbl_cfg.get("trailing_activation_pct", 0.015))

    ts = row[PRIMARY_KEY]
    ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
    close = _safe_float(row.get("close"))

    # 提取三阶段输入
    cooldown = int(_safe_float(row.get("jin10_cooldown_flag"), 0.0))
    mins_jin10 = _safe_float(row.get("mins_to_jin10_5star"), 240.0)

    c3_band_w = _safe_float(row.get("c3_band_width_16"))
    c3_up_q50 = _safe_float(row.get("c3_upside_q50"))
    c3_dn_q10 = _safe_float(row.get("c3_downside_q10"))
    c3_long_rr = _safe_float(row.get("c3_long_rr"))
    c3_short_rr = _safe_float(row.get("c3_short_rr"))
    c3_agg_max_q90 = _safe_float(row.get("c3_agg_max_q90"))
    c3_agg_min_q50 = _safe_float(row.get("c3_agg_min_q50"))
    c3_dn_q50 = (close - c3_agg_min_q50) / close if (np.isfinite(close) and close > 0 and np.isfinite(c3_agg_min_q50)) else np.nan
    c3_up_q90 = (c3_agg_max_q90 - close) / close if (np.isfinite(close) and close > 0 and np.isfinite(c3_agg_max_q90)) else np.nan

    prob_long = _safe_float(row.get("prob_long"))
    prob_short = _safe_float(row.get("prob_short"))
    th_long = _safe_float(row.get("threshold_long"), 0.55)
    th_short = _safe_float(row.get("threshold_short"), 0.55)

    stage1_out = {
        "c3_band_width_16": None if np.isnan(c3_band_w) else round(c3_band_w, 6),
        "c3_upside_q50": None if np.isnan(c3_up_q50) else round(c3_up_q50, 6),
        "c3_downside_q10": None if np.isnan(c3_dn_q10) else round(c3_dn_q10, 6),
        "c3_downside_q50": None if np.isnan(c3_dn_q50) else round(c3_dn_q50, 6),
        "c3_long_rr": None if np.isnan(c3_long_rr) else round(c3_long_rr, 4),
        "c3_short_rr": None if np.isnan(c3_short_rr) else round(c3_short_rr, 4),
    }
    stage2_out = {
        "prob_long": None if np.isnan(prob_long) else round(prob_long, 6),
        "prob_short": None if np.isnan(prob_short) else round(prob_short, 6),
        "threshold_long": None if np.isnan(th_long) else round(th_long, 4),
        "threshold_short": None if np.isnan(th_short) else round(th_short, 4),
        "jin10_cooldown_flag": cooldown,
        "mins_to_jin10_5star": round(mins_jin10, 2),
    }

    def _flat(reason: str) -> dict[str, Any]:
        return {
            "timestamp": ts_str,
            "current_close": round(close, 6) if np.isfinite(close) else None,
            "stage1_chronos3_output": stage1_out,
            "stage2_lgbm_output": stage2_out,
            "final_trade_signal": {
                "action": "FLAT",
                "reason": reason,
                "entry_type": "NONE",
                "hard_stop_price": None,
                "trailing_activation_price": None,
                "trailing_callback_rate": callback_rate,
            },
        }

    if not np.isfinite(close) or close <= 0.0:
        return _flat("invalid_close_price")

    # ---------- 第 1 关：金十风控熔断关 ----------
    if use_jin10_gate:
        if cooldown != 0 or mins_jin10 <= min_mins_jin10:
            return _flat("blocked_by_jin10_circuit_breaker")

    # ---------- 第 2 关：Chronos-3 极值赔率关 ----------
    c3_long_ok = True
    c3_short_ok = True
    if use_chronos3_gate:
        if not np.isfinite(c3_band_w) or c3_band_w < min_band_w:
            return _flat("blocked_by_chronos3_band_width")
        c3_long_ok = (
            np.isfinite(c3_up_q50)
            and np.isfinite(c3_long_rr)
            and c3_up_q50 >= min_up_q50
            and c3_long_rr >= min_long_rr
        )
        c3_short_ok = (
            np.isfinite(c3_dn_q50)
            and np.isfinite(c3_short_rr)
            and c3_dn_q50 >= min_dn_q50
            and c3_short_rr >= min_short_rr
        )
        if not c3_long_ok and not c3_short_ok:
            return _flat("blocked_by_chronos3_rr")

    # ---------- 第 3 关：LightGBM 概率关 ----------
    lgbm_long_ok = True
    lgbm_short_ok = True
    if use_lgbm_gate:
        if not (np.isfinite(prob_long) and np.isfinite(prob_short)):
            return _flat("missing_lgbm_probabilities")
        lgbm_long_ok = (prob_long > th_long) and ((prob_long - prob_short) >= min_prob_margin)
        lgbm_short_ok = (prob_short > th_short) and ((prob_short - prob_long) >= min_prob_margin)

    long_pass = c3_long_ok and lgbm_long_ok
    short_pass = c3_short_ok and lgbm_short_ok

    action = "FLAT"
    if long_pass and not short_pass:
        action = "LONG"
    elif short_pass and not long_pass:
        action = "SHORT"
    elif long_pass and short_pass:
        # 仅在不使用 LightGBM 概率互斥时可能出现双向同时通过极值关，择赔率更高者
        if use_chronos3_gate and np.isfinite(c3_long_rr) and np.isfinite(c3_short_rr):
            if c3_long_rr > c3_short_rr:
                action = "LONG"
            elif c3_short_rr > c3_long_rr:
                action = "SHORT"
            else:
                return _flat("ambiguous_rr_tie")
        else:
            return _flat("ambiguous_bidirectional_signal")
    else:
        return _flat("blocked_by_lgbm_probability")

    # ---------- 第 4 步：风控参数动态映射 ----------
    if action == "LONG":
        if use_chronos3_gate and np.isfinite(c3_dn_q10) and np.isfinite(c3_up_q50):
            stop_pct = min(max_stop_pct, max(min_stop_pct, c3_dn_q10 * q10_mult))
            act_pct = max(min_act_pct, up_mult * c3_up_q50)
        else:
            stop_pct = default_stop_pct
            act_pct = default_act_pct
        hard_stop_price = close * (1.0 - stop_pct)
        trailing_act_price = close * (1.0 + act_pct)
    else:
        if use_chronos3_gate and np.isfinite(c3_up_q90) and np.isfinite(c3_dn_q50):
            stop_pct = min(max_stop_pct, max(min_stop_pct, c3_up_q90 * q10_mult))
            act_pct = max(min_act_pct, up_mult * c3_dn_q50)
        else:
            stop_pct = default_stop_pct
            act_pct = default_act_pct
        hard_stop_price = close * (1.0 + stop_pct)
        trailing_act_price = close * (1.0 - act_pct)

    return {
        "timestamp": ts_str,
        "current_close": round(close, 6),
        "stage1_chronos3_output": stage1_out,
        "stage2_lgbm_output": stage2_out,
        "final_trade_signal": {
            "action": action,
            "reason": "passed_all_gates",
            "entry_type": "NEXT_BAR_OPEN_MARKET",
            "hard_stop_price": round(hard_stop_price, 6),
            "trailing_activation_price": round(trailing_act_price, 6),
            "trailing_callback_rate": callback_rate,
        },
    }


def compose_signals_df(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    use_jin10_gate: bool = True,
    use_chronos3_gate: bool = True,
    use_lgbm_gate: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """批量生成全区间信号表及标准 JSON 信号列表。"""
    signals_json: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []

    for rec in df.to_dict(orient="records"):
        sig = compose_signal_for_row(
            rec,
            cfg=cfg,
            use_jin10_gate=use_jin10_gate,
            use_chronos3_gate=use_chronos3_gate,
            use_lgbm_gate=use_lgbm_gate,
        )
        signals_json.append(sig)
        fts = sig["final_trade_signal"]
        flat_rows.append(
            {
                PRIMARY_KEY: rec[PRIMARY_KEY],
                "action": fts["action"],
                "reason": fts["reason"],
                "hard_stop_price": fts["hard_stop_price"],
                "trailing_activation_price": fts["trailing_activation_price"],
                "trailing_callback_rate": fts["trailing_callback_rate"],
            }
        )

    sig_df = pd.DataFrame(flat_rows)
    sig_df[PRIMARY_KEY] = pd.to_datetime(sig_df[PRIMARY_KEY], utc=True)
    return sig_df, signals_json
