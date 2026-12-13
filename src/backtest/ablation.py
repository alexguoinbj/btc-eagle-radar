"""四组必跑消融实验调度器与 Markdown 对比报告生成器。

四组实验定义：
- Exp 1: 仅微结构宽表 + LightGBM（不含 Chronos-3、不含金十）
- Exp 2: 仅 Chronos-3 极值赔率规则（不含 LightGBM）
- Exp 3: Chronos-3 特征 + 微结构宽表 + LightGBM（核心方案）
- Exp 4: Exp 3 + 金十高星日程 future_df + 标红熔断器（无金十数据时自动跳过）
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.backtest.engine import BacktestResult, ConservativeBacktestEngine
from src.backtest.signal_composer import compose_signals_df
from src.chronos_runner.diagnostics import evaluate_chronos_calibration
from src.config import resolve_data_path
from src.etl.schema import PRIMARY_KEY, SECTION_D_COLUMNS
from src.labeling.triple_barrier import generate_triple_barrier_labels
from src.modeling.lgbm_walkforward import PurgedWalkForwardTrainer

logger = logging.getLogger(__name__)


def _has_chronos3_features(df: pd.DataFrame) -> bool:
    required = {"c3_band_width_16", "c3_upside_q50", "c3_downside_q10", "c3_long_rr", "c3_short_rr", "c3_agg_max_q90", "c3_agg_min_q50"}
    if not required.issubset(df.columns):
        return False
    return bool(df["c3_band_width_16"].notna().any())


def _has_jin10_data(df: pd.DataFrame) -> bool:
    if "mins_to_jin10_5star" not in df.columns or "jin10_cooldown_flag" not in df.columns:
        return False
    has_cal = bool((df["mins_to_jin10_5star"] < 240.0).any())
    has_post = bool((df["jin10_cooldown_flag"] > 0).any() or (df.get("jin10_flash_cnt_15m", 0) > 0).any())
    return has_cal or has_post


def _format_pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def _render_ablation_markdown(
    results: dict[str, dict[str, Any]],
    c3_diag: dict[str, Any] | None,
    target_pf: float,
) -> str:
    lines: list[str] = [
        "# BTC 永续合约短线 Chronos-3 + LightGBM 四组消融实验验收报告",
        "",
        "## 1. 核心绩效总览（扣费 + 滑点 + 8h 资金费后）",
        "",
        f"> 验收目标：核心方案扣费后 **Profit Factor > {target_pf:.2f}**。",
        "",
        "| 实验组 | 说明 | 状态 | 总交易笔数 | 胜率 | Profit Factor | 年化 Sharpe | 最大回撤 | 总净收益 | 单笔平均净收益 | 单笔平均摩擦成本 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for exp_id, info in results.items():
        desc = info["description"]
        if info.get("skipped"):
            lines.append(
                f"| **{exp_id}** | {desc} | 跳过（{info['skip_reason']}） | - | - | - | - | - | - | - | - |"
            )
            continue
        m = info["metrics"]
        pf_flag = " ✅" if m["profit_factor"] >= target_pf else ""
        lines.append(
            f"| **{exp_id}** | {desc} | 已完成 | {m['total_trades']} | {_format_pct(m['win_rate'])} | "
            f"{m['profit_factor']:.3f}{pf_flag} | {m['annualized_sharpe']:.3f} | "
            f"{_format_pct(m['max_drawdown'])} | {_format_pct(m['total_return'])} | "
            f"{_format_pct(m['avg_net_pnl_pct'])} | {_format_pct(m['avg_friction_cost_pct'])} |"
        )

    lines.extend(["", "## 2. Chronos-3 极值与分位带覆盖率诊断", ""])
    if c3_diag and c3_diag.get("n_samples", 0) > 0:
        cov90 = f"{c3_diag['coverage_90_pct']:.2%}" if c3_diag.get("coverage_90_pct") is not None else "N/A"
        lines.extend(
            [
                f"- 样本数：`{c3_diag['n_samples']}`",
                f"- Step-16 WQL：`{c3_diag['wql_step16']}`",
                f"- 80% 分位带实际覆盖率：`{c3_diag['coverage_80_pct']:.2%}`",
                f"- 90% 分位带实际覆盖率：`{cov90}`",
                f"- `c3_agg_min_q10` 实盘不被击穿率：`{c3_diag['agg_min_q10_survival_rate']:.2%}`",
                f"- `c3_agg_max_q90` 实盘不被突破率：`{c3_diag['agg_max_q90_survival_rate']:.2%}`",
            ]
        )
    else:
        lines.append("- 当前宽表未包含有效的 Chronos-3 D 区推理结果，已跳过极值覆盖率诊断。")

    lines.extend(["", "## 3. 按月与按波动率分桶稳定性拆解", ""])
    for exp_id, info in results.items():
        if info.get("skipped"):
            continue
        m = info["metrics"]
        lines.append(f"### {exp_id}：{info['description']}")
        lines.append("")
        lines.append("**按月拆解：**")
        if m["monthly_breakdown"]:
            lines.append("| 月份 | 交易笔数 | 胜率 | Profit Factor | 累计净收益 |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for ym, st in m["monthly_breakdown"].items():
                lines.append(
                    f"| {ym} | {st['trades']} | {_format_pct(st['win_rate'])} | "
                    f"{st['profit_factor']:.3f} | {_format_pct(st['total_net_ret'])} |"
                )
        else:
            lines.append("- 无成交记录。")

        lines.append("")
        lines.append("**按波动率分桶（`rv_16`）拆解：**")
        if m["volatility_breakdown"]:
            lines.append("| 波动率分桶 | 交易笔数 | 胜率 | Profit Factor | 累计净收益 |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for bname, st in m["volatility_breakdown"].items():
                lines.append(
                    f"| {bname} | {st['trades']} | {_format_pct(st['win_rate'])} | "
                    f"{st['profit_factor']:.3f} | {_format_pct(st['total_net_ret'])} |"
                )
        else:
            lines.append("- 无足够波动率样本。")
        lines.append("")

    return "\n".join(lines) + "\n"


def run_ablation_suite(
    master_df: pd.DataFrame,
    cfg: dict[str, Any],
    jin10_available: bool | None = None,
) -> tuple[dict[str, dict[str, Any]], Path]:
    """一键运行 Exp 1 ~ Exp 4 四组消融对照，输出资金曲线 CSV 与 ablation_report.md。"""
    df = master_df.copy()
    df[PRIMARY_KEY] = pd.to_datetime(df[PRIMARY_KEY], utc=True)
    df = df.sort_values(PRIMARY_KEY).reset_index(drop=True)

    has_c3 = _has_chronos3_features(df)
    has_jin10 = _has_jin10_data(df) if jin10_available is None else bool(jin10_available)

    labels_df = generate_triple_barrier_labels(df, cfg)
    trainer = PurgedWalkForwardTrainer(cfg)
    engine = ConservativeBacktestEngine(cfg)

    reports_dir = resolve_data_path(cfg, "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}

    def _exec_and_save(
        exp_id: str,
        desc: str,
        eval_df: pd.DataFrame,
        use_jin10_gate: bool,
        use_chronos3_gate: bool,
        use_lgbm_gate: bool,
    ) -> BacktestResult:
        sig_df, _ = compose_signals_df(
            eval_df,
            cfg=cfg,
            use_jin10_gate=use_jin10_gate,
            use_chronos3_gate=use_chronos3_gate,
            use_lgbm_gate=use_lgbm_gate,
        )
        bt = engine.run(eval_df, sig_df)
        eq_path = reports_dir / f"equity_{exp_id.lower()}.csv"
        bt.equity_df.to_csv(eq_path, index=False)
        results[exp_id] = {
            "description": desc,
            "skipped": False,
            "metrics": bt.metrics,
            "equity_csv": str(eq_path),
        }
        return bt

    # ---------- Exp 1：仅微结构宽表 + LightGBM（不含 Chronos-3、不含金十） ----------
    oof_exp1, _ = trainer.fit_predict_oof(
        master_df=df,
        labels_df=labels_df,
        include_chronos3=False,
        include_jin10=False,
        save_outputs=True,
        oof_filename="oof_exp1.parquet",
    )
    eval_exp1 = df.merge(
        oof_exp1[[PRIMARY_KEY, "prob_long", "prob_short", "threshold_long", "threshold_short"]],
        on=PRIMARY_KEY,
        how="inner",
    )
    _exec_and_save(
        "Exp1",
        "仅微结构宽表 + LightGBM（无 Chronos-3、无金十）",
        eval_exp1,
        use_jin10_gate=False,
        use_chronos3_gate=False,
        use_lgbm_gate=True,
    )
    # 固定统一样本外评测时间戳区间，确保 Exp 2 与 Exp 1/3/4 公平对照
    oof_timestamps = set(oof_exp1[PRIMARY_KEY])

    # ---------- Exp 2：仅 Chronos-3 极值赔率规则（不含 LightGBM） ----------
    if has_c3:
        eval_exp2 = df[df[PRIMARY_KEY].isin(oof_timestamps)].reset_index(drop=True)
        _exec_and_save(
            "Exp2",
            "仅 Chronos-3 极值赔率规则（无 LightGBM）",
            eval_exp2,
            use_jin10_gate=False,
            use_chronos3_gate=True,
            use_lgbm_gate=False,
        )
    else:
        results["Exp2"] = {
            "description": "仅 Chronos-3 极值赔率规则（无 LightGBM）",
            "skipped": True,
            "skip_reason": "宽表缺少 Chronos-3 D 区特征",
        }

    # ---------- Exp 3：Chronos-3 特征 + 微结构宽表 + LightGBM（核心方案） ----------
    if has_c3:
        oof_exp3, _ = trainer.fit_predict_oof(
            master_df=df,
            labels_df=labels_df,
            include_chronos3=True,
            include_jin10=False,
            save_outputs=True,
            oof_filename="oof_exp3.parquet",
        )
        eval_exp3 = df.merge(
            oof_exp3[[PRIMARY_KEY, "prob_long", "prob_short", "threshold_long", "threshold_short"]],
            on=PRIMARY_KEY,
            how="inner",
        )
        _exec_and_save(
            "Exp3",
            "Chronos-3 特征 + 微结构宽表 + LightGBM（核心方案）",
            eval_exp3,
            use_jin10_gate=False,
            use_chronos3_gate=True,
            use_lgbm_gate=True,
        )
    else:
        results["Exp3"] = {
            "description": "Chronos-3 特征 + 微结构宽表 + LightGBM（核心方案）",
            "skipped": True,
            "skip_reason": "宽表缺少 Chronos-3 D 区特征",
        }

    # ---------- Exp 4：Exp 3 + 金十高星日程 future_df + 标红熔断器 ----------
    if has_c3 and has_jin10:
        oof_exp4, _ = trainer.fit_predict_oof(
            master_df=df,
            labels_df=labels_df,
            include_chronos3=True,
            include_jin10=True,
            save_outputs=True,
            oof_filename="oof_exp4.parquet",
        )
        eval_exp4 = df.merge(
            oof_exp4[[PRIMARY_KEY, "prob_long", "prob_short", "threshold_long", "threshold_short"]],
            on=PRIMARY_KEY,
            how="inner",
        )
        _exec_and_save(
            "Exp4",
            "Exp 3 + 金十高星日程 + 标红熔断器",
            eval_exp4,
            use_jin10_gate=True,
            use_chronos3_gate=True,
            use_lgbm_gate=True,
        )
    else:
        reason = "无金十离线数据，已按规范自动跳过" if not has_jin10 else "宽表缺少 Chronos-3 D 区特征"
        results["Exp4"] = {
            "description": "Exp 3 + 金十高星日程 + 标红熔断器",
            "skipped": True,
            "skip_reason": reason,
        }

    # Chronos-3 极值覆盖率诊断
    c3_diag: dict[str, Any] | None = None
    if has_c3:
        c3_cols = [PRIMARY_KEY] + [c for c in SECTION_D_COLUMNS + ["c3_step16_q05", "c3_step16_q95"] if c in df.columns]
        c3_sub = df[c3_cols].dropna(subset=["c3_step16_q10", "c3_agg_min_q10"])
        if not c3_sub.empty:
            c3_diag = evaluate_chronos_calibration(
                master_df=df,
                c3_df=c3_sub,
                horizon=int(cfg["time"]["prediction_length"]),
            )

    target_pf = float(cfg["backtest"].get("target_profit_factor", 1.3))
    report_md = _render_ablation_markdown(results, c3_diag, target_pf=target_pf)
    report_path = reports_dir / "ablation_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    logger.info("[OK] 四组消融对比报告已生成: %s", report_path)
    return results, report_path
