"""项目统一 CLI 入口（供本地与 Google Colab 薄封装 Notebook 调用）。

当前阶段（Phase 1）提供 `ingest` 与 `import-jin10` 子命令。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

# 确保直接执行 python scripts/run_pipeline.py 时可导入 src
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.ablation import run_ablation_suite
from src.chronos_runner.diagnostics import evaluate_chronos_calibration
from src.chronos_runner.runner import Chronos3Runner, merge_d_section_to_master
from src.config import load_config, resolve_data_path
from src.etl.build_feature_store import run_etl_pipeline
from src.etl.schema import PRIMARY_KEY
from src.ingest.binance_ingest import BinanceVisionIngestor, iter_year_months
from src.ingest.jin10_ingest import import_jin10_file
from src.labeling.triple_barrier import generate_triple_barrier_labels
from src.modeling.lgbm_walkforward import PurgedWalkForwardTrainer

logger = logging.getLogger(__name__)


def cmd_ingest(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, base_dir_override=args.base_dir)
    ingestor = BinanceVisionIngestor(cfg)
    report = ingestor.ingest_range(
        start_month=args.start_month,
        end_month=args.end_month,
        datasets=args.datasets,
        force=args.force,
    )
    print(
        f"[Phase 1 Ingest 完成] 新下载: {len(report.downloaded)} | "
        f"断点跳过: {len(report.skipped)} | 缺失日度URL: {len(report.missing_urls)}"
    )
    for p in report.downloaded:
        print(f"  + {p}")


def cmd_import_jin10(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, base_dir_override=args.base_dir)
    jin10_dir = resolve_data_path(cfg, "raw_jin10")
    out_name = Path(args.input).stem + ".parquet"
    out_path = jin10_dir / out_name
    df = import_jin10_file(args.input, output_path=out_path)
    print(f"[Jin10 导入完成] 校验通过 {len(df)} 条记录 -> {out_path}")


def cmd_etl(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, base_dir_override=args.base_dir)
    written_paths, audit = run_etl_pipeline(
        cfg=cfg,
        start_month=args.start_month,
        end_month=args.end_month,
    )
    print(
        f"[Phase 2 ETL 完成] 总行数: {audit['rows']} | "
        f"区间: {audit['start_utc']} -> {audit['end_utc']} | "
        f"重复时间戳: {audit['duplicate_timestamps']} | "
        f"断档数: {audit['time_gaps']} | inf 数: {audit['total_inf_values']} | "
        f"金十可用: {audit['jin10_available']}"
    )
    for p in written_paths:
        print(f"  + {p}")
    non_zero_missing = {k: v for k, v in audit["missing_rate"].items() if v > 0}
    print("非零缺失率列:")
    for col, rate in sorted(non_zero_missing.items(), key=lambda x: -x[1]):
        print(f"  - {col}: {rate:.4%}")


def cmd_chronos(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, base_dir_override=args.base_dir)
    if args.model_name:
        cfg["chronos3"]["model_name"] = args.model_name
    if args.batch_size:
        cfg["chronos3"]["batch_size"] = args.batch_size

    interval = cfg["time"]["interval"]
    fs_dir = resolve_data_path(cfg, "feature_store")
    months = iter_year_months(args.start_month, args.end_month)
    frames = []
    for ym in months:
        p = fs_dir / f"master_{interval}_{ym}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"宽表文件不存在，请先运行 etl: {p}")
        frames.append(pd.read_parquet(p))
    master_df = pd.concat(frames, ignore_index=True).sort_values(PRIMARY_KEY).reset_index(drop=True)

    runner = Chronos3Runner(cfg)
    c3_df, stats = runner.run_inference(master_df, stride=args.stride)
    merged = merge_d_section_to_master(master_df, c3_df)

    # 回写按月更新宽表
    ym_series = pd.to_datetime(merged[PRIMARY_KEY], utc=True).dt.strftime("%Y-%m")
    for ym in months:
        sub = merged[ym_series == ym].reset_index(drop=True)
        if sub.empty:
            continue
        out_path = fs_dir / f"master_{interval}_{ym}.parquet"
        tmp_path = out_path.with_suffix(".parquet.tmp")
        sub.to_parquet(tmp_path, index=False)
        tmp_path.replace(out_path)

    diag = evaluate_chronos_calibration(
        master_df=master_df,
        c3_df=c3_df,
        horizon=int(cfg["time"]["prediction_length"]),
        stats=stats,
    )
    reports_dir = resolve_data_path(cfg, "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    diag_path = reports_dir / f"chronos3_diag_{interval}_{args.start_month}_to_{args.end_month}.json"
    diag_path.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Phase 3 Chronos-3 推理与校准诊断完成]")
    print(json.dumps(diag, ensure_ascii=False, indent=2))


def cmd_train(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, base_dir_override=args.base_dir)
    if args.train_days:
        cfg["modeling"]["train_days"] = args.train_days
    if args.test_days:
        cfg["modeling"]["test_days"] = args.test_days

    interval = cfg["time"]["interval"]
    fs_dir = resolve_data_path(cfg, "feature_store")
    months = iter_year_months(args.start_month, args.end_month)
    frames = []
    for ym in months:
        p = fs_dir / f"master_{interval}_{ym}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"宽表文件不存在，请先运行 etl: {p}")
        frames.append(pd.read_parquet(p))
    master_df = pd.concat(frames, ignore_index=True).sort_values(PRIMARY_KEY).reset_index(drop=True)

    labels_df = generate_triple_barrier_labels(master_df, cfg)
    trainer = PurgedWalkForwardTrainer(cfg)
    oof_df, summary = trainer.fit_predict_oof(
        master_df=master_df,
        labels_df=labels_df,
        include_chronos3=not args.no_chronos3,
        include_jin10=not args.no_jin10,
        save_outputs=True,
    )
    print(
        f"[Phase 4 Purged Walk-Forward 训练完成] 折数: {summary['num_folds']} | "
        f"OOF 样本数: {summary['oof_rows']} | 特征数: {summary['num_features']} | "
        f"y_long 正例率: {oof_df['y_long'].mean():.2%} | y_short 正例率: {oof_df['y_short'].mean():.2%}"
    )


def cmd_ablation(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, base_dir_override=args.base_dir)
    if args.train_days:
        cfg["modeling"]["train_days"] = args.train_days
    if args.test_days:
        cfg["modeling"]["test_days"] = args.test_days

    interval = cfg["time"]["interval"]
    fs_dir = resolve_data_path(cfg, "feature_store")
    months = iter_year_months(args.start_month, args.end_month)
    frames = []
    for ym in months:
        p = fs_dir / f"master_{interval}_{ym}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"宽表文件不存在，请先运行 etl: {p}")
        frames.append(pd.read_parquet(p))
    master_df = pd.concat(frames, ignore_index=True).sort_values(PRIMARY_KEY).reset_index(drop=True)

    results, report_path = run_ablation_suite(master_df=master_df, cfg=cfg)
    print(f"[Phase 5 四组消融验收完成] 对比报告 -> {report_path}")
    for exp_id, info in results.items():
        if info.get("skipped"):
            print(f"  - {exp_id}: 跳过 ({info['skip_reason']})")
        else:
            m = info["metrics"]
            print(
                f"  - {exp_id}: 笔数={m['total_trades']} | 胜率={m['win_rate']:.2%} | "
                f"PF={m['profit_factor']:.3f} | Sharpe={m['annualized_sharpe']:.3f} | "
                f"MaxDD={m['max_drawdown']:.2%}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BTC Chronos-3 + LightGBM Pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="从 data.binance.vision 下载历史归档并落盘 Parquet")
    p_ingest.add_argument("--config", default="configs/default_15m.yaml")
    p_ingest.add_argument("--base-dir", default=None, help="覆盖配置中的 base_dir")
    p_ingest.add_argument("--start-month", required=True, help="起始月份 YYYY-MM")
    p_ingest.add_argument("--end-month", required=True, help="结束月份 YYYY-MM")
    p_ingest.add_argument(
        "--datasets",
        nargs="+",
        default=["perp_klines", "spot_klines", "funding_rate", "metrics"],
        choices=["perp_klines", "spot_klines", "funding_rate", "metrics"],
    )
    p_ingest.add_argument("--force", action="store_true", help="强制重新下载并覆盖")
    p_ingest.set_defaults(func=cmd_ingest)

    p_jin10 = sub.add_parser("import-jin10", help="离线校验并导入金十 JSONL/Parquet 文件")
    p_jin10.add_argument("--config", default="configs/default_15m.yaml")
    p_jin10.add_argument("--base-dir", default=None)
    p_jin10.add_argument("--input", required=True, help="本地金十 JSONL 或 Parquet 文件路径")
    p_jin10.set_defaults(func=cmd_import_jin10)

    p_etl = sub.add_parser("etl", help="构建防泄露 Master Wide Table 并按月输出 Parquet")
    p_etl.add_argument("--config", default="configs/default_15m.yaml")
    p_etl.add_argument("--base-dir", default=None)
    p_etl.add_argument("--start-month", required=True, help="起始月份 YYYY-MM")
    p_etl.add_argument("--end-month", required=True, help="结束月份 YYYY-MM")
    p_etl.set_defaults(func=cmd_etl)

    p_c3 = sub.add_parser("chronos", help="运行 Chronos-3 窄表三头推理并回写宽表 D 区")
    p_c3.add_argument("--config", default="configs/default_15m.yaml")
    p_c3.add_argument("--base-dir", default=None)
    p_c3.add_argument("--start-month", required=True, help="起始月份 YYYY-MM")
    p_c3.add_argument("--end-month", required=True, help="结束月份 YYYY-MM")
    p_c3.add_argument("--model-name", default=None, help="覆盖模型名，如 amazon/chronos-3-small")
    p_c3.add_argument("--batch-size", type=int, default=None, help="覆盖 batch_size")
    p_c3.add_argument("--stride", type=int, default=1, help="推理切点步长，默认 1")
    p_c3.set_defaults(func=cmd_chronos)

    p_train = sub.add_parser("train", help="生成三重障碍标签并运行 Purged Walk-Forward LightGBM")
    p_train.add_argument("--config", default="configs/default_15m.yaml")
    p_train.add_argument("--base-dir", default=None)
    p_train.add_argument("--start-month", required=True, help="起始月份 YYYY-MM")
    p_train.add_argument("--end-month", required=True, help="结束月份 YYYY-MM")
    p_train.add_argument("--train-days", type=float, default=None, help="覆盖滚动训练天数")
    p_train.add_argument("--test-days", type=float, default=None, help="覆盖样本外测试天数")
    p_train.add_argument("--no-chronos3", action="store_true", help="剔除 Chronos-3 D 区特征")
    p_train.add_argument("--no-jin10", action="store_true", help="剔除金十特征")
    p_train.set_defaults(func=cmd_train)

    p_ablation = sub.add_parser("ablation", help="一键运行 Exp 1~4 消融实验并输出 ablation_report.md")
    p_ablation.add_argument("--config", default="configs/default_15m.yaml")
    p_ablation.add_argument("--base-dir", default=None)
    p_ablation.add_argument("--start-month", required=True, help="起始月份 YYYY-MM")
    p_ablation.add_argument("--end-month", required=True, help="结束月份 YYYY-MM")
    p_ablation.add_argument("--train-days", type=float, default=None, help="覆盖滚动训练天数")
    p_ablation.add_argument("--test-days", type=float, default=None, help="覆盖样本外测试天数")
    p_ablation.set_defaults(func=cmd_ablation)

    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
