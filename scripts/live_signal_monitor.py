"""BTC 15m 实时波动率概率与方向信号雷达（支持按天模型缓存、钉钉推送与 GitHub Actions 定时运行）。"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.parse
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_vol_prob import build_live_master_df
from src.etl.schema import PRIMARY_KEY
from src.volatility.vol_labels import build_volatility_labels, threshold_tag
from src.volatility.vol_prob_model import (
    VolatilityProbForecaster,
    _apply_structural_and_monotonic_constraints,
    _fit_calibrated_binary_model,
    _predict_calibrated,
    add_volatility_regime_features,
    select_volatility_features,
)


class CachedLiveVolRadar:
    """支持本地/GitHub Actions 按天缓存的 1h/4h 波动概率雷达。"""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.forecaster = VolatilityProbForecaster(cfg)
        self.thresholds: list[float] = self.forecaster.thresholds
        self.metrics: list[str] = self.forecaster.metrics
        self.horizons: dict[str, int] = {k: int(v) for k, v in cfg["volatility"]["horizons"].items()}
        self.models: dict[str, dict[tuple[str, float], tuple[Any, Any, float]]] = {}
        self.feature_cols: list[str] = []
        self.last_train_day: str | None = None

    def fit(self, master_df: pd.DataFrame) -> None:
        enriched = add_volatility_regime_features(master_df).sort_values(PRIMARY_KEY).reset_index(drop=True)
        self.feature_cols = select_volatility_features(enriched)

        for h_name, h_bars in self.horizons.items():
            labels_df = build_volatility_labels(enriched, horizon_bars=h_bars, thresholds=self.thresholds)
            train_full = enriched.merge(labels_df, on=PRIMARY_KEY, how="inner").dropna(subset=["fut_range_pct"]).reset_index(drop=True)
            if len(train_full) > self.forecaster.train_bars:
                train_full = train_full.iloc[-self.forecaster.train_bars :].reset_index(drop=True)

            eff_gap = max(self.forecaster.purge_gap_bars, h_bars)
            val_size = max(20, int(len(train_full) * self.forecaster.val_ratio))
            val_start = len(train_full) - val_size
            tr_end = val_start - eff_gap

            x_tr = train_full[self.feature_cols].iloc[:tr_end].astype("float64")
            x_va = train_full[self.feature_cols].iloc[val_start:].astype("float64")

            h_models: dict[tuple[str, float], tuple[Any, Any, float]] = {}
            for m_name in self.metrics:
                for tau in self.thresholds:
                    tag = threshold_tag(tau)
                    y_all = train_full[f"y_{m_name}_ge_{tag}"].to_numpy(dtype="float64")
                    h_models[(m_name, tau)] = _fit_calibrated_binary_model(
                        x_tr=x_tr,
                        y_tr=y_all[:tr_end],
                        x_val=x_va,
                        y_val=y_all[val_start:],
                        lgbm_params=self.forecaster.lgbm_params,
                        early_stopping_rounds=self.forecaster.early_stopping_rounds,
                        min_pos=self.forecaster.min_positive_samples,
                        calibration_method=self.forecaster.calibration_method,
                    )
            self.models[h_name] = h_models

        self.last_train_day = pd.Timestamp(enriched[PRIMARY_KEY].iloc[-1]).strftime("%Y-%m-%d")

    def save_cache(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "models": self.models,
                "feature_cols": self.feature_cols,
                "last_train_day": self.last_train_day,
            },
            path,
            compress=3,
        )

    def load_cache(self, path: Path) -> bool:
        if not path.exists():
            return False
        payload = joblib.load(path)
        self.models = payload["models"]
        self.feature_cols = payload["feature_cols"]
        self.last_train_day = payload["last_train_day"]
        return True

    def predict_latest_snapshot(self, master_df: pd.DataFrame) -> dict[str, Any]:
        enriched = add_volatility_regime_features(master_df).sort_values(PRIMARY_KEY).reset_index(drop=True)
        x_latest = enriched[self.feature_cols].iloc[[-1]].astype("float64")
        latest_ts = pd.Timestamp(enriched[PRIMARY_KEY].iloc[-1]).tz_convert("UTC")
        latest_close = float(enriched["close"].iloc[-1])

        horizons_out: dict[str, list[dict[str, Any]]] = {}
        for h_name in self.horizons:
            raw_row: dict[str, float] = {}
            base_map: dict[tuple[str, float], float] = {}
            for (m_name, tau), (model, cal, base_rate) in self.models[h_name].items():
                tag = threshold_tag(tau)
                raw_row[f"prob_{m_name}_ge_{tag}"] = float(_predict_calibrated(model, cal, base_rate, x_latest)[0])
                base_map[(m_name, tau)] = base_rate

            prob_df = _apply_structural_and_monotonic_constraints(
                pd.DataFrame([raw_row]),
                metrics=self.metrics,
                thresholds=self.thresholds,
                enforce_monotonicity=self.forecaster.enforce_monotonicity,
            )
            row_dict = prob_df.iloc[0].to_dict()
            curve = []
            for tau in self.thresholds:
                tag = threshold_tag(tau)
                curve.append(
                    {
                        "threshold_pct": round(tau * 100.0, 2),
                        "down_price": round(latest_close * (1.0 - tau), 2),
                        "up_price": round(latest_close * (1.0 + tau), 2),
                        "prob_up": round(float(row_dict[f"prob_up_ge_{tag}"]), 4),
                        "prob_down": round(float(row_dict[f"prob_down_ge_{tag}"]), 4),
                        "prob_excursion": round(float(row_dict[f"prob_excursion_ge_{tag}"]), 4),
                        "prob_range": round(float(row_dict[f"prob_range_ge_{tag}"]), 4),
                        "base_range": round(float(base_map[("range", tau)]), 4),
                    }
                )
            horizons_out[h_name] = curve

        signal = evaluate_actionable_signal(latest_close, horizons_out)
        return {
            "timestamp_utc": latest_ts.strftime("%Y-%m-%d %H:%M"),
            "timestamp_bjt": latest_ts.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M"),
            "close": round(latest_close, 2),
            "horizons": horizons_out,
            "signal": signal,
        }


def _find_row(curve: list[dict[str, Any]], pct: float) -> dict[str, Any]:
    for r in curve:
        if abs(r["threshold_pct"] - pct) < 1e-6:
            return r
    return curve[0]


def evaluate_actionable_signal(close: float, horizons_out: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """根据 1h / 4h 上升、下降与总振幅概率，判断当前是否为“合适的点”并给出操作建议。"""
    c1 = horizons_out["1h"]
    c4 = horizons_out["4h"]

    r1_05 = _find_row(c1, 0.5)
    r1_10 = _find_row(c1, 1.0)
    r4_10 = _find_row(c4, 1.0)
    r4_20 = _find_row(c4, 2.0)

    p1_up = r1_05["prob_up"]
    p1_dn = r1_05["prob_down"]
    p1_rng1 = r1_10["prob_range"]
    p4_up = r4_10["prob_up"]
    p4_dn = r4_10["prob_down"]
    p4_rng2 = r4_20["prob_range"]

    diff_1h = p1_up - p1_dn
    diff_4h = p4_up - p4_dn

    if p1_up >= 0.40 and diff_1h >= 0.12 and diff_4h >= 0.05:
        action = "BIAS_LONG"
        label = "偏向做多（合适点）"
        reason = (
            f"1h 上涨≥0.5%概率({p1_up*100:.1f}%)显著高于下跌({p1_dn*100:.1f}%)，"
            f"且 4h 上涨≥1%({p4_up*100:.1f}%)同样占优，1h 总振幅≥1%概率 {p1_rng1*100:.1f}%。"
        )
        targets = {"tp_1": round(close * 1.005, 1), "tp_2": round(close * 1.010, 1), "sl_ref": round(close * 0.990, 1)}
    elif p1_dn >= 0.40 and (-diff_1h) >= 0.12 and (-diff_4h) >= 0.05:
        action = "BIAS_SHORT"
        label = "偏向做空（合适点）"
        reason = (
            f"1h 下跌≥0.5%概率({p1_dn*100:.1f}%)显著高于上涨({p1_up*100:.1f}%)，"
            f"且 4h 下跌≥1%({p4_dn*100:.1f}%)同样占优，1h 总振幅≥1%概率 {p1_rng1*100:.1f}%。"
        )
        targets = {"tp_1": round(close * 0.995, 1), "tp_2": round(close * 0.990, 1), "sl_ref": round(close * 1.010, 1)}
    elif p1_rng1 >= 0.50 or p4_rng2 >= 0.60:
        action = "VOL_BREAKOUT"
        label = "高波动变盘点（双向突破 / 不猜方向）"
        reason = (
            f"1h 总振幅≥1%概率高达 {p1_rng1*100:.1f}%（4h≥2%概率 {p4_rng2*100:.1f}%），"
            f"但多空概率接近（1h Up {p1_up*100:.1f}% vs Down {p1_dn*100:.1f}%），适合上下挂条件突破单或轻仓观望。"
        )
        targets = {"buy_stop": round(close * 1.004, 1), "sell_stop": round(close * 0.996, 1)}
    elif p1_rng1 < 0.20 and p4_rng2 < 0.20:
        action = "CALM_WAIT"
        label = "低波动平静期（建议观望 / 勿追合约）"
        reason = (
            f"1h 总振幅≥1%概率仅 {p1_rng1*100:.1f}%，4h≥2%概率仅 {p4_rng2*100:.1f}%，"
            f"波动空间不足覆盖高频手续费，建议空仓等待波动放大。"
        )
        targets = {}
    else:
        action = "NEUTRAL_WAIT"
        label = "中性震荡（暂非高赔率点，观望为主）"
        reason = (
            f"1h 上涨≥0.5%({p1_up*100:.1f}%) vs 下跌≥0.5%({p1_dn*100:.1f}%) 优势不明显，"
            f"1h 总振幅≥1%概率 {p1_rng1*100:.1f}%，等待更明确的不对称机会。"
        )
        targets = {}

    return {
        "action": action,
        "label": label,
        "is_alert": action in {"BIAS_LONG", "BIAS_SHORT", "VOL_BREAKOUT"},
        "reason": reason,
        "reference_levels": targets,
    }


def format_dingtalk_markdown(snap: dict[str, Any], keyword: str = "") -> tuple[str, str]:
    """将快照渲染为钉钉手机端大白话 Markdown 推送卡片。"""
    sig = snap["signal"]
    prefix = f"[{keyword}] " if keyword else ""
    action = sig["action"]
    refs = sig["reference_levels"]

    short_titles = {
        "BIAS_LONG": "偏向做多",
        "BIAS_SHORT": "偏向做空",
        "VOL_BREAKOUT": "要变盘了，先别猜方向",
        "CALM_WAIT": "死鱼横盘，先观望",
        "NEUTRAL_WAIT": "方向不明，先观望",
    }
    title = f"{prefix}BTC {snap['close']:.0f} | {short_titles.get(action, sig['label'])}"

    lines = [
        f"### {prefix}BTC 实时提醒（{snap['timestamp_bjt']}）",
        f"- **当前价格**：**{snap['close']:.2f} USDT**",
        f"- **一句话建议**：**{short_titles.get(action, sig['label'])}**",
    ]
    if action == "VOL_BREAKOUT" and refs:
        lines.append(f"- **怎么操作**：现在别市价乱开，**涨破 `{refs['buy_stop']}` 再追多，跌破 `{refs['sell_stop']}` 再追空**（没突破就空仓）")
    elif action == "BIAS_LONG" and refs:
        lines.append(f"- **参考点位**：目标止盈 `{refs['tp_1']}` / `{refs['tp_2']}`，跌破 `{refs['sl_ref']}` 认错止损")
    elif action == "BIAS_SHORT" and refs:
        lines.append(f"- **参考点位**：目标止盈 `{refs['tp_1']}` / `{refs['tp_2']}`，涨破 `{refs['sl_ref']}` 认错止损")

    for h_name in ["1h", "4h"]:
        lines.append("")
        lines.append(f"**未来 {h_name} 涨跌与波动概率：**")
        for r in snap["horizons"][h_name]:
            if r["threshold_pct"] >= 5.0 and h_name == "1h":
                continue
            lines.append(
                f"- 波动 `≥{r['threshold_pct']:g}%` ({r['down_price']:.0f}~{r['up_price']:.0f})："
                f"向上摸到 **{r['prob_up']*100:.0f}%** | 向下摸到 **{r['prob_down']*100:.0f}%** | 总振幅 **{r['prob_range']*100:.0f}%**"
            )
    return title, "\n\n".join(lines)


def format_bark_message(snap: dict[str, Any]) -> tuple[str, str]:
    """将快照渲染为适合 iOS Bark 弹窗的直白大白话通知（置顶展示买多/买空赚钱概率）。"""
    sig = snap["signal"]
    action = sig["action"]
    refs = sig["reference_levels"]
    c1 = snap["horizons"]["1h"]
    c4 = snap["horizons"]["4h"]
    r1_05 = _find_row(c1, 0.5)
    r1_10 = _find_row(c1, 1.0)
    r4_10 = _find_row(c4, 1.0)
    r4_20 = _find_row(c4, 2.0)

    short_titles = {
        "BIAS_LONG": "偏向做多",
        "BIAS_SHORT": "偏向做空",
        "VOL_BREAKOUT": "要变盘了",
        "CALM_WAIT": "横盘观望",
        "NEUTRAL_WAIT": "方向不明",
    }
    title = (
        f"BTC {snap['close']:.0f} | "
        f"1h多{r1_05['prob_up']*100:.0f}% 空{r1_05['prob_down']*100:.0f}% ({short_titles.get(action, sig['label'])})"
    )

    lines = [
        f"【1h 赚≥0.5%概率】买多 {r1_05['prob_up']*100:.0f}% | 买空 {r1_05['prob_down']*100:.0f}%",
        f"【4h 赚≥1.0%概率】买多 {r4_10['prob_up']*100:.0f}% | 买空 {r4_10['prob_down']*100:.0f}%",
        f"【波动有多大】1h振幅≥1%: {r1_10['prob_range']*100:.0f}% | 4h≥2%: {r4_20['prob_range']*100:.0f}%",
    ]
    if action == "VOL_BREAKOUT" and refs:
        lines.append(f"参考：涨破 {refs['buy_stop']} 跟多 / 跌破 {refs['sell_stop']} 跟空")
    elif action == "BIAS_LONG" and refs:
        lines.append(f"参考：做多止盈 {refs['tp_1']}/{refs['tp_2']}，跌破 {refs['sl_ref']} 止损")
    elif action == "BIAS_SHORT" and refs:
        lines.append(f"参考：做空止盈 {refs['tp_1']}/{refs['tp_2']}，涨破 {refs['sl_ref']} 止损")
    else:
        lines.append("参考：波动小或胜率接近，先空仓观望")
    return title, "\n".join(lines)


def send_bark_notification(
    bark_url: str,
    title: str,
    body: str,
    group: str = "BTC波动雷达",
) -> dict[str, Any]:
    """通过 Bark POST JSON 接口推送 iOS 通知（支持多行正文与中文，无 URL 截断问题）。"""
    url = bark_url.strip().rstrip("/")
    payload = {
        "title": title,
        "body": body,
        "group": group,
        "level": "timeSensitive",
    }
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()
    return resp.json()


def send_dingtalk_markdown(
    webhook_url: str,
    title: str,
    markdown_text: str,
    secret: str | None = None,
) -> dict[str, Any]:
    """通过钉钉自定义机器人 Webhook 发送 Markdown 卡片（可选支持加签 secret）。"""
    url = webhook_url.strip()
    if secret:
        timestamp = str(round(time.time() * 1000))
        string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
        hmac_code = hmac.new(secret.encode("utf-8"), string_to_sign, digestmod=hashlib.sha256).digest()
        sign = urllib.parse.quote_plus(base64.b64encode(hmac_code))
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}timestamp={timestamp}&sign={sign}"

    payload = {
        "msgtype": "markdown",
        "markdown": {"title": title, "text": markdown_text},
    }
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()
    return resp.json()


def print_snapshot_card(snap: dict[str, Any]) -> None:
    sig = snap["signal"]
    bar = "=" * 78
    print(f"\n{bar}")
    print(f"  BTCUSDT 实时波动概率雷达 | 北京时间: {snap['timestamp_bjt']} | 现价: {snap['close']:.2f} USDT")
    print(f"  【当前信号】: {sig['label']} ({sig['action']})")
    print(f"  【判定依据】: {sig['reason']}")
    if sig["reference_levels"]:
        print(f"  【参考价位】: {sig['reference_levels']}")
    print(bar)

    for h_name in ["1h", "4h"]:
        print(f"\n  >>> 未来 {h_name} 波动宽度概率分布：")
        print(f"  {'幅度≥':<6} {'下探价 ~ 上冲价':<19} {'上升(Up)':<10} {'下降(Down)':<11} {'单边偏离':<10} {'总振幅(Range)':<12}")
        print("  " + "-" * 72)
        for r in snap["horizons"][h_name]:
            rng_txt = f"{r['down_price']:.0f} ~ {r['up_price']:.0f}"
            print(
                f"  {r['threshold_pct']:<5g}% {rng_txt:<19} "
                f"{r['prob_up']*100:>6.1f}%   {r['prob_down']*100:>7.1f}%    "
                f"{r['prob_excursion']*100:>6.1f}%   {r['prob_range']*100:>8.1f}%"
            )
    print(bar + "\n", flush=True)


def _seconds_until_next_15m_close(buffer_sec: int = 12) -> float:
    now = dt.datetime.now(dt.timezone.utc)
    next_min = ((now.minute // 15) + 1) * 15
    if next_min >= 60:
        target = now.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
    else:
        target = now.replace(minute=next_min, second=0, microsecond=0)
    wait = (target - now).total_seconds() + buffer_sec
    return max(5.0, wait)


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC 实时波动率概率与多空方向信号雷达")
    parser.add_argument("--config", default="configs/volatility_prob.yaml")
    parser.add_argument("--watch", action="store_true", help="开启本地每 15 分钟自动盯盘轮询模式")
    parser.add_argument("--cache-dir", default="data/cache/vol_radar", help="按天缓存校准模型的目录")
    parser.add_argument("--dingtalk-webhook", default=None, help="钉钉 Webhook URL（优先读取环境变量 DINGTALK_WEBHOOK）")
    parser.add_argument("--dingtalk-secret", default=None, help="钉钉加签密钥（可选，环境变量 DINGTALK_SECRET）")
    parser.add_argument("--dingtalk-keyword", default="", help="钉钉自定义安全关键词（可选，环境变量 DINGTALK_KEYWORD）")
    parser.add_argument("--bark-url", default=None, help="Bark 推送基础 URL，如 https://api.day.app/<key>（环境变量 BARK_URL）")
    parser.add_argument("--notify-all", action="store_true", help="即使为观望状态也推送（用于测试连通性）")
    parser.add_argument("--log-jsonl", default="data/reports/live_signal_log.jsonl", help="信号日志追加文件")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train_days = max(50, int(cfg["modeling"].get("train_days", 45)) + 5)

    webhook = args.dingtalk_webhook or os.environ.get("DINGTALK_WEBHOOK", "").strip()
    secret = args.dingtalk_secret or os.environ.get("DINGTALK_SECRET", "").strip() or None
    keyword = args.dingtalk_keyword or os.environ.get("DINGTALK_KEYWORD", "").strip()
    bark_url = args.bark_url or os.environ.get("BARK_URL", "").strip()

    today_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    cache_path = Path(args.cache_dir) / f"radar_{today_utc}.joblib"

    radar = CachedLiveVolRadar(cfg)
    if radar.load_cache(cache_path):
        print(f"[Cache HIT] 已秒级加载今日校准模型: {cache_path}，仅拉取最近 3 天增量行情...", flush=True)
        master = build_live_master_df(days=3)
    else:
        print("正在初始化实时波动雷达（拉取最近 50 天数据并校准 1h/4h 模型）...", flush=True)
        master = build_live_master_df(days=train_days)
        radar.fit(master)
        radar.save_cache(cache_path)
        print(f"[Cache SAVED] 今日模型已缓存至: {cache_path}", flush=True)

    log_path = Path(args.log_jsonl)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    while True:
        snap = radar.predict_latest_snapshot(master)
        print_snapshot_card(snap)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(snap, ensure_ascii=False) + "\n")

        should_push = snap["signal"]["is_alert"] or args.notify_all
        if should_push and webhook:
            try:
                title, md_text = format_dingtalk_markdown(snap, keyword=keyword)
                res = send_dingtalk_markdown(webhook, title, md_text, secret=secret)
                print(f"[DingTalk] 推送回执: {res}", flush=True)
                if res.get("errcode", 0) != 0:
                    print(f"[DingTalk WARNING] 推送被拒，请检查机器人安全设置（关键词/加签）: {res}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[DingTalk ERROR] 推送异常: {exc}", flush=True)

        if should_push and bark_url:
            try:
                b_title, b_body = format_bark_message(snap)
                b_res = send_bark_notification(bark_url, b_title, b_body)
                print(f"[Bark] 推送回执: {b_res}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[Bark ERROR] 推送异常: {exc}", flush=True)

        if not args.watch:
            break

        wait_s = _seconds_until_next_15m_close(buffer_sec=12)
        print(f"等待下一根 15m K 线闭合（约 {wait_s:.0f} 秒后自动刷新）...", flush=True)
        time.sleep(wait_s)

        inc = build_live_master_df(days=2)
        master = (
            pd.concat([master, inc], ignore_index=True)
            .drop_duplicates(subset=[PRIMARY_KEY], keep="last")
            .sort_values(PRIMARY_KEY)
            .tail(train_days * 96 + 128)
            .reset_index(drop=True)
        )
        today_str = pd.Timestamp(master[PRIMARY_KEY].iloc[-1]).strftime("%Y-%m-%d")
        if today_str != radar.last_train_day:
            print(f"检测到跨日 ({today_str})，重新拉取 50 天并刷新校准模型...", flush=True)
            master = build_live_master_df(days=train_days)
            radar.fit(master)
            radar.save_cache(Path(args.cache_dir) / f"radar_{today_str}.joblib")


if __name__ == "__main__":
    main()
