"""熬鹰风格双引擎 BTC 3倍杠杆实时雷达（S1 跨市场狙击 + S4 4H趋势 + 红字快讯熔断器）。

基于 12 个月严格防泄露回测筛选出的高胜率、正期望双引擎：
1. 引擎 S1（王牌狙击，回测 3x +48.56%，最大回撤 -10.02%，PF 2.45）：
   - 监控纳指期货（NQ=F）与科技龙头（NVDA + TSLA）4H 级别异动；
   - 当美股强劲单边（>= 1.0%）且 BTC 明显滞后时，触发滞后补涨 / 补跌狙击信号。
2. 引擎 S4（4H 趋势，配合 S1 组成双引擎 S5，回测 3x +41.32%，回撤压至 -19.66%）：
   - 监控 BTC 4H 唐奇安 40 周期突破轨道与 20 周期追踪止盈轨道；
   - 结合 DefiLlama 稳定币 7 日增速（stb_chg_7d）、VIX 24H 变化与美元指数（DXY）过滤假突破；
   - 自动给出 3 倍杠杆分批止盈（+1.5 ATR 减半保本）与硬止损点位。
3. 红字快讯 30 分钟熔断器（华尔街见闻 global + blockchain 双频道）：
   - 过去 30 分钟内出现重要红字宏观/加密快讯时，强制提示暂停新开仓，规避上下插针双杀。

用法：
    python scripts/live_eagle_radar.py
    python scripts/live_eagle_radar.py --watch 300   # 每 5 分钟自动刷新一次
"""

from __future__ import annotations

import argparse
import base64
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

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingest.us_market_ingest import (
    fetch_defillama_stablecoins,
    fetch_fear_greed_index,
    fetch_yahoo_1h,
)

_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
BJ_TZ = "Asia/Shanghai"
_MEM_CACHE: dict[str, tuple[float, Any]] = {}


def _cache_get(key: str, ttl_sec: float) -> Any | None:
    hit = _MEM_CACHE.get(key)
    if hit is not None and (time.monotonic() - hit[0]) < ttl_sec:
        return hit[1]
    return None


def _cache_set(key: str, val: Any) -> Any:
    _MEM_CACHE[key] = (time.monotonic(), val)
    return val


def fetch_okx_btc_4h(limit: int = 320) -> tuple[pd.DataFrame, float, pd.Timestamp]:
    """从 OKX 公开接口分页拉取最新 BTC-USDT-SWAP 4H K 线（用于精确计算日线 EMA50）与当前实时最新价。"""
    sess = requests.Session()
    closed_rows: list[list[str]] = []
    seen: set[int] = set()
    after: str | None = None
    live_price = np.nan
    live_ts = pd.Timestamp.now(tz="UTC")

    for page in range(5):
        if page == 0:
            url = "https://www.okx.com/api/v5/market/candles"
            params = {"instId": "BTC-USDT-SWAP", "bar": "4H", "limit": "100"}
        else:
            url = "https://www.okx.com/api/v5/market/history-candles"
            params = {"instId": "BTC-USDT-SWAP", "bar": "4H", "limit": "100", "after": after}
        resp = sess.get(url, params=params, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json().get("data") or []
        if not data:
            break
        for idx, row in enumerate(data):
            ts_ms = int(row[0])
            if page == 0 and idx == 0:
                live_price = float(row[4])
                live_ts = pd.Timestamp.now(tz="UTC")
            if str(row[8]) == "1" and ts_ms not in seen:
                seen.add(ts_ms)
                closed_rows.append(row)
        after = data[-1][0]
        if len(closed_rows) >= limit:
            break

    if not closed_rows:
        raise RuntimeError("OKX 4H K 线返回为空")

    df = pd.DataFrame(
        closed_rows,
        columns=["open_ts_ms", "open", "high", "low", "close", "volume", "vol_ccy", "quote_volume", "confirm"],
    )
    df["open_ts_ms"] = df["open_ts_ms"].astype("int64")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype("float64")
    df["close_time_utc"] = pd.to_datetime(df["open_ts_ms"], unit="ms", utc=True) + pd.Timedelta(hours=4)
    df = df.sort_values("close_time_utc").reset_index(drop=True)
    return df, live_price, live_ts


def fetch_gateio_btc_4h(limit: int = 320) -> tuple[pd.DataFrame, float, pd.Timestamp]:
    """Gate.io USDT 永续合约 4H K 线备用源（防止部分海外云机房 IP 访问 OKX 受限）。"""
    url = "https://api.gateio.ws/api/v4/futures/usdt/candlesticks"
    resp = requests.get(
        url,
        params={"contract": "BTC_USDT", "interval": "4h", "limit": str(min(limit + 2, 500))},
        headers=_HEADERS,
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json() or []
    if len(data) < 45:
        raise RuntimeError("Gate.io 4H K 线返回不足")
    now_ts = pd.Timestamp.now(tz="UTC")
    live_price = float(data[-1]["c"])
    closed_items = []
    for item in data:
        open_ts = pd.Timestamp(int(item["t"]), unit="s", tz="UTC")
        close_ts = open_ts + pd.Timedelta(hours=4)
        if close_ts <= now_ts:
            closed_items.append(
                {
                    "open": float(item["o"]),
                    "high": float(item["h"]),
                    "low": float(item["l"]),
                    "close": float(item["c"]),
                    "volume": float(item.get("v", 0.0)),
                    "close_time_utc": close_ts,
                }
            )
    df = pd.DataFrame(closed_items).sort_values("close_time_utc").tail(limit).reset_index(drop=True)
    return df, live_price, now_ts


def fetch_btc_4h_with_fallback(limit: int = 320) -> tuple[pd.DataFrame, float, pd.Timestamp]:
    """优先拉取 OKX 永续 4H K 线（历史分页缓存10分钟，每30秒仅拉最新页刷新现价与新收线），失败自动切 Gate.io。"""
    base_df = _cache_get("btc_4h_base", ttl_sec=600.0)
    if base_df is not None:
        try:
            df_head, live_price, live_ts = fetch_okx_btc_4h(limit=5)
            merged = (
                pd.concat([base_df, df_head], ignore_index=True)
                .sort_values("close_time_utc")
                .drop_duplicates("close_time_utc", keep="last")
                .tail(limit)
                .reset_index(drop=True)
            )
            return merged, live_price, live_ts
        except Exception:  # noqa: BLE001
            pass

    try:
        df_full, live_price, live_ts = fetch_okx_btc_4h(limit=limit)
        _cache_set("btc_4h_base", df_full)
        return df_full, live_price, live_ts
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] OKX 接口受限 ({exc})，自动切换 Gate.io 备用源...", flush=True)
        df_full, live_price, live_ts = fetch_gateio_btc_4h(limit=limit)
        _cache_set("btc_4h_base", df_full)
        return df_full, live_price, live_ts


def compute_btc_4h_metrics(df_4h: pd.DataFrame, live_price: float) -> dict[str, Any]:
    """计算 4H 唐奇安 40/20 轨道、ATR(14) 以及最新 4H/24H 涨跌幅。"""
    w = df_4h.copy()
    prev_close = w["close"].shift(1)
    tr = pd.concat(
        [
            w["high"] - w["low"],
            (w["high"] - prev_close).abs(),
            (w["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    w["atr14"] = tr.rolling(14, min_periods=10).mean()

    # 严格防泄露：用上一根闭合 K 线之前的 40 / 20 根极值作为当前突破轨道
    w["dc40_high_prev"] = w["high"].rolling(40).max().shift(1)
    w["dc40_low_prev"] = w["low"].rolling(40).min().shift(1)
    w["dc20_high_prev"] = w["high"].rolling(20).max().shift(1)
    w["dc20_low_prev"] = w["low"].rolling(20).min().shift(1)

    # 最新实时监控轨道（含刚闭合的最新 1 根，共最近 40 / 20 根完整 4H K 线）
    live_dc40_high = float(w["high"].tail(40).max())
    live_dc40_low = float(w["low"].tail(40).min())
    live_dc20_high = float(w["high"].tail(20).max())
    live_dc20_low = float(w["low"].tail(20).min())

    # 日线 EMA50（等价于 4H 300 周期 EMA）
    w["ema50_1d"] = w["close"].ewm(span=300, adjust=False).mean()

    last = w.iloc[-1]
    atr14 = float(last["atr14"])
    atr_pct = atr14 / live_price
    ema50_1d = float(last["ema50_1d"])

    btc_ret_4h_closed = float(last["close"] / w["close"].iloc[-2] - 1.0)
    btc_ret_4h_live = float(live_price / last["close"] - 1.0)
    btc_ret_24h = float(live_price / w["close"].iloc[-6] - 1.0) if len(w) >= 6 else np.nan

    return {
        "last_closed_bar_utc": last["close_time_utc"],
        "last_closed_close": float(last["close"]),
        "live_price": live_price,
        "atr14": atr14,
        "atr_pct": atr_pct,
        "ema50_1d": ema50_1d,
        "btc_ret_4h_closed": btc_ret_4h_closed,
        "btc_ret_4h_live": btc_ret_4h_live,
        "btc_ret_24h": btc_ret_24h,
        # 刚闭合 4H K 线的突破轨道
        "closed_dc40_high": float(last["dc40_high_prev"]),
        "closed_dc40_low": float(last["dc40_low_prev"]),
        # 盘中实时观察轨道
        "live_dc40_high": live_dc40_high,
        "live_dc40_low": live_dc40_low,
        "live_dc20_high": live_dc20_high,
        "live_dc20_low": live_dc20_low,
        "dist_to_dc40_high_pct": (live_dc40_high - live_price) / live_price,
        "dist_to_dc40_low_pct": (live_price - live_dc40_low) / live_price,
    }


def fetch_macro_snapshot(now_utc: pd.Timestamp) -> dict[str, Any]:
    """拉取跨市场实时/最近闭合宏观与链上快照（分级 TTL 缓存防高频轮询限流）。"""
    snap: dict[str, Any] = {}

    def _safe_yahoo(sym: str, lookback_4h: int = 4, lookback_24h: int = 24) -> dict[str, Any]:
        ckey = f"yahoo:{sym}"
        cached = _cache_get(ckey, ttl_sec=55.0)
        if cached is not None:
            out = dict(cached)
            out["age_hours"] = float((now_utc - out["last_ts_utc"]).total_seconds() / 3600.0)
            return out
        try:
            df = fetch_yahoo_1h(sym, range_str="10d")
            if df.empty:
                return {"ok": False, "err": "empty"}
            last_close = float(df["close"].iloc[-1])
            last_ts = df["close_time_utc"].iloc[-1]
            age_hours = float((now_utc - last_ts).total_seconds() / 3600.0)
            ret_4h = float(last_close / df["close"].iloc[-1 - lookback_4h] - 1.0) if len(df) > lookback_4h else np.nan
            ret_24h = float(last_close / df["close"].iloc[-1 - min(lookback_24h, len(df) - 1)] - 1.0)
            res = {
                "ok": True,
                "price": last_close,
                "last_ts_utc": last_ts,
                "age_hours": age_hours,
                "ret_4h": ret_4h,
                "ret_24h": ret_24h,
            }
            return _cache_set(ckey, res)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "err": str(exc)}

    snap["nq"] = _safe_yahoo("NQ=F", lookback_4h=4, lookback_24h=23)
    snap["nvda"] = _safe_yahoo("NVDA", lookback_4h=4, lookback_24h=7)
    snap["tsla"] = _safe_yahoo("TSLA", lookback_4h=4, lookback_24h=7)
    snap["vix"] = _safe_yahoo("^VIX", lookback_4h=4, lookback_24h=7)
    snap["dxy"] = _safe_yahoo("DX-Y.NYB", lookback_4h=4, lookback_24h=23)

    # 稳定币 7 日增速（DefiLlama 日度数据，进程内缓存 10 分钟）
    stb_cached = _cache_get("defillama_stb", ttl_sec=600.0)
    if stb_cached is not None:
        snap["stablecoins"] = stb_cached
    else:
        try:
            df_stb = fetch_defillama_stablecoins()
            cur_mcap = float(df_stb["stablecoin_mcap_usd"].iloc[-1])
            prev_7d = float(df_stb["stablecoin_mcap_usd"].iloc[-8])
            snap["stablecoins"] = _cache_set(
                "defillama_stb",
                {
                    "ok": True,
                    "mcap_b": cur_mcap / 1e9,
                    "chg_7d": cur_mcap / prev_7d - 1.0,
                    "date_utc": df_stb["date_utc"].iloc[-1],
                },
            )
        except Exception as exc:  # noqa: BLE001
            snap["stablecoins"] = {"ok": False, "err": str(exc)}

    # 恐慌与贪婪指数（Alternative.me 日度数据，进程内缓存 10 分钟）
    fng_cached = _cache_get("alt_fng", ttl_sec=600.0)
    if fng_cached is not None:
        snap["fng"] = fng_cached
    else:
        try:
            df_fng = fetch_fear_greed_index(limit=10)
            snap["fng"] = _cache_set(
                "alt_fng",
                {
                    "ok": True,
                    "value": float(df_fng["fng_value"].iloc[-1]),
                    "date_utc": df_fng["date_utc"].iloc[-1],
                },
            )
        except Exception as exc:  # noqa: BLE001
            snap["fng"] = {"ok": False, "err": str(exc)}

    return snap


def fetch_recent_red_flashes(now_utc: pd.Timestamp, window_minutes: int = 30) -> dict[str, Any]:
    """查询华尔街见闻 global + blockchain 双频道最近快讯，判断 30 分钟红字熔断状态。"""
    url = "https://api-one-wscn.awtmt.com/apiv1/content/lives"
    cutoff_red = now_utc - pd.Timedelta(minutes=window_minutes)
    cutoff_recent = now_utc - pd.Timedelta(hours=3)
    red_hits: list[dict[str, Any]] = []
    recent_notable: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for ch in ["blockchain-channel", "global-channel"]:
        try:
            resp = requests.get(
                url,
                params={"channel": ch, "client": "pc", "limit": 30},
                headers=_HEADERS,
                timeout=12,
            )
            resp.raise_for_status()
            items = (resp.json().get("data") or {}).get("items") or []
            for it in items:
                iid = int(it.get("id") or 0)
                if iid in seen_ids:
                    continue
                seen_ids.add(iid)
                ts = int(it.get("display_time") or 0)
                if ts <= 0:
                    continue
                pub_utc = pd.Timestamp(ts, unit="s", tz="UTC")
                score = int(it.get("score") or 1)
                title = (it.get("title") or "").strip()
                body = (it.get("content_text") or "").strip()
                text = f"【{title}】{body}" if title and title not in body else (body or title)
                text_short = text[:110] + ("..." if len(text) > 110 else "")
                rec = {
                    "channel": ch,
                    "pub_bj": pub_utc.tz_convert(BJ_TZ).strftime("%m-%d %H:%M"),
                    "mins_ago": round((now_utc - pub_utc).total_seconds() / 60.0, 1),
                    "score": score,
                    "text": text_short,
                }
                if score >= 2 and pub_utc >= cutoff_red:
                    red_hits.append(rec)
                if score >= 2 and pub_utc >= cutoff_recent:
                    recent_notable.append(rec)
        except Exception:  # noqa: BLE001
            continue

    red_hits.sort(key=lambda x: x["mins_ago"])
    recent_notable.sort(key=lambda x: x["mins_ago"])
    return {
        "circuit_breaker_active": len(red_hits) > 0,
        "window_minutes": window_minutes,
        "red_hits": red_hits,
        "recent_3h_red": recent_notable[:5],
    }


def evaluate_signals(btc: dict[str, Any], macro: dict[str, Any], news: dict[str, Any]) -> dict[str, Any]:
    """综合评估 S1 引擎、S4 引擎与红字熔断器，输出 3 倍杠杆操作计划。"""
    price = btc["live_price"]
    atr = btc["atr14"]
    cb_active = news["circuit_breaker_active"]

    # ---------------- 引擎 S1：纳指 4H 异动 + NVDA/TSLA 滞后补涨/补跌 ----------------
    nq = macro.get("nq", {})
    nvda = macro.get("nvda", {})
    tsla = macro.get("tsla", {})

    s1_status = "WAIT"
    s1_reason = "未达到美股 4H 异动阈值（|NQ| >= 1.0% 且 |科技龙头| >= 1.0%）"
    s1_plan: dict[str, Any] | None = None

    if not (nq.get("ok") and nvda.get("ok") and tsla.get("ok")):
        s1_status = "OFFLINE"
        s1_reason = "部分美股数据源拉取失败"
    elif nq["age_hours"] > 6.0:
        s1_status = "MARKET_CLOSED"
        s1_reason = f"美股/纳指期货当前休市（最近 K 线距今 {nq['age_hours']:.1f} 小时），S1 引擎自动静默"
    else:
        nq_r4 = nq["ret_4h"]
        nq_r24 = nq["ret_24h"]
        tech_r4 = 0.5 * (nvda["ret_4h"] + tsla["ret_4h"])
        btc_r4 = btc["btc_ret_4h_closed"]

        if nq_r4 >= 0.01 and tech_r4 >= 0.01 and btc_r4 < nq_r4 - 0.002:
            if nq_r24 > 0.025:
                s1_status = "FILTERED_LONG"
                s1_reason = f"纳指4H达标，但24H已暴涨 +{nq_r24*100:.2f}%（>2.5%防接盘滤网拦截）"
            else:
                s1_status = "LONG"
                s1_reason = (
                    f"纳指4H +{nq_r4*100:.2f}%（24H {nq_r24*100:+.2f}%未过热）且 NVDA/TSLA +{tech_r4*100:.2f}%，BTC({btc_r4*100:+.2f}%)滞后补涨"
                )
                sl = price * (1.0 - min(0.025, max(0.018, 1.5 * btc["atr_pct"])))
                s1_plan = {
                    "dir": "做多 (LONG)",
                    "entry": price,
                    "maker_limit": price * 0.9965,
                    "sl": sl,
                    "tp2": price * 1.045,
                    "max_hold": "24H",
                }
        elif nq_r4 <= -0.01 and tech_r4 <= -0.01 and btc_r4 > nq_r4 + 0.002:
            if nq_r24 < -0.025:
                s1_status = "FILTERED_SHORT"
                s1_reason = f"纳指4H达标，但24H已暴跌 {nq_r24*100:.2f}%（<-2.5%防追空滤网拦截）"
            else:
                s1_status = "SHORT"
                s1_reason = (
                    f"纳指4H {nq_r4*100:.2f}%（24H {nq_r24*100:+.2f}%未超跌）且 NVDA/TSLA {tech_r4*100:.2f}%，BTC({btc_r4*100:+.2f}%)滞后补跌"
                )
                sl = price * (1.0 + min(0.025, max(0.018, 1.5 * btc["atr_pct"])))
                s1_plan = {
                    "dir": "做空 (SHORT)",
                    "entry": price,
                    "maker_limit": price * 1.0035,
                    "sl": sl,
                    "tp2": price * 0.955,
                    "max_hold": "24H",
                }

    # ---------------- 引擎 S4：4H 唐奇安 40/20 突破 + 稳定币/VIX/DXY 过滤 ----------------
    stb = macro.get("stablecoins", {})
    vix = macro.get("vix", {})
    dxy = macro.get("dxy", {})

    stb_7d = stb.get("chg_7d", 0.0) if stb.get("ok") else 0.0
    vix_24h = vix.get("ret_24h", 0.0) if vix.get("ok") else 0.0
    dxy_24h = dxy.get("ret_24h", 0.0) if dxy.get("ok") else 0.0

    long_macro_ok = (stb_7d >= -0.005) and (vix_24h < 0.15) and (dxy_24h < 0.008) and (price >= btc["ema50_1d"])
    short_macro_ok = ((stb_7d <= 0.012) or (vix_24h > 0.0)) and (price <= btc["ema50_1d"])

    closed_break_up = btc["last_closed_close"] > btc["closed_dc40_high"]
    closed_break_dn = btc["last_closed_close"] < btc["closed_dc40_low"]
    live_break_up = price > btc["live_dc40_high"]
    live_break_dn = price < btc["live_dc40_low"]

    s4_status = "WAIT"
    s4_reason = (
        f"处于 40 周期震荡箱体 [{btc['live_dc40_low']:,.1f}, {btc['live_dc40_high']:,.1f}] 内"
        f"（距上轨 {btc['dist_to_dc40_high_pct']*100:+.2f}% / 距下轨 {btc['dist_to_dc40_low_pct']*100:+.2f}%）"
    )
    s4_plan: dict[str, Any] | None = None

    sl_dist = min(2.5 * atr, price * 0.04)  # 严格限制 1x 止损 <= 4%（3x 杠杆单笔最大回撤 <= 12%）
    if closed_break_up or live_break_up:
        if long_macro_ok:
            s4_status = "LONG" if closed_break_up else "PRE_LONG"
            tag = "已收盘确认向上突破 40 轨" if closed_break_up else "盘中正在上破 40 轨（等 4H 收线确认）"
            s4_reason = f"{tag}，宏观过滤通过（稳定币7d {stb_7d*100:+.2f}%，VIX24h {vix_24h*100:+.2f}%）"
            s4_plan = {
                "dir": "做多 (LONG)",
                "entry": price,
                "maker_limit": price * 0.9965,
                "sl": price - sl_dist,
                "tp1_half_be": price + 1.5 * atr,
                "trail_exit": btc["live_dc20_low"],
            }
        else:
            s4_status = "FILTERED_LONG"
            s4_reason = f"价格上破 40 轨，但被日线EMA50({btc['ema50_1d']:,.1f})或宏观滤网拦截"
    elif closed_break_dn or live_break_dn:
        if short_macro_ok:
            s4_status = "SHORT" if closed_break_dn else "PRE_SHORT"
            tag = "已收盘确认向下跌破 40 轨" if closed_break_dn else "盘中正在下破 40 轨（等 4H 收线确认）"
            s4_reason = f"{tag}，顺日线EMA50且宏观过滤通过（稳定币7d {stb_7d*100:+.2f}%）"
            s4_plan = {
                "dir": "做空 (SHORT)",
                "entry": price,
                "maker_limit": price * 1.0035,
                "sl": price + sl_dist,
                "tp1_half_be": price - 1.5 * atr,
                "trail_exit": btc["live_dc20_high"],
            }
        else:
            s4_status = "FILTERED_SHORT"
            s4_reason = f"价格下破 40 轨，但被日线EMA50({btc['ema50_1d']:,.1f})或稳定币大增滤网拦截"

    # ---------------- 综合指令 ----------------
    if cb_active:
        final_action = "⛔ 暂停新开仓（30分钟红字快讯熔断中，防插针双杀）"
    elif s1_status in {"LONG", "SHORT"} and s4_status in {"LONG", "SHORT"} and s1_status == s4_status:
        final_action = f"🔥🔥 双引擎共振 {s1_status}！可按 S5 满额计划（100% 3x 仓位）执行"
    elif s1_status in {"LONG", "SHORT"}:
        final_action = f"⚡ 引擎 S1 触发 {s1_status}！建议分配 50% 策略资金，3x 杠杆轻仓狙击"
    elif s4_status in {"LONG", "SHORT"}:
        final_action = f"📈 引擎 S4 触发 {s4_status}！建议分配 50% 策略资金，3x 杠杆顺势跟进"
    elif s4_status in {"PRE_LONG", "PRE_SHORT"}:
        final_action = f"👀 引擎 S4 盘中逼近/试探突破（{s4_status}），等待当前 4H K 线收线确认"
    else:
        final_action = "☕ 空仓观望（双引擎均未触发，耐心等高胜率击球点）"

    return {
        "final_action": final_action,
        "s1": {"status": s1_status, "reason": s1_reason, "plan": s1_plan},
        "s4": {"status": s4_status, "reason": s4_reason, "plan": s4_plan},
    }


def render_dashboard(now_utc: pd.Timestamp, btc: dict[str, Any], macro: dict[str, Any], news: dict[str, Any], sig: dict[str, Any]) -> str:
    """渲染清晰的中文命令行实时监控看板。"""
    now_bj = now_utc.tz_convert(BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")
    last_bar_bj = btc["last_closed_bar_utc"].tz_convert(BJ_TZ).strftime("%m-%d %H:%M")

    def _fmt_y(key: str, label: str) -> str:
        d = macro.get(key, {})
        if not d.get("ok"):
            return f"  - {label:<12}: 获取失败 ({d.get('err', 'N/A')})"
        tag = " [休市/滞后]" if d["age_hours"] > 6.0 else ""
        return (
            f"  - {label:<12}: {d['price']:>9,.2f} | "
            f"4H {d['ret_4h']*100:+6.2f}% | 24H {d['ret_24h']*100:+6.2f}%{tag}"
        )

    lines = [
        "=" * 76,
        f"🦅 BTC 熬鹰双引擎 3x 实时雷达 | 北京时间: {now_bj}",
        "=" * 76,
        f"【综合指令】 {sig['final_action']}",
        "-" * 76,
        "【1. BTC 4H 实时结构（OKX 永续）】",
        f"  - 当前最新价  : {btc['live_price']:>10,.1f} USDT | 刚闭合 4H({last_bar_bj}): {btc['last_closed_close']:,.1f}",
        f"  - 4H 涨跌幅   : 闭合 {btc['btc_ret_4h_closed']*100:+6.2f}% | 盘中 {btc['btc_ret_4h_live']*100:+6.2f}% | 24H {btc['btc_ret_24h']*100:+6.2f}%",
        f"  - 4H ATR(14)  : {btc['atr14']:>10,.1f} USDT ({btc['atr_pct']*100:.2f}%) | 日线 EMA50: {btc['ema50_1d']:,.1f} ({'多头区' if btc['live_price'] >= btc['ema50_1d'] else '空头区'})",
        f"  - 40 周期突破轨: 上轨 {btc['live_dc40_high']:>10,.1f} (距 {btc['dist_to_dc40_high_pct']*100:+.2f}%) | 下轨 {btc['live_dc40_low']:>10,.1f} (距 {btc['dist_to_dc40_low_pct']*100:+.2f}%)",
        f"  - 20 周期止盈轨: 上轨 {btc['live_dc20_high']:>10,.1f} | 下轨 {btc['live_dc20_low']:>10,.1f}",
        "-" * 76,
        "【2. 核心跨市场与链上因子（12个月 IC 胜出因子）】",
        _fmt_y("nq", "纳指期货 NQ=F"),
        _fmt_y("nvda", "英伟达 NVDA"),
        _fmt_y("tsla", "特斯拉 TSLA"),
        _fmt_y("vix", "恐慌指数 VIX"),
        _fmt_y("dxy", "美元指数 DXY"),
    ]

    stb = macro.get("stablecoins", {})
    if stb.get("ok"):
        lines.append(
            f"  - 稳定币总市值: {stb['mcap_b']:>8.2f} B USD | 7日增速 {stb['chg_7d']*100:+6.2f}% (DefiLlama)"
        )
    else:
        lines.append(f"  - 稳定币总市值: 获取失败 ({stb.get('err', 'N/A')})")

    fng = macro.get("fng", {})
    if fng.get("ok"):
        lines.append(f"  - 恐慌贪婪指数: {fng['value']:>6.0f} / 100 (Alternative.me)")

    lines.extend(
        [
            "-" * 76,
            "【3. 双引擎信号判定与 3x 风控参考】",
            f"  ▶ 引擎 S1（纳指+科技滞后狙击）: [{sig['s1']['status']}] {sig['s1']['reason']}",
        ]
    )
    if sig["s1"]["plan"]:
        p = sig["s1"]["plan"]
        lines.append(
            f"    └─ 建议 {p['dir']} | 直接市价进场 {p['entry']:,.1f} (勿等回踩防踏空好单) | "
            f"硬止损 {p['sl']:,.1f} | 止盈 {p['tp2']:,.1f} | 最长持仓 {p['max_hold']}"
        )

    lines.append(f"  ▶ 引擎 S4（4H唐奇安40/20趋势）: [{sig['s4']['status']}] {sig['s4']['reason']}")
    if sig["s4"]["plan"]:
        p = sig["s4"]["plan"]
        lines.append(
            f"    └─ 建议 {p['dir']} | 优先Maker回踩挂单 {p['maker_limit']:,.1f} (市价 {p['entry']:,.1f}) | "
            f"硬止损 {p['sl']:,.1f} | TP1(减半保本) {p['tp1_half_be']:,.1f} | 20轨追踪出场 {p['trail_exit']:,.1f}"
        )

    lines.append("-" * 76)
    cb_txt = "⛔ 触发熔断（30分钟内有重磅红字快讯）" if news["circuit_breaker_active"] else "✅ 正常（近30分钟无红字冲击）"
    lines.append(f"【4. 华尔街见闻红字快讯熔断器】 {cb_txt}")
    if news["red_hits"]:
        for h in news["red_hits"][:3]:
            lines.append(f"  🔴 [{h['pub_bj']} | {h['mins_ago']}分前] {h['text']}")
    elif news["recent_3h_red"]:
        lines.append("  （近 3 小时重要红字快讯参考：）")
        for h in news["recent_3h_red"][:3]:
            lines.append(f"  • [{h['pub_bj']} | {h['mins_ago']}分前] {h['text']}")
    else:
        lines.append("  （近 3 小时暂无重磅红字快讯）")

    lines.append("=" * 76)
    lines.append("风控提示：3x 杠杆单笔止损严格控制在标的价格 2%~4%（账户 6%~12%）内，切勿扛单。")
    return "\n".join(lines)


def render_markdown_card(
    now_utc: pd.Timestamp,
    btc: dict[str, Any],
    macro: dict[str, Any],
    news: dict[str, Any],
    sig: dict[str, Any],
) -> tuple[str, str]:
    """生成适合手机微信/钉钉推送与 GitHub Step Summary 的直白下单指令卡片。"""
    now_bj_ts = now_utc.tz_convert(BJ_TZ)
    now_bj = now_bj_ts.strftime("%Y-%m-%d %H:%M")
    deadline_24h_bj = (now_bj_ts + pd.Timedelta(hours=24)).strftime("%m-%d %H:%M")
    deadline_8h_bj = (now_bj_ts + pd.Timedelta(hours=8)).strftime("%m-%d %H:%M")

    s1_st = sig["s1"]["status"]
    s4_st = sig["s4"]["status"]
    cb = news["circuit_breaker_active"]

    active_dir = ""
    if not cb:
        if s1_st == "LONG" or s4_st == "LONG":
            active_dir = "LONG"
        elif s1_st == "SHORT" or s4_st == "SHORT":
            active_dir = "SHORT"

    if active_dir == "LONG":
        title = f"🟢【买入做多】BTC开单信号 @ {btc['live_price']:,.0f}"
    elif active_dir == "SHORT":
        title = f"🔴【卖出做空】BTC开单信号 @ {btc['live_price']:,.0f}"
    elif not cb and s4_st in {"PRE_LONG", "PRE_SHORT"}:
        action_cn = "准备做多" if s4_st == "PRE_LONG" else "准备做空"
        title = f"👀【盘中预警·{action_cn}】等4H收线确认 @ {btc['live_price']:,.0f}"
    else:
        title = f"☕BTC雷达巡检 | 空仓观望 @ {btc['live_price']:,.0f}"

    md = [
        f"## 🦅 BTC 熬鹰双引擎 3x 实时雷达（{now_bj}）",
        f"**综合结论**：{sig['final_action']}",
    ]

    # 触发正式信号时，置顶渲染傻瓜式三步填单指引
    if not cb and s1_st in {"LONG", "SHORT"} and sig["s1"]["plan"]:
        p = sig["s1"]["plan"]
        is_long = s1_st == "LONG"
        verb = "🟢 买入开多 (Buy / Long)" if is_long else "🔴 卖出开空 (Sell / Short)"
        close_verb = "卖出平多" if is_long else "买入平空"
        sl_pct = abs(p["sl"] / p["entry"] - 1.0) * 100
        tp_pct = abs(p["tp2"] / p["entry"] - 1.0) * 100
        pos_pct = "100% 策略本金（双引擎共振）" if s4_st == s1_st else "50% 策略本金"
        md.extend(
            [
                "",
                "### 📋 立即下单照抄指引（引擎 S1：美股异动狙击）",
                f"- **交易方向**：**{verb}**",
                f"- **合约模式**：`BTCUSDT 永续` ｜ **逐仓 3x 杠杆** ｜ 动用仓位：**{pos_pct}**",
                f"- **第 1 步（进场）**：⚡ **直接市价下单**（参考现价 `{p['entry']:,.1f}`，勿挂单等回踩！）",
                f"- **第 2 步（挂止损）**：🛡️ 成交后立即设置**止损触发价 `{p['sl']:,.1f}`**（距现价 `-{sl_pct:.2f}%`，3x 最多亏 `-{sl_pct*3:.1f}%`）",
                f"- **第 3 步（挂止盈）**：🎯 设置**全额止盈价 `{p['tp2']:,.1f}`**（`+{tp_pct:.2f}%`，3x 约赚 `+{tp_pct*3:.1f}%`）",
                f"- **第 4 步（超时平仓）**：⏰ 定闹钟到 **`{deadline_24h_bj}`（满24小时）**，若既没止盈也没止损，手动市价{close_verb}离场！",
            ]
        )

    if not cb and s4_st in {"LONG", "SHORT"} and sig["s4"]["plan"]:
        p = sig["s4"]["plan"]
        is_long = s4_st == "LONG"
        verb = "🟢 买入开多 (Buy / Long)" if is_long else "🔴 卖出开空 (Sell / Short)"
        sl_pct = abs(p["sl"] / p["maker_limit"] - 1.0) * 100
        tp1_pct = abs(p["tp1_half_be"] / p["maker_limit"] - 1.0) * 100
        md.extend(
            [
                "",
                "### 📋 立即下单照抄指引（引擎 S4：4H大趋势突破）",
                f"- **交易方向**：**{verb}**",
                "- **合约模式**：`BTCUSDT 永续` ｜ **逐仓 3x 杠杆** ｜ 动用仓位：**50% 策略本金**",
                f"- **第 1 步（挂单进场）**：⏳ **限价委托（勾选只做Maker）填 `{p['maker_limit']:,.1f}`**（若到 `{deadline_8h_bj}` 满8小时仍未成交，直接撤单放弃！）",
                f"- **第 2 步（挂止损）**：🛡️ 成交后立即设置**止损触发价 `{p['sl']:,.1f}`**（约 `-{sl_pct:.2f}%`，3x 最多亏 `-{sl_pct*3:.1f}%`）",
                f"- **第 3 步（减半保本）**：🎯 挂 **50% 仓位止盈价 `{p['tp1_half_be']:,.1f}`**（`+{tp1_pct:.2f}%`）；一旦成交一半，立刻把剩下 50% 仓位的止损改到开仓成本价 `{p['maker_limit']:,.1f}`！",
                f"- **第 4 步（趋势拿大肉）**：📈 剩余 50% 仓位拿住，直到 4H 收盘反向破 20 轨（当前 `{p['trail_exit']:,.1f}`）再全平。",
            ]
        )

    md.extend(
        [
            "",
            "### 🔍 双引擎状态明细",
            f"- **引擎 S1（美股滞后狙击）**：`{s1_st}` — {sig['s1']['reason']}",
            f"- **引擎 S4（4H唐奇安趋势）**：`{s4_st}` — {sig['s4']['reason']}",
        ]
    )

    stb = macro.get("stablecoins", {})
    stb_txt = f"{stb['mcap_b']:.2f}B ({stb['chg_7d']*100:+.2f}%)" if stb.get("ok") else "N/A"
    nq = macro.get("nq", {})
    nq_txt = f"{nq['price']:,.1f} (4H {nq['ret_4h']*100:+.2f}% / 24H {nq['ret_24h']*100:+.2f}%)" if nq.get("ok") else "N/A"

    md.extend(
        [
            "",
            "### 📊 核心行情与宏观快照",
            f"- **BTC 现价**：`{btc['live_price']:,.1f} USDT`（24H `{btc['btc_ret_24h']*100:+.2f}%`｜4H ATR `{btc['atr14']:,.0f}`）",
            f"- **日线 EMA50**：`{btc['ema50_1d']:,.1f}`（{'多头区' if btc['live_price'] >= btc['ema50_1d'] else '空头区'}）",
            f"- **40 周期突破轨**：上轨 `{btc['live_dc40_high']:,.1f}` / 下轨 `{btc['live_dc40_low']:,.1f}`",
            f"- **20 周期止盈轨**：上轨 `{btc['live_dc20_high']:,.1f}` / 下轨 `{btc['live_dc20_low']:,.1f}`",
            f"- **纳指期货 NQ=F**：`{nq_txt}`",
            f"- **全网稳定币(7d)**：`{stb_txt}`",
            f"- **红字快讯熔断**：{'⛔ 熔断中' if cb else '✅ 正常'}",
            "",
            "> 风控铁律：逐仓 3x 杠杆，成交必挂硬止损，绝不扛单。",
        ]
    )
    return title, "\n".join(md)


def send_wechat_notification(title: str, markdown_body: str) -> list[str]:
    """自动识别环境变量并向已配置的微信渠道（PushPlus / Server酱 / 企业微信 Webhook）推送消息。"""
    sent: list[str] = []

    pushplus_token = os.getenv("PUSHPLUS_TOKEN", "").strip()
    if pushplus_token:
        try:
            r = requests.post(
                "https://www.pushplus.plus/send",
                json={"token": pushplus_token, "title": title, "content": markdown_body, "template": "markdown"},
                timeout=15,
            )
            r.raise_for_status()
            js = r.json()
            if js.get("code") == 200:
                sent.append("PushPlus(OK)")
            else:
                print(f"[WARN] PushPlus 返回非200 ({js.get('code')}): {js.get('msg')} {js.get('data', '')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] PushPlus 推送失败: {exc}", flush=True)

    serverchan_key = os.getenv("SERVERCHAN_SENDKEY", "").strip()
    if serverchan_key:
        try:
            r = requests.post(
                f"https://sctapi.ftqq.com/{serverchan_key}.send",
                data={"title": title, "desp": markdown_body},
                timeout=15,
            )
            r.raise_for_status()
            js = r.json()
            if js.get("code") == 0:
                sent.append("ServerChan(OK)")
            else:
                print(f"[WARN] Server酱 返回异常 ({js.get('code')}): {js.get('message')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Server酱 推送失败: {exc}", flush=True)

    wecom_url = os.getenv("WECOM_WEBHOOK_URL", "").strip()
    if wecom_url:
        try:
            r = requests.post(
                wecom_url,
                json={"msgtype": "markdown", "markdown": {"content": f"### {title}\n{markdown_body}"}},
                timeout=15,
            )
            r.raise_for_status()
            js = r.json()
            if js.get("errcode") == 0:
                sent.append("WeComWebhook(OK)")
            else:
                print(f"[WARN] 企业微信 Webhook 返回异常 ({js.get('errcode')}): {js.get('errmsg')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] 企业微信 Webhook 推送失败: {exc}", flush=True)

    ding_url = os.getenv("DINGTALK_WEBHOOK_URL", "").strip()
    if ding_url:
        try:
            target_url = ding_url
            ding_secret = os.getenv("DINGTALK_SECRET", "").strip()
            if ding_secret:
                ts_ms = str(round(time.time() * 1000))
                str_to_sign = f"{ts_ms}\n{ding_secret}".encode("utf-8")
                hmac_code = hmac.new(ding_secret.encode("utf-8"), str_to_sign, digestmod=hashlib.sha256).digest()
                sign = urllib.parse.quote_plus(base64.b64encode(hmac_code))
                sep = "&" if "?" in target_url else "?"
                target_url = f"{target_url}{sep}timestamp={ts_ms}&sign={sign}"

            ding_kw = os.getenv("DINGTALK_KEYWORD", "").strip()
            kw_prefix = f"【{ding_kw}】" if ding_kw and ding_kw not in title and ding_kw not in markdown_body else ""
            r = requests.post(
                target_url,
                json={
                    "msgtype": "markdown",
                    "markdown": {"title": f"{kw_prefix}{title}", "text": f"### {kw_prefix}{title}\n\n{markdown_body}"},
                },
                timeout=15,
            )
            r.raise_for_status()
            js = r.json()
            if js.get("errcode") == 0:
                sent.append("DingTalk(OK)")
            else:
                print(f"[WARN] 钉钉 Webhook 返回异常 ({js.get('errcode')}): {js.get('errmsg')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] 钉钉 Webhook 推送失败: {exc}", flush=True)

    bark_key = os.getenv("BARK_KEY", "").strip()
    if bark_key:
        try:
            # 兼容传入纯 key 或 https://api.day.app/<key>
            if bark_key.startswith("http://") or bark_key.startswith("https://"):
                bark_endpoint = bark_key.rstrip("/")
            else:
                bark_endpoint = f"https://api.day.app/{bark_key}"
            # 为 iOS 锁屏通知清理 Markdown 粗体/反引号符号，让手机弹窗更清爽易读
            plain_body = (
                markdown_body.replace("**", "")
                .replace("`", "")
                .replace("### ", "")
                .replace("## ", "")
            )
            is_urgent = ("买入做多" in title) or ("卖出做空" in title)
            payload = {
                "title": title,
                "body": plain_body,
                "group": "BTC雷达",
                "ttl": 600,
                "level": "timeSensitive" if is_urgent else "active",
            }
            r = requests.post(bark_endpoint, json=payload, timeout=15)
            r.raise_for_status()
            js = r.json()
            if js.get("code") == 200:
                sent.append("Bark(OK)")
            else:
                print(f"[WARN] Bark 返回异常 ({js.get('code')}): {js.get('message')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Bark 推送失败: {exc}", flush=True)

    return sent


def maybe_notify_and_write_summary(
    now_utc: pd.Timestamp,
    btc: dict[str, Any],
    macro: dict[str, Any],
    news: dict[str, Any],
    sig: dict[str, Any],
    notify: bool,
    force_notify: bool,
    state_file: Path | None,
) -> None:
    """写入 GitHub Actions Step Summary，并按去重规则决定是否推送到微信。"""
    title, md_body = render_markdown_card(now_utc, btc, macro, news, sig)

    summary_path = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        try:
            Path(summary_path).write_text(md_body + "\n", encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    if not (notify or force_notify):
        return

    s1_st = sig["s1"]["status"]
    s4_st = sig["s4"]["status"]
    actionable = (not news["circuit_breaker_active"]) and (
        s1_st in {"LONG", "SHORT"} or s4_st in {"LONG", "SHORT", "PRE_LONG", "PRE_SHORT"}
    )

    if not force_notify and not actionable:
        print("[NOTIFY] 当前无新开仓信号，静默跳过微信推送（不打扰）。", flush=True)
        return

    dedup_key = f"{btc['last_closed_bar_utc'].isoformat()}|S1:{s1_st}|S4:{s4_st}"
    if not force_notify and state_file is not None and state_file.exists():
        try:
            prev = json.loads(state_file.read_text(encoding="utf-8"))
            if prev.get("last_key") == dedup_key:
                print(f"[NOTIFY] 同一 4H 周期信号 ({dedup_key}) 已推送过，防骚扰跳过。", flush=True)
                return
        except Exception:  # noqa: BLE001
            pass

    channels = send_wechat_notification(title, md_body)
    if channels:
        print(f"[NOTIFY] 微信推送成功: {', '.join(channels)}", flush=True)
        if state_file is not None and actionable:
            state_file.parent.mkdir(parents=True, exist_ok=True)
            state_file.write_text(
                json.dumps({"last_key": dedup_key, "sent_at_utc": now_utc.isoformat()}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    else:
        print(
            "[NOTIFY] 未检测到推送密钥环境变量（请配置 PUSHPLUS_TOKEN / SERVERCHAN_SENDKEY / WECOM_WEBHOOK_URL / DINGTALK_WEBHOOK_URL 任一）。",
            flush=True,
        )


def run_once(
    as_json: bool = False,
    notify: bool = False,
    force_notify: bool = False,
    state_file: Path | None = None,
) -> None:
    now_utc = pd.Timestamp.now(tz="UTC")
    df_4h, live_price, _ = fetch_btc_4h_with_fallback(limit=320)
    btc = compute_btc_4h_metrics(df_4h, live_price)
    macro = fetch_macro_snapshot(now_utc)
    news = fetch_recent_red_flashes(now_utc, window_minutes=30)
    sig = evaluate_signals(btc, macro, news)

    if as_json:
        payload = {
            "timestamp_utc": now_utc.isoformat(),
            "btc": {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in btc.items()},
            "signals": sig,
            "news_circuit_breaker": news["circuit_breaker_active"],
            "red_hits": news["red_hits"],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render_dashboard(now_utc, btc, macro, news, sig), flush=True)

    maybe_notify_and_write_summary(now_utc, btc, macro, news, sig, notify, force_notify, state_file)


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC 熬鹰双引擎 3x 实时雷达")
    parser.add_argument("--watch", type=int, default=0, help="持续轮询间隔秒数（0 表示仅运行一次）")
    parser.add_argument("--max-duration", type=int, default=0, help="持续轮询最长运行总秒数（0 表示不限时，用于云端容器平滑接力）")
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式结果")
    parser.add_argument("--notify", action="store_true", help="当触发信号时自动发送微信/钉钉通知")
    parser.add_argument("--force-notify", action="store_true", help="强制立即发送一次通知（用于测试）")
    parser.add_argument(
        "--state-file",
        type=str,
        default=".radar_state/last_alert.json",
        help="同一 4H 信号防重复推送缓存文件路径",
    )
    args = parser.parse_args()
    state_path = Path(args.state_file) if args.state_file else None

    if args.watch <= 0:
        run_once(as_json=args.json, notify=args.notify, force_notify=args.force_notify, state_file=state_path)
        return

    start_mono = time.monotonic()
    tick = 0
    while True:
        tick += 1
        try:
            run_once(
                as_json=args.json,
                notify=args.notify,
                force_notify=(args.force_notify and tick == 1),
                state_file=state_path,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] 雷达第 {tick} 次扫描失败: {exc}", flush=True)

        if args.max_duration > 0 and (time.monotonic() - start_mono + args.watch) >= args.max_duration:
            elapsed = time.monotonic() - start_mono
            print(f"[RELAY] 本班次已完成 {tick} 轮高频巡检（耗时 {elapsed:.1f}s），平滑退出交棒下一班容器。", flush=True)
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
