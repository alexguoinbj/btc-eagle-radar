"""跨市场美股、宏观期货、币股影子股、稳定币总市值与恐慌贪婪指数历史采集器。

数据源（全部免费免 Key）：
1. Yahoo Finance 1h：NQ=F, NVDA, TSLA, QQQ, DX-Y.NYB, MSTR, COIN, IBIT, GC=F, ^TNX, ^VIX
2. DefiLlama Stablecoins（日度 USDT+USDC 等全网稳定币总市值）
3. Alternative.me Fear & Greed Index（日度加密恐慌与贪婪指数）

防泄露铁律：
- 1h K 线按 open_time_utc + 1h 记为 close_time_utc；
- 日度宏观/链上数据严格按 date_utc + 1 day 记为 close_time_utc（仅次日可见），杜绝盘中未来泄露。
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

DEFAULT_US_SYMBOLS: dict[str, str] = {
    "NQ=F": "nq_fut",
    "NVDA": "nvda",
    "TSLA": "tsla",
    "QQQ": "qqq",
    "DX-Y.NYB": "dxy",
    "MSTR": "mstr",
    "COIN": "coin",
    "IBIT": "ibit",
    "GC=F": "gold",
    "^TNX": "us10y",
    "^VIX": "vix",
}

_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def fetch_yahoo_1h(symbol: str, range_str: str = "1y") -> pd.DataFrame:
    """拉取 Yahoo Finance 指定标的的 1h 历史 K 线并标准化为 UTC 收盘时间。"""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    resp = requests.get(url, params={"interval": "1h", "range": range_str}, headers=_HEADERS, timeout=20)
    resp.raise_for_status()
    res = resp.json()["chart"]["result"][0]
    ts_list = res.get("timestamp") or []
    quote = res["indicators"]["quote"][0]

    df = pd.DataFrame(
        {
            "open_time_utc": pd.to_datetime(ts_list, unit="s", utc=True),
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        }
    )
    df = df.dropna(subset=["close"]).copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["close_time_utc"] = df["open_time_utc"] + pd.Timedelta(hours=1)
    return df.sort_values("close_time_utc").drop_duplicates("close_time_utc", keep="last").reset_index(drop=True)


def fetch_defillama_stablecoins() -> pd.DataFrame:
    """拉取 DefiLlama 全网稳定币总市值日度历史（严格 +1d 对齐防泄露）。"""
    url = "https://stablecoins.llama.fi/stablecoincharts/all"
    resp = requests.get(url, headers=_HEADERS, timeout=25)
    resp.raise_for_status()
    rows = []
    for item in resp.json():
        ts = int(item["date"])
        mcap = float((item.get("totalCirculatingUSD") or {}).get("peggedUSD") or 0.0)
        if mcap > 0:
            rows.append({"date_utc": pd.Timestamp(ts, unit="s", tz="UTC"), "stablecoin_mcap_usd": mcap})
    df = pd.DataFrame(rows).sort_values("date_utc").drop_duplicates("date_utc", keep="last").reset_index(drop=True)
    # 日度数据仅在次日 00:00 UTC 彻底闭合后可见
    df["close_time_utc"] = df["date_utc"] + pd.Timedelta(days=1)
    return df


def fetch_fear_greed_index(limit: int = 450) -> pd.DataFrame:
    """拉取 Alternative.me 加密恐慌与贪婪指数日度历史（严格 +1d 对齐防泄露）。"""
    url = f"https://api.alternative.me/fng/?limit={limit}"
    resp = requests.get(url, headers=_HEADERS, timeout=20)
    resp.raise_for_status()
    rows = []
    for item in resp.json().get("data", []):
        ts = int(item["timestamp"])
        val = float(item["value"])
        rows.append({"date_utc": pd.Timestamp(ts, unit="s", tz="UTC"), "fng_value": val})
    df = pd.DataFrame(rows).sort_values("date_utc").drop_duplicates("date_utc", keep="last").reset_index(drop=True)
    df["close_time_utc"] = df["date_utc"] + pd.Timedelta(days=1)
    return df


def ingest_all_cross_market_data(output_dir: str | Path, range_str: str = "1y") -> dict[str, Path]:
    """一键采集并落盘全部 13 个跨市场与链上情绪数据源。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    for sym, alias in DEFAULT_US_SYMBOLS.items():
        df = fetch_yahoo_1h(sym, range_str=range_str)
        out_path = out_dir / f"{alias}_1h.parquet"
        df.to_parquet(out_path, index=False)
        saved[alias] = out_path
        logger.info("[OK] %s (%s): %d 行", alias, sym, len(df))

    df_stb = fetch_defillama_stablecoins()
    p_stb = out_dir / "stablecoins_1d.parquet"
    df_stb.to_parquet(p_stb, index=False)
    saved["stablecoins"] = p_stb
    logger.info("[OK] stablecoins (DefiLlama): %d 行", len(df_stb))

    df_fng = fetch_fear_greed_index(limit=450)
    p_fng = out_dir / "fear_greed_1d.parquet"
    df_fng.to_parquet(p_fng, index=False)
    saved["fear_greed"] = p_fng
    logger.info("[OK] fear_greed (Alternative.me): %d 行", len(df_fng))

    return saved


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    base_out = Path(__file__).resolve().parents[2] / "data" / "raw" / "us_market"
    res = ingest_all_cross_market_data(base_out, range_str="1y")
    print(f"全部采集完成，共 {len(res)} 个数据源落盘至 {base_out}")
