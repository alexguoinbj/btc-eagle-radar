"""Binance Vision 历史归档数据采集器（绕开美区 API 451 限制与 30 天 OI 限制）。

仅负责从 https://data.binance.vision/ 下载官方月度/日度 ZIP 归档、
解压并标准化 UTC 时间戳后以原始 Parquet 落盘，不做任何业务清洗。
"""

from __future__ import annotations

import argparse
import calendar
import io
import logging
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import load_config, resolve_data_path

logger = logging.getLogger(__name__)

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]

KLINE_FLOAT_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "taker_buy_volume",
    "taker_buy_quote_volume",
]


def build_perp_klines_url(base_url: str, symbol: str, interval: str, year_month: str) -> str:
    """构建永续合约月度 K 线归档 URL。"""
    base = base_url.rstrip("/")
    return (
        f"{base}/data/futures/um/monthly/klines/{symbol}/{interval}/"
        f"{symbol}-{interval}-{year_month}.zip"
    )


def build_spot_klines_url(base_url: str, symbol: str, interval: str, year_month: str) -> str:
    """构建现货月度 K 线归档 URL。"""
    base = base_url.rstrip("/")
    return (
        f"{base}/data/spot/monthly/klines/{symbol}/{interval}/"
        f"{symbol}-{interval}-{year_month}.zip"
    )


def build_funding_rate_url(base_url: str, symbol: str, year_month: str) -> str:
    """构建永续合约月度资金费率归档 URL。"""
    base = base_url.rstrip("/")
    return (
        f"{base}/data/futures/um/monthly/fundingRate/{symbol}/"
        f"{symbol}-fundingRate-{year_month}.zip"
    )


def build_daily_metrics_url(base_url: str, symbol: str, date_str: str) -> str:
    """构建永续合约日度衍生品指标（含 5m 级历史 OI）归档 URL。"""
    base = base_url.rstrip("/")
    return (
        f"{base}/data/futures/um/daily/metrics/{symbol}/"
        f"{symbol}-metrics-{date_str}.zip"
    )


def iter_year_months(start_month: str, end_month: str) -> list[str]:
    """展开闭区间起止年月（格式 YYYY-MM）。"""
    sy, sm = map(int, start_month.split("-"))
    ey, em = map(int, end_month.split("-"))
    if (sy, sm) > (ey, em):
        raise ValueError(f"start_month ({start_month}) 不能晚于 end_month ({end_month})")
    months: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        months.append(f"{y:04d}-{m:02d}")
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1
    return months


def iter_dates_in_month(year_month: str) -> list[str]:
    """返回指定年月（YYYY-MM）内的所有日期字符串（YYYY-MM-DD）。"""
    y, m = map(int, year_month.split("-"))
    days = calendar.monthrange(y, m)[1]
    return [f"{y:04d}-{m:02d}-{d:02d}" for d in range(1, days + 1)]


def normalize_epoch_to_utc(series: pd.Series) -> pd.Series:
    """将 Unix 时间戳（自动兼容 s / ms / us / ns）或日期字符串统一转为 UTC datetime。"""
    if series.empty:
        return pd.to_datetime(series, utc=True)
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        max_abs = float(numeric.abs().max())
        if max_abs >= 1e17:
            unit = "ns"
        elif max_abs >= 1e14:
            unit = "us"
        elif max_abs >= 1e11:
            unit = "ms"
        else:
            unit = "s"
        return pd.to_datetime(numeric.astype("int64"), unit=unit, utc=True)

    return pd.to_datetime(series, utc=True)


def _read_first_csv_from_zip(zip_bytes: bytes) -> bytes:
    """从 ZIP 字节流中提取第一个 CSV 文件的原始内容。"""
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("ZIP 压缩包中未找到 CSV 文件。")
        return zf.read(csv_names[0])


def _first_token_is_numeric(csv_bytes: bytes) -> bool:
    first_line = csv_bytes.splitlines()[0].decode("utf-8", errors="ignore").strip()
    if not first_line:
        return False
    first_cell = first_line.split(",")[0].strip().strip('"')
    try:
        float(first_cell)
        return True
    except ValueError:
        return False


def parse_klines_zip(zip_bytes: bytes) -> pd.DataFrame:
    """解析永续或现货 K 线 ZIP 归档，兼容带表头与无表头、ms 与 us 时间戳。"""
    csv_bytes = _read_first_csv_from_zip(zip_bytes)
    has_header = not _first_token_is_numeric(csv_bytes)
    df = pd.read_csv(
        io.BytesIO(csv_bytes),
        header=0 if has_header else None,
        names=KLINE_COLUMNS if not has_header else None,
    )
    if len(df.columns) < 12:
        raise ValueError(f"K 线 CSV 列数异常: 期望 12 列，实际 {len(df.columns)} 列")
    df = df.iloc[:, :12].copy()
    df.columns = KLINE_COLUMNS

    df["open_time"] = pd.to_numeric(df["open_time"], errors="raise").astype("int64")
    df["close_time"] = pd.to_numeric(df["close_time"], errors="raise").astype("int64")
    df["open_time_utc"] = normalize_epoch_to_utc(df["open_time"])
    df["close_time_utc"] = normalize_epoch_to_utc(df["close_time"])

    for col in KLINE_FLOAT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["count"] = pd.to_numeric(df["count"], errors="coerce").astype("Int64")
    return df


def parse_funding_zip(zip_bytes: bytes) -> pd.DataFrame:
    """解析永续资金费率 ZIP 归档并标准化 UTC 时间戳。"""
    csv_bytes = _read_first_csv_from_zip(zip_bytes)
    has_header = not _first_token_is_numeric(csv_bytes)
    if has_header:
        df = pd.read_csv(io.BytesIO(csv_bytes))
    else:
        raw = pd.read_csv(io.BytesIO(csv_bytes), header=None)
        if raw.shape[1] == 3:
            raw.columns = ["calc_time", "funding_interval_hours", "last_funding_rate"]
        elif raw.shape[1] == 2:
            raw.columns = ["calc_time", "last_funding_rate"]
        else:
            raise ValueError(f"资金费率 CSV 列数异常: {raw.shape[1]}")
        df = raw

    if "calc_time" not in df.columns or "last_funding_rate" not in df.columns:
        raise ValueError(f"资金费率 CSV 缺少必要列，实际列为: {list(df.columns)}")

    df["calc_time"] = pd.to_numeric(df["calc_time"], errors="raise").astype("int64")
    df["calc_time_utc"] = normalize_epoch_to_utc(df["calc_time"])
    df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce").astype("float64")
    if "funding_interval_hours" in df.columns:
        df["funding_interval_hours"] = pd.to_numeric(
            df["funding_interval_hours"], errors="coerce"
        ).astype("Int64")
    return df


def parse_metrics_zip(zip_bytes: bytes) -> pd.DataFrame:
    """解析日度衍生品指标（metrics，含 5m 历史 OI）ZIP 归档。"""
    csv_bytes = _read_first_csv_from_zip(zip_bytes)
    df = pd.read_csv(io.BytesIO(csv_bytes))
    if "create_time" not in df.columns or "sum_open_interest" not in df.columns:
        raise ValueError(f"metrics CSV 缺少必要列，实际列为: {list(df.columns)}")

    df["create_time_utc"] = normalize_epoch_to_utc(df["create_time"])
    numeric_cols = [
        c for c in df.columns if c not in {"create_time", "create_time_utc", "symbol"}
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


@dataclass
class IngestReport:
    """记录一次批量采集的结果摘要。"""

    downloaded: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    missing_urls: list[str] = field(default_factory=list)


class BinanceVisionIngestor:
    """从 data.binance.vision 批量拉取并落盘原始 Parquet 的采集器。"""

    def __init__(
        self,
        cfg: dict[str, Any],
        session: requests.Session | None = None,
    ) -> None:
        self.cfg = cfg
        self.symbol: str = cfg["project"]["symbol"]
        self.interval: str = cfg["time"]["interval"]
        ingest_cfg = cfg["ingest"]
        self.base_url: str = ingest_cfg["binance_vision_base_url"]
        self.timeout_sec: int = int(ingest_cfg.get("request_timeout_sec", 30))
        self.max_retries: int = int(ingest_cfg.get("max_retries", 3))
        self.retry_backoff_sec: float = float(ingest_cfg.get("retry_backoff_sec", 2.0))
        self.skip_existing: bool = bool(ingest_cfg.get("skip_existing", True))
        self.allow_missing_daily_metrics: bool = bool(
            ingest_cfg.get("allow_missing_daily_metrics", True)
        )

        self.klines_dir: Path = resolve_data_path(cfg, "raw_binance_klines")
        self.oi_dir: Path = resolve_data_path(cfg, "raw_binance_oi")
        self.klines_dir.mkdir(parents=True, exist_ok=True)
        self.oi_dir.mkdir(parents=True, exist_ok=True)

        self.session = session or requests.Session()

    def _download_bytes(self, url: str, allow_404: bool = False) -> bytes | None:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(url, timeout=self.timeout_sec)
                if resp.status_code == 200:
                    return resp.content
                if resp.status_code == 404:
                    if allow_404:
                        logger.warning("归档文件不存在 (404)，已跳过: %s", url)
                        return None
                    raise FileNotFoundError(f"Binance Vision 归档不存在 (404): {url}")
                resp.raise_for_status()
            except FileNotFoundError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries:
                    sleep_s = self.retry_backoff_sec * attempt
                    logger.warning(
                        "下载失败 (%s/%s): %s | %s，%.1fs 后重试",
                        attempt,
                        self.max_retries,
                        url,
                        exc,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
        raise RuntimeError(f"下载多次重试仍失败: {url}") from last_exc

    def _should_skip(self, target_path: Path, force: bool) -> bool:
        return (not force) and self.skip_existing and target_path.exists() and target_path.stat().st_size > 0

    def _write_parquet_atomic(self, df: pd.DataFrame, target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(target_path)

    def ingest_perp_klines_month(self, year_month: str, force: bool = False) -> tuple[Path, bool]:
        out_path = self.klines_dir / f"perp_{self.symbol}_{self.interval}_{year_month}.parquet"
        if self._should_skip(out_path, force):
            logger.info("[SKIP] 永续 K 线已存在: %s", out_path)
            return out_path, False

        url = build_perp_klines_url(self.base_url, self.symbol, self.interval, year_month)
        raw_bytes = self._download_bytes(url, allow_404=False)
        assert raw_bytes is not None
        df = parse_klines_zip(raw_bytes)
        self._write_parquet_atomic(df, out_path)
        logger.info("[OK] 永续 K 线落盘: %s (%d 行)", out_path, len(df))
        return out_path, True

    def ingest_spot_klines_month(self, year_month: str, force: bool = False) -> tuple[Path, bool]:
        out_path = self.klines_dir / f"spot_{self.symbol}_{self.interval}_{year_month}.parquet"
        if self._should_skip(out_path, force):
            logger.info("[SKIP] 现货 K 线已存在: %s", out_path)
            return out_path, False

        url = build_spot_klines_url(self.base_url, self.symbol, self.interval, year_month)
        raw_bytes = self._download_bytes(url, allow_404=False)
        assert raw_bytes is not None
        df = parse_klines_zip(raw_bytes)
        self._write_parquet_atomic(df, out_path)
        logger.info("[OK] 现货 K 线落盘: %s (%d 行)", out_path, len(df))
        return out_path, True

    def ingest_funding_rate_month(self, year_month: str, force: bool = False) -> tuple[Path, bool]:
        out_path = self.oi_dir / f"funding_{self.symbol}_{year_month}.parquet"
        if self._should_skip(out_path, force):
            logger.info("[SKIP] 资金费率已存在: %s", out_path)
            return out_path, False

        url = build_funding_rate_url(self.base_url, self.symbol, year_month)
        raw_bytes = self._download_bytes(url, allow_404=False)
        assert raw_bytes is not None
        df = parse_funding_zip(raw_bytes)
        self._write_parquet_atomic(df, out_path)
        logger.info("[OK] 资金费率落盘: %s (%d 行)", out_path, len(df))
        return out_path, True

    def ingest_metrics_month(
        self, year_month: str, force: bool = False
    ) -> tuple[Path | None, bool, list[str]]:
        out_path = self.oi_dir / f"metrics_{self.symbol}_{year_month}.parquet"
        if self._should_skip(out_path, force):
            logger.info("[SKIP] 衍生品 metrics(OI) 已存在: %s", out_path)
            return out_path, False, []

        frames: list[pd.DataFrame] = []
        missing_urls: list[str] = []
        for date_str in iter_dates_in_month(year_month):
            url = build_daily_metrics_url(self.base_url, self.symbol, date_str)
            raw_bytes = self._download_bytes(url, allow_404=self.allow_missing_daily_metrics)
            if raw_bytes is None:
                missing_urls.append(url)
                continue
            frames.append(parse_metrics_zip(raw_bytes))

        if not frames:
            logger.warning("月份 %s 未获取到任何 metrics 数据。", year_month)
            return None, False, missing_urls

        df = pd.concat(frames, ignore_index=True)
        df = df.sort_values("create_time_utc").reset_index(drop=True)
        self._write_parquet_atomic(df, out_path)
        logger.info(
            "[OK] 衍生品 metrics(OI) 落盘: %s (%d 行，缺失天数: %d)",
            out_path,
            len(df),
            len(missing_urls),
        )
        return out_path, True, missing_urls

    def ingest_range(
        self,
        start_month: str,
        end_month: str,
        datasets: list[str] | None = None,
        force: bool = False,
    ) -> IngestReport:
        """按起止年月批量采集并落盘指定数据集。"""
        selected = set(datasets or ["perp_klines", "spot_klines", "funding_rate", "metrics"])
        report = IngestReport()

        for ym in iter_year_months(start_month, end_month):
            if "perp_klines" in selected:
                path, did_dl = self.ingest_perp_klines_month(ym, force=force)
                (report.downloaded if did_dl else report.skipped).append(str(path))

            if "spot_klines" in selected:
                path, did_dl = self.ingest_spot_klines_month(ym, force=force)
                (report.downloaded if did_dl else report.skipped).append(str(path))

            if "funding_rate" in selected:
                path, did_dl = self.ingest_funding_rate_month(ym, force=force)
                (report.downloaded if did_dl else report.skipped).append(str(path))

            if "metrics" in selected:
                path, did_dl, missing = self.ingest_metrics_month(ym, force=force)
                report.missing_urls.extend(missing)
                if path is not None:
                    (report.downloaded if did_dl else report.skipped).append(str(path))

        return report


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="下载 Binance Vision 历史归档至原始 Parquet")
    parser.add_argument("--config", default="configs/default_15m.yaml", help="YAML 配置文件路径")
    parser.add_argument("--base-dir", default=None, help="覆盖配置中的 base_dir（Colab Drive 路径）")
    parser.add_argument("--start-month", required=True, help="起始月份，格式 YYYY-MM")
    parser.add_argument("--end-month", required=True, help="结束月份，格式 YYYY-MM")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["perp_klines", "spot_klines", "funding_rate", "metrics"],
        choices=["perp_klines", "spot_klines", "funding_rate", "metrics"],
        help="要采集的数据集列表",
    )
    parser.add_argument("--force", action="store_true", help="强制覆盖已存在的 Parquet 文件")
    args = parser.parse_args()

    cfg = load_config(args.config, base_dir_override=args.base_dir)
    ingestor = BinanceVisionIngestor(cfg)
    report = ingestor.ingest_range(
        start_month=args.start_month,
        end_month=args.end_month,
        datasets=args.datasets,
        force=args.force,
    )
    logger.info(
        "采集完成 | 新下载: %d | 断点跳过: %d | 缺失日度URL: %d",
        len(report.downloaded),
        len(report.skipped),
        len(report.missing_urls),
    )


if __name__ == "__main__":
    main()
