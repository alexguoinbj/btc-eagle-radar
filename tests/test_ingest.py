"""Phase 1 单元测试：配置契约、Binance Vision 采集（Mock）、UTC 标准化与金十 Schema 校验。"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.config import load_config, validate_config
from src.ingest.binance_ingest import (
    BinanceVisionIngestor,
    build_daily_metrics_url,
    build_funding_rate_url,
    build_perp_klines_url,
    build_spot_klines_url,
    iter_dates_in_month,
    iter_year_months,
    normalize_epoch_to_utc,
    parse_funding_zip,
    parse_klines_zip,
    parse_metrics_zip,
)
from src.ingest.jin10_ingest import (
    JIN10_REQUIRED_COLUMNS,
    import_jin10_file,
    load_jin10_raw,
    validate_jin10_dataframe,
)


def _make_zip(csv_name: str, csv_content: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_name, csv_content.encode("utf-8"))
    return buf.getvalue()


def _make_mock_response(status_code: int = 200, content: bytes = b"") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    resp.raise_for_status = MagicMock()
    return resp


def test_default_config_and_contracts() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default_15m.yaml"
    cfg = load_config(cfg_path)
    assert cfg["time"]["interval"] == "15m"
    assert cfg["time"]["context_length"] == 4096
    assert cfg["time"]["prediction_length"] == 16
    assert cfg["chronos3"]["use_text"] is False

    # 禁止 1m
    bad_cfg = load_config(cfg_path)
    bad_cfg["time"]["interval"] = "1m"
    with pytest.raises(ValueError, match="1m"):
        validate_config(bad_cfg)

    # context_length 必须为 patch_size=16 的整数倍
    bad_ctx = load_config(cfg_path)
    bad_ctx["time"]["context_length"] = 4090
    with pytest.raises(ValueError, match="整数倍"):
        validate_config(bad_ctx)

    # 强制关闭 text 引导
    bad_text = load_config(cfg_path)
    bad_text["chronos3"]["use_text"] = True
    with pytest.raises(ValueError, match="use_text"):
        validate_config(bad_text)


def test_binance_vision_url_builders() -> None:
    base = "https://data.binance.vision"
    assert (
        build_perp_klines_url(base, "BTCUSDT", "15m", "2025-01")
        == "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/15m/BTCUSDT-15m-2025-01.zip"
    )
    assert (
        build_spot_klines_url(base, "BTCUSDT", "15m", "2025-01")
        == "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/15m/BTCUSDT-15m-2025-01.zip"
    )
    assert (
        build_funding_rate_url(base, "BTCUSDT", "2025-01")
        == "https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2025-01.zip"
    )
    assert (
        build_daily_metrics_url(base, "BTCUSDT", "2025-01-15")
        == "https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2025-01-15.zip"
    )
    assert iter_year_months("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]
    assert len(iter_dates_in_month("2025-02")) == 28


def test_parse_klines_zip_header_and_no_header_and_us_ms_utc() -> None:
    # 1. 带表头 + 13 位毫秒时间戳（永续常见格式）
    csv_with_header = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
        "taker_buy_volume,taker_buy_quote_volume,ignore\n"
        "1735689600000,93500.0,93600.0,93400.0,93550.0,120.5,1735690499999,11270000.0,1500,65.2,6098000.0,0\n"
    )
    df_perp = parse_klines_zip(_make_zip("BTCUSDT-15m-2025-01.csv", csv_with_header))
    assert len(df_perp) == 1
    assert df_perp["open_time_utc"].iloc[0] == pd.Timestamp("2025-01-01 00:00:00+00:00")
    assert df_perp["close_time_utc"].iloc[0] == pd.Timestamp("2025-01-01 00:14:59.999000+00:00")
    assert df_perp["taker_buy_volume"].iloc[0] == pytest.approx(65.2)

    # 2. 无表头 + 16 位微秒时间戳（2025 起现货常见格式）
    csv_no_header_us = (
        "1735689600000000,93480.0,93580.0,93380.0,93530.0,80.0,1735690499999999,7482400.0,900,40.0,3741200.0,0\n"
    )
    df_spot = parse_klines_zip(_make_zip("BTCUSDT-15m-2025-01.csv", csv_no_header_us))
    assert len(df_spot) == 1
    assert df_spot["open_time_utc"].iloc[0] == pd.Timestamp("2025-01-01 00:00:00+00:00")
    assert df_spot["close_time_utc"].iloc[0].year == 2025
    assert str(df_spot["open_time_utc"].dt.tz) == "UTC"


def test_parse_funding_and_metrics_zip() -> None:
    funding_csv = (
        "calc_time,funding_interval_hours,last_funding_rate\n"
        "1735689600000,8,0.00010000\n"
    )
    df_fund = parse_funding_zip(_make_zip("BTCUSDT-fundingRate-2025-01.csv", funding_csv))
    assert df_fund["calc_time_utc"].iloc[0] == pd.Timestamp("2025-01-01 00:00:00+00:00")
    assert df_fund["last_funding_rate"].iloc[0] == pytest.approx(0.0001)

    metrics_csv = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2025-01-01 00:05:00,BTCUSDT,81234.5,7600000000.0,1.12,1.05,1.30,0.98\n"
    )
    df_metrics = parse_metrics_zip(_make_zip("BTCUSDT-metrics-2025-01-01.csv", metrics_csv))
    assert df_metrics["create_time_utc"].iloc[0] == pd.Timestamp("2025-01-01 00:05:00+00:00")
    assert df_metrics["sum_open_interest"].iloc[0] == pytest.approx(81234.5)


def test_ingestor_download_and_skip_existing(tmp_path: Path) -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default_15m.yaml"
    cfg = load_config(cfg_path, base_dir_override=str(tmp_path))

    perp_zip = _make_zip(
        "perp.csv",
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
        "taker_buy_volume,taker_buy_quote_volume,ignore\n"
        "1735689600000,93500,93600,93400,93550,100,1735690499999,9355000,1000,55,5145250,0\n",
    )
    spot_zip = _make_zip(
        "spot.csv",
        "1735689600000000,93490,93590,93390,93540,90,1735690499999999,8418600,800,45,4209300,0\n",
    )
    funding_zip = _make_zip(
        "funding.csv",
        "calc_time,funding_interval_hours,last_funding_rate\n"
        "1735689600000,8,0.0001\n",
    )
    metrics_zip = _make_zip(
        "metrics.csv",
        "create_time,symbol,sum_open_interest,sum_open_interest_value\n"
        "2025-01-01 00:05:00,BTCUSDT,80000.0,7500000000.0\n",
    )

    session = MagicMock()

    def _fake_get(url: str, timeout: int = 30) -> MagicMock:
        if "/futures/um/monthly/klines/" in url:
            return _make_mock_response(200, perp_zip)
        if "/spot/monthly/klines/" in url:
            return _make_mock_response(200, spot_zip)
        if "/fundingRate/" in url:
            return _make_mock_response(200, funding_zip)
        if "/daily/metrics/" in url:
            if url.endswith("2025-01-01.zip"):
                return _make_mock_response(200, metrics_zip)
            return _make_mock_response(404, b"")
        return _make_mock_response(404, b"")

    session.get.side_effect = _fake_get

    ingestor = BinanceVisionIngestor(cfg, session=session)
    report1 = ingestor.ingest_range("2025-01", "2025-01")
    assert len(report1.downloaded) == 4
    assert len(report1.skipped) == 0
    assert len(report1.missing_urls) == 30  # 2025-01 共 31 天，仅 mock 了 01-01

    first_call_count = session.get.call_count
    assert first_call_count == 3 + 31

    # 二次运行应触发断点跳过，不再发起网络请求
    report2 = ingestor.ingest_range("2025-01", "2025-01")
    assert len(report2.downloaded) == 0
    assert len(report2.skipped) == 4
    assert session.get.call_count == first_call_count


def test_jin10_schema_validation_and_graceful_degrade(tmp_path: Path) -> None:
    # 1. 空目录优雅降级
    empty_dir = tmp_path / "jin10_raw"
    df_empty, available = load_jin10_raw(empty_dir, graceful_degrade=True)
    assert available is False
    assert df_empty.empty
    assert list(df_empty.columns) == JIN10_REQUIRED_COLUMNS

    # 2. 正常 JSONL 导入与 UTC 标准化（物理分离 event_time 与 published_at）
    jsonl_path = tmp_path / "sample_jin10.jsonl"
    records = [
        {
            "scraped_at": "2025-01-10T13:30:06Z",
            "event_time": "2025-01-10T13:30:00Z",
            "published_at": "2025-01-10T13:30:05Z",
            "importance_star": 5,
            "is_red": True,
            "actual": 256.0,
            "consensus": 160.0,
            "previous": 212.0,
            "raw_text": "美国12月季调后非农就业人口(万人) 公布25.6 预期16 前值21.2",
        }
    ]
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")

    out_parquet = empty_dir / "jin10_2025-01.parquet"
    imported = import_jin10_file(jsonl_path, output_path=out_parquet)
    assert len(imported) == 1
    assert imported["event_time"].iloc[0] == pd.Timestamp("2025-01-10 13:30:00+00:00")
    assert imported["published_at"].iloc[0] == pd.Timestamp("2025-01-10 13:30:05+00:00")
    assert bool(imported["is_red"].iloc[0]) is True

    loaded, available_after = load_jin10_raw(empty_dir, graceful_degrade=True)
    assert available_after is True
    assert len(loaded) == 1

    # 3. 缺失必填列应抛出 ValueError
    bad_df = pd.DataFrame([{"raw_text": "缺少字段"}])
    with pytest.raises(ValueError, match="缺少必填字段"):
        validate_jin10_dataframe(bad_df)


def test_normalize_epoch_to_utc_units() -> None:
    s_sec = pd.Series([1735689600])
    s_ms = pd.Series([1735689600000])
    s_us = pd.Series([1735689600000000])
    expected = pd.Timestamp("2025-01-01 00:00:00+00:00")
    assert normalize_epoch_to_utc(s_sec).iloc[0] == expected
    assert normalize_epoch_to_utc(s_ms).iloc[0] == expected
    assert normalize_epoch_to_utc(s_us).iloc[0] == expected
