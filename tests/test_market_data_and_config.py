import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.crypto_bot.config import TradingConfig
from src.crypto_bot.market_data import compute_technical_features, validate_ohlcv_dataframe


def _make_sample_ohlcv(n: int = 80, start_ms: int = 1_700_000_000_000) -> pd.DataFrame:
    interval_ms = 60 * 60 * 1000
    rows = []
    price = 100.0
    for i in range(n):
        ts = start_ms + i * interval_ms
        open_p = price
        close_p = price + (0.5 if i % 2 == 0 else -0.3)
        high_p = max(open_p, close_p) + 0.4
        low_p = min(open_p, close_p) - 0.4
        rows.append([ts, open_p, high_p, low_p, close_p, 1000.0 + i, 100000.0])
        price = close_p
    return pd.DataFrame(
        rows,
        columns=["start_ms", "open", "high", "low", "close", "volume", "turnover"],
    )


class TestConfigAndMarketData(unittest.TestCase):
    def test_bybit_demo_url_evaluated_dynamically(self):
        with patch.dict(os.environ, {"BYBIT_DEMO_URL": "https://proxy.example.workers.dev/"}):
            cfg = TradingConfig()
            self.assertEqual(cfg.bybit_demo_url, "https://proxy.example.workers.dev")

    def test_validate_ohlcv_filters_duplicates_and_bad_rows(self):
        df = _make_sample_ohlcv(70)
        # Tambah 1 duplikat dan 1 row invalid (high < low)
        dup = df.iloc[[5]].copy()
        bad = df.iloc[[10]].copy()
        bad["start_ms"] = int(df.iloc[-1]["start_ms"]) + (60 * 60 * 1000)
        bad["high"] = 1.0
        bad["low"] = 999.0
        combined = pd.concat([df, dup, bad], ignore_index=True)

        now_ms = int(df.iloc[-1]["start_ms"]) + (60 * 60 * 1000) + 1000
        clean, err, quality = validate_ohlcv_dataframe(combined, "BTCUSDT", "60", now_ms=now_ms)
        self.assertIsNone(err)
        self.assertIsNotNone(clean)
        self.assertEqual(quality["duplicates_removed"], 1)
        self.assertEqual(quality["invalid_ohlc_removed"], 1)
        self.assertTrue(quality["volume_available"])

    def test_validate_ohlcv_rejects_stale_data(self):
        df = _make_sample_ohlcv(70)
        stale_now_ms = int(df.iloc[-1]["start_ms"]) + (5 * 60 * 60 * 1000)
        clean, err, quality = validate_ohlcv_dataframe(df, "BTCUSDT", "60", now_ms=stale_now_ms)
        self.assertIsNone(clean)
        self.assertEqual(quality["status"], "STALE")
        self.assertIn("Stale data", err or "")

    def test_compute_technical_features_target_nan_on_last_3_rows(self):
        ts = pd.date_range("2026-12-01", periods=100, freq="1h", tz="UTC")
        closes = np.linspace(100.0, 150.0, 100)
        df = pd.DataFrame({
            "timestamp_utc": ts,
            "open": closes,
            "high": closes + 1.0,
            "low": closes - 1.0,
            "close": closes,
            "volume": np.full(100, 1000.0),
        })
        feat = compute_technical_features(df, horizon_hours=72)
        self.assertTrue(feat["target"].iloc[-72:].isna().all())
        self.assertTrue(feat["target"].iloc[:-72].notna().all())
        self.assertTrue(set(feat["target"].dropna().unique()).issubset({0.0, 1.0}))


if __name__ == "__main__":
    unittest.main()
