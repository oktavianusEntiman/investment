import unittest
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from src.crypto_bot.config import TradingConfig
from src.crypto_bot.learning_engine import (
    build_walk_forward_splits,
    evaluate_probability_calibration,
    parse_sheet_timestamp_to_utc,
    simulate_trades_realistic,
)
from src.crypto_bot.predictor import SignalPrediction
from src.crypto_bot.risk_manager import RiskManager


def _sample_signal(direction="SHORT", trend="UPTREND", regime="TRENDING_HIGH_VOL") -> SignalPrediction:
    entry = 100.0
    sl = 102.0 if direction == "SHORT" else 98.0
    tp = 96.0 if direction == "SHORT" else 104.0
    return SignalPrediction(
        signal_id="SIG-XRPUSDT-202612180300-SHORT",
        timestamp_utc="2026-12-18 03:00:00 UTC",
        symbol="XRPUSDT",
        timeframe="1h",
        current_price=entry,
        prob_up=30.0 if direction == "SHORT" else 70.0,
        prob_down=70.0 if direction == "SHORT" else 30.0,
        predicted_direction=direction,
        trend_classification=trend,
        market_regime=regime,
        signal_strength="STRONG",
        confidence_score=40.0,
        recommended_entry=entry,
        stop_loss=sl,
        take_profit=tp,
        risk_reward=2.0,
        atr_14=1.5,
        rsi_14=45.0,
        vol_ratio=1.2,
        rank_score=50.0,
        model_version="test-model",
    )


class TestPhase2MLAndRisk(unittest.TestCase):
    def setUp(self):
        self.cfg = TradingConfig(block_high_vol_chop=True, require_trend_alignment=True)
        self.rm = RiskManager(self.cfg)
        self.wallet = {"equity": 10000.0, "available_to_withdraw": 10000.0, "wallet_balance": 10000.0}
        self.rules = {
            "tick_size": 0.01,
            "qty_step": 0.1,
            "min_order_qty": 0.1,
            "min_notional_value": 5.0,
        }

    def test_parse_sheet_timestamp_supports_wib_and_utc(self):
        dt_wib = parse_sheet_timestamp_to_utc("2026-12-18 03:03:41 WIB")
        dt_utc = parse_sheet_timestamp_to_utc("2026-12-17 20:03:41 UTC")
        self.assertEqual(dt_wib, datetime(2026, 12, 17, 20, 3, 41, tzinfo=timezone.utc))
        self.assertEqual(dt_wib, dt_utc)

    def test_risk_manager_blocks_high_vol_chop(self):
        sig = _sample_signal(direction="SHORT", trend="SIDEWAYS", regime="HIGH_VOL_CHOP")
        res = self.rm.validate_and_size_trade(sig, self.wallet, [], self.rules, set())
        self.assertFalse(res.approved)
        self.assertIn("HIGH_VOL_CHOP", res.reason)

    def test_risk_manager_blocks_counter_trend_short_in_uptrend(self):
        sig = _sample_signal(direction="SHORT", trend="UPTREND", regime="TRENDING_HIGH_VOL")
        res = self.rm.validate_and_size_trade(sig, self.wallet, [], self.rules, set())
        self.assertFalse(res.approved)
        self.assertIn("UPTREND", res.reason)

    def test_risk_manager_approves_aligned_trend_signal(self):
        sig = _sample_signal(direction="SHORT", trend="DOWNTREND", regime="TRENDING_LOW_VOL")
        res = self.rm.validate_and_size_trade(sig, self.wallet, [], self.rules, set())
        self.assertTrue(res.approved)
        self.assertGreater(res.quantity_float, 0.0)

    def test_build_walk_forward_splits_chronological_and_purged(self):
        ts = pd.date_range("2026-12-01", periods=100, freq="1h", tz="UTC")
        df = pd.DataFrame({"timestamp_utc": ts, "close": np.linspace(100, 120, 100)})
        splits = build_walk_forward_splits(df, n_splits=3, train_ratio_start=0.5, purge_hours=4)
        self.assertEqual(len(splits), 3)
        for train_df, val_df in splits:
            gap_hours = (val_df["timestamp_utc"].min() - train_df["timestamp_utc"].max()).total_seconds() / 3600.0
            self.assertGreaterEqual(gap_hours, 4.0)

    def test_evaluate_probability_calibration_reports_brier_and_buckets(self):
        y_true = np.array([0, 0, 1, 1, 1, 0])
        probs = np.array([0.1, 0.2, 0.8, 0.9, 0.7, 0.3])
        report = evaluate_probability_calibration(y_true, probs, n_bins=5)
        self.assertLess(report["brier_score"], 0.1)
        self.assertEqual(report["sample_count"], 6)
        self.assertGreaterEqual(len(report["buckets"]), 2)

    def test_simulate_trades_realistic_conservative_sl_and_costs(self):
        ts = pd.date_range("2026-12-01", periods=6, freq="1h", tz="UTC")
        # Bar 1 touches both SL (98.8) and TP (102.0) -> must assume SL hit first
        df = pd.DataFrame({
            "timestamp_utc": ts,
            "symbol": ["BTCUSDT"] * 6,
            "close": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "high": [100.0, 105.0, 100.0, 100.0, 100.0, 100.0],
            "low": [100.0, 95.0, 100.0, 100.0, 100.0, 100.0],
            "atr_14": [1.0] * 6,
        })
        probs = np.array([0.80, 0.80, 0.50, 0.50, 0.50, 0.50])
        res = simulate_trades_realistic(
            df,
            probs,
            horizon_bars=3,
            long_threshold=0.62,
            short_threshold=0.38,
            fee_bps_per_side=5.5,
            slippage_bps_per_side=3.0,
            funding_bps_per_8h=1.0,
        )
        self.assertEqual(res["trades"], 2)
        self.assertLess(res["net_expectancy_r"], 0.0)
        self.assertIn("BTCUSDT", res["by_symbol"])


if __name__ == "__main__":
    unittest.main()
