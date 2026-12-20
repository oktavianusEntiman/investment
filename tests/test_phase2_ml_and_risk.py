import unittest
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from src.crypto_bot.config import TradingConfig
from src.crypto_bot.learning_engine import (
    build_walk_forward_splits,
    evaluate_probability_calibration,
    evaluate_promotion_gate,
    parse_sheet_timestamp_to_utc,
    simulate_trades_realistic,
)
from src.crypto_bot.market_data import compute_technical_features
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
        self.assertIn("baseline_brier_score", report)
        self.assertFalse(report["applied_to_production"])
        self.assertEqual(report["sample_count"], 6)
        self.assertGreaterEqual(len(report["buckets"]), 2)
        self.assertTrue(all(b["insufficient_sample"] for b in report["buckets"]))

    def test_simulate_trades_realistic_conservative_sl_and_costs(self):
        ts = pd.date_range("2026-12-01", periods=6, freq="1h", tz="UTC")
        # Sinyal bar 0 (0.80) -> entry next-bar open di bar 1.
        # Bar 1 touches both SL (98.8) and TP (102.0) -> must assume SL hit first,
        # lalu next eligible bar adalah bar 2 (0.50 / NEUTRAL) -> hanya 1 trade (no overlap).
        df = pd.DataFrame({
            "timestamp_utc": ts,
            "symbol": ["BTCUSDT"] * 6,
            "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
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
        self.assertEqual(res["trades"], 1)
        self.assertLess(res["net_expectancy_r"], 0.0)
        self.assertIn("BTCUSDT", res["by_symbol"])
        self.assertEqual(res["assumptions"]["entry_reference"], "next_bar_open")
        self.assertFalse(res["assumptions"]["funding_is_historical_exchange_data"])


    def test_horizon_label_alignment_24h_72h_120h_and_missing_candle(self):
        ts = pd.date_range("2026-11-01", periods=160, freq="1h", tz="UTC")
        closes = np.linspace(100.0, 259.0, 160)
        df = pd.DataFrame({
            "timestamp_utc": ts,
            "open": closes,
            "high": closes + 1.0,
            "low": closes - 1.0,
            "close": closes,
            "volume": np.full(160, 1000.0),
        })
        # Add duplicate timestamp to verify deduplication
        df_dup = pd.concat([df, df.iloc[[10]]], ignore_index=True)

        for horizon in (24, 72, 120):
            feat = compute_technical_features(df_dup, horizon_hours=horizon)
            self.assertEqual(len(feat), 160)
            self.assertTrue(feat["target"].iloc[-horizon:].isna().all())
            self.assertEqual(float(feat["target"].iloc[0]), 1.0)

        # Drop candle at index 72 -> row 0 must have NaN target for 72h horizon
        df_gap = df.drop(index=72).reset_index(drop=True)
        feat_gap = compute_technical_features(df_gap, horizon_hours=72)
        self.assertTrue(pd.isna(feat_gap["target"].iloc[0]))

    def test_promotion_gate_rejects_insufficient_or_weak_evidence(self):
        weak_metrics = {
            "walk_forward_windows": 1,
            "trades": 12,
            "net_expectancy_r": -0.05,
            "profit_factor": 0.92,
            "max_drawdown_r": 25.0,
            "brier_score": 0.27,
            "roc_auc": 0.49,
        }
        approved, reasons = evaluate_promotion_gate(weak_metrics, self.cfg, min_trades=30, min_windows=2)
        self.assertFalse(approved)
        self.assertGreaterEqual(len(reasons), 5)

        strong_metrics = {
            "walk_forward_windows": 3,
            "trades": 45,
            "net_expectancy_r": 0.22,
            "profit_factor": 1.38,
            "max_drawdown_r": 6.5,
            "brier_score": 0.23,
            "roc_auc": 0.56,
        }
        approved_ok, reasons_ok = evaluate_promotion_gate(strong_metrics, self.cfg, min_trades=30, min_windows=2)
        self.assertTrue(approved_ok)
        self.assertEqual(reasons_ok, [])

        nan_metrics = dict(strong_metrics, brier_score=float("nan"))
        approved_nan, reasons_nan = evaluate_promotion_gate(nan_metrics, self.cfg, min_trades=30, min_windows=2)
        self.assertFalse(approved_nan)
        self.assertTrue(any("brier_score" in r for r in reasons_nan))

        none_metrics = dict(strong_metrics, roc_auc=None)
        approved_none, reasons_none = evaluate_promotion_gate(none_metrics, self.cfg, min_trades=30, min_windows=2)
        self.assertFalse(approved_none)
        self.assertTrue(any("roc_auc" in r for r in reasons_none))



if __name__ == "__main__":
    unittest.main()
