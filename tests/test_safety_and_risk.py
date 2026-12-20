import os
import sys
import unittest

sys.path.insert(0, os.path.abspath("src"))

from crypto_bot.config import LiveTradingGuardError, TradingConfig
from crypto_bot.predictor import SignalPrediction
from crypto_bot.risk_manager import RiskManager


class TestSafetyAndRisk(unittest.TestCase):
    def test_live_mode_blocked_by_default(self):
        cfg = TradingConfig(
            trading_mode="BYBIT_LIVE",
            enable_live_trading=False,
            bybit_live_api_key="live_key",
            bybit_live_api_secret="live_secret",
        )
        with self.assertRaises(LiveTradingGuardError):
            cfg.validate_environment()

    def test_live_mode_requires_explicit_approval_phrase(self):
        cfg = TradingConfig(
            trading_mode="BYBIT_LIVE",
            enable_live_trading=True,
            live_explicit_approval="",
            bybit_live_api_key="live_key",
            bybit_live_api_secret="live_secret",
        )
        with self.assertRaises(LiveTradingGuardError):
            cfg.validate_environment()

    def test_demo_mode_isolates_endpoint(self):
        cfg = TradingConfig(
            trading_mode="BYBIT_DEMO",
            bybit_demo_api_key="demo_k",
            bybit_demo_api_secret="demo_s",
        )
        url, k, s = cfg.validate_environment()
        self.assertEqual(url, "https://api-demo.bybit.com")
        self.assertEqual(k, "demo_k")

    def test_position_sizing_and_sl_tp_validation(self):
        cfg = TradingConfig(initial_capital=1000.0, risk_per_trade_pct=0.5)
        rm = RiskManager(cfg)
        sig = SignalPrediction(
            signal_id="SIG-BTCUSDT-202612111500-LONG",
            timestamp_utc="2026-12-11 08:00:00 UTC",
            symbol="BTCUSDT",
            timeframe="1h",
            current_price=95000.0,
            prob_up=68.5,
            prob_down=31.5,
            predicted_direction="LONG",
            trend_classification="UPTREND",
            market_regime="TRENDING_LOW_VOL",
            signal_strength="STRONG",
            confidence_score=37.0,
            recommended_entry=95000.0,
            stop_loss=94000.0,
            take_profit=97000.0,
            risk_reward=2.0,
            atr_14=833.3,
            rsi_14=58.0,
            vol_ratio=1.3,
            rank_score=50.0,
            model_version="test-v1",
        )
        rules = {
            "qty_step": 0.001,
            "min_order_qty": 0.001,
            "min_notional_value": 5.0,
            "tick_size": 0.1,
        }
        wallet = {"equity": 1000.0, "available_to_withdraw": 950.0}
        approval = rm.validate_and_size_trade(sig, wallet, [], rules, set())
        self.assertTrue(approval.approved)
        self.assertLessEqual(approval.estimated_risk_usd, 5.75)

    def test_circuit_breaker_trips_on_drawdown_and_unprotected(self):
        cfg = TradingConfig(max_total_drawdown_pct=10.0, max_daily_loss_pct=2.0)
        rm = RiskManager(cfg)

        tripped, _ = rm.evaluate_circuit_breaker(890.0, {"high_water_mark": "1000"}, [])
        self.assertTrue(tripped)

        tripped_unprot, _ = rm.evaluate_circuit_breaker(995.0, {"high_water_mark": "1000"}, ["ETHUSDT"])
        self.assertTrue(tripped_unprot)

    def test_reduce_risk_scaling_uses_real_risk_approval_fields(self):
        from decimal import ROUND_DOWN
        from crypto_bot.risk_manager import RiskApproval, _quantize_step

        approval = RiskApproval(
            approved=True,
            reason="APPROVED",
            quantity_str="0.010",
            quantity_float=0.010,
            entry_price_str="95000.0",
            stop_loss_str="94000.0",
            take_profit_str="97000.0",
            leverage=1,
            estimated_risk_usd=10.0,
            notional_value_usd=950.0,
        )
        multiplier = 0.5
        qty_step = 0.001
        scaled_qty_str = _quantize_step(approval.quantity_float * multiplier, qty_step, ROUND_DOWN)
        approval.quantity_str = scaled_qty_str
        approval.quantity_float = float(scaled_qty_str)
        approval.notional_value_usd = round(approval.quantity_float * float(approval.entry_price_str), 2)
        approval.estimated_risk_usd = round(approval.estimated_risk_usd * multiplier, 2)

        self.assertEqual(approval.quantity_str, "0.005")
        self.assertAlmostEqual(approval.quantity_float, 0.005)
        self.assertAlmostEqual(approval.estimated_risk_usd, 5.0)
        self.assertAlmostEqual(approval.notional_value_usd, 475.0)


if __name__ == "__main__":
    unittest.main()