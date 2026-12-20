import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath("src"))

from crypto_bot.ai_risk_guard import (
    AIRiskGuard,
    STATE_API_ERROR,
    STATE_NEWS_UNAVAILABLE,
    STATE_SKIPPED_BY_CONFIG,
)
from crypto_bot.config import LiveTradingGuardError, TradingConfig
from crypto_bot.execution_engine import ExecutionEngine
from crypto_bot.predictor import SignalPrediction
from crypto_bot.risk_manager import CB_PAUSED, RiskManager
from crypto_bot.sheets_storage import SheetsStorage


def _sample_signal(symbol: str = "BTCUSDT", direction: str = "LONG") -> SignalPrediction:
    return SignalPrediction(
        signal_id=f"SIG-{symbol}-202612201200-{direction}",
        timestamp_utc="2026-12-20 12:00:00 UTC",
        symbol=symbol,
        timeframe="1h",
        current_price=95000.0,
        prob_up=70.0,
        prob_down=30.0,
        predicted_direction=direction,
        trend_classification="UPTREND",
        market_regime="TRENDING_LOW_VOL",
        signal_strength="STRONG",
        confidence_score=40.0,
        recommended_entry=95000.0,
        stop_loss=94000.0,
        take_profit=97000.0,
        risk_reward=2.0,
        atr_14=800.0,
        rsi_14=55.0,
        vol_ratio=1.2,
        rank_score=55.0,
        model_version="test-v1",
    )


class TestPhase1SafetyHardening(unittest.TestCase):
    # --- 1. Endpoint Allowlist ---
    def test_demo_mode_rejects_live_testnet_and_unknown_endpoints(self):
        for bad_url in (
            "https://api.bybit.com",
            "https://api-testnet.bybit.com",
            "https://evil-exchange.example.com",
        ):
            cfg = TradingConfig(
                trading_mode="BYBIT_DEMO",
                bybit_demo_url=bad_url,
                bybit_demo_api_key="demo_k",
                bybit_demo_api_secret="demo_s",
            )
            with self.assertRaises(LiveTradingGuardError):
                cfg.validate_environment()

    def test_demo_mode_rejects_missing_credentials(self):
        cfg = TradingConfig(
            trading_mode="BYBIT_DEMO",
            bybit_demo_url="https://api-demo.bybit.com",
            bybit_demo_api_key="",
            bybit_demo_api_secret="",
        )
        with self.assertRaises(ValueError):
            cfg.validate_environment()

    # --- 2. AI Risk Guard Fail-Closed ---
    def test_ai_guard_fails_closed_when_api_key_missing(self):
        guard = AIRiskGuard(enabled=True, allow_skip_by_config=False, api_key="")
        verdict = guard.evaluate_trade(_sample_signal(), {})
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.decision, STATE_API_ERROR)
        self.assertEqual(verdict.risk_multiplier, 0.0)

    def test_ai_guard_skipped_by_config_requires_explicit_allow_skip(self):
        guard_blocked = AIRiskGuard(enabled=False, allow_skip_by_config=False, api_key="")
        v1 = guard_blocked.evaluate_trade(_sample_signal(), {})
        self.assertFalse(v1.approved)
        self.assertEqual(v1.decision, STATE_SKIPPED_BY_CONFIG)

        guard_allowed = AIRiskGuard(enabled=False, allow_skip_by_config=True, api_key="")
        v2 = guard_allowed.evaluate_trade(_sample_signal(), {})
        self.assertTrue(v2.approved)
        self.assertEqual(v2.decision, STATE_SKIPPED_BY_CONFIG)

    @patch.object(AIRiskGuard, "_fetch_crypto_headlines", return_value=([], False))
    def test_ai_guard_rejects_when_news_unavailable(self, _mock_news):
        guard = AIRiskGuard(enabled=True, require_news=True, api_key="fake-key")
        verdict = guard.evaluate_trade(_sample_signal(), {})
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.decision, STATE_NEWS_UNAVAILABLE)

    # --- 3. Circuit Breaker Persistence & Aggregate Risk ---
    def test_circuit_breaker_does_not_auto_reset(self):
        cfg = TradingConfig()
        rm = RiskManager(cfg)
        state = {"trading_status": CB_PAUSED, "circuit_breaker_tripped": "true", "pause_reason": "Daily loss"}
        tripped, reason = rm.evaluate_circuit_breaker(1000.0, state, [])
        self.assertTrue(tripped)
        self.assertIn("PAUSED", reason)

        next_state = rm.transition_circuit_breaker_state(state, is_tripped=False, reason="OK")
        self.assertEqual(next_state["trading_status"], CB_PAUSED)
        self.assertEqual(next_state["circuit_breaker_tripped"], "true")

    def test_risk_manager_rejects_zero_available_margin_even_with_wallet_balance(self):
        cfg = TradingConfig(initial_capital=1000.0, risk_per_trade_pct=0.5)
        rm = RiskManager(cfg)
        wallet = {"equity": 1000.0, "wallet_balance": 1000.0, "available_margin": 0.0}
        rules = {"qty_step": 0.001, "min_order_qty": 0.001, "min_notional_value": 5.0, "tick_size": 0.1}
        approval = rm.validate_and_size_trade(_sample_signal(), wallet, [], rules, set())
        self.assertFalse(approval.approved)

    def test_risk_manager_enforces_aggregate_open_risk_limit(self):
        cfg = TradingConfig(initial_capital=1000.0, risk_per_trade_pct=0.5, max_aggregate_open_risk_pct=1.0)
        rm = RiskManager(cfg)
        wallet = {"equity": 1000.0, "available_margin": 800.0}
        rules = {"qty_step": 0.001, "min_order_qty": 0.001, "min_notional_value": 5.0, "tick_size": 0.1}
        # 2 posisi terbuka masing-masing risiko SL ~$4.5 -> total $9.0
        open_positions = [
            {"symbol": "ETHUSDT", "side": "Buy", "size": "0.15", "avgPrice": "3000", "markPrice": "3000", "stopLoss": "2970"},
            {"symbol": "SOLUSDT", "side": "Sell", "size": "1.5", "avgPrice": "180", "markPrice": "180", "stopLoss": "183"},
        ]
        # Posisi ke-3 BTCUSDT (~$5) akan membuat aggregate ~$14 > $10 (1.0%)
        approval = rm.validate_and_size_trade(_sample_signal("BTCUSDT", "LONG"), wallet, open_positions, rules, set())
        self.assertFalse(approval.approved)
        self.assertIn("Aggregate open risk", approval.reason)

    # --- 4. Execution Lock (Best-Effort) ---
    def test_execution_lock_acquire_conflict_expire_and_release(self):
        storage = SheetsStorage.__new__(SheetsStorage)
        db: dict[str, str] = {}
        storage.read_key_value_sheet = lambda _t: dict(db)
        storage.upsert_key_values = lambda _t, updates: db.update(updates)

        ok, msg = storage.acquire_execution_lock("owner-1", lease_seconds=60, verify_delay_seconds=0, now_ts=1000)
        self.assertTrue(ok, msg)

        # Konflik saat owner-2 mencoba acquire sebelum expired
        ok2, msg2 = storage.acquire_execution_lock("owner-2", lease_seconds=60, verify_delay_seconds=0, now_ts=1030)
        self.assertFalse(ok2)
        self.assertIn("LOCK_HELD_BY_owner-1", msg2)

        # owner-2 tidak boleh melepas lock milik owner-1
        rel2, _ = storage.release_execution_lock("owner-2")
        self.assertFalse(rel2)
        self.assertEqual(db["exec_lock_owner"], "owner-1")

        # Setelah expired, owner-2 boleh mengambil alih
        ok3, _ = storage.acquire_execution_lock("owner-2", lease_seconds=60, verify_delay_seconds=0, now_ts=1061)
        self.assertTrue(ok3)

        rel_ok, _ = storage.release_execution_lock("owner-2")
        self.assertTrue(rel_ok)
        self.assertEqual(db["exec_lock_owner"], "")

    # --- 5. Separate SL vs TP Failure Policy & Emergency Close ---
    def test_tp_missing_with_verified_sl_does_not_emergency_close(self):
        cfg = TradingConfig(sl_install_max_retries=2, emergency_close_max_retries=1)
        client = MagicMock()
        client.get_open_positions.return_value = [
            {"symbol": "BTCUSDT", "side": "Buy", "size": "0.01", "stopLoss": "94000", "takeProfit": "0", "positionIdx": 0}
        ]
        storage = MagicMock()
        engine = ExecutionEngine(cfg, client, storage)

        status, close_res = engine._ensure_position_protection("BTCUSDT", "94000", "97000", sleep_seconds=0)
        self.assertEqual(status, "SL_ONLY_TP_MISSING")
        self.assertIsNone(close_res)
        client.close_position_market.assert_not_called()

    def test_sl_missing_triggers_emergency_close_with_actual_qty_and_confirms(self):
        cfg = TradingConfig(sl_install_max_retries=1, emergency_close_max_retries=1)
        client = MagicMock()
        client.get_open_positions.side_effect = [
            # Verifikasi awal & retry: SL tetap 0
            [{"symbol": "BTCUSDT", "side": "Buy", "size": "0.007", "stopLoss": "0", "takeProfit": "97000", "positionIdx": 0, "createdTime": "123"}],
            [{"symbol": "BTCUSDT", "side": "Buy", "size": "0.007", "stopLoss": "0", "takeProfit": "97000", "positionIdx": 0, "createdTime": "123"}],
            # Di dalam emergency_close_position: posisi aktual 0.007
            [{"symbol": "BTCUSDT", "side": "Buy", "size": "0.007", "stopLoss": "0", "takeProfit": "97000", "positionIdx": 0, "createdTime": "123"}],
            # Pasca-close: kosong (terkonfirmasi tertutup)
            [],
        ]
        client.get_order_by_link_id.return_value = None
        storage = MagicMock()
        engine = ExecutionEngine(cfg, client, storage)

        status, close_res = engine._ensure_position_protection("BTCUSDT", "94000", "97000", sleep_seconds=0)
        self.assertEqual(status, "EMERGENCY_CLOSED")
        self.assertTrue(close_res["closed"])
        client.close_position_market.assert_called_once()
        call_kwargs = client.close_position_market.call_args.kwargs
        self.assertEqual(call_kwargs["qty"], "0.007")
        self.assertEqual(call_kwargs["position_idx"], 0)

    def test_emergency_close_detects_residual_position(self):
        cfg = TradingConfig(emergency_close_max_retries=1)
        client = MagicMock()
        client.get_open_positions.return_value = [
            {"symbol": "BTCUSDT", "side": "Buy", "size": "0.003", "stopLoss": "0", "positionIdx": 0, "createdTime": "456"}
        ]
        client.get_order_by_link_id.return_value = None
        storage = MagicMock()
        engine = ExecutionEngine(cfg, client, storage)

        res = engine.emergency_close_position("BTCUSDT", "test residual", sleep_seconds=0)
        self.assertFalse(res["closed"])
        self.assertAlmostEqual(res["residual_qty"], 0.003)
        self.assertIn("RESIDUAL_POSITION_REMAINING", res["status"])


if __name__ == "__main__":
    unittest.main()
