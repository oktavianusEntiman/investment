import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock

from src.crypto_bot.config import TradingConfig
from src.crypto_bot.execution_engine import ExecutionEngine
from src.crypto_bot.predictor import SignalPrediction
from src.crypto_bot.readiness_gate import (
    BLOCKED,
    NOT_READY,
    READY_FOR_DEMO,
    apply_manual_recovery_approval,
    evaluate_demo_readiness,
    evaluate_model_readiness,
)
from src.crypto_bot.risk_manager import (
    CB_DEMO_ONLY_ACTIVE,
    CB_PAUSED,
    CB_RECOVERY_APPROVED,
    RiskApproval,
    RiskManager,
)


def _write_registry(tmpdir: str, active_version: str, metrics: dict, cal_exists: bool = True, cal_applied: bool = True) -> str:
    cal_path = os.path.join(tmpdir, "cal.pkl") if cal_exists else os.path.join(tmpdir, "missing_cal.pkl")
    if cal_exists:
        with open(cal_path, "wb") as f:
            f.write(b"dummy")
    reg_path = os.path.join(tmpdir, "registry.json")
    payload = {
        "active_version": active_version,
        "models": {
            active_version: {
                "validation_metrics": metrics,
                "calibrator_path": cal_path,
                "calibration_diagnostics": {"applied_to_production": cal_applied},
            }
        },
    }
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return reg_path


def _passing_metrics() -> dict:
    return {
        "walk_forward_windows": 3,
        "oos_trades": 45,
        "net_expectancy": 0.12,
        "profit_factor": 1.35,
        "max_drawdown_pct": 4.2,
        "brier_score": 0.231,
        "roc_auc": 0.56,
        "no_leakage_verified": True,
    }


def _dummy_signal() -> SignalPrediction:
    return SignalPrediction(
        signal_id="SIG-BTCUSDT-TEST-LONG",
        timestamp_utc="2026-12-23 10:00:00 UTC",
        symbol="BTCUSDT",
        timeframe="1h",
        current_price=50000.0,
        prob_up=70.0,
        prob_down=30.0,
        predicted_direction="LONG",
        trend_classification="UPTREND",
        market_regime="TRENDING_LOW_VOL",
        signal_strength="STRONG",
        confidence_score=40.0,
        recommended_entry=50000.0,
        stop_loss=49000.0,
        take_profit=52000.0,
        risk_reward=2.0,
        atr_14=500.0,
        rsi_14=55.0,
        vol_ratio=1.2,
        rank_score=70.0,
        model_version="lgbm-v20261215.1857",
    )


class TestRecoveryAndReadinessGate(unittest.TestCase):
    def test_three_consecutive_losses_trips_and_persists_cb_event(self):
        mgr = RiskManager(TradingConfig())
        state = {"trading_status": "ACTIVE", "consecutive_losses": "3", "state_version": "1"}
        tripped, reason = mgr.evaluate_circuit_breaker(1000.0, state, [])
        self.assertTrue(tripped)
        next_state = mgr.transition_circuit_breaker_state(state, tripped, reason)
        self.assertEqual(next_state["trading_status"], CB_PAUSED)
        self.assertEqual(next_state["circuit_breaker_tripped"], "true")
        self.assertTrue(bool(next_state.get("cb_event_timestamp_utc")))
        self.assertEqual(next_state["consecutive_losses"], "3")

    def test_restart_does_not_clear_paused_state(self):
        mgr = RiskManager(TradingConfig())
        persisted = {
            "trading_status": CB_PAUSED,
            "circuit_breaker_tripped": "true",
            "pause_reason": "CONSECUTIVE LOSSES LIMIT (3x berturut-turut).",
            "cb_event_timestamp_utc": "2026-12-23T01:00:00Z",
            "cb_event_reason": "CONSECUTIVE LOSSES LIMIT (3x berturut-turut).",
        }
        next_state = mgr.transition_circuit_breaker_state(persisted, is_tripped=False, reason="OK")
        self.assertEqual(next_state["trading_status"], CB_PAUSED)
        self.assertEqual(next_state["circuit_breaker_tripped"], "true")

    def test_execution_engine_blocks_entry_when_not_ready(self):
        cfg = TradingConfig(trading_mode="BYBIT_DEMO", bybit_demo_api_key="k", bybit_demo_api_secret="s")
        client = MagicMock()
        storage = MagicMock()
        engine = ExecutionEngine(cfg, client, storage)
        res = engine.execute_signal(
            _dummy_signal(),
            RiskApproval(approved=True, reason="APPROVED"),
            readiness_status=NOT_READY,
            readiness_reasons=["MODEL_ROC_AUC_FAILED_OR_MISSING:None"],
        )
        self.assertFalse(res["executed"])
        self.assertIn("BLOCKED_READINESS_GATE", res["status"])
        client.place_order_with_sl_tp.assert_not_called()

    def test_protective_exits_continue_while_entries_blocked(self):
        cfg = TradingConfig(trading_mode="BYBIT_DEMO", max_holding_time_hours=4)
        client = MagicMock()
        client.get_open_positions.return_value = [
            {"symbol": "BTCUSDT", "side": "Buy", "size": "0.1", "stopLoss": "49000", "createdTime": 1000, "positionIdx": 0}
        ]
        engine = ExecutionEngine(cfg, client, MagicMock())
        _, _, closed = engine.reconcile_positions_and_time_exits()
        self.assertEqual(len(closed), 1)
        client.close_position_market.assert_called_once()

    def test_missing_roc_auc_blocks_model_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = _passing_metrics()
            del m["roc_auc"]
            reg = _write_registry(tmp, "lgbm-v20261215.1857", m)
            rep = evaluate_model_readiness(reg, "lgbm-v20261215.1857", 10.0)
            self.assertEqual(rep.status, NOT_READY)
            self.assertFalse(rep.checks["roc_auc_ge_0_52"])

    def test_brier_score_failure_blocks_model_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = _passing_metrics()
            m["brier_score"] = 0.2509
            reg = _write_registry(tmp, "lgbm-v20261215.1857", m)
            rep = evaluate_model_readiness(reg, "lgbm-v20261215.1857", 10.0)
            self.assertEqual(rep.status, NOT_READY)
            self.assertFalse(rep.checks["brier_score_lt_0_250"])

    def test_missing_calibration_artifact_blocks_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = _write_registry(tmp, "lgbm-v20261215.1857", _passing_metrics(), cal_exists=False, cal_applied=False)
            rep = evaluate_model_readiness(reg, "lgbm-v20261215.1857", 10.0, require_calibration=True)
            self.assertEqual(rep.status, NOT_READY)
            self.assertFalse(rep.checks["calibration_artifact_valid"])

    def test_approval_does_not_bypass_model_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TradingConfig(trading_mode="BYBIT_DEMO", enable_live_trading=False)
            m = _passing_metrics()
            m["brier_score"] = 0.27
            reg = _write_registry(tmp, "lgbm-v20261215.1857", m)
            model_rep = evaluate_model_readiness(reg, "lgbm-v20261215.1857", 10.0)
            state = apply_manual_recovery_approval(
                {"trading_status": CB_PAUSED, "circuit_breaker_tripped": "true", "consecutive_losses": "3"},
                operator="kaisar",
                reason="Reviewed losses",
                trading_mode="BYBIT_DEMO",
                active_model_version="lgbm-v20261215.1857",
            )
            demo_rep = evaluate_demo_readiness(cfg, state, model_rep, True, True, True)
            self.assertEqual(demo_rep.status, NOT_READY)

    def test_stale_approval_rejected_when_conditions_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TradingConfig(trading_mode="BYBIT_DEMO", enable_live_trading=False)
            reg = _write_registry(tmp, "lgbm-v20261215.1857", _passing_metrics())
            model_rep = evaluate_model_readiness(reg, "lgbm-v20261215.1857", 10.0)
            state = apply_manual_recovery_approval(
                {"trading_status": CB_PAUSED, "circuit_breaker_tripped": "true", "consecutive_losses": "3"},
                operator="kaisar",
                reason="Reviewed losses",
                trading_mode="BYBIT_DEMO",
                active_model_version="lgbm-v20261215.1857",
            )
            state["consecutive_losses"] = "4"  # material change after approval
            demo_rep = evaluate_demo_readiness(cfg, state, model_rep, True, True, True)
            self.assertEqual(demo_rep.status, NOT_READY)
            self.assertIn("MANUAL_APPROVAL_STALE_FINGERPRINT_MISMATCH", demo_rep.reasons)

    def test_valid_approval_and_passing_gates_transition_to_demo_only_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TradingConfig(trading_mode="BYBIT_DEMO", enable_live_trading=False)
            reg = _write_registry(tmp, "lgbm-v20261215.1857", _passing_metrics())
            model_rep = evaluate_model_readiness(reg, "lgbm-v20261215.1857", 10.0)
            state = apply_manual_recovery_approval(
                {"trading_status": CB_PAUSED, "circuit_breaker_tripped": "true", "consecutive_losses": "3"},
                operator="kaisar",
                reason="Verified model & risk",
                trading_mode="BYBIT_DEMO",
                active_model_version="lgbm-v20261215.1857",
            )
            demo_rep = evaluate_demo_readiness(cfg, state, model_rep, True, True, True)
            self.assertEqual(demo_rep.status, READY_FOR_DEMO)
            next_state = RiskManager(cfg).transition_circuit_breaker_state(
                state, is_tripped=False, reason="OK", demo_readiness_status=demo_rep.status
            )
            self.assertEqual(next_state["trading_status"], CB_DEMO_ONLY_ACTIVE)

    def test_demo_readiness_blocks_live_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TradingConfig(trading_mode="BYBIT_LIVE", enable_live_trading=True)
            reg = _write_registry(tmp, "lgbm-v20261215.1857", _passing_metrics())
            model_rep = evaluate_model_readiness(reg, "lgbm-v20261215.1857", 10.0)
            demo_rep = evaluate_demo_readiness(cfg, {"trading_status": "ACTIVE"}, model_rep, True, True, True)
            self.assertEqual(demo_rep.status, BLOCKED)
            self.assertFalse(demo_rep.gates["environment"])


if __name__ == "__main__":
    unittest.main()
