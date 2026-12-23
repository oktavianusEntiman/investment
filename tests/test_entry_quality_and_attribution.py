import unittest
from unittest.mock import MagicMock
import numpy as np
import pandas as pd

from src.crypto_bot.config import TradingConfig
from src.crypto_bot.predictor import CryptoPredictor, FEATURE_COLUMNS
from src.crypto_bot.risk_manager import CB_PAUSED, RiskManager
from src.quant_crypto_enhance import _infer_closing_reason


def _make_df(
    n: int = 80,
    ema_cross: float = 0.0,
    htf_trend: float = 0.0,
    ret_1: float = 0.0,
    atr_pct: float = 0.01,
    bb_width: float = 0.03,
    bullish_candle: bool = False,
    bearish_candle: bool = False,
    shock_last_atr: bool = False,
) -> pd.DataFrame:
    ts = pd.date_range("2026-12-20 00:00:00", periods=n, freq="h", tz="UTC")
    data = {col: np.zeros(n) for col in FEATURE_COLUMNS}
    data["ema_cross"] = np.full(n, ema_cross)
    data["htf_4h_trend"] = np.full(n, htf_trend)
    data["ret_1"] = np.full(n, 0.001)
    data["ret_1"][-1] = ret_1
    data["atr_pct"] = np.full(n, atr_pct)
    if shock_last_atr:
        data["atr_pct"][-1] = atr_pct * 3.0
    data["bb_width"] = np.full(n, bb_width)
    data["rsi_14"] = np.full(n, 50.0)
    data["vol_ratio"] = np.full(n, 1.0)

    df = pd.DataFrame(data)
    df["timestamp_utc"] = ts.strftime("%Y-%m-%d %H:%M:%S UTC")
    df["close"] = np.full(n, 100.0)
    df["open"] = np.full(n, 100.0)
    df["high"] = np.full(n, 101.0)
    df["low"] = np.full(n, 99.0)
    df["atr_14"] = np.full(n, 1.0)

    if bullish_candle:
        df.loc[n - 1, "open"] = 98.0
        df.loc[n - 1, "low"] = 97.9
        df.loc[n - 1, "close"] = 100.0
        df.loc[n - 1, "high"] = 100.1
    elif bearish_candle:
        df.loc[n - 1, "open"] = 102.0
        df.loc[n - 1, "high"] = 102.1
        df.loc[n - 1, "close"] = 100.0
        df.loc[n - 1, "low"] = 99.9
    return df


class _FixedProbModel:
    def __init__(self, prob_up: float):
        self.prob_up = prob_up

    def predict_proba(self, X):
        return np.array([[1.0 - self.prob_up, self.prob_up]])


class TestEntryQualityAndAttribution(unittest.TestCase):
    def _predictor(self, prob_up: float) -> CryptoPredictor:
        p = CryptoPredictor(TradingConfig(), registry_path="nonexistent_registry.json")
        p.active_model = _FixedProbModel(prob_up)
        p.model_version = "test-model"
        return p

    def test_short_blocked_in_sideways_with_bullish_momentum(self):
        p = self._predictor(prob_up=0.20)
        df = _make_df(ema_cross=0.001, htf_trend=-0.001)  # SIDEWAYS, tapi momentum 1H naik
        sig = p.predict_symbol("BTCUSDT", df)
        self.assertEqual(sig.trend_classification, "SIDEWAYS")
        self.assertEqual(sig.predicted_direction, "NEUTRAL")

    def test_long_blocked_in_sideways_with_bearish_momentum(self):
        p = self._predictor(prob_up=0.80)
        df = _make_df(ema_cross=-0.001, htf_trend=0.001)  # SIDEWAYS, tapi momentum 1H turun
        sig = p.predict_symbol("BTCUSDT", df)
        self.assertEqual(sig.trend_classification, "SIDEWAYS")
        self.assertEqual(sig.predicted_direction, "NEUTRAL")

    def test_short_blocked_on_bullish_impulse_candle(self):
        p = self._predictor(prob_up=0.20)
        df = _make_df(ema_cross=-0.003, htf_trend=-0.002, ret_1=0.015, atr_pct=0.01, bullish_candle=True)
        sig = p.predict_symbol("ETHUSDT", df)
        self.assertEqual(sig.predicted_direction, "NEUTRAL")

    def test_high_volatility_shock_blocks_entry(self):
        p = self._predictor(prob_up=0.80)
        df = _make_df(ema_cross=0.003, htf_trend=0.002, atr_pct=0.005, shock_last_atr=True)
        sig = p.predict_symbol("SOLUSDT", df)
        self.assertEqual(sig.predicted_direction, "NEUTRAL")

    def test_probability_calibration_and_edge_confidence(self):
        p = self._predictor(prob_up=0.80)
        cal = MagicMock()
        cal.predict_proba.return_value = np.array([[0.30, 0.70]])
        p.active_calibrator = cal
        df = _make_df(ema_cross=0.003, htf_trend=0.002)
        sig = p.predict_symbol("BTCUSDT", df)
        self.assertEqual(sig.prob_up, 70.0)
        self.assertEqual(sig.confidence_score, 40.0)  # |70-50|/50*100
        self.assertEqual(sig.signal_strength, "STRONG")

    def test_pause_reason_no_nesting_and_stable_state_version(self):
        mgr = RiskManager(TradingConfig())
        state = {
            "trading_status": CB_PAUSED,
            "circuit_breaker_tripped": "true",
            "pause_reason": "CONSECUTIVE LOSSES LIMIT (3x berturut-turut).",
            "state_version": "5",
        }
        tripped, reason = mgr.evaluate_circuit_breaker(1000.0, state, [])
        self.assertTrue(tripped)
        next_state = mgr.transition_circuit_breaker_state(state, tripped, reason)
        self.assertEqual(next_state["pause_reason"], "CONSECUTIVE LOSSES LIMIT (3x berturut-turut).")
        self.assertEqual(next_state["state_version"], "5")
        self.assertEqual(next_state["trading_status"], CB_PAUSED)

    def test_exit_reason_attribution_from_exchange_evidence(self):
        r1, _, _ = _infer_closing_reason({"orderLinkId": "emrg-123"}, None, 100.0)
        self.assertEqual(r1, "EMERGENCY_CLOSE")

        r2, _, _ = _infer_closing_reason({"orderLinkId": "timeexit-123"}, None, 100.0)
        self.assertEqual(r2, "TIME_EXIT")

        r3, sl, tp = _infer_closing_reason(
            {"orderLinkId": "aiq-123", "execType": "Trade"},
            {"Stop_Loss": "99.0", "Take_Profit": "105.0"},
            99.05,
        )
        self.assertEqual(r3, "STOP_LOSS")
        self.assertEqual(sl, "99.0")
        self.assertEqual(tp, "105.0")

        r4, _, _ = _infer_closing_reason({"orderLinkId": "aiq-999", "execType": "Trade"}, None, 100.0)
        self.assertEqual(r4, "EXCHANGE_TRADE_UNATTRIBUTED")


if __name__ == "__main__":
    unittest.main()
