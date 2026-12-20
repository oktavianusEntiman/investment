import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch
import requests

sys.path.insert(0, os.path.abspath("src"))

from crypto_bot.ai_risk_guard import (
    AIRiskGuard,
    ERR_AUTHENTICATION_ERROR,
    ERR_INVALID_RESPONSE,
    ERR_QUOTA_EXHAUSTED,
    ERR_RATE_LIMITED,
    ERR_REQUEST_TIMEOUT,
    ERR_SERVICE_UNAVAILABLE,
    GEMINI_AUTH_ERROR,
    GEMINI_AVAILABLE,
    GEMINI_QUOTA_EXHAUSTED,
    GEMINI_RATE_LIMITED,
    GEMINI_TEMP_UNAVAILABLE,
    STATE_API_ERROR,
    STATE_APPROVED,
)
from crypto_bot.predictor import SignalPrediction


def _sig() -> SignalPrediction:
    return SignalPrediction(
        signal_id="SIG-BTCUSDT-202612201900-LONG",
        timestamp_utc="2026-12-20 19:00:00 UTC",
        symbol="BTCUSDT",
        timeframe="1h",
        current_price=95000.0,
        prob_up=72.0,
        prob_down=28.0,
        predicted_direction="LONG",
        trend_classification="UPTREND",
        market_regime="TRENDING_LOW_VOL",
        signal_strength="STRONG",
        confidence_score=44.0,
        recommended_entry=95000.0,
        stop_loss=94000.0,
        take_profit=97000.0,
        risk_reward=2.0,
        atr_14=800.0,
        rsi_14=56.0,
        vol_ratio=1.2,
        rank_score=55.0,
        model_version="test-v1",
    )


def _mock_resp(status_code: int, payload: dict | str, headers: dict | None = None) -> MagicMock:
    m = MagicMock()
    m.status_code = status_code
    m.headers = headers or {}
    if isinstance(payload, dict):
        m.text = json.dumps(payload)
        m.json.return_value = payload
    else:
        m.text = payload
        m.json.side_effect = ValueError("not json")
    return m


def _ok_gemini_resp(decision: str = "APPROVE", reason: str = "Safe") -> MagicMock:
    return _mock_resp(200, {
        "candidates": [{"content": {"parts": [{"text": json.dumps({"decision": decision, "risk_multiplier": 1.0, "reason": reason})}]}}]
    })


@patch.object(AIRiskGuard, "_fetch_crypto_headlines", return_value=(["BTC steady"], True))
class TestGeminiResilience(unittest.TestCase):
    def _guard(self, **kwargs) -> AIRiskGuard:
        defaults = dict(
            api_key="SUPER_SECRET_GEMINI_KEY_12345",
            max_retries=2,
            initial_backoff_seconds=1.0,
            max_backoff_seconds=10.0,
            request_timeout_seconds=5,
            cooldown_seconds=300,
            max_total_duration_seconds=30.0,
            model_name="gemini-2.5-flash",
        )
        defaults.update(kwargs)
        return AIRiskGuard(**defaults)

    @patch("crypto_bot.ai_risk_guard.time.sleep")
    @patch("crypto_bot.ai_risk_guard.requests.post")
    def test_429_rate_limit_retries_with_retry_after_and_sets_cooldown(self, mock_post, mock_sleep, _mock_news):
        mock_post.return_value = _mock_resp(
            429,
            {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Rate limit exceeded"}},
            headers={"Retry-After": "3"},
        )
        state = {"trading_status": "ACTIVE", "circuit_breaker_tripped": "false"}
        v = self._guard().evaluate_trade(_sig(), state, now_ts=1000)

        self.assertFalse(v.approved)
        self.assertEqual(v.decision, STATE_API_ERROR)
        self.assertEqual(v.error_category, ERR_RATE_LIMITED)
        self.assertEqual(v.gemini_state, GEMINI_RATE_LIMITED)
        self.assertEqual(v.alert_event, "GEMINI_RATE_LIMITED")
        self.assertEqual(mock_post.call_count, 3)  # 1 + 2 retries
        mock_sleep.assert_called_with(3.0)
        self.assertEqual(state["gemini_cooldown_until_ts"], "1300")
        self.assertEqual(state["trading_status"], "ACTIVE")  # tidak menyentuh CB

    @patch("crypto_bot.ai_risk_guard.time.sleep")
    @patch("crypto_bot.ai_risk_guard.requests.post")
    def test_429_quota_exhausted_does_not_retry(self, mock_post, mock_sleep, _mock_news):
        mock_post.return_value = _mock_resp(
            429,
            {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "You exceeded your current quota, check billing."}},
        )
        state: dict[str, str] = {}
        v = self._guard().evaluate_trade(_sig(), state, now_ts=1000)

        self.assertFalse(v.approved)
        self.assertEqual(v.error_category, ERR_QUOTA_EXHAUSTED)
        self.assertEqual(v.gemini_state, GEMINI_QUOTA_EXHAUSTED)
        self.assertEqual(v.alert_event, "GEMINI_QUOTA_EXHAUSTED")
        self.assertEqual(mock_post.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("crypto_bot.ai_risk_guard.time.sleep")
    @patch("crypto_bot.ai_risk_guard.requests.post")
    def test_503_retries_bounded_and_sets_temp_unavailable(self, mock_post, _mock_sleep, _mock_news):
        mock_post.return_value = _mock_resp(503, {"error": {"message": "Service unavailable"}})
        state: dict[str, str] = {}
        v = self._guard(max_retries=1).evaluate_trade(_sig(), state, now_ts=1000)

        self.assertFalse(v.approved)
        self.assertEqual(v.error_category, ERR_SERVICE_UNAVAILABLE)
        self.assertEqual(v.gemini_state, GEMINI_TEMP_UNAVAILABLE)
        self.assertEqual(mock_post.call_count, 2)

    @patch("crypto_bot.ai_risk_guard.time.sleep")
    @patch("crypto_bot.ai_risk_guard.requests.post", side_effect=requests.Timeout("timed out"))
    def test_timeout_classified_and_fails_closed(self, mock_post, _mock_sleep, _mock_news):
        state: dict[str, str] = {}
        v = self._guard(max_retries=1).evaluate_trade(_sig(), state, now_ts=1000)
        self.assertFalse(v.approved)
        self.assertEqual(v.error_category, ERR_REQUEST_TIMEOUT)
        self.assertEqual(mock_post.call_count, 2)

    @patch("crypto_bot.ai_risk_guard.time.sleep")
    @patch("crypto_bot.ai_risk_guard.requests.post")
    def test_invalid_api_key_does_not_retry_and_redacts_secret(self, mock_post, mock_sleep, _mock_news):
        secret = "SUPER_SECRET_GEMINI_KEY_12345"
        mock_post.return_value = _mock_resp(
            403,
            {"error": {"status": "PERMISSION_DENIED", "message": f"API key not valid: {secret}"}},
        )
        state: dict[str, str] = {}
        v = self._guard(api_key=secret).evaluate_trade(_sig(), state, now_ts=1000)

        self.assertFalse(v.approved)
        self.assertEqual(v.error_category, ERR_AUTHENTICATION_ERROR)
        self.assertEqual(v.gemini_state, GEMINI_AUTH_ERROR)
        self.assertEqual(mock_post.call_count, 1)
        mock_sleep.assert_not_called()
        self.assertNotIn(secret, v.reason)
        self.assertNotIn(secret, state.get("gemini_last_error", ""))

    @patch("crypto_bot.ai_risk_guard.requests.post")
    def test_invalid_response_fails_closed(self, mock_post, _mock_news):
        mock_post.return_value = _mock_resp(200, "not-valid-json")
        state: dict[str, str] = {}
        v = self._guard().evaluate_trade(_sig(), state, now_ts=1000)
        self.assertFalse(v.approved)
        self.assertEqual(v.error_category, ERR_INVALID_RESPONSE)

    @patch("crypto_bot.ai_risk_guard.requests.post")
    def test_cooldown_suppresses_requests_and_recovers_without_resetting_cb(self, mock_post, _mock_news):
        state = {
            "trading_status": "PAUSED",
            "circuit_breaker_tripped": "true",
            "gemini_api_state": GEMINI_RATE_LIMITED,
            "gemini_cooldown_until_ts": "1300",
        }
        # Selama cooldown: request tidak boleh dikirim
        v_blocked = self._guard().evaluate_trade(_sig(), state, now_ts=1100)
        self.assertFalse(v_blocked.approved)
        mock_post.assert_not_called()

        # Setelah cooldown berakhir dan Gemini sukses: state pulih, tetapi CB tetap PAUSED
        mock_post.return_value = _ok_gemini_resp("APPROVE", "Looks good")
        v_rec = self._guard().evaluate_trade(_sig(), state, now_ts=1301)
        self.assertTrue(v_rec.approved)
        self.assertEqual(v_rec.decision, STATE_APPROVED)
        self.assertEqual(v_rec.gemini_state, GEMINI_AVAILABLE)
        self.assertEqual(v_rec.alert_event, "GEMINI_RECOVERED")
        self.assertEqual(state["trading_status"], "PAUSED")
        self.assertEqual(state["circuit_breaker_tripped"], "true")

    @patch("crypto_bot.ai_risk_guard.requests.post")
    def test_no_duplicate_alert_event_on_same_failure_state(self, mock_post, _mock_news):
        mock_post.return_value = _mock_resp(
            429,
            {"error": {"message": "Exceeded your current quota"}},
        )
        state: dict[str, str] = {}
        guard = self._guard(max_retries=0)
        v1 = guard.evaluate_trade(_sig(), state, now_ts=1000)
        self.assertEqual(v1.alert_event, "GEMINI_QUOTA_EXHAUSTED")

        # Panggilan berikutnya saat sudah QUOTA_EXHAUSTED tidak memicu alert baru maupun request baru
        v2 = guard.evaluate_trade(_sig(), state, now_ts=1010)
        self.assertEqual(v2.alert_event, "")
        self.assertEqual(mock_post.call_count, 1)

    @patch("crypto_bot.ai_risk_guard.time.sleep")
    @patch("crypto_bot.ai_risk_guard.requests.post")
    def test_retry_after_exceeding_max_total_duration_stops_retry(self, mock_post, mock_sleep, _mock_news):
        mock_post.return_value = _mock_resp(
            429,
            {"error": {"message": "Rate limit exceeded"}},
            headers={"Retry-After": "60"},
        )
        state: dict[str, str] = {}
        # max_total_duration_seconds=5 < Retry-After (60s clamped to max_backoff=10s)
        v = self._guard(max_retries=2, max_backoff_seconds=10.0, max_total_duration_seconds=5.0).evaluate_trade(
            _sig(), state, now_ts=1000
        )
        self.assertFalse(v.approved)
        self.assertEqual(v.error_category, ERR_RATE_LIMITED)
        self.assertEqual(mock_post.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("crypto_bot.ai_risk_guard.requests.post")
    def test_gemini_state_persists_across_simulated_process_restart(self, mock_post, _mock_news):
        # Simulasi serialisasi/deserialisasi RISK_STATE Google Sheets antar proses
        mock_post.return_value = _mock_resp(
            429,
            {"error": {"message": "Exceeded your current quota"}},
        )
        persisted_sheet: dict[str, str] = {}
        guard_proc1 = self._guard(max_retries=0)
        v1 = guard_proc1.evaluate_trade(_sig(), persisted_sheet, now_ts=2000)
        self.assertFalse(v1.approved)
        self.assertEqual(v1.gemini_state, GEMINI_QUOTA_EXHAUSTED)

        # Proses baru membaca ulang state yang tersimpan (instance AIRiskGuard baru)
        reloaded_state = dict(persisted_sheet)
        guard_proc2 = self._guard(max_retries=0)
        v2 = guard_proc2.evaluate_trade(_sig(), reloaded_state, now_ts=5000)
        self.assertFalse(v2.approved)
        self.assertEqual(v2.gemini_state, GEMINI_QUOTA_EXHAUSTED)
        self.assertEqual(mock_post.call_count, 1)  # tidak ada request baru di proses ke-2

    @patch("crypto_bot.ai_risk_guard.requests.post")
    def test_auth_error_suppresses_subsequent_requests_until_explicit_reset(self, mock_post, _mock_news):
        state = {"gemini_api_state": GEMINI_AUTH_ERROR, "gemini_cooldown_until_ts": "0"}
        v = self._guard().evaluate_trade(_sig(), state, now_ts=999999)
        self.assertFalse(v.approved)
        self.assertEqual(v.gemini_state, GEMINI_AUTH_ERROR)
        mock_post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
