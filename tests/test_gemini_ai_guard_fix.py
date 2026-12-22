import os
import unittest
from unittest.mock import MagicMock, patch
import requests

from src.crypto_bot.config import TradingConfig
from src.crypto_bot.ai_risk_guard import (
    AIRiskGuard,
    ERR_AUTHENTICATION_ERROR,
    ERR_INVALID_RESPONSE,
    ERR_MODEL_UNAVAILABLE,
    ERR_RATE_LIMITED,
    ERR_REQUEST_TIMEOUT,
    ERR_SERVICE_UNAVAILABLE,
    GEMINI_AVAILABLE,
    GEMINI_TEMP_UNAVAILABLE,
    STATE_API_ERROR,
    STATE_APPROVED,
    STATE_REJECTED,
)
from src.crypto_bot.predictor import SignalPrediction


def _dummy_signal() -> SignalPrediction:
    return SignalPrediction(
        signal_id="SIG-BTCUSDT-TEST-LONG",
        timestamp_utc="2026-12-22 10:00:00 UTC",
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
        model_version="test-model",
    )


def _mock_resp(status_code: int, json_data: dict | None = None, text: str = "", headers: dict | None = None):
    m = MagicMock()
    m.status_code = status_code
    m.text = text
    m.headers = headers or {}
    if json_data is not None:
        m.json.return_value = json_data
    else:
        m.json.side_effect = ValueError("No JSON")
    return m


class TestGeminiAIRiskGuardFix(unittest.TestCase):
    def test_config_default_and_env_override_gemini_model(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = TradingConfig()
            self.assertEqual(cfg.gemini_model, "gemini-3.5-flash-lite")
            self.assertFalse(cfg.ai_guard_allow_skip_by_config)
        with patch.dict(os.environ, {"GEMINI_MODEL": "custom-gemini-model"}, clear=True):
            cfg = TradingConfig()
            self.assertEqual(cfg.gemini_model, "custom-gemini-model")

    @patch("src.crypto_bot.ai_risk_guard.requests.post")
    def test_successful_approval(self, mock_post):
        guard = AIRiskGuard(api_key="test-key", max_retries=0, require_news=False)
        guard._fetch_crypto_headlines = MagicMock(return_value=(["BTC steady"], True))
        mock_post.return_value = _mock_resp(
            200,
            {"candidates": [{"content": {"parts": [{"text": '{"decision":"APPROVE","risk_multiplier":1.0,"reason":"Aligned"}'}]}}]},
        )
        verdict = guard.evaluate_trade(_dummy_signal(), {}, now_ts=1000)
        self.assertTrue(verdict.approved)
        self.assertEqual(verdict.decision, STATE_APPROVED)
        self.assertEqual(verdict.model_used, "gemini-3.5-flash-lite")

    @patch("src.crypto_bot.ai_risk_guard.requests.post")
    def test_http_200_with_ai_veto_blocks_trade(self, mock_post):
        guard = AIRiskGuard(api_key="test-key", max_retries=0, require_news=False)
        guard._fetch_crypto_headlines = MagicMock(return_value=(["Exchange hack"], True))
        mock_post.return_value = _mock_resp(
            200,
            {"candidates": [{"content": {"parts": [{"text": '{"decision":"VETO","risk_multiplier":0.0,"reason":"Hack risk"}'}]}}]},
        )
        verdict = guard.evaluate_trade(_dummy_signal(), {}, now_ts=1000)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.decision, STATE_REJECTED)
        self.assertEqual(verdict.risk_multiplier, 0.0)

    @patch("src.crypto_bot.ai_risk_guard.requests.post")
    def test_invalid_model_response_fails_closed(self, mock_post):
        guard = AIRiskGuard(api_key="test-key", max_retries=0, require_news=False)
        guard._fetch_crypto_headlines = MagicMock(return_value=([], True))
        mock_post.return_value = _mock_resp(
            200,
            {"candidates": [{"content": {"parts": [{"text": "not-json"}]}}]},
        )
        verdict = guard.evaluate_trade(_dummy_signal(), {}, now_ts=1000)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.decision, STATE_API_ERROR)
        self.assertEqual(verdict.error_category, ERR_INVALID_RESPONSE)

    @patch("src.crypto_bot.ai_risk_guard.requests.post")
    def test_model_unavailable_404_classification(self, mock_post):
        guard = AIRiskGuard(api_key="test-key", max_retries=0, require_news=False)
        guard._fetch_crypto_headlines = MagicMock(return_value=([], True))
        mock_post.return_value = _mock_resp(
            404, text='{"error":{"code":404,"message":"Model is not found"}}'
        )
        verdict = guard.evaluate_trade(_dummy_signal(), {}, now_ts=1000)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.error_category, ERR_MODEL_UNAVAILABLE)

    @patch("src.crypto_bot.ai_risk_guard.requests.post")
    def test_invalid_api_key_401_classification(self, mock_post):
        guard = AIRiskGuard(api_key="bad-key", max_retries=0, require_news=False)
        guard._fetch_crypto_headlines = MagicMock(return_value=([], True))
        mock_post.return_value = _mock_resp(
            401, text='{"error":{"code":401,"message":"API key not valid"}}'
        )
        verdict = guard.evaluate_trade(_dummy_signal(), {}, now_ts=1000)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.error_category, ERR_AUTHENTICATION_ERROR)

    @patch("src.crypto_bot.ai_risk_guard.requests.post")
    def test_rate_limit_429_and_server_error_503(self, mock_post):
        guard = AIRiskGuard(api_key="test-key", max_retries=0, require_news=False)
        guard._fetch_crypto_headlines = MagicMock(return_value=([], True))
        mock_post.return_value = _mock_resp(429, text='{"error":{"message":"Too many requests"}}', headers={"Retry-After": "1"})
        v429 = guard.evaluate_trade(_dummy_signal(), {}, now_ts=1000)
        self.assertFalse(v429.approved)
        self.assertEqual(v429.error_category, ERR_RATE_LIMITED)

        mock_post.return_value = _mock_resp(503, text='{"error":{"message":"Service unavailable"}}')
        v503 = guard.evaluate_trade(_dummy_signal(), {}, now_ts=2000)
        self.assertFalse(v503.approved)
        self.assertEqual(v503.error_category, ERR_SERVICE_UNAVAILABLE)

    @patch("src.crypto_bot.ai_risk_guard.requests.post")
    def test_timeout_fails_closed(self, mock_post):
        guard = AIRiskGuard(api_key="test-key", max_retries=0, require_news=False)
        guard._fetch_crypto_headlines = MagicMock(return_value=([], True))
        mock_post.side_effect = requests.Timeout("Read timed out")
        verdict = guard.evaluate_trade(_dummy_signal(), {}, now_ts=1000)
        self.assertFalse(verdict.approved)
        self.assertEqual(verdict.error_category, ERR_REQUEST_TIMEOUT)

    @patch("src.crypto_bot.ai_risk_guard.requests.get")
    def test_validate_model_recovers_stale_error_state(self, mock_get):
        risk_state = {
            "gemini_api_state": GEMINI_TEMP_UNAVAILABLE,
            "gemini_cooldown_until_ts": "9999999999",
            "gemini_last_error": "API_ERROR|gemini-2.5-flash",
        }
        mock_get.return_value = _mock_resp(
            200, {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]}
        )
        guard = AIRiskGuard(api_key="test-key", model_name="gemini-3.5-flash-lite")
        ok, cat, _ = guard.validate_model_availability(risk_state=risk_state, now_ts=1000)
        self.assertTrue(ok)
        self.assertEqual(cat, "OK")
        self.assertEqual(risk_state["gemini_api_state"], GEMINI_AVAILABLE)
        self.assertEqual(risk_state["gemini_cooldown_until_ts"], "0")


if __name__ == "__main__":
    unittest.main()
