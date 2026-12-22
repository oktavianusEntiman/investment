from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import random
import re
import time
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
import requests
from .logging_config import get_logger
from .predictor import SignalPrediction

logger = get_logger("crypto_bot.ai_risk_guard")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

AI_GUARD_SYSTEM_PROMPT = """ROLE: CRYPTO FUTURES RISK & CATALYST GATEKEEPER
Tugas: Evaluasi apakah sinyal teknikal LightGBM aman dieksekusi atau harus di-VETO / diperkecil risikonya berdasarkan berita/katalis terkini.
Aturan:
- VETO (risk_multiplier: 0.0): Ada berita ekstrem berlawanan arah (hack, delisting, regulasi berat, flash crash, atau katalis bullish kuat saat sinyal SHORT / sebaliknya).
- REDUCE_RISK (risk_multiplier: 0.5): Sentimen campuran atau menjelang rilis makro volatil (CPI/FOMC) sehingga ukuran posisi perlu dikurangi 50%.
- APPROVE (risk_multiplier: 1.0): Berita netral atau searah dengan sinyal teknikal.
Kembalikan HANYA JSON valid:
{"decision":"APPROVE|REDUCE_RISK|VETO","risk_multiplier":1.0,"reason":"Alasan padat maks 15 kata"}"""

# State eksplisit AI Risk Guard
STATE_APPROVED = "APPROVED"
STATE_REJECTED = "REJECTED"
STATE_NEWS_UNAVAILABLE = "NEWS_UNAVAILABLE"
STATE_API_ERROR = "API_ERROR"
STATE_SKIPPED_BY_CONFIG = "SKIPPED_BY_CONFIGURATION"

# Kategori error terstruktur Gemini API
ERR_MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
ERR_RATE_LIMITED = "RATE_LIMITED"
ERR_QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
ERR_SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
ERR_REQUEST_TIMEOUT = "REQUEST_TIMEOUT"
ERR_AUTHENTICATION_ERROR = "AUTHENTICATION_ERROR"
ERR_INVALID_RESPONSE = "INVALID_RESPONSE"
ERR_NETWORK_ERROR = "NETWORK_ERROR"
ERR_UNKNOWN_API_ERROR = "UNKNOWN_API_ERROR"

# State ketersediaan Gemini API (TERPISAH dari trading circuit breaker)
GEMINI_AVAILABLE = "AVAILABLE"
GEMINI_MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
GEMINI_RATE_LIMITED = "RATE_LIMITED"
GEMINI_QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
GEMINI_TEMP_UNAVAILABLE = "TEMPORARILY_UNAVAILABLE"
GEMINI_AUTH_ERROR = "AUTHENTICATION_ERROR"

_QUOTA_KEYWORDS = (
    "quota",
    "exceeded your current quota",
    "billing",
    "daily limit",
    "resource exhausted",
    "limit: 0",
)

_MODEL_ERROR_KEYWORDS = (
    "not found",
    "is not supported",
    "does not exist",
    "unknown model",
    "invalid model",
    "deprecated",
    "model_not_found",
)


def _redact_secret(text: str, secret: str) -> str:
    if not text:
        return ""
    if secret:
        return text.replace(secret, "[REDACTED]")
    return text


def _parse_retry_after(headers: dict | None, body_text: str = "") -> float | None:
    if headers:
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is not None:
            try:
                return max(0.0, float(str(raw).strip()))
            except ValueError:
                pass
    if body_text:
        m = re.search(r'"retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s"', body_text)
        if m:
            try:
                return max(0.0, float(m.group(1)))
            except ValueError:
                pass
    return None


@dataclass
class GeminiErrorInfo:
    category: str
    http_status: int | None
    error_code: str
    message: str
    retry_after_seconds: float | None
    model_name: str
    request_id: str
    timestamp_utc: str
    retryable: bool


@dataclass
class AIGuardVerdict:
    approved: bool
    decision: str          # APPROVED | REJECTED | NEWS_UNAVAILABLE | API_ERROR | SKIPPED_BY_CONFIGURATION
    risk_multiplier: float # 0.0 .. 1.0 (AI tidak pernah boleh menaikkan risk budget > 1.0)
    reason: str
    model_used: str
    error_category: str = ""
    gemini_state: str = GEMINI_AVAILABLE
    alert_event: str = ""  # GEMINI_RATE_LIMITED | GEMINI_QUOTA_EXHAUSTED | GEMINI_UNAVAILABLE | GEMINI_RECOVERED


class AIRiskGuard:
    """
    Fail-closed AI Risk & News Guard dengan:
    - Klasifikasi error terstruktur Gemini API (model unavailable, auth, rate limit, quota, timeout, 5xx, invalid response)
    - Bounded exponential backoff dengan jitter & dukungan Retry-After
    - Validasi konektivitas & kemampuan generateContent model
    - State ketersediaan & cooldown Gemini terpisah dari trading circuit breaker
    - Tidak pernah melakukan implicit approval saat gagal
    - Tidak pernah membocorkan API key ke log/pesan
    """

    def __init__(
        self,
        cache_ttl_seconds: int = 10800,
        max_ai_attempts: int | None = None,
        max_retries: int = 2,
        initial_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 15.0,
        request_timeout_seconds: int = 30,
        cooldown_seconds: int = 300,
        max_total_duration_seconds: float = 45.0,
        model_name: str | None = None,
        enabled: bool = True,
        allow_skip_by_config: bool = False,
        require_news: bool = True,
        api_key: str | None = None,
    ):
        self.api_key = (os.getenv("GEMINI_API_KEY", "") if api_key is None else api_key).strip()
        env_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        self.model_name = (model_name if model_name else env_model).strip() or DEFAULT_GEMINI_MODEL
        self.cache_ttl = cache_ttl_seconds
        self.max_retries = max_retries if max_ai_attempts is None else max(0, int(max_ai_attempts) - 1)
        self.initial_backoff_seconds = max(0.0, float(initial_backoff_seconds))
        self.max_backoff_seconds = max(0.0, float(max_backoff_seconds))
        self.request_timeout_seconds = max(1, int(request_timeout_seconds))
        self.cooldown_seconds = max(1, int(cooldown_seconds))
        self.max_total_duration_seconds = max(1.0, float(max_total_duration_seconds))
        self.enabled = enabled
        self.allow_skip_by_config = allow_skip_by_config
        self.require_news = require_news

    def _classify_http_error(
        self,
        status_code: int,
        body_text: str,
        headers: dict | None,
        request_id: str,
    ) -> GeminiErrorInfo:
        ts_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        retry_after = _parse_retry_after(headers, body_text)
        err_code = ""
        err_msg = body_text[:200]

        try:
            parsed = json.loads(body_text)
            err_obj = parsed.get("error", {}) if isinstance(parsed, dict) else {}
            err_code = str(err_obj.get("status") or err_obj.get("code") or "")
            if err_obj.get("message"):
                err_msg = str(err_obj["message"])[:200]
        except Exception:
            pass

        err_msg = _redact_secret(err_msg, self.api_key)
        lowered = f"{err_code} {err_msg}".lower()

        if status_code in (401, 403) or "api key not valid" in lowered or "unauthenticated" in lowered:
            return GeminiErrorInfo(
                ERR_AUTHENTICATION_ERROR, status_code, err_code, err_msg,
                retry_after, self.model_name, request_id, ts_iso, retryable=False,
            )

        if status_code == 404 or (
            status_code == 400 and any(k in lowered for k in _MODEL_ERROR_KEYWORDS)
        ):
            return GeminiErrorInfo(
                ERR_MODEL_UNAVAILABLE, status_code, err_code, err_msg,
                retry_after, self.model_name, request_id, ts_iso, retryable=False,
            )

        if status_code == 429:
            is_quota = any(k in lowered for k in _QUOTA_KEYWORDS) and retry_after is None
            if is_quota:
                return GeminiErrorInfo(
                    ERR_QUOTA_EXHAUSTED, status_code, err_code, err_msg,
                    retry_after, self.model_name, request_id, ts_iso, retryable=False,
                )
            return GeminiErrorInfo(
                ERR_RATE_LIMITED, status_code, err_code, err_msg,
                retry_after, self.model_name, request_id, ts_iso, retryable=True,
            )

        if status_code in (500, 502, 503, 504):
            return GeminiErrorInfo(
                ERR_SERVICE_UNAVAILABLE, status_code, err_code, err_msg,
                retry_after, self.model_name, request_id, ts_iso, retryable=True,
            )

        return GeminiErrorInfo(
            ERR_UNKNOWN_API_ERROR, status_code, err_code, err_msg,
            retry_after, self.model_name, request_id, ts_iso, retryable=False,
        )

    def _compute_backoff(self, attempt_index: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(self.max_backoff_seconds, max(0.0, retry_after))
        base = min(self.max_backoff_seconds, self.initial_backoff_seconds * (2 ** attempt_index))
        jitter = random.uniform(0.0, min(0.5, base * 0.25)) if base > 0 else 0.0
        return min(self.max_backoff_seconds, base + jitter)

    def _transition_gemini_state(
        self,
        risk_state: dict[str, str],
        new_state: str,
        now_ts: int,
        reason: str = "",
        cooldown_seconds: int = 0,
    ) -> str:
        prev_state = str(risk_state.get("gemini_api_state", GEMINI_AVAILABLE)).strip().upper()
        now_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        risk_state["gemini_api_state"] = new_state
        risk_state["gemini_state_updated_at_utc"] = now_iso
        risk_state["gemini_last_error"] = _redact_secret(reason, self.api_key)[:180]

        if new_state == GEMINI_AVAILABLE:
            risk_state["gemini_cooldown_until_ts"] = "0"
            risk_state["gemini_cooldown_until_utc"] = ""
            if prev_state != GEMINI_AVAILABLE:
                return "GEMINI_RECOVERED"
            return ""

        if cooldown_seconds > 0:
            until_ts = now_ts + int(cooldown_seconds)
            risk_state["gemini_cooldown_until_ts"] = str(until_ts)
            risk_state["gemini_cooldown_until_utc"] = datetime.fromtimestamp(
                until_ts, tz=timezone.utc
            ).strftime("%Y-%m-%dT%H:%M:%SZ")

        if prev_state == new_state:
            return ""

        if new_state == GEMINI_RATE_LIMITED:
            return "GEMINI_RATE_LIMITED"
        if new_state == GEMINI_QUOTA_EXHAUSTED:
            return "GEMINI_QUOTA_EXHAUSTED"
        return "GEMINI_UNAVAILABLE"

    def _check_gemini_blocked(self, risk_state: dict[str, str], now_ts: int) -> tuple[bool, str, str]:
        state = str(risk_state.get("gemini_api_state", GEMINI_AVAILABLE)).strip().upper()
        if state == GEMINI_AVAILABLE:
            return False, state, ""

        if state in (GEMINI_QUOTA_EXHAUSTED, GEMINI_AUTH_ERROR, GEMINI_MODEL_UNAVAILABLE):
            return True, state, f"Gemini diblokir ({state}); validasi/reset eksplisit diperlukan."

        try:
            until_ts = int(float(risk_state.get("gemini_cooldown_until_ts", "0") or 0))
        except ValueError:
            until_ts = 0

        if until_ts > now_ts:
            remaining = until_ts - now_ts
            return True, state, f"Gemini dalam cooldown ({state}), sisa {remaining}s."

        return False, state, ""

    def validate_model_availability(
        self,
        risk_state: dict[str, str] | None = None,
        now_ts: int | None = None,
    ) -> tuple[bool, str, str]:
        """
        Memverifikasi ketersediaan model di Gemini API serta dukungan operasi 'generateContent'.
        Jika valid dan risk_state diberikan, stale error/cooldown state di-reset ke AVAILABLE.
        Mengembalikan (ok, category_or_ok, detail_message).
        """
        ts = int(time.time()) if now_ts is None else int(now_ts)
        if not self.api_key:
            return False, ERR_AUTHENTICATION_ERROR, "GEMINI_API_KEY kosong."

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}?key={self.api_key}"
        req_id = f"gem-chk-{uuid.uuid4().hex[:8]}"
        try:
            resp = requests.get(url, timeout=self.request_timeout_seconds)
        except requests.Timeout as exc:
            return False, ERR_REQUEST_TIMEOUT, _redact_secret(str(exc), self.api_key)
        except requests.RequestException as exc:
            return False, ERR_NETWORK_ERROR, _redact_secret(str(exc), self.api_key)

        if resp.status_code != 200:
            err = self._classify_http_error(resp.status_code, resp.text or "", dict(resp.headers or {}), req_id)
            return False, err.category, err.message

        try:
            meta = resp.json()
            methods = meta.get("supportedGenerationMethods", [])
            if not isinstance(methods, list) or "generateContent" not in methods:
                return (
                    False,
                    ERR_MODEL_UNAVAILABLE,
                    f"Model {self.model_name} tidak mendukung generateContent ({methods}).",
                )
        except Exception as exc:
            return False, ERR_INVALID_RESPONSE, _redact_secret(str(exc), self.api_key)

        if risk_state is not None:
            self._transition_gemini_state(risk_state, GEMINI_AVAILABLE, ts)
        return True, "OK", f"Model {self.model_name} valid dan mendukung generateContent."

    def _fetch_crypto_headlines(self, symbol: str) -> tuple[list[str], bool]:
        coin = symbol.replace("USDT", "").upper()
        query = urllib.parse.quote(f"{coin} crypto news")
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        try:
            resp = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            if resp.status_code != 200:
                return [], False
            root = ET.fromstring(resp.content)
            titles = []
            for item in root.findall(".//item")[:3]:
                t = item.find("title")
                if t is not None and t.text:
                    titles.append(t.text.rsplit(" - ", 1)[0].strip()[:110])
            return titles, True
        except Exception:
            return [], False

    def evaluate_trade(
        self,
        signal: SignalPrediction,
        risk_state: dict[str, str],
        now_ts: int | None = None,
    ) -> AIGuardVerdict:
        ts = int(time.time()) if now_ts is None else int(now_ts)

        if not self.enabled:
            if self.allow_skip_by_config:
                return AIGuardVerdict(
                    approved=True,
                    decision=STATE_SKIPPED_BY_CONFIG,
                    risk_multiplier=1.0,
                    reason="AI Guard dinonaktifkan secara eksplisit melalui konfigurasi (allow_skip=true).",
                    model_used="config-bypass",
                )
            return AIGuardVerdict(
                approved=False,
                decision=STATE_SKIPPED_BY_CONFIG,
                risk_multiplier=0.0,
                reason="AI Guard nonaktif tetapi bypass eksplisit tidak diizinkan (fail-closed).",
                model_used="config-blocked",
            )

        if not self.api_key:
            alert = self._transition_gemini_state(
                risk_state, GEMINI_AUTH_ERROR, ts, reason="GEMINI_API_KEY kosong"
            )
            return AIGuardVerdict(
                approved=False,
                decision=STATE_API_ERROR,
                risk_multiplier=0.0,
                reason="GEMINI_API_KEY kosong; validasi risiko AI gagal (fail-closed).",
                model_used="none",
                error_category=ERR_AUTHENTICATION_ERROR,
                gemini_state=GEMINI_AUTH_ERROR,
                alert_event=alert,
            )

        blocked, cur_state, block_reason = self._check_gemini_blocked(risk_state, ts)
        if blocked:
            return AIGuardVerdict(
                approved=False,
                decision=STATE_API_ERROR,
                risk_multiplier=0.0,
                reason=block_reason,
                model_used=self.model_name,
                error_category=cur_state,
                gemini_state=cur_state,
            )

        cache_key = f"ai_guard_{signal.symbol}_{signal.predicted_direction}"
        raw_cache = risk_state.get(cache_key, "")
        if raw_cache:
            try:
                cached = json.loads(raw_cache)
                if ts - int(cached.get("ts", 0)) < self.cache_ttl:
                    c_dec = str(cached.get("decision", "")).upper()
                    c_mult = min(1.0, max(0.0, float(cached.get("risk_multiplier", 0.0))))
                    if c_dec == STATE_APPROVED and c_mult > 0.0:
                        return AIGuardVerdict(
                            approved=True,
                            decision=STATE_APPROVED,
                            risk_multiplier=c_mult,
                            reason=f"[Cached] {cached.get('reason', '')}",
                            model_used=cached.get("model_used", "cache"),
                        )
                    return AIGuardVerdict(
                        approved=False,
                        decision=c_dec if c_dec in (STATE_REJECTED, STATE_NEWS_UNAVAILABLE, STATE_API_ERROR) else STATE_REJECTED,
                        risk_multiplier=0.0,
                        reason=f"[Cached] {cached.get('reason', '')}",
                        model_used=cached.get("model_used", "cache"),
                    )
            except Exception:
                pass

        headlines, news_ok = self._fetch_crypto_headlines(signal.symbol)
        if not news_ok:
            if self.require_news:
                return AIGuardVerdict(
                    approved=False,
                    decision=STATE_NEWS_UNAVAILABLE,
                    risk_multiplier=0.0,
                    reason="Layanan berita tidak tersedia; entry ditolak (fail-closed).",
                    model_used="news-check",
                )
            news_text = "- Layanan berita tidak tersedia (require_news=false)."
        else:
            news_text = "\n".join(f"- {h}" for h in headlines) if headlines else "- Tidak ada berita besar terbaru."

        user_prompt = (
            f"Pair: {signal.symbol} | Arah: {signal.predicted_direction} ({signal.signal_strength})\n"
            f"Prob Up: {signal.prob_up}% | Regime: {signal.market_regime} | Trend: {signal.trend_classification}\n"
            f"Berita Terkini:\n{news_text}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": AI_GUARD_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 220,
                "responseMimeType": "application/json",
            },
        }
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={self.api_key}"
        )

        start_mono = time.monotonic()
        last_err: GeminiErrorInfo | None = None
        max_attempts = 1 + self.max_retries

        for attempt in range(max_attempts):
            if attempt > 0 and (time.monotonic() - start_mono) >= self.max_total_duration_seconds:
                break

            req_id = f"gem-{uuid.uuid4().hex[:8]}"
            try:
                resp = requests.post(url, json=payload, timeout=self.request_timeout_seconds)
            except requests.Timeout as exc:
                last_err = GeminiErrorInfo(
                    ERR_REQUEST_TIMEOUT, None, "TIMEOUT",
                    _redact_secret(str(exc), self.api_key), None,
                    self.model_name, req_id,
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    retryable=True,
                )
            except requests.RequestException as exc:
                last_err = GeminiErrorInfo(
                    ERR_NETWORK_ERROR, None, "NETWORK",
                    _redact_secret(str(exc), self.api_key), None,
                    self.model_name, req_id,
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    retryable=True,
                )
            else:
                if resp.status_code == 200:
                    try:
                        raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                        raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
                        data = json.loads(raw)
                        raw_decision = str(data.get("decision", "")).upper()
                        if raw_decision not in ("APPROVE", "REDUCE_RISK", "VETO"):
                            raise ValueError(f"Keputusan tidak dikenal: {raw_decision}")
                    except Exception as exc:
                        last_err = GeminiErrorInfo(
                            ERR_INVALID_RESPONSE, 200, "INVALID_JSON",
                            _redact_secret(str(exc), self.api_key), None,
                            self.model_name, req_id,
                            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            retryable=False,
                        )
                    else:
                        if raw_decision == "VETO":
                            decision, approved, mult = STATE_REJECTED, False, 0.0
                        elif raw_decision == "REDUCE_RISK":
                            decision, approved, mult = STATE_APPROVED, True, 0.5
                        else:
                            decision, approved, mult = STATE_APPROVED, True, 1.0

                        mult = min(1.0, max(0.0, mult))
                        reason = _redact_secret(str(data.get("reason", "Validasi AI selesai")).strip(), self.api_key)[:120]

                        recovery_alert = self._transition_gemini_state(risk_state, GEMINI_AVAILABLE, ts)
                        risk_state[cache_key] = json.dumps({
                            "ts": ts,
                            "decision": decision,
                            "risk_multiplier": mult,
                            "reason": reason,
                            "model_used": self.model_name,
                        })
                        return AIGuardVerdict(
                            approved=approved,
                            decision=decision,
                            risk_multiplier=mult,
                            reason=reason,
                            model_used=self.model_name,
                            gemini_state=GEMINI_AVAILABLE,
                            alert_event=recovery_alert,
                        )
                else:
                    last_err = self._classify_http_error(
                        resp.status_code, resp.text or "", dict(resp.headers or {}), req_id
                    )

            logger.warning(
                "Gemini error [%s] status=%s model=%s attempt=%d/%d req_id=%s msg=%s",
                last_err.category, last_err.http_status, last_err.model_name,
                attempt + 1, max_attempts, last_err.request_id, last_err.message,
            )

            if not last_err.retryable or attempt >= self.max_retries:
                break

            delay = self._compute_backoff(attempt, last_err.retry_after_seconds)
            if (time.monotonic() - start_mono) + delay >= self.max_total_duration_seconds:
                break
            if delay > 0:
                time.sleep(delay)

        # Fail-closed return untuk seluruh kegagalan API/timeout/invalid response
        err_cat = last_err.category if last_err else ERR_UNKNOWN_API_ERROR
        err_msg = last_err.message if last_err else "Unknown Gemini error"

        if err_cat == ERR_MODEL_UNAVAILABLE:
            next_state, cooldown = GEMINI_MODEL_UNAVAILABLE, 0
        elif err_cat == ERR_AUTHENTICATION_ERROR:
            next_state, cooldown = GEMINI_AUTH_ERROR, 0
        elif err_cat == ERR_QUOTA_EXHAUSTED:
            next_state, cooldown = GEMINI_QUOTA_EXHAUSTED, 0
        elif err_cat == ERR_RATE_LIMITED:
            next_state, cooldown = GEMINI_RATE_LIMITED, self.cooldown_seconds
        else:
            next_state, cooldown = GEMINI_TEMP_UNAVAILABLE, self.cooldown_seconds

        alert = self._transition_gemini_state(
            risk_state, next_state, ts, reason=f"{err_cat}|{self.model_name}: {err_msg}", cooldown_seconds=cooldown
        )
        return AIGuardVerdict(
            approved=False,
            decision=STATE_API_ERROR,
            risk_multiplier=0.0,
            reason=f"{err_cat}|{self.model_name}: {err_msg}",
            model_used=self.model_name,
            error_category=err_cat,
            gemini_state=next_state,
            alert_event=alert,
        )
