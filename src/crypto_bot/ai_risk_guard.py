from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
import requests
from .predictor import SignalPrediction

GEMINI_MODEL_CHAIN = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]

AI_GUARD_SYSTEM_PROMPT = """ROLE: CRYPTO FUTURES RISK & CATALYST GATEKEEPER
Tugas: Evaluasi apakah sinyal teknikal LightGBM aman dieksekusi atau harus di-VETO / diperkecil risikonya berdasarkan berita/katalis terkini.
Aturan:
- VETO (risk_multiplier: 0.0): Ada berita ekstrem berlawanan arah (hack, delisting, regulasi berat, flash crash, atau katalis bullish kuat saat sinyal SHORT / sebaliknya).
- REDUCE_RISK (risk_multiplier: 0.5): Sentimen campuran atau menjelang rilis makro volatil (CPI/FOMC) sehingga ukuran posisi perlu dikurangi 50%.
- APPROVE (risk_multiplier: 1.0): Berita netral atau searah dengan sinyal teknikal.
Kembalikan HANYA JSON valid:
{"decision":"APPROVE|REDUCE_RISK|VETO","risk_multiplier":1.0,"reason":"Alasan padat maks 15 kata"}"""


@dataclass
class AIGuardVerdict:
    approved: bool
    decision: str          # APPROVE | REDUCE_RISK | VETO | SKIPPED_FALLBACK
    risk_multiplier: float # 1.0 | 0.5 | 0.0
    reason: str
    model_used: str


class AIRiskGuard:
    def __init__(self, cache_ttl_seconds: int = 10800, max_ai_attempts: int = 3):
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.cache_ttl = cache_ttl_seconds  # Cache 3 jam per simbol+arah
        self.max_ai_attempts = max_ai_attempts
        self._available_models: list[str] | None = None

    def _get_model_candidates(self) -> list[str]:
        if self._available_models is not None:
            return self._available_models
        try:
            list_url = (
                "https://generativelanguage.googleapis.com/v1beta/models?key="
                + self.api_key
            )
            resp = requests.get(list_url, timeout=10)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                valid_set = {
                    m["name"].replace("models/", "")
                    for m in models
                    if "generateContent" in m.get("supportedGenerationMethods", [])
                }
                ordered = [m for m in GEMINI_MODEL_CHAIN if m in valid_set]
                if ordered:
                    self._available_models = ordered
                    return ordered
        except Exception:
            pass
        self._available_models = list(GEMINI_MODEL_CHAIN)
        return self._available_models

    def _fetch_crypto_headlines(self, symbol: str) -> list[str]:
        coin = symbol.replace("USDT", "").upper()
        query = urllib.parse.quote(f"{coin} crypto news")
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        try:
            resp = requests.get(
                rss_url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=8,
            )
            if resp.status_code != 200:
                return []
            root = ET.fromstring(resp.content)
            titles = []
            for item in root.findall(".//item")[:3]:
                t = item.find("title")
                if t is not None and t.text:
                    titles.append(t.text.rsplit(" - ", 1)[0].strip()[:110])
            return titles
        except Exception:
            return []

    def evaluate_trade(
        self,
        signal: SignalPrediction,
        risk_state: dict[str, str],
    ) -> AIGuardVerdict:
        # 1. Cek cache di RISK_STATE agar tidak memanggil Gemini berulang dalam 3 jam
        cache_key = f"ai_guard_{signal.symbol}_{signal.predicted_direction}"
        raw_cache = risk_state.get(cache_key, "")
        now_ts = int(time.time())
        if raw_cache:
            try:
                cached = json.loads(raw_cache)
                if now_ts - int(cached.get("ts", 0)) < self.cache_ttl:
                    return AIGuardVerdict(
                        approved=cached["decision"] != "VETO",
                        decision=cached["decision"],
                        risk_multiplier=float(cached["risk_multiplier"]),
                        reason=f"[Cached] {cached['reason']}",
                        model_used=cached.get("model_used", "cache"),
                    )
            except Exception:
                pass

        if not self.api_key:
            return AIGuardVerdict(
                approved=True,
                decision="SKIPPED_FALLBACK",
                risk_multiplier=1.0,
                reason="GEMINI_API_KEY kosong, lanjut dengan aturan matematis.",
                model_used="none",
            )

        headlines = self._fetch_crypto_headlines(signal.symbol)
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

        attempts = 0
        for model_name in self._get_model_candidates():
            if attempts >= self.max_ai_attempts:
                break
            attempts += 1

            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={self.api_key}"
            )
            try:
                resp = requests.post(url, json=payload, timeout=25)
                if resp.status_code == 200:
                    raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
                    data = json.loads(raw)

                    decision = str(data.get("decision", "APPROVE")).upper()
                    if decision not in ("APPROVE", "REDUCE_RISK", "VETO"):
                        decision = "APPROVE"
                    mult = 0.0 if decision == "VETO" else (0.5 if decision == "REDUCE_RISK" else 1.0)
                    reason = str(data.get("reason", "Validasi AI selesai")).strip()[:120]

                    risk_state[cache_key] = json.dumps({
                        "ts": now_ts,
                        "decision": decision,
                        "risk_multiplier": mult,
                        "reason": reason,
                        "model_used": model_name,
                    })
                    return AIGuardVerdict(
                        approved=(decision != "VETO"),
                        decision=decision,
                        risk_multiplier=mult,
                        reason=reason,
                        model_used=model_name,
                    )

                print(f"[AIRiskGuard] Percobaan {attempts}/{self.max_ai_attempts} ({model_name}) status {resp.status_code}")
            except Exception as e:
                print(f"[AIRiskGuard] Percobaan {attempts}/{self.max_ai_attempts} ({model_name}) error: {e}")

        # Fail-safe setelah 3x percobaan gagal: kurangi ukuran posisi 50% demi keamanan
        return AIGuardVerdict(
            approved=True,
            decision="SKIPPED_FALLBACK",
            risk_multiplier=0.5,
            reason=f"AI fallback ({self.max_ai_attempts}x limit/503): ukuran posisi dikurangi 50%.",
            model_used="fallback-safe",
        )