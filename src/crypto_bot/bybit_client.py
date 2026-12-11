import hashlib
import hmac
import json
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .config import LiveTradingGuardError, TradingConfig, enforce_ipv4

enforce_ipv4()


class BybitV5Client:
    """
    Adapter REST API Bybit V5 dengan isolasi environment ketat (Demo vs Live),
    tanda tangan HMAC-SHA256, dan dukungan exchange-native SL/TP.
    """

    def __init__(self, cfg: TradingConfig):
        self.cfg = cfg
        self.base_url, self.api_key, self.api_secret = cfg.validate_environment()
        self.recv_window = "10000"
        self.session = requests.Session()
        # Tambahkan User-Agent standar agar mengurangi risiko blokir WAF/CloudFront
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (compatible; QuantBot/1.0)"
        })
        retries = Retry(
            total=3,
            backoff_factor=1.0,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST"],
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retries))

    def _guard_live_safety(self) -> None:
        if self.base_url == self.cfg.bybit_live_url and not self.cfg.enable_live_trading:
            raise LiveTradingGuardError("BLOCKED: Akses ke endpoint Live ditolak oleh safety guard.")

    def _sign_request(self, timestamp_ms: str, payload_str: str) -> str:
        raw = f"{timestamp_ms}{self.api_key}{self.recv_window}{payload_str}"
        return hmac.new(
            self.api_secret.encode("utf-8"),
            raw.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def _request(self, method: str, endpoint: str, params: dict | None = None) -> dict:
        self._guard_live_safety()
        params = params or {}
        timestamp_ms = str(int(time.time() * 1000))

        if method.upper() == "GET":
            query_str = "&".join(f"{k}={v}" for k, v in sorted(params.items()) if v is not None)
            signature = self._sign_request(timestamp_ms, query_str)
            url = f"{self.base_url}{endpoint}" + (f"?{query_str}" if query_str else "")
            body = None
        else:
            body = json.dumps(params, separators=(",", ":"))
            signature = self._sign_request(timestamp_ms, body)
            url = f"{self.base_url}{endpoint}"

        headers = {
            "X-BAPI-API-KEY": self.api_key,
            "X-BAPI-SIGN": signature,
            "X-BAPI-SIGN-TYPE": "2",
            "X-BAPI-TIMESTAMP": timestamp_ms,
            "X-BAPI-RECV-WINDOW": self.recv_window,
            "Content-Type": "application/json",
        }

        resp = self.session.request(method.upper(), url, headers=headers, data=body, timeout=15)

        # 1. Cek jika HTTP status bukan 200 (misal 403 Geo-block/WAF dari GitHub Actions)
        if resp.status_code != 200:
            snippet = resp.text.strip().replace("\n", " ")[:300]
            raise RuntimeError(
                f"Bybit HTTP {resp.status_code} [{endpoint}] (url={self.base_url}): {snippet}"
            )

        # 2. Tangkap error parsing JSON dan tampilkan isi mentah responsnya
        try:
            data = resp.json()
        except requests.exceptions.JSONDecodeError as exc:
            snippet = resp.text.strip().replace("\n", " ")[:300]
            raise RuntimeError(
                f"Bybit Non-JSON Response [{endpoint}] HTTP {resp.status_code}: {snippet}"
            ) from exc

        if data.get("retCode") != 0:
            raise RuntimeError(
                f"Bybit API Error [{endpoint}] retCode={data.get('retCode')}: {data.get('retMsg')}"
            )
        return data.get("result", {})