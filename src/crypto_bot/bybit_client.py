import hashlib
import hmac
import json
import time
import requests
from requests.adapters import HTTPAdapter
import os
from urllib3.util.retry import Retry
from .config import ALLOWED_DEMO_ENDPOINTS, LiveTradingGuardError, TradingConfig, enforce_ipv4

enforce_ipv4()


class BybitV5Client:
    """
    Adapter REST API Bybit V5 dengan isolasi environment ketat (Demo vs Live),
    validasi allowlist sebelum setiap order path, tanda tangan HMAC-SHA256,
    dan dukungan exchange-native SL/TP serta reduce-only emergency close.
    """

    def __init__(self, cfg: TradingConfig):
        self.cfg = cfg
        self.base_url, self.api_key, self.api_secret = cfg.validate_environment()
        self.recv_window = "10000"
        self.session = requests.Session()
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
        allowed_demo_urls = {"https://api-demo.bybit.com"}
        extra_allowlist = os.getenv("BYBIT_DEMO_ALLOWLIST", "").strip()
        if extra_allowlist:
            for item in extra_allowlist.split(","):
                cleaned = item.strip().rstrip("/")
                if cleaned.startswith("https://"):
                    allowed_demo_urls.add(cleaned)

        base_url = self.base_url.rstrip("/")

        blocked_hosts = ("api.bybit.com", "api-testnet.bybit.com")
        if any(h in base_url for h in blocked_hosts):
            raise LiveTradingGuardError(
                f"BLOCKED: Endpoint live/testnet dilarang di mode Demo Trading ({base_url})."
            )

        if base_url not in allowed_demo_urls:
            raise LiveTradingGuardError(
                f"BLOCKED: Endpoint {base_url} tidak ada dalam allowlist Demo Trading."
            )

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

        if resp.status_code != 200:
            snippet = resp.text.strip().replace("\n", " ")[:300]
            raise RuntimeError(
                f"Bybit HTTP {resp.status_code} [{endpoint}] (url={self.base_url}): {snippet}"
            )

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

    # --- ACCOUNT & INSTRUMENT INFO ---
    def get_usdt_wallet_balance(self) -> dict[str, float]:
        """
        Memisahkan field saldo dan margin Bybit V5 UNIFIED secara eksplisit.
        Tidak pernah mengganti available_margin dengan wallet_balance secara diam-diam.
        """
        res = self._request("GET", "/v5/account/wallet-balance", {"accountType": "UNIFIED", "coin": "USDT"})
        account_list = res.get("list", [])
        if not account_list:
            return {
                "equity": 0.0,
                "wallet_balance": 0.0,
                "available_margin": 0.0,
                "available_to_withdraw": 0.0,
                "initial_margin": 0.0,
                "maintenance_margin": 0.0,
                "unrealized_pnl": 0.0,
            }

        account = account_list[0]
        total_equity = float(account.get("totalEquity") or 0.0)
        total_avail = float(account.get("totalAvailableBalance") or 0.0)
        total_im = float(account.get("totalInitialMargin") or 0.0)
        total_mm = float(account.get("totalMaintenanceMargin") or 0.0)

        for c in account.get("coin", []):
            if c.get("coin") == "USDT":
                equity = float(c.get("equity") or total_equity)
                wallet_bal = float(c.get("walletBalance") or 0.0)
                avail_withdraw = float(c.get("availableToWithdraw") or 0.0)
                im = float(c.get("totalPositionIM") or total_im)
                mm = float(c.get("totalPositionMM") or total_mm)
                upnl = float(c.get("unrealisedPnl") or 0.0)
                available_margin = total_avail if total_avail > 0 else avail_withdraw
                return {
                    "equity": equity,
                    "wallet_balance": wallet_bal,
                    "available_margin": available_margin,
                    "available_to_withdraw": avail_withdraw,
                    "initial_margin": im,
                    "maintenance_margin": mm,
                    "unrealized_pnl": upnl,
                }

        return {
            "equity": total_equity,
            "wallet_balance": 0.0,
            "available_margin": total_avail,
            "available_to_withdraw": total_avail,
            "initial_margin": total_im,
            "maintenance_margin": total_mm,
            "unrealized_pnl": 0.0,
        }

    def get_instrument_rules(self, symbol: str) -> dict[str, float]:
        res = self._request("GET", "/v5/market/instruments-info", {"category": "linear", "symbol": symbol})
        info = res.get("list", [{}])[0]
        lot = info.get("lotSizeFilter", {})
        price_filter = info.get("priceFilter", {})
        return {
            "qty_step": float(lot.get("qtyStep", 0.001)),
            "min_order_qty": float(lot.get("minOrderQty", 0.001)),
            "max_order_qty": float(lot.get("maxOrderQty", 100000)),
            "min_notional_value": float(lot.get("minNotionalValue", 5.0)),
            "tick_size": float(price_filter.get("tickSize", 0.01)),
        }

    # --- POSITIONS & LEVERAGE ---
    def get_open_positions(self, symbol: str | None = None) -> list[dict]:
        params = {"category": "linear", "settleCoin": "USDT"}
        if symbol:
            params["symbol"] = symbol
        res = self._request("GET", "/v5/position/list", params)
        active = []
        for p in res.get("list", []):
            size = float(p.get("size") or 0.0)
            if size > 0:
                active.append(p)
        return active

    def set_leverage(self, symbol: str, leverage: int) -> None:
        lev_str = str(leverage)
        try:
            self._request(
                "POST",
                "/v5/position/set-leverage",
                {
                    "category": "linear",
                    "symbol": symbol,
                    "buyLeverage": lev_str,
                    "sellLeverage": lev_str,
                },
            )
        except RuntimeError as e:
            # retCode 110043 = leverage tidak berubah (sudah sesuai)
            if "110043" not in str(e):
                raise

    # --- ORDER EXECUTION & RECONCILIATION ---
    def place_order_with_sl_tp(
        self,
        symbol: str,
        side: str,               # "Buy" atau "Sell"
        qty: str,
        order_link_id: str,
        stop_loss: str,
        take_profit: str,
        order_type: str = "Market",
        price: str | None = None,
        reduce_only: bool = False,
        position_idx: int = 0,
    ) -> dict:
        self._guard_live_safety()
        if not self.cfg.allow_order_execution and not reduce_only:
            raise LiveTradingGuardError("BLOCKED: ALLOW_ORDER_EXECUTION=false untuk order pembukaan posisi.")
        payload = {
            "category": "linear",
            "symbol": symbol,
            "side": side,
            "orderType": order_type,
            "qty": qty,
            "orderLinkId": order_link_id,
            "timeInForce": "GTC" if order_type == "Limit" else "IOC",
            "reduceOnly": reduce_only,
            "positionIdx": position_idx,
            "tpslMode": "Full",
            "stopLoss": stop_loss,
            "takeProfit": take_profit,
            "slTriggerBy": "MarkPrice",
            "tpTriggerBy": "LastPrice",
        }
        if order_type == "Limit" and price:
            payload["price"] = price
        return self._request("POST", "/v5/order/create", payload)

    def set_trading_stop(
        self,
        symbol: str,
        stop_loss: str = "",
        take_profit: str = "",
        position_idx: int = 0,
    ) -> dict:
        """Memasang atau memperbaiki SL/TP pada posisi yang sudah terbuka (proteksi wajib)."""
        self._guard_live_safety()
        payload = {
            "category": "linear",
            "symbol": symbol,
            "tpslMode": "Full",
            "slTriggerBy": "MarkPrice",
            "tpTriggerBy": "LastPrice",
            "positionIdx": position_idx,
        }
        if stop_loss:
            payload["stopLoss"] = stop_loss
        if take_profit:
            payload["takeProfit"] = take_profit
        return self._request("POST", "/v5/position/trading-stop", payload)

    def close_position_market(
        self,
        symbol: str,
        current_side: str,
        qty: str,
        order_link_id: str,
        position_idx: int = 0,
    ) -> dict:
        """Menutup posisi secara reduce-only Market dengan positionIdx eksplisit."""
        self._guard_live_safety()
        if current_side not in ("Buy", "Sell"):
            raise ValueError(f"Side posisi tidak valid untuk close: {current_side}")
        close_side = "Sell" if current_side == "Buy" else "Buy"
        return self._request(
            "POST",
            "/v5/order/create",
            {
                "category": "linear",
                "symbol": symbol,
                "side": close_side,
                "orderType": "Market",
                "qty": qty,
                "orderLinkId": order_link_id,
                "reduceOnly": True,
                "positionIdx": position_idx,
            },
        )

    def get_order_by_link_id(self, symbol: str, order_link_id: str) -> dict | None:
        """Dipakai saat timeout atau rekonsiliasi untuk mencegah duplicate order."""
        realtime = self._request(
            "GET",
            "/v5/order/realtime",
            {"category": "linear", "symbol": symbol, "orderLinkId": order_link_id},
        ).get("list", [])
        if realtime:
            return realtime[0]

        history = self._request(
            "GET",
            "/v5/order/history",
            {"category": "linear", "symbol": symbol, "orderLinkId": order_link_id},
        ).get("list", [])
        return history[0] if history else None

    def get_closed_pnl(self, symbol: str | None = None, limit: int = 20) -> list[dict]:
        params = {"category": "linear", "limit": limit}
        if symbol:
            params["symbol"] = symbol
        return self._request("GET", "/v5/position/closed-pnl", params).get("list", [])
