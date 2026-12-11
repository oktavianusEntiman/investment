from datetime import datetime, timezone
import hashlib
import time
from .bybit_client import BybitV5Client
from .config import UTC, TradingConfig
from .predictor import SignalPrediction
from .risk_manager import RiskApproval, RiskManager
from .sheets_storage import SheetsStorage


class ExecutionEngine:
    """
    Mesin eksekusi & rekonsiliasi order/posisi pada Bybit V5:
    - Idempotent orderLinkId (mencegah duplicate order saat timeout/retry)
    - Verifikasi fill & pemasangan exchange-native SL/TP
    - Penutupan otomatis posisi yang melewati MAX_HOLDING_TIME_HOURS (4 jam)
    """

    def __init__(self, cfg: TradingConfig, client: BybitV5Client, storage: SheetsStorage):
        self.cfg = cfg
        self.client = client
        self.storage = storage
        self.risk_mgr = RiskManager(cfg)

    def _build_order_link_id(self, signal_id: str) -> str:
        # Bybit V5 membatasi orderLinkId maksimal 36 karakter
        digest = hashlib.sha256(signal_id.encode("utf-8")).hexdigest()[:24]
        return f"aiq-{digest}"

    def reconcile_positions_and_time_exits(self) -> tuple[list[dict], list[str], list[dict]]:
        """
        Memeriksa seluruh posisi aktif di Bybit:
        1. Mendeteksi posisi tanpa SL/TP (unprotected).
        2. Menutup posisi yang sudah melewati batas waktu tahan (4 jam).
        3. Mengembalikan snapshot posisi untuk dicatat ke POSITION_HISTORY.
        """
        positions = self.client.get_open_positions()
        unprotected: list[str] = []
        time_closed_events: list[dict] = []
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        max_hold_ms = self.cfg.max_holding_time_hours * 3600 * 1000

        remaining_positions: list[dict] = []
        for pos in positions:
            symbol = pos.get("symbol", "")
            side = pos.get("side", "")
            size = str(pos.get("size", "0"))
            sl = float(pos.get("stopLoss") or 0.0)
            tp = float(pos.get("takeProfit") or 0.0)
            created_ms = int(pos.get("createdTime") or now_ms)

            if sl <= 0 or tp <= 0:
                unprotected.append(symbol)

            # Time-based exit: tutup jika sudah melewati 4 jam
            if (now_ms - created_ms) >= max_hold_ms:
                close_link_id = self._build_order_link_id(f"TIMEEXIT-{symbol}-{created_ms}")
                try:
                    self.client.close_position_market(symbol, side, size, close_link_id)
                    time_closed_events.append({
                        "symbol": symbol,
                        "side": side,
                        "qty": size,
                        "reason": f"Max holding time ({self.cfg.max_holding_time_hours}h) reached",
                    })
                    continue
                except Exception as e:
                    print(f"[Error] Gagal menutup posisi time-exit {symbol}: {e}")

            remaining_positions.append(pos)

        return remaining_positions, unprotected, time_closed_events

    def execute_signal(
        self,
        signal: SignalPrediction,
        approval: RiskApproval,
    ) -> dict:
        """
        Mengeksekusi order dengan proteksi idempotensi:
        Jika request timeout, sistem memeriksa orderLinkId & posisi aktual sebelum bertindak.
        """
        order_link_id = self._build_order_link_id(signal.signal_id)
        side = "Buy" if signal.predicted_direction == "LONG" else "Sell"

        # Cek apakah orderLinkId ini sudah pernah ada di Bybit
        existing_order = self.client.get_order_by_link_id(signal.symbol, order_link_id)
        if existing_order:
            return {
                "executed": False,
                "status": f"SKIP_EXISTING_ORDER ({existing_order.get('orderStatus')})",
                "order_link_id": order_link_id,
            }

        self.client.set_leverage(signal.symbol, approval.leverage)

        try:
            res = self.client.place_order_with_sl_tp(
                symbol=signal.symbol,
                side=side,
                qty=approval.quantity_str,
                order_link_id=order_link_id,
                stop_loss=approval.stop_loss_str,
                take_profit=approval.take_profit_str,
                order_type="Market",
            )
            order_id = res.get("orderId", "")
        except Exception as e:
            # Timeout / network error: jangan langsung resend, cek orderLinkId dulu
            time.sleep(2)
            recovered = self.client.get_order_by_link_id(signal.symbol, order_link_id)
            if not recovered:
                return {
                    "executed": False,
                    "status": f"ORDER_FAILED: {str(e)}",
                    "order_link_id": order_link_id,
                }
            order_id = recovered.get("orderId", "")

        # Verifikasi status fill & posisi aktual di Bybit
        time.sleep(1.5)
        order_detail = self.client.get_order_by_link_id(signal.symbol, order_link_id) or {}
        order_status = order_detail.get("orderStatus", "Unknown")
        avg_price = float(order_detail.get("avgPrice") or signal.recommended_entry)

        open_pos = self.client.get_open_positions(signal.symbol)
        if not open_pos:
            return {
                "executed": False,
                "status": f"NOT_FILLED ({order_status})",
                "order_id": order_id,
                "order_link_id": order_link_id,
            }

        pos = open_pos[0]
        # Pastikan exchange-native SL/TP benar-benar aktif di posisi
        if float(pos.get("stopLoss") or 0.0) <= 0 or float(pos.get("takeProfit") or 0.0) <= 0:
            self.client.set_trading_stop(
                symbol=signal.symbol,
                stop_loss=approval.stop_loss_str,
                take_profit=approval.take_profit_str,
            )

        now_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.storage.append_unique_rows(
            "ORDER_HISTORY",
            [[
                order_id or order_link_id,
                order_link_id,
                signal.signal_id,
                signal.symbol,
                side,
                "Market",
                approval.quantity_str,
                avg_price,
                approval.stop_loss_str,
                approval.take_profit_str,
                order_status,
                now_utc,
            ]],
            id_col_index=1,
        )

        return {
            "executed": True,
            "status": "FILLED",
            "order_id": order_id,
            "order_link_id": order_link_id,
            "symbol": signal.symbol,
            "direction": signal.predicted_direction,
            "entry_price": avg_price,
            "quantity": approval.quantity_str,
            "leverage": approval.leverage,
            "stop_loss": approval.stop_loss_str,
            "take_profit": approval.take_profit_str,
            "estimated_risk_usd": approval.estimated_risk_usd,
        }