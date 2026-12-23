from datetime import datetime, timezone
import hashlib
import time
from .bybit_client import BybitV5Client
from .config import UTC, TradingConfig
from .predictor import SignalPrediction
from .risk_manager import RiskApproval, RiskManager
from .sheets_storage import SheetsStorage

PROCESSING_ORDER_STATUSES = {"New", "Created", "Untriggered", "PartiallyFilled", "Active"}


class ExecutionEngine:
    """
    Mesin eksekusi & rekonsiliasi order/posisi pada Bybit V5:
    - Idempotent orderLinkId (mencegah duplicate order saat timeout/retry)
    - Kebijakan terpisah kegagalan SL vs TP
    - Emergency reduce-only close berbasis actual exchange position quantity
    - Verifikasi pasca-close & deteksi residual position
    - Penutupan otomatis posisi yang melewati MAX_HOLDING_TIME_HOURS
    """

    def __init__(self, cfg: TradingConfig, client: BybitV5Client, storage: SheetsStorage):
        self.cfg = cfg
        self.client = client
        self.storage = storage
        self.risk_mgr = RiskManager(cfg)

    def _build_order_link_id(self, seed: str, prefix: str = "aiq") -> str:
        # Bybit V5 membatasi orderLinkId maksimal 36 karakter
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]
        return f"{prefix}-{digest}"

    def _build_emergency_link_id(self, symbol: str, created_ms: int, attempt: int) -> str:
        return self._build_order_link_id(f"EMRG-{symbol}-{created_ms}-A{attempt}", prefix="emrg")

    def _verify_position_sl_tp(self, symbol: str) -> tuple[bool, bool, dict | None]:
        """
        Memeriksa status SL/TP langsung dari exchange.
        Mengembalikan (sl_verified, tp_verified, position_or_none).
        Jika posisi gagal diambil, SL dianggap tidak terverifikasi (unprotected).
        """
        try:
            positions = self.client.get_open_positions(symbol)
        except Exception:
            return False, False, None

        if not positions:
            return False, False, None

        pos = positions[0]
        try:
            sl_val = float(pos.get("stopLoss") or 0.0)
            tp_val = float(pos.get("takeProfit") or 0.0)
        except (TypeError, ValueError):
            return False, False, pos

        return sl_val > 0, tp_val > 0, pos

    def emergency_close_position(
        self,
        symbol: str,
        reason: str,
        sleep_seconds: float = 1.0,
    ) -> dict:
        """
        Menutup posisi secara darurat dengan protokol idempotensi:
        1. Ambil posisi aktual dari exchange & gunakan actual qty.
        2. Sebelum retry setelah timeout/respons tidak pasti, cek status orderLinkId sebelumnya.
        3. Validasi reduceOnly=True, positionIdx, dan side aktual.
        4. Verifikasi pasca-close untuk mendeteksi partial close / residual position.
        Tidak pernah mengklaim tertutup tanpa konfirmasi exchange.
        """
        max_retries = max(1, int(self.cfg.emergency_close_max_retries))
        last_error = ""
        last_order_link_id = ""
        last_exec_price = 0.0

        for attempt in range(1, max_retries + 1):
            positions = self.client.get_open_positions(symbol)
            if not positions:
                return {
                    "closed": True,
                    "status": "CLOSED_CONFIRMED",
                    "residual_qty": 0.0,
                    "order_link_id": last_order_link_id,
                    "exec_price": last_exec_price,
                    "reason": reason,
                }

            pos = positions[0]
            actual_qty = str(pos.get("size") or "0")
            try:
                actual_qty_f = float(actual_qty)
            except ValueError:
                actual_qty_f = 0.0

            if actual_qty_f <= 0:
                return {
                    "closed": True,
                    "status": "CLOSED_CONFIRMED",
                    "residual_qty": 0.0,
                    "order_link_id": last_order_link_id,
                    "exec_price": last_exec_price,
                    "reason": reason,
                }

            actual_side = str(pos.get("side") or "")
            if actual_side not in ("Buy", "Sell"):
                return {
                    "closed": False,
                    "status": f"INVALID_POSITION_SIDE ({actual_side})",
                    "residual_qty": actual_qty_f,
                    "order_link_id": last_order_link_id,
                    "exec_price": last_exec_price,
                    "reason": reason,
                }

            position_idx = int(pos.get("positionIdx") or 0)
            created_ms = int(pos.get("createdTime") or 0)
            emrg_link_id = self._build_emergency_link_id(symbol, created_ms, attempt)
            last_order_link_id = emrg_link_id

            # Cek order darurat sebelumnya agar tidak terjadi duplicate close
            prev_order = self.client.get_order_by_link_id(symbol, emrg_link_id)
            if prev_order:
                prev_status = str(prev_order.get("orderStatus") or "")
                last_exec_price = float(prev_order.get("avgPrice") or last_exec_price)
                if prev_status in PROCESSING_ORDER_STATUSES:
                    if sleep_seconds > 0:
                        time.sleep(sleep_seconds)
                    continue
                if prev_status == "Filled":
                    remaining = self.client.get_open_positions(symbol)
                    if not remaining:
                        return {
                            "closed": True,
                            "status": "CLOSED_CONFIRMED",
                            "residual_qty": 0.0,
                            "order_link_id": emrg_link_id,
                            "exec_price": last_exec_price,
                            "reason": reason,
                        }
                    # Masih ada residual position; lanjutkan ke attempt berikutnya dengan id baru
                    continue

            try:
                self.client.close_position_market(
                    symbol=symbol,
                    current_side=actual_side,
                    qty=actual_qty,
                    order_link_id=emrg_link_id,
                    position_idx=position_idx,
                )
            except Exception as exc:
                last_error = str(exc)
                # Timeout / error tidak pasti: cek status orderLinkId dulu sebelum retry
                recovered = self.client.get_order_by_link_id(symbol, emrg_link_id)
                if recovered:
                    last_exec_price = float(recovered.get("avgPrice") or last_exec_price)
                    prev_status = str(recovered.get("orderStatus") or "")
                    if prev_status in PROCESSING_ORDER_STATUSES:
                        if sleep_seconds > 0:
                            time.sleep(sleep_seconds)
                        continue

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

            order_detail = self.client.get_order_by_link_id(symbol, emrg_link_id) or {}
            last_exec_price = float(order_detail.get("avgPrice") or last_exec_price)

            remaining_after = self.client.get_open_positions(symbol)
            if not remaining_after:
                return {
                    "closed": True,
                    "status": "CLOSED_CONFIRMED",
                    "residual_qty": 0.0,
                    "order_link_id": emrg_link_id,
                    "exec_price": last_exec_price,
                    "reason": reason,
                }

        # Jika masih ada posisi terbuka setelah seluruh retry habis
        final_positions = self.client.get_open_positions(symbol)
        residual_qty = float(final_positions[0].get("size") or 0.0) if final_positions else 0.0
        if residual_qty <= 0:
            return {
                "closed": True,
                "status": "CLOSED_CONFIRMED",
                "residual_qty": 0.0,
                "order_link_id": last_order_link_id,
                "exec_price": last_exec_price,
                "reason": reason,
            }
        return {
            "closed": False,
            "status": f"RESIDUAL_POSITION_REMAINING ({residual_qty}) | last_error={last_error}",
            "residual_qty": residual_qty,
            "order_link_id": last_order_link_id,
            "exec_price": last_exec_price,
            "reason": reason,
        }

    def _ensure_position_protection(
        self,
        symbol: str,
        stop_loss: str,
        take_profit: str,
        position_idx: int = 0,
        sleep_seconds: float = 0.5,
    ) -> tuple[str, dict | None]:
        """
        Memastikan proteksi posisi dengan kebijakan terpisah untuk SL vs TP:
        - SL gagal / tidak dapat diverifikasi -> retry terbatas -> emergency close.
        - TP gagal tetapi SL terverifikasi -> SL_ONLY_TP_MISSING (jangan close hanya karena TP).
        - Keduanya gagal -> emergency close.
        """
        sl_ok, tp_ok, _ = self._verify_position_sl_tp(symbol)
        if sl_ok and tp_ok:
            return "PROTECTED", None

        max_retries = max(1, int(self.cfg.sl_install_max_retries))
        for _ in range(max_retries):
            if not sl_ok or not tp_ok:
                try:
                    self.client.set_trading_stop(
                        symbol=symbol,
                        stop_loss=stop_loss if not sl_ok else "",
                        take_profit=take_profit if not tp_ok else "",
                        position_idx=position_idx,
                    )
                except Exception as exc:
                    print(f"[ExecutionEngine] Retry set_trading_stop {symbol} gagal: {exc}")

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

            sl_ok, tp_ok, _ = self._verify_position_sl_tp(symbol)
            if sl_ok and tp_ok:
                return "PROTECTED", None

        # SL terverifikasi, hanya TP yang belum terpasang -> JANGAN emergency close
        if sl_ok and not tp_ok:
            return "SL_ONLY_TP_MISSING", None

        # SL gagal atau tidak dapat diverifikasi -> perlakukan sebagai unprotected -> emergency close
        close_res = self.emergency_close_position(
            symbol=symbol,
            reason="SL installation/verification failed after retries",
            sleep_seconds=sleep_seconds,
        )
        return "EMERGENCY_CLOSED" if close_res.get("closed") else "UNPROTECTED_CRITICAL", close_res

    def reconcile_positions_and_time_exits(self) -> tuple[list[dict], list[str], list[dict]]:
        """
        Memeriksa seluruh posisi aktif di Bybit:
        1. Mendeteksi posisi tanpa SL (unprotected). TP hilang dicatat terpisah.
        2. Menutup posisi yang sudah melewati batas waktu tahan (max_holding_time_hours).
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
            created_ms = int(pos.get("createdTime") or now_ms)
            position_idx = int(pos.get("positionIdx") or 0)

            if sl <= 0:
                unprotected.append(symbol)

            if (now_ms - created_ms) >= max_hold_ms:
                close_link_id = self._build_order_link_id(f"TIMEEXIT-{symbol}-{created_ms}")
                try:
                    self.client.close_position_market(symbol, side, size, close_link_id, position_idx=position_idx)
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
        readiness_status: str = "BLOCKED",
        readiness_reasons: list[str] | None = None,
    ) -> dict:
        """
        Mengeksekusi order dengan proteksi idempotensi, readiness gate, & verifikasi SL/TP terpisah.
        """
        self.cfg.validate_environment()
        if readiness_status != "READY_FOR_DEMO":
            joined = ",".join(readiness_reasons or ["READINESS_NOT_PASSED"])
            return {
                "executed": False,
                "status": f"BLOCKED_READINESS_GATE ({readiness_status}: {joined})",
                "order_link_id": "",
            }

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
        order_status = str(order_detail.get("orderStatus", "Unknown"))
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
        actual_qty = str(pos.get("size") or approval.quantity_str)
        position_idx = int(pos.get("positionIdx") or 0)

        protection_status, close_res = self._ensure_position_protection(
            symbol=signal.symbol,
            stop_loss=approval.stop_loss_str,
            take_profit=approval.take_profit_str,
            position_idx=position_idx,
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
                actual_qty,
                avg_price,
                approval.stop_loss_str,
                approval.take_profit_str,
                f"{order_status}|{protection_status}",
                now_utc,
            ]],
            id_col_index=1,
        )

        if protection_status in ("EMERGENCY_CLOSED", "UNPROTECTED_CRITICAL"):
            return {
                "executed": False,
                "status": protection_status,
                "trigger_circuit_breaker": True,
                "critical_incident": True,
                "order_id": order_id,
                "order_link_id": order_link_id,
                "symbol": signal.symbol,
                "close_result": close_res,
            }

        return {
            "executed": True,
            "status": "PARTIALLY_FILLED" if order_status == "PartiallyFilled" else "FILLED",
            "protection_status": protection_status,
            "order_id": order_id,
            "order_link_id": order_link_id,
            "symbol": signal.symbol,
            "direction": signal.predicted_direction,
            "entry_price": avg_price,
            "quantity": actual_qty,
            "leverage": approval.leverage,
            "stop_loss": approval.stop_loss_str,
            "take_profit": approval.take_profit_str,
            "estimated_risk_usd": approval.estimated_risk_usd,
        }
