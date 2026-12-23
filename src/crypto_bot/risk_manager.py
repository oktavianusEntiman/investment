from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from .config import TradingConfig
from .predictor import SignalPrediction
import re

# State Circuit Breaker Persisten
CB_ACTIVE = "ACTIVE"
CB_PAUSED = "PAUSED"
CB_RECOVERY_REVIEW = "RECOVERY_REVIEW"
CB_ACTIVE_AFTER_APPROVAL = "ACTIVE_AFTER_APPROVAL"
VALID_CB_STATES = (CB_ACTIVE, CB_PAUSED, CB_RECOVERY_REVIEW, CB_ACTIVE_AFTER_APPROVAL)
CB_RECOVERY_APPROVED = "RECOVERY_APPROVED"
CB_DEMO_ONLY_ACTIVE = "DEMO_ONLY_ACTIVE"
VALID_CB_STATES = (
    CB_ACTIVE,
    CB_PAUSED,
    CB_RECOVERY_REVIEW,
    CB_RECOVERY_APPROVED,
    CB_DEMO_ONLY_ACTIVE,
    CB_ACTIVE_AFTER_APPROVAL,
)


_CB_PREFIX_RE = re.compile(r"^(?:CIRCUIT BREAKER AKTIF\s*(?:\([^)]*\))?:\s*)+", re.IGNORECASE)


def _strip_cb_prefix(reason: str) -> str:
    cleaned = _CB_PREFIX_RE.sub("", str(reason or "").strip()).strip()
    return cleaned or "Manual review & recovery approval diperlukan."


@dataclass
class RiskApproval:
    approved: bool
    reason: str
    quantity_str: str = "0"
    quantity_float: float = 0.0
    entry_price_str: str = "0"
    stop_loss_str: str = "0"
    take_profit_str: str = "0"
    leverage: int = 1
    estimated_risk_usd: float = 0.0
    notional_value_usd: float = 0.0
    aggregate_open_risk_usd: float = 0.0


def _quantize_step(value: float, step: float, rounding=ROUND_DOWN) -> str:
    d_val = Decimal(str(value))
    d_step = Decimal(str(step))
    quantized = (d_val / d_step).to_integral_value(rounding=rounding) * d_step
    return format(quantized.normalize(), "f")


def estimate_position_open_risk_usd(pos: dict, fallback_risk_usd: float) -> float:
    """Menghitung estimasi risiko stop-loss dari posisi terbuka berdasarkan data exchange."""
    try:
        size = float(pos.get("size") or 0.0)
        avg_price = float(pos.get("avgPrice") or pos.get("entryPrice") or 0.0)
        sl = float(pos.get("stopLoss") or 0.0)
    except (TypeError, ValueError):
        return fallback_risk_usd

    if size > 0 and avg_price > 0 and sl > 0:
        return abs(avg_price - sl) * size
    # Fallback konservatif jika SL/harga tidak terbaca lengkap
    return fallback_risk_usd


class RiskManager:
    """
    Pengendali risiko wajib sebelum setiap order:
    - State machine circuit breaker persisten (tanpa auto-reset)
    - Validasi margin ketat (tanpa fallback wallet_balance)
    - Position sizing berbasis risk budget (0.5% equity) & jarak SL + fee/slippage
    - Aggregate open SL risk (1.0% equity), total notional, BTC/altcoin & korelasi konservatif
    """

    def __init__(self, cfg: TradingConfig):
        self.cfg = cfg

    def evaluate_circuit_breaker(
        self,
        current_equity: float,
        risk_state: dict[str, str],
        unprotected_positions: list[str],
        reconciliation_failed: bool = False,
        abnormal_execution_error: bool = False,
    ) -> tuple[bool, str]:
        """Mengembalikan (is_tripped, reason). Tidak pernah auto-reset jika sudah PAUSED/tripped."""
        if current_equity <= 0:
            return True, "CIRCUIT BREAKER: Equity akun tidak valid (<= 0)."

        if unprotected_positions:
            return True, f"CIRCUIT BREAKER: Posisi tanpa SL terdeteksi ({', '.join(unprotected_positions)})."

        if reconciliation_failed:
            return True, "CIRCUIT BREAKER: Kegagalan rekonsiliasi posisi dengan exchange."

        if abnormal_execution_error:
            return True, "CIRCUIT BREAKER: Kegagalan eksekusi abnormal terdeteksi."

        stored_status = str(risk_state.get("trading_status", CB_ACTIVE)).strip().upper()
        tripped_flag = str(risk_state.get("circuit_breaker_tripped", "false")).strip().lower() == "true"

        if stored_status in (CB_PAUSED, CB_RECOVERY_REVIEW) or tripped_flag:
            reason = risk_state.get("pause_reason") or "Manual review & recovery approval diperlukan."
            return True, f"CIRCUIT BREAKER AKTIF ({stored_status}): {reason}"

        if stored_status == CB_ACTIVE_AFTER_APPROVAL:
            if not str(risk_state.get("recovery_approved_by", "")).strip():
                return True, "CIRCUIT BREAKER AKTIF: ACTIVE_AFTER_APPROVAL tanpa recovery_approved_by."

        hwm = float(risk_state.get("high_water_mark", current_equity) or current_equity)
        hwm = max(hwm, current_equity)
        if hwm > 0:
            drawdown_pct = ((hwm - current_equity) / hwm) * 100.0
            if drawdown_pct >= self.cfg.max_total_drawdown_pct:
                return (
                    True,
                    f"MAX DRAWDOWN TERCAPAI ({drawdown_pct:.2f}% >= {self.cfg.max_total_drawdown_pct}%).",
                )

        daily_start = float(risk_state.get("daily_starting_equity", current_equity) or current_equity)
        if daily_start > 0:
            daily_loss_pct = ((daily_start - current_equity) / daily_start) * 100.0
            if daily_loss_pct >= self.cfg.max_daily_loss_pct:
                return (
                    True,
                    f"DAILY LOSS LIMIT TERCAPAI ({daily_loss_pct:.2f}% >= {self.cfg.max_daily_loss_pct}%).",
                )

        consec_losses = int(risk_state.get("consecutive_losses", 0) or 0)
        if consec_losses >= self.cfg.max_consecutive_losses:
            return (
                True,
                f"CONSECUTIVE LOSSES LIMIT ({consec_losses}x berturut-turut).",
            )

        return False, "OK"

    def transition_circuit_breaker_state(
        self,
        risk_state: dict[str, str],
        is_tripped: bool,
        reason: str,
        demo_readiness_status: str = "NOT_READY",
    ) -> dict[str, str]:
        updated = dict(risk_state)
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        prev_status = str(updated.get("trading_status", CB_ACTIVE)).strip().upper()
        prev_tripped = str(updated.get("circuit_breaker_tripped", "false")).strip().lower() == "true"
        prev_clean_reason = _strip_cb_prefix(updated.get("pause_reason", ""))

        try:
            version = int(updated.get("state_version", "0") or 0)
        except ValueError:
            version = 0

        if is_tripped:
            new_status = CB_RECOVERY_REVIEW if prev_status == CB_RECOVERY_REVIEW else CB_PAUSED
            clean_reason = _strip_cb_prefix(reason)
            updated["trading_status"] = new_status
            updated["circuit_breaker_tripped"] = "true"
            updated["pause_reason"] = clean_reason

            # Preserve original CB event metadata for auditability
            if not updated.get("cb_event_timestamp_utc"):
                updated["cb_event_timestamp_utc"] = now_iso
            if not updated.get("cb_event_reason"):
                updated["cb_event_reason"] = clean_reason

            changed = (
                (not prev_tripped)
                or (prev_status != new_status)
                or (updated.get("pause_reason") != risk_state.get("pause_reason"))
                or (prev_clean_reason != clean_reason)
            )
            if changed:
                updated["state_version"] = str(version + 1)
                updated["state_updated_at_utc"] = now_iso
        else:
            if prev_status in (CB_PAUSED, CB_RECOVERY_REVIEW) or prev_tripped:
                if (
                    prev_status == CB_RECOVERY_APPROVED
                    and demo_readiness_status == "READY_FOR_DEMO"
                    and self.cfg.trading_mode == "BYBIT_DEMO"
                ):
                    updated["trading_status"] = CB_DEMO_ONLY_ACTIVE
                    updated["circuit_breaker_tripped"] = "false"
                    updated["pause_reason"] = ""
                    updated["state_version"] = str(version + 1)
                    updated["state_updated_at_utc"] = now_iso
                else:
                    # Defense-in-depth: never auto-reset or bypass readiness gate
                    updated["trading_status"] = (
                        prev_status if prev_status in (CB_PAUSED, CB_RECOVERY_REVIEW, CB_RECOVERY_APPROVED) else CB_PAUSED
                    )
                    updated["circuit_breaker_tripped"] = "true"
            else:
                if prev_status not in (CB_ACTIVE_AFTER_APPROVAL, CB_DEMO_ONLY_ACTIVE):
                    updated["trading_status"] = CB_ACTIVE
                updated["circuit_breaker_tripped"] = "false"
                updated["pause_reason"] = ""
                if prev_status != updated["trading_status"]:
                    updated["state_version"] = str(version + 1)
                    updated["state_updated_at_utc"] = now_iso
        return updated



    def validate_and_size_trade(
        self,
        signal: SignalPrediction,
        wallet: dict[str, float],
        open_positions: list[dict],
        instrument_rules: dict[str, float],
        processed_signal_ids: set[str],
    ) -> RiskApproval:
        if signal.predicted_direction not in ("LONG", "SHORT"):
            return RiskApproval(False, f"Sinyal {signal.predicted_direction} tidak dieksekusi.")

        # Defense-in-depth: Hard regime & counter-trend filter
        if self.cfg.block_high_vol_chop and signal.market_regime == "HIGH_VOL_CHOP":
            return RiskApproval(False, f"Regime {signal.market_regime} diblokir oleh Risk Manager.")

        if self.cfg.require_trend_alignment:
            if signal.predicted_direction == "SHORT" and signal.trend_classification == "UPTREND":
                return RiskApproval(False, "SHORT diblokir: melawan UPTREND.")
            if signal.predicted_direction == "LONG" and signal.trend_classification == "DOWNTREND":
                return RiskApproval(False, "LONG diblokir: melawan DOWNTREND.")

        if signal.signal_id in processed_signal_ids:
            return RiskApproval(False, f"Signal {signal.signal_id} sudah pernah diproses.")

        if signal.risk_reward < self.cfg.min_risk_reward_ratio:
            return RiskApproval(
                False,
                f"Risk/Reward {signal.risk_reward} < minimum {self.cfg.min_risk_reward_ratio}.",
            )

        if len(open_positions) >= self.cfg.max_open_positions:
            return RiskApproval(
                False,
                f"Batas maksimal {self.cfg.max_open_positions} posisi terbuka telah tercapai.",
            )

        equity = float(wallet.get("equity") or 0.0)
        # Jangan pernah fallback ke wallet_balance secara diam-diam
        if "available_margin" in wallet:
            available_margin = float(wallet.get("available_margin") or 0.0)
        else:
            available_margin = float(wallet.get("available_to_withdraw") or 0.0)

        if equity <= 0 or available_margin <= 5.0:
            return RiskApproval(
                False,
                f"Equity ({equity:.2f}) atau available_margin ({available_margin:.2f}) tidak mencukupi.",
            )

        # Eksposur simbol, directional, altcoin, total notional, dan aggregate open risk
        risk_budget_usd = equity * (self.cfg.risk_per_trade_pct / 100.0)
        max_aggregate_risk_usd = equity * (self.cfg.max_aggregate_open_risk_pct / 100.0)

        same_dir_count = 0
        altcoin_count = 0
        total_notional_open = 0.0
        aggregate_open_risk = 0.0

        for pos in open_positions:
            pos_sym = str(pos.get("symbol", "")).upper()
            if pos_sym == signal.symbol.upper():
                return RiskApproval(False, f"Posisi pada {signal.symbol} sudah terbuka.")
            pos_dir = "LONG" if pos.get("side") == "Buy" else "SHORT"
            if pos_dir == signal.predicted_direction:
                same_dir_count += 1
            if pos_sym and pos_sym != "BTCUSDT":
                altcoin_count += 1

            pos_size = float(pos.get("size") or 0.0)
            pos_mark = float(pos.get("markPrice") or pos.get("avgPrice") or 0.0)
            total_notional_open += pos_size * pos_mark
            aggregate_open_risk += estimate_position_open_risk_usd(pos, fallback_risk_usd=risk_budget_usd)

        # Konservatif: perlakukan aset searah (BTC/ETH/altcoin) sebagai berkorelasi tinggi
        if same_dir_count >= 2:
            return RiskApproval(
                False,
                f"Batas eksposur korelasi: sudah ada {same_dir_count} posisi {signal.predicted_direction} aktif.",
            )

        if signal.symbol.upper() != "BTCUSDT" and altcoin_count >= self.cfg.max_altcoin_positions:
            return RiskApproval(
                False,
                f"Batas eksposur altcoin tercapai ({altcoin_count} >= {self.cfg.max_altcoin_positions}).",
            )

        tick_size = instrument_rules["tick_size"]
        qty_step = instrument_rules["qty_step"]
        min_qty = instrument_rules["min_order_qty"]
        min_notional = instrument_rules["min_notional_value"]

        entry_str = _quantize_step(signal.recommended_entry, tick_size, ROUND_HALF_UP)
        sl_str = _quantize_step(signal.stop_loss, tick_size, ROUND_HALF_UP)
        tp_str = _quantize_step(signal.take_profit, tick_size, ROUND_HALF_UP)

        entry_f = float(entry_str)
        sl_f = float(sl_str)
        tp_f = float(tp_str)

        if signal.predicted_direction == "LONG" and not (sl_f < entry_f < tp_f):
            return RiskApproval(False, "Level SL/Entry/TP LONG tidak valid setelah pembulatan tick.")
        if signal.predicted_direction == "SHORT" and not (tp_f < entry_f < sl_f):
            return RiskApproval(False, "Level SL/Entry/TP SHORT tidak valid setelah pembulatan tick.")

        sl_distance = abs(entry_f - sl_f)
        friction_per_unit = entry_f * (
            (2 * self.cfg.estimated_fee_rate) + (2 * self.cfg.estimated_slippage_rate)
        )
        effective_risk_per_unit = sl_distance + friction_per_unit
        if effective_risk_per_unit <= 0:
            return RiskApproval(False, "Jarak risiko per unit <= 0.")

        raw_qty = risk_budget_usd / effective_risk_per_unit
        leverage = min(self.cfg.default_leverage, self.cfg.max_leverage)

        max_notional_by_margin = available_margin * leverage * 0.80
        if (raw_qty * entry_f) > max_notional_by_margin:
            raw_qty = max_notional_by_margin / entry_f

        qty_str = _quantize_step(raw_qty, qty_step, ROUND_DOWN)
        qty_f = float(qty_str)
        notional = qty_f * entry_f

        if qty_f < min_qty or notional < min_notional:
            return RiskApproval(
                False,
                f"Ukuran posisi ({qty_str} / ${notional:.2f}) di bawah minimum kontrak Bybit.",
            )

        max_total_notional = equity * self.cfg.max_total_notional_multiplier
        if (total_notional_open + notional) > max_total_notional:
            return RiskApproval(
                False,
                f"Total notional (${total_notional_open + notional:.2f}) melebihi batas (${max_total_notional:.2f}).",
            )

        estimated_risk = round(qty_f * effective_risk_per_unit, 2)
        if estimated_risk > (risk_budget_usd * 1.15):
            return RiskApproval(
                False,
                f"Estimasi risiko (${estimated_risk}) melebihi risk budget (${risk_budget_usd:.2f}).",
            )

        projected_aggregate_risk = round(aggregate_open_risk + estimated_risk, 2)
        if projected_aggregate_risk > (max_aggregate_risk_usd * 1.05):
            return RiskApproval(
                False,
                f"Aggregate open risk (${projected_aggregate_risk:.2f}) melebihi batas "
                f"{self.cfg.max_aggregate_open_risk_pct}% equity (${max_aggregate_risk_usd:.2f}).",
            )

        return RiskApproval(
            approved=True,
            reason="APPROVED",
            quantity_str=qty_str,
            quantity_float=qty_f,
            entry_price_str=entry_str,
            stop_loss_str=sl_str,
            take_profit_str=tp_str,
            leverage=leverage,
            estimated_risk_usd=estimated_risk,
            notional_value_usd=round(notional, 2),
            aggregate_open_risk_usd=projected_aggregate_risk,
        )
