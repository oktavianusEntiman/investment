from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from .config import TradingConfig
from .predictor import SignalPrediction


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


def _quantize_step(value: float, step: float, rounding=ROUND_DOWN) -> str:
    d_val = Decimal(str(value))
    d_step = Decimal(str(step))
    quantized = (d_val / d_step).to_integral_value(rounding=rounding) * d_step
    return format(quantized.normalize(), "f")


class RiskManager:
    """
    Pengendali risiko wajib sebelum setiap order:
    - Hard filter regime (HIGH_VOL_CHOP) & counter-trend alignment
    - Position sizing berbasis risk budget (0.5% equity) & jarak SL + fee/slippage
    - Daily loss limit (2%), Max drawdown (10%), Consecutive losses
    - Batas eksposur & korelasi (BTC/ETH/altcoin)
    - Circuit breaker menyeluruh
    """

    def __init__(self, cfg: TradingConfig):
        self.cfg = cfg

    def evaluate_circuit_breaker(
        self,
        current_equity: float,
        risk_state: dict[str, str],
        unprotected_positions: list[str],
    ) -> tuple[bool, str]:
        """Mengembalikan (is_tripped, reason)."""
        if unprotected_positions:
            return True, f"CIRCUIT BREAKER: Posisi tanpa SL/TP terdeteksi ({', '.join(unprotected_positions)})."

        if risk_state.get("circuit_breaker_tripped", "false").lower() == "true":
            return True, f"CIRCUIT BREAKER AKTIF: {risk_state.get('pause_reason', 'Manual review diperlukan')}"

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

        same_dir_count = 0
        for pos in open_positions:
            if pos.get("symbol") == signal.symbol:
                return RiskApproval(False, f"Posisi pada {signal.symbol} sudah terbuka.")
            pos_dir = "LONG" if pos.get("side") == "Buy" else "SHORT"
            if pos_dir == signal.predicted_direction:
                same_dir_count += 1

        if same_dir_count >= 2:
            return RiskApproval(
                False,
                f"Batas eksposur korelasi: sudah ada {same_dir_count} posisi {signal.predicted_direction} aktif.",
            )

        equity = wallet.get("equity", 0.0)
        available_margin = wallet.get("available_to_withdraw", 0.0)
        if available_margin <= 0:
            available_margin = wallet.get("wallet_balance", equity)
        if equity <= 0 or available_margin <= 5.0:
            return RiskApproval(False, "Equity atau available margin tidak mencukupi.")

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

        risk_budget_usd = equity * (self.cfg.risk_per_trade_pct / 100.0)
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

        estimated_risk = round(qty_f * effective_risk_per_unit, 2)
        if estimated_risk > (risk_budget_usd * 1.15):
            return RiskApproval(
                False,
                f"Estimasi risiko (${estimated_risk}) melebihi risk budget (${risk_budget_usd:.2f}).",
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
        )
