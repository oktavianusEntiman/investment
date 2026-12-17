from datetime import datetime, timezone
import uuid
from crypto_bot.ai_risk_guard import AIRiskGuard
from crypto_bot.bybit_client import BybitV5Client
from crypto_bot.config import UTC, TradingConfig
from crypto_bot.execution_engine import ExecutionEngine
from crypto_bot.learning_engine import LearningEngine
from crypto_bot.market_data import (
    compute_technical_features,
    fetch_bybit_perpetual_klines,
    get_usd_to_idr,
)
from crypto_bot.notifier import TelegramNotifier
from crypto_bot.predictor import CryptoPredictor, SignalPrediction
from crypto_bot.risk_manager import RiskManager
from crypto_bot.sheets_storage import SheetsStorage


def sync_closed_trades(
    client: BybitV5Client,
    storage: SheetsStorage,
    notifier: TelegramNotifier,
    risk_state: dict[str, str],
    usd_idr: float,
) -> dict[str, str]:
    """Menarik closed PnL dari Bybit, mencatat ke TRADE_HISTORY, dan memperbarui consecutive losses."""
    closed_list = client.get_closed_pnl(limit=15)
    if not closed_list:
        return risk_state

    existing_ids = {
        r.get("Trade_ID") for r in storage.read_recent_records("TRADE_HISTORY", limit=300)
    }
    consec_losses = int(risk_state.get("consecutive_losses", 0) or 0)
    new_rows: list[list] = []

    for item in reversed(closed_list):
        order_id = str(item.get("orderId", ""))
        if not order_id or order_id in existing_ids:
            continue

        symbol = item.get("symbol", "")
        side = item.get("side", "")
        # Jika order penutup adalah Sell, posisi sebelumnya adalah LONG
        direction = "LONG" if side == "Sell" else "SHORT"
        entry_p = float(item.get("avgEntryPrice") or 0.0)
        exit_p = float(item.get("avgExitPrice") or 0.0)
        qty = float(item.get("qty") or 0.0)
        lev = item.get("leverage", "1")
        net_pnl = float(item.get("closedPnl") or 0.0)
        fee = float(item.get("openFee") or 0.0) + float(item.get("closeFee") or 0.0)
        gross_pnl = round(net_pnl + fee, 4)
        created_ms = int(item.get("createdTime") or 0)
        updated_ms = int(item.get("updatedTime") or created_ms)
        hold_min = round(max(0.0, (updated_ms - created_ms) / 60000.0), 1)
        closed_utc = datetime.fromtimestamp(updated_ms / 1000.0, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
        opened_utc = datetime.fromtimestamp(created_ms / 1000.0, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )

        if net_pnl < 0:
            consec_losses += 1
        elif net_pnl > 0:
            consec_losses = 0

        new_rows.append([
            order_id,
            item.get("orderLinkId", ""),
            symbol,
            direction,
            entry_p,
            exit_p,
            qty,
            lev,
            "",
            "",
            round(fee, 5),
            gross_pnl,
            round(net_pnl, 4),
            hold_min,
            item.get("execType", "Trade"),
            opened_utc,
            closed_utc,
        ])
        notifier.notify_trade_closed(
            {
                "trade_id": order_id,
                "symbol": symbol,
                "direction": direction,
                "exit_price": exit_p,
                "net_pnl": net_pnl,
                "fees": fee,
                "reason": item.get("execType", "TP/SL/TimeExit"),
            },
            usd_idr,
        )

    if new_rows:
        storage.append_unique_rows("TRADE_HISTORY", new_rows, id_col_index=0)
    risk_state["consecutive_losses"] = str(consec_losses)
    return risk_state


def _build_position_rows(positions: list[dict], execution_id: str, suffix: str = "") -> list[list]:
    ts_now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    rows = []
    for p in positions:
        sym = p.get("symbol", "")
        sl_val = float(p.get("stopLoss") or 0.0)
        tp_val = float(p.get("takeProfit") or 0.0)
        rows.append([
            f"POS-{execution_id}-{sym}{suffix}",
            ts_now,
            sym,
            "LONG" if p.get("side") == "Buy" else "SHORT",
            "OPEN",
            p.get("avgPrice", 0),
            p.get("markPrice", 0),
            p.get("size", 0),
            p.get("unrealisedPnl", 0),
            p.get("curRealisedPnl", 0),
            p.get("leverage", 1),
            sl_val,
            tp_val,
            str(sl_val > 0 and tp_val > 0),
        ])
    return rows


def main() -> None:
    execution_id = f"EXEC-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    cfg = TradingConfig()
    notifier = TelegramNotifier(cfg)

    # 1. Validasi Isolasi Environment & Safety Guard
    base_url, _, _ = cfg.validate_environment()
    client = BybitV5Client(cfg)

    # 2. Inisialisasi Google Sheets & Pastikan 13 Tab Tersedia
    storage = SheetsStorage(cfg.gcp_sa_key, cfg.gsheet_id)
    storage.ensure_all_worksheets()

    try:
        usd_idr = get_usd_to_idr()
        now_utc = datetime.now(UTC)
        today_utc_str = now_utc.strftime("%Y-%m-%d")

        # 3. Rekonsiliasi Posisi Aktif & Time-Based Exit (4 Jam)
        exec_engine = ExecutionEngine(cfg, client, storage)
        open_positions, unprotected_symbols, _ = exec_engine.reconcile_positions_and_time_exits()
        storage.append_unique_rows(
            "POSITION_HISTORY",
            _build_position_rows(open_positions, execution_id),
            id_col_index=0,
        )

        # 4. Sinkronisasi Wallet, Risk State & Closed Trades
        wallet = client.get_usdt_wallet_balance()
        current_equity = wallet["equity"] if wallet["equity"] > 0 else cfg.initial_capital
        risk_state = storage.read_key_value_sheet("RISK_STATE")

        if risk_state.get("current_date_utc") != today_utc_str:
            risk_state["current_date_utc"] = today_utc_str
            risk_state["daily_starting_equity"] = str(round(current_equity, 4))

        hwm = max(float(risk_state.get("high_water_mark", current_equity) or current_equity), current_equity)
        risk_state["high_water_mark"] = str(round(hwm, 4))
        risk_state["current_equity"] = str(round(current_equity, 4))
        risk_state = sync_closed_trades(client, storage, notifier, risk_state, usd_idr)

        # 5. Evaluasi Outcome Sinyal Historis yang Sudah Matang
        learner = LearningEngine(cfg, storage)
        learner.evaluate_matured_signals(base_url)

        # 6. Pengambilan Data Market Bybit V5 & Analisis AI Multi-Timeframe
        predictor = CryptoPredictor(cfg)
        predictions: list[SignalPrediction] = []
        market_rows: list[list] = []

        for sym in cfg.watchlist:
            df_1h, err_1h = fetch_bybit_perpetual_klines(base_url, sym, cfg.primary_timeframe, cfg.kline_limit)
            df_4h, _ = fetch_bybit_perpetual_klines(base_url, sym, cfg.confirm_timeframe, 150)

            if err_1h or df_1h is None:
                storage.log_system_event(execution_id, "WARN", "MarketData", "WARNING", f"{sym}: {err_1h}")
                continue

            featured = compute_technical_features(df_1h, df_4h)
            pred = predictor.predict_symbol(sym, featured)
            if pred:
                predictions.append(pred)
                last_bar = featured.iloc[-1]
                market_rows.append([
                    pred.timestamp_utc,
                    sym,
                    "1h",
                    float(last_bar["open"]),
                    float(last_bar["high"]),
                    float(last_bar["low"]),
                    float(last_bar["close"]),
                    float(last_bar["volume"]),
                    round(float(last_bar["ema_9"]), 4),
                    round(float(last_bar["ema_21"]), 4),
                    round(float(last_bar["rsi_14"]), 2),
                    round(float(last_bar["macd"]), 4),
                    round(float(last_bar["atr_14"]), 4),
                    round(float(last_bar["bb_width"]), 4),
                    round(float(last_bar["atr_pct"]) * 100, 3),
                    pred.trend_classification,
                    pred.market_regime,
                ])

        storage.append_unique_rows("MARKET_DATA", market_rows, id_col_index=0)
        ranked_signals = predictor.rank_signals(predictions)

        # 7. Evaluasi Circuit Breaker & Risk Management
        risk_mgr = RiskManager(cfg)
        cb_tripped, cb_reason = risk_mgr.evaluate_circuit_breaker(
            current_equity=current_equity,
            risk_state=risk_state,
            unprotected_positions=unprotected_symbols,
        )

        last_alert = risk_state.get("last_alert_reason", "")
        if cb_tripped:
            risk_state["trading_status"] = "PAUSED"
            risk_state["pause_reason"] = cb_reason
            if cb_reason != last_alert:
                notifier.notify_risk_alert("CIRCUIT BREAKER", cb_reason, risk_state)
                risk_state["last_alert_reason"] = cb_reason
        else:
            risk_state["trading_status"] = "ACTIVE"
            risk_state["pause_reason"] = ""
            risk_state["last_alert_reason"] = ""
            risk_state["last_alert_reason"] = ""


        last_alert = risk_state.get("last_alert_reason", "")
        if cb_tripped:
            risk_state["trading_status"] = "PAUSED"
            risk_state["pause_reason"] = cb_reason
            if cb_reason != last_alert:
                notifier.notify_risk_alert("CIRCUIT BREAKER", cb_reason, risk_state)
                risk_state["last_alert_reason"] = cb_reason
        else:
            risk_state["trading_status"] = "ACTIVE"
            risk_state["pause_reason"] = ""
            risk_state["last_alert_reason"] = ""

        # 8. Eksekusi Order Demo Jika Memenuhi Syarat
        ai_guard = AIRiskGuard(cache_ttl_seconds=10800)  # Cache 3 jam untuk hemat token
        processed_ids = {
            r.get("Signal_ID") for r in storage.read_recent_records("SIGNAL_HISTORY", limit=300)
        }
        signal_rows: list[list] = []

        for sig in ranked_signals:
            exec_status = "ANALYZED_ONLY"
            if not cb_tripped and sig.predicted_direction in ("LONG", "SHORT"):
                rules = client.get_instrument_rules(sig.symbol)
                approval = risk_mgr.validate_and_size_trade(
                    signal=sig,
                    wallet=wallet,
                    open_positions=open_positions,
                    instrument_rules=rules,
                    processed_signal_ids=processed_ids,
                )
                if approval.approved:
                    # 1. Evaluasi AI Risk Guard sebelum eksekusi order
                    verdict = ai_guard.evaluate_trade(sig, risk_state)
                    if not verdict.approved:
                        exec_status = f"REJECTED_AI_GUARD ({verdict.model_used}): {verdict.reason}"
                    else:
                        if verdict.risk_multiplier < 1.0:
                            qty_step = float(rules.get("qty_step", 0.001))
                            min_qty = float(rules.get("min_qty", qty_step))

                            # Cari nama atribut kuantitas yang sesuai pada RiskApproval
                            qty_attr = next(
                                (a for a in ("quantity", "qty", "order_qty", "size") if hasattr(approval, a)),
                                None,
                            )
                            if qty_attr:
                                current_qty = float(getattr(approval, qty_attr))
                                scaled_qty = int((current_qty * verdict.risk_multiplier) / qty_step) * qty_step
                                if scaled_qty < min_qty:
                                    exec_status = f"REJECTED_AI_SIZE: Qty setelah {verdict.decision} di bawah min_qty"
                                    signal_rows.append([
                                        sig.signal_id,
                                        sig.timestamp_utc,
                                        sig.symbol,
                                        sig.timeframe,
                                        sig.current_price,
                                        sig.prob_up,
                                        sig.prob_down,
                                        sig.predicted_direction,
                                        sig.signal_strength,
                                        sig.confidence_score,
                                        sig.recommended_entry,
                                        sig.stop_loss,
                                        sig.take_profit,
                                        sig.risk_reward,
                                        sig.rank_score,
                                        sig.model_version,
                                        exec_status,
                                    ])
                                    continue
                                setattr(approval, qty_attr, round(scaled_qty, 6))

                            if hasattr(approval, "risk_usd"):
                                approval.risk_usd = round(float(approval.risk_usd) * verdict.risk_multiplier, 2)

                        # 2. Kirim order ke Bybit & sertakan saldo terkini + alasan AI di Telegram
                        exec_res = exec_engine.execute_signal(sig, approval)
                        exec_status = f"{exec_res['status']} | AI:{verdict.decision} ({verdict.reason})"
                        if exec_res.get("executed"):
                            processed_ids.add(sig.signal_id)
                            open_positions = client.get_open_positions()
                            wallet = client.get_usdt_wallet_balance()
                            latest_equity = wallet["equity"] if wallet["equity"] > 0 else current_equity
                            current_equity = latest_equity

                            exec_res["current_equity"] = latest_equity
                            exec_res["ai_note"] = (
                                f"{verdict.decision} [{verdict.model_used}]: {verdict.reason}"
                            )
                            notifier.notify_trade_opened(exec_res, usd_idr)
                            storage.append_unique_rows(
                                "POSITION_HISTORY",
                                _build_position_rows(open_positions, execution_id, suffix="-POST"),
                                id_col_index=0,
                            )
                else:
                    exec_status = f"REJECTED_RISK: {approval.reason}"
            elif cb_tripped and sig.predicted_direction in ("LONG", "SHORT"):
                exec_status = f"BLOCKED_CB: {cb_reason}"

            signal_rows.append([
                sig.signal_id,
                sig.timestamp_utc,
                sig.symbol,
                sig.timeframe,
                sig.current_price,
                sig.prob_up,
                sig.prob_down,
                sig.predicted_direction,
                sig.signal_strength,
                sig.confidence_score,
                sig.recommended_entry,
                sig.stop_loss,
                sig.take_profit,
                sig.risk_reward,
                sig.rank_score,
                sig.model_version,
                exec_status,
            ])

        storage.append_unique_rows("SIGNAL_HISTORY", signal_rows, id_col_index=0)
        storage.upsert_key_values("RISK_STATE", risk_state)

        # 9. Kirim Laporan Analisis & Ranking ke Telegram
        if ranked_signals:
            notifier.notify_market_analysis(ranked_signals, usd_idr, current_equity, len(open_positions))

        storage.log_system_event(
            execution_id, "SUCCESS", "Orchestrator", "INFO", f"Evaluated {len(ranked_signals)} symbols."
        )

    except Exception as e:
        err_msg = f"Workflow failure: {str(e)}"
        print(err_msg)
        storage.log_system_event(execution_id, "FAILED", "Orchestrator", "ERROR", err_msg)
        notifier.notify_risk_alert("SYSTEM / API FAILURE", err_msg, {})
        raise


if __name__ == "__main__":
    main()