from datetime import datetime, timezone
from decimal import ROUND_DOWN
import uuid
from crypto_bot.ai_risk_guard import AIRiskGuard
from crypto_bot.bybit_client import BybitV5Client
from crypto_bot.config import UTC, WIB, TradingConfig
from crypto_bot.execution_engine import ExecutionEngine
from crypto_bot.learning_engine import LearningEngine
from crypto_bot.market_data import (
    compute_technical_features,
    fetch_bybit_perpetual_klines,
    get_usd_to_idr,
)
from crypto_bot.notifier import TelegramNotifier
from crypto_bot.predictor import CryptoPredictor, SignalPrediction
from crypto_bot.risk_manager import RiskManager, _quantize_step
from crypto_bot.sheets_storage import SheetsStorage
from crypto_bot.readiness_gate import (
    READY_FOR_DEMO,
    evaluate_demo_readiness,
    evaluate_model_readiness,
)


def _infer_closing_reason(
    item: dict,
    order_row: dict | None,
    exit_price: float,
    tolerance_pct: float = 0.0035,
) -> tuple[str, str, str]:
    """
    Mengatribusikan Closing_Reason hanya berdasarkan bukti exchange/order_history.
    Mengembalikan (closing_reason, stop_loss_str, take_profit_str).
    """
    order_link_id = str(item.get("orderLinkId") or "").strip().lower()
    exec_type = str(item.get("execType") or "").strip()
    stop_order_type = str(item.get("stopOrderType") or "").strip().lower()

    sl_str = str(order_row.get("Stop_Loss", "")).strip() if order_row else ""
    tp_str = str(order_row.get("Take_Profit", "")).strip() if order_row else ""

    if order_link_id.startswith("emrg-"):
        return "EMERGENCY_CLOSE", sl_str, tp_str
    if "timeexit" in order_link_id:
        return "TIME_EXIT", sl_str, tp_str
    if stop_order_type == "stoploss":
        return "STOP_LOSS", sl_str, tp_str
    if stop_order_type == "takeprofit":
        return "TAKE_PROFIT", sl_str, tp_str

    if exit_price > 0:
        try:
            sl_val = float(sl_str) if sl_str else 0.0
            if sl_val > 0 and abs(exit_price - sl_val) / sl_val <= tolerance_pct:
                return "STOP_LOSS", sl_str, tp_str
        except ValueError:
            pass
        try:
            tp_val = float(tp_str) if tp_str else 0.0
            if tp_val > 0 and abs(exit_price - tp_val) / tp_val <= tolerance_pct:
                return "TAKE_PROFIT", sl_str, tp_str
        except ValueError:
            pass

    if exec_type and exec_type.lower() != "trade":
        return f"EXCHANGE_{exec_type.upper()}", sl_str, tp_str

    return "EXCHANGE_TRADE_UNATTRIBUTED", sl_str, tp_str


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
    order_records = storage.read_recent_records("ORDER_HISTORY", limit=300)
    orders_by_link_id = {
        str(r.get("Order_Link_ID", "")).strip(): r
        for r in order_records
        if str(r.get("Order_Link_ID", "")).strip()
    }
    orders_by_order_id = {
        str(r.get("Order_ID", "")).strip(): r
        for r in order_records
        if str(r.get("Order_ID", "")).strip()
    }

    consec_losses = int(risk_state.get("consecutive_losses", 0) or 0)
    new_rows: list[list] = []

    for item in reversed(closed_list):
        order_id = str(item.get("orderId", ""))
        if not order_id or order_id in existing_ids:
            continue

        order_link_id = str(item.get("orderLinkId", "")).strip()
        matched_order = orders_by_link_id.get(order_link_id) or orders_by_order_id.get(order_id)

        symbol = item.get("symbol", "")
        side = item.get("side", "")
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
        closed_wib = datetime.fromtimestamp(updated_ms / 1000.0, tz=WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
        opened_wib = datetime.fromtimestamp(created_ms / 1000.0, tz=WIB).strftime("%Y-%m-%d %H:%M:%S WIB")

        closing_reason, sl_str, tp_str = _infer_closing_reason(item, matched_order, exit_p)

        if net_pnl < 0:
            consec_losses += 1
        elif net_pnl > 0:
            consec_losses = 0

        new_rows.append([
            order_id,
            order_link_id,
            symbol,
            direction,
            entry_p,
            exit_p,
            qty,
            lev,
            sl_str,
            tp_str,
            round(fee, 5),
            gross_pnl,
            round(net_pnl, 4),
            hold_min,
            closing_reason,
            opened_wib,
            closed_wib,
        ])
        notifier.notify_trade_closed(
            {
                "trade_id": order_id,
                "symbol": symbol,
                "direction": direction,
                "exit_price": exit_p,
                "net_pnl": net_pnl,
                "fees": fee,
                "reason": closing_reason,
            },
            usd_idr,
        )

    if new_rows:
        storage.append_unique_rows("TRADE_HISTORY", new_rows, id_col_index=0)
    risk_state["consecutive_losses"] = str(consec_losses)
    return risk_state


def _build_position_rows(positions: list[dict], execution_id: str, suffix: str = "") -> list[list]:
    ts_now = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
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

    # 1. Validasi Isolasi Environment & Allowlist Demo
    base_url, _, _ = cfg.validate_environment()
    client = BybitV5Client(cfg)

    # 2. Inisialisasi Google Sheets & Pastikan 13 Tab Tersedia
    storage = SheetsStorage(cfg.gcp_sa_key, cfg.gsheet_id)
    storage.ensure_all_worksheets()

    # 3. Akuisisi Best-Effort Execution Lock (wajib sebelum order apa pun)
    lock_ok, lock_reason = storage.acquire_execution_lock(
        owner_id=execution_id,
        lease_seconds=cfg.execution_lock_lease_seconds,
    )
    if not lock_ok:
        msg = f"Eksekusi dilewati karena execution lock gagal/sedang aktif: {lock_reason}"
        print(msg)
        storage.log_system_event(execution_id, "SKIPPED_LOCK", "Orchestrator", "WARNING", msg)
        return

    try:
        usd_idr = get_usd_to_idr()
        now_utc = datetime.now(UTC)
        today_utc_str = now_utc.strftime("%Y-%m-%d")

        # 4. Rekonsiliasi Posisi Aktif & Time-Based Exit
        exec_engine = ExecutionEngine(cfg, client, storage)
        reconciliation_failed = False
        try:
            open_positions, unprotected_symbols, _ = exec_engine.reconcile_positions_and_time_exits()
        except Exception as rec_exc:
            reconciliation_failed = True
            open_positions, unprotected_symbols = [], []
            storage.log_system_event(execution_id, "FAILED", "Reconcile", "ERROR", str(rec_exc))

        storage.append_unique_rows(
            "POSITION_HISTORY",
            _build_position_rows(open_positions, execution_id),
            id_col_index=0,
        )
        
        # 5. Sinkronisasi Wallet, Risk State & Closed Trades
        wallet = client.get_usdt_wallet_balance()
        current_equity = wallet["equity"] if wallet["equity"] > 0 else 0.0
        risk_state = storage.read_key_value_sheet("RISK_STATE")
        expected_version = str(risk_state.get("state_version", "0")).strip()

        if current_equity > 0 and risk_state.get("current_date_utc") != today_utc_str:
            risk_state["current_date_utc"] = today_utc_str
            risk_state["daily_starting_equity"] = str(round(current_equity, 4))

        if current_equity > 0:
            hwm = max(float(risk_state.get("high_water_mark", current_equity) or current_equity), current_equity)
            risk_state["high_water_mark"] = str(round(hwm, 4))
            risk_state["current_equity"] = str(round(current_equity, 4))

        risk_state = sync_closed_trades(client, storage, notifier, risk_state, usd_idr)

        # 6. Evaluasi Outcome Sinyal Historis yang Sudah Matang
        learner = LearningEngine(cfg, storage)
        learner.evaluate_matured_signals(base_url)

        # 7. Pengambilan Data Market Bybit V5 & Analisis AI Multi-Timeframe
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

        # 8. Evaluasi Circuit Breaker Persisten (Tanpa Auto-Reset)
        risk_mgr = RiskManager(cfg)
        cb_tripped, cb_reason = risk_mgr.evaluate_circuit_breaker(
            current_equity=current_equity,
            risk_state=risk_state,
            unprotected_positions=unprotected_symbols,
            reconciliation_failed=reconciliation_failed,
        )

        # --- Demo Readiness Gate (hanya mengontrol entry baru, tidak memblokir protective exit) ---
        model_report = evaluate_model_readiness(
            registry_path="models/registry.json",
            inference_model_version=predictor.model_version,
            max_drawdown_limit_pct=float(getattr(cfg, "max_drawdown_pct", 10.0)),
            require_calibration=True,
        )

        risk_limits_ok = not cb_tripped
        persistence_ok = bool(risk_state.get("trading_status"))
        market_data_ok = len(predictions) > 0

        demo_readiness = evaluate_demo_readiness(
            cfg=cfg,
            risk_state=risk_state,
            model_report=model_report,
            risk_limits_ok=risk_limits_ok,
            persistence_ok=persistence_ok,
            market_data_ok=market_data_ok,
        )

        print(
            f"[ReadinessGate] status={demo_readiness.status} | "
            f"model={model_report.status} ({model_report.active_model_version}) | "
            f"reasons={demo_readiness.reasons}"
        )

        # Transisi aman PAUSED/RECOVERY_APPROVED -> DEMO_ONLY_ACTIVE hanya jika seluruh gate lolos
        risk_state = risk_mgr.transition_circuit_breaker_state(
            risk_state,
            is_tripped=cb_tripped,
            reason=cb_reason,
            demo_readiness_status=demo_readiness.status,
        )

        last_alert = risk_state.get("last_alert_reason", "")
        if cb_tripped and cb_reason != last_alert:
            notifier.notify_risk_alert("CIRCUIT BREAKER", cb_reason, risk_state)
            risk_state["last_alert_reason"] = cb_reason
        elif not cb_tripped:
            risk_state["last_alert_reason"] = ""


        # 9. Eksekusi Order Demo Jika Memenuhi Syarat
        ai_guard = AIRiskGuard(
            cache_ttl_seconds=10800,
            max_retries=cfg.gemini_max_retries,
            initial_backoff_seconds=cfg.gemini_initial_backoff_seconds,
            max_backoff_seconds=cfg.gemini_max_backoff_seconds,
            request_timeout_seconds=cfg.gemini_request_timeout_seconds,
            cooldown_seconds=cfg.gemini_cooldown_seconds,
            max_total_duration_seconds=cfg.gemini_max_total_duration_seconds,
            model_name=cfg.gemini_model,
            enabled=cfg.ai_guard_enabled,
            allow_skip_by_config=cfg.ai_guard_allow_skip_by_config,
            require_news=cfg.ai_guard_require_news,
        )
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
                    verdict = ai_guard.evaluate_trade(sig, risk_state)
                    if verdict.alert_event and risk_state.get("gemini_last_alert_state") != verdict.alert_event:
                        notifier.notify_risk_alert(
                            verdict.alert_event,
                            f"{sig.symbol}: {verdict.reason}",
                            risk_state,
                        )
                        risk_state["gemini_last_alert_state"] = verdict.alert_event
                    if not verdict.approved:
                        exec_status = f"REJECTED_AI_GUARD ({verdict.decision}|{verdict.model_used}): {verdict.reason}"
                    else:
                        if verdict.risk_multiplier < 1.0:
                            qty_step = float(rules.get("qty_step", 0.001))
                            min_qty = float(rules.get("min_order_qty", qty_step))
                            min_notional = float(rules.get("min_notional_value", 5.0))

                            scaled_qty_str = _quantize_step(
                                approval.quantity_float * verdict.risk_multiplier,
                                qty_step,
                                ROUND_DOWN,
                            )
                            scaled_qty = float(scaled_qty_str)
                            entry_f = float(approval.entry_price_str)
                            scaled_notional = scaled_qty * entry_f

                            if scaled_qty < min_qty or scaled_notional < min_notional:
                                exec_status = (
                                    f"REJECTED_AI_SIZE: Qty ({scaled_qty_str} / ${scaled_notional:.2f}) "
                                    f"setelah {verdict.decision} di bawah minimum Bybit"
                                )
                                signal_rows.append([
                                    sig.signal_id, sig.timestamp_utc, sig.symbol, sig.timeframe,
                                    sig.current_price, sig.prob_up, sig.prob_down, sig.predicted_direction,
                                    sig.signal_strength, sig.confidence_score, sig.recommended_entry,
                                    sig.stop_loss, sig.take_profit, sig.risk_reward, sig.rank_score,
                                    sig.model_version, exec_status,
                                ])
                                continue

                            approval.quantity_str = scaled_qty_str
                            approval.quantity_float = scaled_qty
                            approval.notional_value_usd = round(scaled_notional, 2)
                            approval.estimated_risk_usd = round(
                                approval.estimated_risk_usd * verdict.risk_multiplier, 2
                            )

                        exec_res = exec_engine.execute_signal(
                            signal=sig,
                            approval=approval,
                            readiness_status=demo_readiness.status,
                            readiness_reasons=demo_readiness.reasons,
                        )


                        exec_status = f"{exec_res['status']} | AI:{verdict.decision} ({verdict.reason})"

                        if exec_res.get("trigger_circuit_breaker"):
                            cb_tripped = True
                            cb_reason = f"CRITICAL PROTECTION FAILURE: {sig.symbol} ({exec_res['status']})"
                            risk_state = risk_mgr.transition_circuit_breaker_state(risk_state, True, cb_reason)
                            notifier.notify_risk_alert("UNPROTECTED POSITION / EMERGENCY CLOSE", cb_reason, risk_state)

                        if exec_res.get("protection_status") == "SL_ONLY_TP_MISSING":
                            notifier.notify_risk_alert(
                                "TP MISSING (SL VERIFIED)",
                                f"{sig.symbol}: SL terverifikasi tetapi TP gagal dipasang.",
                                risk_state,
                            )

                        if exec_res.get("executed"):
                            processed_ids.add(sig.signal_id)
                            open_positions = client.get_open_positions()
                            wallet = client.get_usdt_wallet_balance()
                            latest_equity = wallet["equity"] if wallet["equity"] > 0 else current_equity
                            current_equity = latest_equity

                            exec_res["current_equity"] = latest_equity
                            exec_res["ai_note"] = f"{verdict.decision} [{verdict.model_used}]: {verdict.reason}"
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
                sig.signal_id, sig.timestamp_utc, sig.symbol, sig.timeframe,
                sig.current_price, sig.prob_up, sig.prob_down, sig.predicted_direction,
                sig.signal_strength, sig.confidence_score, sig.recommended_entry,
                sig.stop_loss, sig.take_profit, sig.risk_reward, sig.rank_score,
                sig.model_version, exec_status,
            ])

        storage.append_unique_rows("SIGNAL_HISTORY", signal_rows, id_col_index=0)

        # Update RISK_STATE dengan optimistic state_version check
        ver_ok, ver_msg = storage.update_risk_state_if_version_matches(expected_version, risk_state)
        if not ver_ok:
            storage.log_system_event(execution_id, "WARN", "RiskState", "WARNING", ver_msg)
            notifier.notify_risk_alert("RISK_STATE VERSION CONFLICT", ver_msg, risk_state)

        # 10. Kirim Laporan Analisis & Ranking ke Telegram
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
    finally:
        rel_ok, rel_msg = storage.release_execution_lock(execution_id)
        if not rel_ok:
            storage.log_system_event(execution_id, "WARN", "ExecutionLock", "WARNING", rel_msg)


if __name__ == "__main__":
    main()
