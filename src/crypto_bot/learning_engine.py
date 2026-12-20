from datetime import datetime, timezone
import json
import os
import pickle
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import UTC, WIB, TradingConfig
from .logging_config import get_logger
from .market_data import compute_technical_features, fetch_bybit_perpetual_klines
from .predictor import FEATURE_COLUMNS
from .sheets_storage import SheetsStorage

logger = get_logger("crypto_bot.learning_engine")


def _parse_float(val, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = str(val).strip().replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return default


def parse_sheet_timestamp_to_utc(raw_ts: str) -> datetime | None:
    """
    Mem-parsing timestamp Google Sheets baik berformat 'WIB' maupun 'UTC'
    dan mengembalikannya sebagai datetime timezone-aware UTC.
    """
    if not raw_ts:
        return None
    text = str(raw_ts).strip()
    is_wib = text.upper().endswith("WIB")
    cleaned = text.replace(" WIB", "").replace(" UTC", "").strip()
    try:
        dt = datetime.strptime(cleaned, "%Y-%m-%d %H:%M:%S")
        if is_wib:
            return dt.replace(tzinfo=WIB).astimezone(timezone.utc)
        return dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def build_walk_forward_splits(
    df: pd.DataFrame,
    n_splits: int = 3,
    train_ratio_start: float = 0.5,
    purge_hours: int = 4,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Membuat split chronological expanding-window walk-forward tanpa random shuffling
    dan dengan purge gap antar train dan validation untuk mencegah leakage antar simbol.
    """
    if df is None or df.empty or "timestamp_utc" not in df.columns or n_splits < 1:
        return []

    unique_ts = sorted(df["timestamp_utc"].unique())
    n_ts = len(unique_ts)
    start_idx = int(n_ts * train_ratio_start)
    remaining = n_ts - start_idx
    val_step = remaining // n_splits
    if val_step < 1:
        return []

    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for i in range(n_splits):
        val_start_idx = start_idx + (i * val_step)
        val_end_idx = n_ts if i == n_splits - 1 else start_idx + ((i + 1) * val_step)
        split_ts = unique_ts[val_start_idx]
        val_end_ts = unique_ts[val_end_idx - 1]
        purge_cutoff = split_ts - pd.Timedelta(hours=purge_hours)

        train_df = df[df["timestamp_utc"] <= purge_cutoff]
        val_df = df[(df["timestamp_utc"] >= split_ts) & (df["timestamp_utc"] <= val_end_ts)]
        if not train_df.empty and not val_df.empty:
            splits.append((train_df, val_df))

    return splits


def evaluate_probability_calibration(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray | pd.Series,
    n_bins: int = 5,
) -> dict:
    """
    Mengevaluasi kualitas kalibrasi probabilitas menggunakan Brier score dan
    reliability per probability bucket. Tidak memaksa kalibrasi ulang bila sampel kecil.
    """
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    if len(y_arr) == 0 or len(y_arr) != len(p_arr):
        return {"brier_score": None, "sample_count": 0, "buckets": []}

    brier = round(float(brier_score_loss(y_arr, p_arr)), 4)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    buckets: list[dict] = []

    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        mask = (p_arr >= low) & (p_arr <= high if i == n_bins - 1 else p_arr < high)
        count = int(mask.sum())
        if count == 0:
            continue
        avg_pred = float(p_arr[mask].mean())
        obs_rate = float(y_arr[mask].mean())
        buckets.append({
            "range": f"{low:.2f}-{high:.2f}",
            "count": count,
            "avg_predicted_prob": round(avg_pred, 4),
            "observed_up_rate": round(obs_rate, 4),
            "gap": round(obs_rate - avg_pred, 4),
        })

    return {
        "brier_score": brier,
        "sample_count": int(len(y_arr)),
        "buckets": buckets,
    }


def simulate_trades_realistic(
    df: pd.DataFrame,
    probs: np.ndarray | pd.Series,
    horizon_bars: int = 3,
    long_threshold: float = 0.62,
    short_threshold: float = 0.38,
    sl_atr_mult: float = 1.2,
    tp_atr_mult: float = 2.0,
    fee_bps_per_side: float = 5.5,
    slippage_bps_per_side: float = 3.0,
    funding_bps_per_8h: float = 1.0,
) -> dict:
    """
    Simulasi trading realistis per simbol (tanpa overlapping position per simbol)
    dengan SL/TP, fee taker, slippage, dan funding cost.
    Jika SL dan TP sama-sama tersentuh dalam 1 bar, diasumsikan SL terkena lebih dulu (konservatif).
    """
    if df is None or df.empty or len(df) != len(probs):
        return {
            "trades": 0,
            "win_rate": 0.0,
            "net_expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "by_symbol": {},
        }

    sim_df = df.copy().reset_index(drop=True)
    sim_df["_prob_up"] = np.asarray(probs, dtype=float)
    if "symbol" not in sim_df.columns:
        sim_df["symbol"] = "UNKNOWN"

    cost_rate_rt = 2.0 * (fee_bps_per_side + slippage_bps_per_side) / 10000.0
    funding_per_bar = (funding_bps_per_8h / 10000.0) / 8.0

    trade_results: list[tuple[str, float]] = []

    for sym, grp in sim_df.groupby("symbol", sort=False):
        grp = grp.sort_values("timestamp_utc").reset_index(drop=True)
        n = len(grp)
        idx = 0
        while idx < n - horizon_bars:
            row = grp.iloc[idx]
            p_up = float(row["_prob_up"])
            if p_up >= long_threshold:
                direction = "LONG"
            elif p_up <= short_threshold:
                direction = "SHORT"
            else:
                idx += 1
                continue

            entry = float(row["close"])
            atr = float(row.get("atr_14", 0.0))
            if entry <= 0 or atr <= 0:
                idx += 1
                continue

            risk_dist = sl_atr_mult * atr
            reward_dist = tp_atr_mult * atr
            if direction == "LONG":
                sl = entry - risk_dist
                tp = entry + reward_dist
            else:
                sl = entry + risk_dist
                tp = entry - reward_dist

            exit_price = float(grp.iloc[idx + horizon_bars]["close"])
            bars_held = horizon_bars
            for step in range(1, horizon_bars + 1):
                bar = grp.iloc[idx + step]
                high = float(bar["high"])
                low = float(bar["low"])
                if direction == "LONG":
                    sl_hit = low <= sl
                    tp_hit = high >= tp
                else:
                    sl_hit = high >= sl
                    tp_hit = low <= tp

                if sl_hit:
                    exit_price = sl
                    bars_held = step
                    break
                if tp_hit:
                    exit_price = tp
                    bars_held = step
                    break

            raw_ret = (exit_price - entry) / entry if direction == "LONG" else (entry - exit_price) / entry
            net_ret = raw_ret - cost_rate_rt - (funding_per_bar * bars_held)
            r_multiple = net_ret / (risk_dist / entry)
            trade_results.append((str(sym), r_multiple))
            idx += bars_held  # hindari overlapping position pada simbol yang sama

    if not trade_results:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "net_expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "by_symbol": {},
        }

    r_vals = np.array([r for _, r in trade_results], dtype=float)
    wins = r_vals[r_vals > 0]
    losses = r_vals[r_vals <= 0]
    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    profit_factor = round(gross_profit / gross_loss, 4) if gross_loss > 0 else float("inf")

    equity = np.cumsum(r_vals)
    peaks = np.maximum.accumulate(np.insert(equity, 0, 0.0))[1:]
    drawdowns = peaks - equity
    max_dd = round(float(drawdowns.max()), 4) if len(drawdowns) else 0.0

    by_symbol: dict[str, dict] = {}
    for sym in sorted({s for s, _ in trade_results}):
        sr = np.array([r for s, r in trade_results if s == sym], dtype=float)
        by_symbol[sym] = {
            "trades": int(len(sr)),
            "win_rate": round(float((sr > 0).mean()), 4),
            "net_expectancy_r": round(float(sr.mean()), 4),
        }

    return {
        "trades": int(len(r_vals)),
        "win_rate": round(float((r_vals > 0).mean()), 4),
        "net_expectancy_r": round(float(r_vals.mean()), 4),
        "profit_factor": profit_factor,
        "max_drawdown_r": max_dd,
        "avg_win_r": round(float(wins.mean()), 4) if len(wins) else 0.0,
        "avg_loss_r": round(float(losses.mean()), 4) if len(losses) else 0.0,
        "by_symbol": by_symbol,
    }


def evaluate_promotion_gate(
    metrics: dict,
    cfg: TradingConfig,
    min_trades: int = 30,
    min_windows: int = 2,
) -> tuple[bool, list[str]]:
    """
    Gate promosi model objektif berbasis hasil walk-forward out-of-sample,
    simulasi trading realistis (setelah fee, slippage, funding), dan kalibrasi probabilitas.
    """
    reasons: list[str] = []
    windows_eval = int(metrics.get("walk_forward_windows", 0))
    if windows_eval < min_windows:
        reasons.append(f"walk_forward_windows ({windows_eval}) < {min_windows}")

    trades = int(metrics.get("trades", 0))
    if trades < min_trades:
        reasons.append(f"trades ({trades}) < {min_trades}")

    net_exp = float(metrics.get("net_expectancy_r", -1.0))
    if net_exp <= 0.0:
        reasons.append(f"net_expectancy_r ({net_exp}) <= 0")

    pf = float(metrics.get("profit_factor", 0.0))
    if pf <= 1.0:
        reasons.append(f"profit_factor ({pf}) <= 1.0")

    max_dd_r = float(metrics.get("max_drawdown_r", 999.0))
    max_allowed_dd_r = (
        cfg.max_total_drawdown_pct / cfg.risk_per_trade_pct
        if cfg.risk_per_trade_pct > 0
        else 20.0
    )
    if max_dd_r > max_allowed_dd_r:
        reasons.append(f"max_drawdown_r ({max_dd_r}) > limit ({max_allowed_dd_r:.2f}R)")

    brier = metrics.get("brier_score")
    if brier is None or float(brier) >= 0.250:
        reasons.append(f"brier_score ({brier}) >= 0.250")

    roc_auc = float(metrics.get("roc_auc", 0.0))
    if roc_auc < 0.52:
        reasons.append(f"roc_auc ({roc_auc}) < 0.52")

    return (len(reasons) == 0), reasons


class LearningEngine:
    """
    Mesin evaluasi outcome sinyal & retraining LightGBM tervalidasi:
    - Mendukung timestamp WIB maupun UTC dari Google Sheets
    - Time-based purge 4 jam pada split multi-simbol agar bebas data leakage
    - Evaluasi ROC-AUC, Brier Score, Confusion Matrix, dan Baseline comparison
    """

    def __init__(
        self,
        cfg: TradingConfig,
        storage: SheetsStorage,
        registry_path: str = "models/registry.json",
    ):
        self.cfg = cfg
        self.storage = storage
        self.registry_path = registry_path

    def evaluate_matured_signals(self, base_url: str) -> dict:
        signals = self.storage.read_recent_records("SIGNAL_HISTORY", limit=300)
        existing_outcomes = {
            r.get("Signal_ID") for r in self.storage.read_recent_records("SIGNAL_OUTCOME", limit=500)
        }

        now_utc = datetime.now(timezone.utc)
        kline_cache: dict[str, pd.DataFrame] = {}
        outcome_rows: list[list] = []

        horizon_hours = self.cfg.prediction_horizon_hours
        for sig in signals:
            sig_id = sig.get("Signal_ID", "")
            direction = sig.get("Predicted_Direction", "NEUTRAL")
            if not sig_id or sig_id in existing_outcomes or direction == "NEUTRAL":
                continue

            sig_time = parse_sheet_timestamp_to_utc(sig.get("Timestamp_UTC", ""))
            if sig_time is None:
                continue

            if (now_utc - sig_time).total_seconds() < (horizon_hours + 1) * 3600:
                continue

            symbol = sig.get("Symbol", "")
            if symbol not in kline_cache:
                df, _ = fetch_bybit_perpetual_klines(base_url, symbol, interval="60", limit=max(200, horizon_hours + 50))
                kline_cache[symbol] = df if df is not None else pd.DataFrame()

            df = kline_cache[symbol]
            if df.empty:
                continue

            future_bars = df[df["timestamp_utc"] > sig_time].head(horizon_hours)
            if len(future_bars) < horizon_hours:
                continue

            entry = _parse_float(sig.get("Entry_Price"), 0.0)
            sl = _parse_float(sig.get("Stop_Loss"), 0.0)
            tp = _parse_float(sig.get("Take_Profit"), 0.0)
            actual_exit = _parse_float(future_bars.iloc[-1]["close"])
            max_high = _parse_float(future_bars["high"].max())
            min_low = _parse_float(future_bars["low"].min())

            if direction == "LONG":
                tp_hit = max_high >= tp
                sl_hit = min_low <= sl
                actual_dir = "UP" if actual_exit > entry else "DOWN"
                correct = (tp_hit and not sl_hit) or (actual_exit > entry and not sl_hit)
            else:
                tp_hit = min_low <= tp
                sl_hit = max_high >= sl
                actual_dir = "DOWN" if actual_exit < entry else "UP"
                correct = (tp_hit and not sl_hit) or (actual_exit < entry and not sl_hit)

            outcome_label = "WIN" if correct else "LOSS"
            outcome_rows.append([
                sig_id,
                symbol,
                sig.get("Timestamp_UTC", ""),
                direction,
                entry,
                actual_exit,
                actual_dir,
                str(tp_hit),
                str(sl_hit),
                str(correct),
                outcome_label,
            ])

        inserted = self.storage.append_unique_rows("SIGNAL_OUTCOME", outcome_rows, id_col_index=0)
        return {"evaluated_new": inserted}

    def _extract_outcome_weights(self) -> dict[tuple[str, str], float]:
        weight_map: dict[tuple[str, str], float] = {}

        outcomes = self.storage.read_recent_records("SIGNAL_OUTCOME", limit=500)
        for out in outcomes:
            sym = str(out.get("Symbol", "")).strip()
            label = str(out.get("Outcome", "")).strip().upper()
            dt_utc = parse_sheet_timestamp_to_utc(out.get("Timestamp_UTC", ""))
            if sym and label in ("WIN", "LOSS") and dt_utc is not None:
                key = (sym, dt_utc.strftime("%Y-%m-%d %H:00"))
                # Beri bobot moderat hanya pada pola WIN agar tidak memperkuat noise pada target asli saat LOSS
                weight_map[key] = 1.5 if label == "WIN" else 1.0

        trades = self.storage.read_recent_records("TRADE_HISTORY", limit=500)
        for tr in trades:
            sym = str(tr.get("Symbol", "")).strip()
            net_pnl = _parse_float(tr.get("Net_PnL"), 0.0)
            dt_utc = parse_sheet_timestamp_to_utc(tr.get("Opened_At_UTC", ""))
            if sym and net_pnl != 0.0 and dt_utc is not None:
                key = (sym, dt_utc.strftime("%Y-%m-%d %H:00"))
                weight_map[key] = 1.5 if net_pnl > 0 else 1.0

        return weight_map

    def run_walk_forward_retraining(self, base_url: str, execution_id: str) -> dict:
        horizon_hours = self.cfg.prediction_horizon_hours
        purge_hours = self.cfg.purge_hours
        outcome_weights = self._extract_outcome_weights()
        frames: list[pd.DataFrame] = []

        for sym in self.cfg.watchlist:
            df_1h, _ = fetch_bybit_perpetual_klines(base_url, sym, interval="60", limit=999)
            df_4h, _ = fetch_bybit_perpetual_klines(base_url, sym, interval="240", limit=400)
            if df_1h is not None and len(df_1h) >= max(200, horizon_hours + 80):
                feat = compute_technical_features(df_1h, df_4h, horizon_hours=horizon_hours)
                feat = feat.dropna(subset=FEATURE_COLUMNS + ["target"]).copy()
                feat["symbol"] = sym
                feat["hour_key"] = pd.to_datetime(feat["timestamp_utc"]).dt.strftime("%Y-%m-%d %H:00")
                feat["sample_weight"] = feat.apply(
                    lambda r: outcome_weights.get((r["symbol"], r["hour_key"]), 1.0),
                    axis=1,
                )
                frames.append(feat)

        if not frames:
            return {"status": "SKIPPED", "reason": "Dataset historis tidak mencukupi."}

        full_df = pd.concat(frames, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
        min_required_samples = max(600, horizon_hours * 6)
        if len(full_df) < min_required_samples:
            return {
                "status": "SKIPPED",
                "reason": f"Total sampel ({len(full_df)}) < minimum ({min_required_samples}) untuk horizon {horizon_hours}h.",
            }

        # Chronological expanding-window walk-forward dengan purge gap = horizon + 1 jam
        splits = build_walk_forward_splits(
            full_df,
            n_splits=3,
            train_ratio_start=0.5,
            purge_hours=purge_hours,
        )
        if len(splits) < 2:
            return {
                "status": "SKIPPED",
                "reason": f"Split walk-forward tidak mencukupi ({len(splits)}) dengan purge {purge_hours}h.",
            }

        hyperparams = {
            "n_estimators": 120,
            "learning_rate": 0.04,
            "max_depth": 4,
            "num_leaves": 15,
            "min_child_samples": 25,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "random_state": 42,
            "verbose": -1,
        }

        oos_dfs: list[pd.DataFrame] = []
        oos_y_true: list[np.ndarray] = []
        oos_probs: list[np.ndarray] = []
        window_reports: list[dict] = []
        last_candidate = None

        fee_bps = self.cfg.estimated_fee_rate * 10000.0
        slippage_bps = self.cfg.estimated_slippage_rate * 10000.0
        long_thr = self.cfg.long_prob_threshold / 100.0
        short_thr = self.cfg.short_prob_threshold / 100.0

        for idx, (train_df, val_df) in enumerate(splits, start=1):
            if len(train_df) < 200 or len(val_df) < 50 or val_df["target"].nunique() < 2:
                continue

            X_train, y_train = train_df[FEATURE_COLUMNS], train_df["target"].astype(int)
            w_train = train_df["sample_weight"].values
            X_val, y_val = val_df[FEATURE_COLUMNS], val_df["target"].astype(int)

            candidate = lgb.LGBMClassifier(**hyperparams)
            candidate.fit(X_train, y_train, sample_weight=w_train)
            last_candidate = candidate

            val_probs = candidate.predict_proba(X_val)[:, 1]
            val_preds = (val_probs >= 0.5).astype(int)

            w_sim = simulate_trades_realistic(
                val_df,
                val_probs,
                horizon_bars=horizon_hours,
                long_threshold=long_thr,
                short_threshold=short_thr,
                fee_bps_per_side=fee_bps,
                slippage_bps_per_side=slippage_bps,
            )
            w_cal = evaluate_probability_calibration(y_val.values, val_probs, n_bins=5)
            window_reports.append({
                "window": idx,
                "train_samples": int(len(train_df)),
                "val_samples": int(len(val_df)),
                "accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
                "roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
                "brier_score": w_cal["brier_score"],
                "trades": w_sim["trades"],
                "net_expectancy_r": w_sim["net_expectancy_r"],
                "profit_factor": w_sim["profit_factor"],
            })

            oos_dfs.append(val_df)
            oos_y_true.append(y_val.values)
            oos_probs.append(val_probs)

        if not oos_dfs or last_candidate is None:
            return {"status": "SKIPPED", "reason": "Tidak ada window walk-forward valid untuk dievaluasi."}

        eval_df = pd.concat(oos_dfs, ignore_index=True)
        y_all = np.concatenate(oos_y_true)
        p_all = np.concatenate(oos_probs)
        preds_all = (p_all >= 0.5).astype(int)

        acc = round(float(accuracy_score(y_all, preds_all)), 4)
        baseline_acc = round(float(max(y_all.mean(), 1.0 - y_all.mean())), 4)
        prec = round(float(precision_score(y_all, preds_all, zero_division=0)), 4)
        rec = round(float(recall_score(y_all, preds_all, zero_division=0)), 4)
        f1 = round(float(f1_score(y_all, preds_all, zero_division=0)), 4)
        roc_auc = round(float(roc_auc_score(y_all, p_all)), 4)
        cm = confusion_matrix(y_all, preds_all).tolist()

        cal_report = evaluate_probability_calibration(y_all, p_all, n_bins=5)
        sim_report = simulate_trades_realistic(
            eval_df,
            p_all,
            horizon_bars=horizon_hours,
            long_threshold=long_thr,
            short_threshold=short_thr,
            fee_bps_per_side=fee_bps,
            slippage_bps_per_side=slippage_bps,
        )

        win_learned_count = int((full_df["sample_weight"] == 1.5).sum())
        loss_learned_count = 0
        metrics = {
            "horizon_hours": horizon_hours,
            "purge_hours": purge_hours,
            "walk_forward_windows": len(window_reports),
            "accuracy": acc,
            "baseline_accuracy": baseline_acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "brier_score": cal_report["brier_score"],
            "calibration": cal_report,
            "confusion_matrix": cm,
            "trades": sim_report["trades"],
            "win_rate": sim_report["win_rate"],
            "net_expectancy_r": sim_report["net_expectancy_r"],
            "profit_factor": sim_report["profit_factor"],
            "max_drawdown_r": sim_report["max_drawdown_r"],
            "avg_win_r": sim_report["avg_win_r"],
            "avg_loss_r": sim_report["avg_loss_r"],
            "by_symbol": sim_report["by_symbol"],
            "windows": window_reports,
            "expectancy_r": sim_report["net_expectancy_r"],
            "win_patterns_weighted": win_learned_count,
            "loss_patterns_weighted": loss_learned_count,
        }

        promote, reject_reasons = evaluate_promotion_gate(metrics, self.cfg)
        status = "PROMOTED_ACTIVE" if promote else "REJECTED_CANDIDATE"

        now_wib = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
        version_tag = f"lgbm-v{datetime.now(UTC).strftime('%Y%m%d.%H%M')}"
        os.makedirs("models", exist_ok=True)
        artifact_path = f"models/{version_tag}.pkl"

        with open(artifact_path, "wb") as f:
            pickle.dump(last_candidate, f)

        registry = {"active_version": "lgbm-baseline-v1.0", "previous_version": "", "models": {}}
        if os.path.exists(self.registry_path):
            with open(self.registry_path, "r", encoding="utf-8") as rf:
                registry = json.load(rf)

        if promote:
            registry["previous_version"] = registry.get("active_version", "")
            registry["active_version"] = version_tag

        registry["models"][version_tag] = {
            "artifact_path": artifact_path,
            "trained_at_utc": now_wib,
            "samples": len(full_df),
            "metrics": metrics,
            "status": status,
        }
        with open(self.registry_path, "w", encoding="utf-8") as wf:
            json.dump(registry, wf, indent=2)

        self.storage.append_unique_rows(
            "MODEL_REGISTRY",
            [[
                version_tag,
                version_tag,
                now_wib,
                f"{full_df['timestamp_utc'].iloc[0]} -> {full_df['timestamp_utc'].iloc[-1]}",
                len(full_df),
                json.dumps(metrics),
                json.dumps(hyperparams),
                status,
            ]],
            id_col_index=0,
        )
        note = (
            f"Lolos walk-forward gate ({len(window_reports)} windows, horizon={horizon_hours}h)"
            if promote
            else f"Ditolak gate: {'; '.join(reject_reasons)}"
        )
        self.storage.append_unique_rows(
            "LEARNING_LOG",
            [[
                execution_id,
                now_wib,
                len(full_df),
                json.dumps(metrics),
                status,
                note,
            ]],
            id_col_index=0,
        )
        logger.info("Retraining selesai: %s | status=%s | metrics=%s", version_tag, status, metrics)
        return {
            "status": status,
            "version": version_tag,
            "samples": len(full_df),
            "metrics": metrics,
            "reject_reasons": reject_reasons,
        }
