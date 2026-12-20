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

        for sig in signals:
            sig_id = sig.get("Signal_ID", "")
            direction = sig.get("Predicted_Direction", "NEUTRAL")
            if not sig_id or sig_id in existing_outcomes or direction == "NEUTRAL":
                continue

            sig_time = parse_sheet_timestamp_to_utc(sig.get("Timestamp_UTC", ""))
            if sig_time is None:
                continue

            if (now_utc - sig_time).total_seconds() < 4 * 3600:
                continue

            symbol = sig.get("Symbol", "")
            if symbol not in kline_cache:
                df, _ = fetch_bybit_perpetual_klines(base_url, symbol, interval="60", limit=200)
                kline_cache[symbol] = df if df is not None else pd.DataFrame()

            df = kline_cache[symbol]
            if df.empty:
                continue

            future_bars = df[df["timestamp_utc"] > sig_time].head(3)
            if len(future_bars) < 3:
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
        outcome_weights = self._extract_outcome_weights()
        frames: list[pd.DataFrame] = []

        for sym in self.cfg.watchlist:
            df_1h, _ = fetch_bybit_perpetual_klines(base_url, sym, interval="60", limit=999)
            df_4h, _ = fetch_bybit_perpetual_klines(base_url, sym, interval="240", limit=400)
            if df_1h is not None and len(df_1h) >= 200:
                feat = compute_technical_features(df_1h, df_4h)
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
        if len(full_df) < 600:
            return {"status": "SKIPPED", "reason": f"Total sampel ({len(full_df)}) < 600."}

        # Chronological split 80/20 dengan time-based purge 4 jam (bebas bocor antar simbol)
        unique_ts = sorted(full_df["timestamp_utc"].unique())
        split_ts = unique_ts[int(len(unique_ts) * 0.8)]
        purge_cutoff = split_ts - pd.Timedelta(hours=4)

        train_df = full_df[full_df["timestamp_utc"] <= purge_cutoff]
        test_df = full_df[full_df["timestamp_utc"] >= split_ts]

        if len(train_df) < 400 or len(test_df) < 100 or test_df["target"].nunique() < 2:
            return {"status": "SKIPPED", "reason": "Split train/test tidak mencukupi atau hanya 1 kelas."}

        X_train, y_train = train_df[FEATURE_COLUMNS], train_df["target"].astype(int)
        w_train = train_df["sample_weight"].values
        X_test, y_test = test_df[FEATURE_COLUMNS], test_df["target"].astype(int)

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
        candidate = lgb.LGBMClassifier(**hyperparams)
        candidate.fit(X_train, y_train, sample_weight=w_train)

        probs = candidate.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        acc = round(float(accuracy_score(y_test, preds)), 4)
        baseline_acc = round(float(max(y_test.mean(), 1.0 - y_test.mean())), 4)
        prec = round(float(precision_score(y_test, preds, zero_division=0)), 4)
        rec = round(float(recall_score(y_test, preds, zero_division=0)), 4)
        f1 = round(float(f1_score(y_test, preds, zero_division=0)), 4)
        brier = round(float(brier_score_loss(y_test, probs)), 4)
        roc_auc = round(float(roc_auc_score(y_test, probs)), 4)
        cm = confusion_matrix(y_test, preds).tolist()

        high_conf_mask = (probs >= 0.62) | (probs <= 0.38)
        if high_conf_mask.sum() >= 10:
            hc_preds = (probs[high_conf_mask] >= 0.5).astype(int)
            hc_actual = y_test.values[high_conf_mask]
            win_rate = float((hc_preds == hc_actual).mean())
            expectancy = round((win_rate * 1.85) - ((1.0 - win_rate) * 1.35), 4)
        else:
            win_rate = acc
            expectancy = -1.0

        now_wib = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
        version_tag = f"lgbm-v{datetime.now(UTC).strftime('%Y%m%d.%H%M')}"
        os.makedirs("models", exist_ok=True)
        artifact_path = f"models/{version_tag}.pkl"

        promote = (brier < 0.250) and (acc >= 0.52) and (roc_auc >= 0.52) and (expectancy > 0.0)
        status = "PROMOTED_ACTIVE" if promote else "REJECTED_CANDIDATE"

        with open(artifact_path, "wb") as f:
            pickle.dump(candidate, f)

        registry = {"active_version": "lgbm-baseline-v1.0", "previous_version": "", "models": {}}
        if os.path.exists(self.registry_path):
            with open(self.registry_path, "r", encoding="utf-8") as rf:
                registry = json.load(rf)

        if promote:
            registry["previous_version"] = registry.get("active_version", "")
            registry["active_version"] = version_tag

        win_learned_count = int((full_df["sample_weight"] == 1.5).sum())
        loss_learned_count = 0
        metrics = {
            "accuracy": acc,
            "baseline_accuracy": baseline_acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "brier_score": brier,
            "confusion_matrix": cm,
            "high_conf_win_rate": round(win_rate, 4),
            "expectancy_r": expectancy,
            "win_patterns_weighted": win_learned_count,
            "loss_patterns_weighted": loss_learned_count,
        }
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
        self.storage.append_unique_rows(
            "LEARNING_LOG",
            [[
                execution_id,
                now_wib,
                len(full_df),
                json.dumps(metrics),
                status,
                f"Lolos validasi (learned {win_learned_count} WIN & {loss_learned_count} LOSS patterns)"
                if promote
                else "Belum melampaui ambang validasi (ROC-AUC / Brier / Expectancy)",
            ]],
            id_col_index=0,
        )
        logger.info("Retraining selesai: %s | status=%s | metrics=%s", version_tag, status, metrics)
        return {
            "status": status,
            "version": version_tag,
            "samples": len(full_df),
            "metrics": metrics,
        }
