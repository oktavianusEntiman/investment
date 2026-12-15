from datetime import datetime, timezone
import json
import os
import pickle
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score
from .config import UTC, TradingConfig
from .market_data import compute_technical_features, fetch_bybit_perpetual_klines
from .predictor import FEATURE_COLUMNS
from .sheets_storage import SheetsStorage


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


class LearningEngine:
    """
    Mesin evaluasi outcome sinyal & retraining LightGBM tervalidasi:
    - Mengevaluasi sinyal historis yang sudah melewati horizon 3 jam tanpa look-ahead bias
    - Menyerap hasil transaksi nyata (WIN & LOSS) dari TRADE_HISTORY dan SIGNAL_OUTCOME
    - Walk-forward out-of-sample validation sebelum mempromosikan model baru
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
        """Memeriksa sinyal di SIGNAL_HISTORY yang berusia >= 4 jam dan mencatat hasilnya ke SIGNAL_OUTCOME."""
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

            ts_str = sig.get("Timestamp_UTC", "").replace(" UTC", "")
            try:
                sig_time = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            except ValueError:
                continue

            # Hanya evaluasi sinyal yang sudah matang (>= 4 jam)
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
        """
        Memetakan pasangan (Symbol, Jam_UTC) dari TRADE_HISTORY & SIGNAL_OUTCOME
        ke bobot pembelajaran: WIN -> 2.5x, LOSS -> 3.0x (TRADE_HISTORY aktual diprioritaskan).
        """
        weight_map: dict[tuple[str, str], float] = {}

        # 1. Baca seluruh hasil evaluasi sinyal matang di SIGNAL_OUTCOME (WIN & LOSS)
        outcomes = self.storage.read_recent_records("SIGNAL_OUTCOME", limit=500)
        for out in outcomes:
            sym = str(out.get("Symbol", "")).strip()
            label = str(out.get("Outcome", "")).strip().upper()
            ts_str = str(out.get("Timestamp_UTC", "")).replace(" UTC", "").strip()
            if sym and label in ("WIN", "LOSS") and ts_str:
                try:
                    dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                    key = (sym, dt.strftime("%Y-%m-%d %H:00"))
                    weight_map[key] = 2.5 if label == "WIN" else 3.0
                except ValueError:
                    pass

        # 2. Baca transaksi tertutup aktual di TRADE_HISTORY (menimpa SIGNAL_OUTCOME jika ada)
        trades = self.storage.read_recent_records("TRADE_HISTORY", limit=500)
        for tr in trades:
            sym = str(tr.get("Symbol", "")).strip()
            net_pnl = _parse_float(tr.get("Net_PnL"), 0.0)
            opened_str = str(tr.get("Opened_At_UTC", "")).replace(" UTC", "").strip()
            if sym and net_pnl != 0.0 and opened_str:
                try:
                    dt = datetime.strptime(opened_str, "%Y-%m-%d %H:%M:%S")
                    key = (sym, dt.strftime("%Y-%m-%d %H:00"))
                    weight_map[key] = 2.5 if net_pnl > 0 else 3.0
                except ValueError:
                    pass

        return weight_map

    def run_walk_forward_retraining(self, base_url: str, execution_id: str) -> dict:
        """
        Melatih candidate model LightGBM menggunakan gabungan data historis watchlist
        + pembobotan simetris untuk pola yang terbukti WIN (2.5x) dan LOSS (3.0x).
        """
        outcome_weights = self._extract_outcome_weights()
        frames: list[pd.DataFrame] = []

        for sym in self.cfg.watchlist:
            df_1h, _ = fetch_bybit_perpetual_klines(base_url, sym, interval="60", limit=999)
            df_4h, _ = fetch_bybit_perpetual_klines(base_url, sym, interval="240", limit=400)
            if df_1h is not None and len(df_1h) >= 200:
                feat = compute_technical_features(df_1h, df_4h)
                feat = feat.iloc[:-3].dropna(subset=FEATURE_COLUMNS + ["target"]).copy()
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

        # Time-series split 80% train / 20% out-of-sample test dengan purge 6 baris
        split_idx = int(len(full_df) * 0.8)
        train_df = full_df.iloc[: split_idx - 6]
        test_df = full_df.iloc[split_idx:]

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
        prec = round(float(precision_score(y_test, preds, zero_division=0)), 4)
        rec = round(float(recall_score(y_test, preds, zero_division=0)), 4)
        f1 = round(float(f1_score(y_test, preds, zero_division=0)), 4)
        brier = round(float(brier_score_loss(y_test, probs)), 4)

        high_conf_mask = (probs >= 0.62) | (probs <= 0.38)
        if high_conf_mask.sum() >= 10:
            hc_preds = (probs[high_conf_mask] >= 0.5).astype(int)
            hc_actual = y_test.values[high_conf_mask]
            win_rate = float((hc_preds == hc_actual).mean())
            expectancy = round((win_rate * 1.85) - ((1.0 - win_rate) * 1.35), 4)
        else:
            win_rate = acc
            expectancy = -1.0

        now_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        version_tag = f"lgbm-v{datetime.now(UTC).strftime('%Y%m%d.%H%M')}"
        os.makedirs("models", exist_ok=True)
        artifact_path = f"models/{version_tag}.pkl"

        promote = (brier < 0.255) and (acc >= 0.52) and (expectancy > 0.0)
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

        win_learned_count = int((full_df["sample_weight"] == 2.5).sum())
        loss_learned_count = int((full_df["sample_weight"] == 3.0).sum())
        metrics = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "brier_score": brier,
            "high_conf_win_rate": round(win_rate, 4),
            "expectancy_r": expectancy,
            "win_patterns_weighted": win_learned_count,
            "loss_patterns_weighted": loss_learned_count,
        }
        registry["models"][version_tag] = {
            "artifact_path": artifact_path,
            "trained_at_utc": now_utc,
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
                now_utc,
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
                now_utc,
                len(full_df),
                json.dumps(metrics),
                status,
                f"Lolos validasi (learned {win_learned_count} WIN & {loss_learned_count} LOSS patterns)" if promote else "Belum melampaui ambang validasi",
            ]],
            id_col_index=0,
        )
        return {
            "status": status,
            "version": version_tag,
            "samples": len(full_df),
            "metrics": metrics,
        }