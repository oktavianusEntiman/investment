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


def parse_signal_candle_timestamp_utc(signal_id: str, raw_ts: str) -> datetime | None:
    """
    Mengambil timestamp candle UTC sinyal secara konsisten:
    1. Prioritas: segmen YYYYMMDDHHMM pada Signal_ID (SIG-<SYMBOL>-<YYYYMMDDHHMM>-<DIR>)
       karena selalu berasal dari timestamp candle pembentuk sinyal.
    2. Fallback: parse Timestamp_UTC dari sheet bila format Signal_ID tidak standar.
    """
    if signal_id:
        parts = str(signal_id).strip().split("-")
        if len(parts) >= 4 and len(parts[2]) == 12 and parts[2].isdigit():
            try:
                return datetime.strptime(parts[2], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
            except ValueError:
                pass
    return parse_sheet_timestamp_to_utc(raw_ts)


def build_walk_forward_splits(
    df: pd.DataFrame,
    n_splits: int = 3,
    train_ratio_start: float = 0.5,
    purge_hours: int = 73,
    holdout_ratio: float = 0.0,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Membuat split chronological expanding-window walk-forward tanpa random shuffling
    dan dengan purge gap berbasis timestamp UTC eksak (purge_hours >= horizon_hours + 1).
    Jika holdout_ratio > 0, blok waktu paling akhir disisihkan sebagai final OOS holdout
    dan tidak dimasukkan ke dalam validation windows.
    """
    if df is None or df.empty or "timestamp_utc" not in df.columns or n_splits < 1:
        return []

    work = df.copy()
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True)
    unique_ts = sorted(work["timestamp_utc"].unique())
    n_ts = len(unique_ts)

    if holdout_ratio > 0.0:
        dev_end_idx = max(1, int(n_ts * (1.0 - holdout_ratio)))
        unique_ts = unique_ts[:dev_end_idx]
        n_ts = len(unique_ts)

    start_idx = int(n_ts * train_ratio_start)
    remaining = n_ts - start_idx
    val_step = remaining // n_splits
    if val_step < 1:
        return []

    safe_purge = max(0, int(purge_hours))
    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for i in range(n_splits):
        val_start_idx = start_idx + (i * val_step)
        val_end_idx = n_ts if i == n_splits - 1 else start_idx + ((i + 1) * val_step)
        split_ts = unique_ts[val_start_idx]
        val_end_ts = unique_ts[val_end_idx - 1]
        purge_cutoff = split_ts - pd.Timedelta(hours=safe_purge)

        train_df = work[work["timestamp_utc"] <= purge_cutoff]
        val_df = work[(work["timestamp_utc"] >= split_ts) & (work["timestamp_utc"] <= val_end_ts)]
        if not train_df.empty and not val_df.empty:
            splits.append((train_df, val_df))

    return splits


def split_final_oos_holdout(
    df: pd.DataFrame,
    holdout_ratio: float = 0.15,
    purge_hours: int = 73,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Memisahkan dataset menjadi (dev_df, final_holdout_df) secara kronologis
    dengan purge gap = purge_hours di antara keduanya.
    """
    if df is None or df.empty or "timestamp_utc" not in df.columns or holdout_ratio <= 0.0:
        return (df.copy() if df is not None else pd.DataFrame()), pd.DataFrame()

    work = df.copy()
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True)
    unique_ts = sorted(work["timestamp_utc"].unique())
    n_ts = len(unique_ts)
    if n_ts < 10:
        return work, pd.DataFrame()

    holdout_start_idx = int(n_ts * (1.0 - holdout_ratio))
    holdout_start_ts = unique_ts[holdout_start_idx]
    dev_cutoff_ts = holdout_start_ts - pd.Timedelta(hours=max(0, int(purge_hours)))

    dev_df = work[work["timestamp_utc"] <= dev_cutoff_ts].copy()
    final_holdout_df = work[work["timestamp_utc"] >= holdout_start_ts].copy()
    return dev_df, final_holdout_df


def evaluate_probability_calibration(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray | pd.Series,
    n_bins: int = 5,
    train_prevalence: float | None = None,
    min_bucket_samples: int = 10,
) -> dict:
    """
    Mengevaluasi kualitas kalibrasi probabilitas menggunakan Brier score,
    perbandingan baseline prevalensi training, dan reliability per probability bucket.
    Evaluasi ini bersifat diagnostik dan TIDAK mengubah probabilitas produksi.
    """
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    if len(y_arr) == 0 or len(y_arr) != len(p_arr):
        return {
            "brier_score": None,
            "baseline_brier_score": None,
            "brier_skill_score": None,
            "train_prevalence": None,
            "sample_count": 0,
            "min_bucket_samples": int(min_bucket_samples),
            "applied_to_production": False,
            "buckets": [],
        }

    brier = float(brier_score_loss(y_arr, p_arr))
    ref_prob = (
        float(np.clip(train_prevalence, 0.0, 1.0))
        if train_prevalence is not None
        else float(y_arr.mean())
    )
    baseline_probs = np.full_like(y_arr, ref_prob, dtype=float)
    baseline_brier = float(brier_score_loss(y_arr, baseline_probs))
    bss = (1.0 - (brier / baseline_brier)) if baseline_brier > 0.0 else None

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
            "insufficient_sample": count < int(min_bucket_samples),
        })

    return {
        "brier_score": round(brier, 4),
        "baseline_brier_score": round(baseline_brier, 4),
        "brier_skill_score": round(bss, 4) if bss is not None else None,
        "train_prevalence": round(ref_prob, 4),
        "sample_count": int(len(y_arr)),
        "min_bucket_samples": int(min_bucket_samples),
        "applied_to_production": False,
        "buckets": buckets,
    }



def simulate_trades_realistic(
    df: pd.DataFrame,
    probs: np.ndarray | pd.Series,
    horizon_bars: int = 72,
    long_threshold: float = 0.62,
    short_threshold: float = 0.38,
    sl_atr_mult: float = 1.2,
    tp_atr_mult: float = 2.0,
    fee_bps_per_side: float = 5.5,
    slippage_bps_per_side: float = 3.0,
    funding_bps_per_8h: float = 1.0,
) -> dict:
    """
    Simulasi trading realistis per simbol (tanpa overlapping position per simbol):
    - Entry default menggunakan OPEN bar berikutnya (next-bar open) setelah sinyal close.
    - Jika kolom 'open' tidak tersedia pada DataFrame uji lama, fallback ke 'close' bar berikutnya.
    - Batas holding period menggunakan timestamp UTC eksak (bukan positional index).
    - Jika SL dan TP sama-sama tersentuh dalam 1 bar, diasumsikan SL terkena lebih dulu (konservatif).
    - Funding dihitung sebagai aproksimasi tetap (bukan histori funding aktual exchange).
    """
    empty_result = {
        "trades": 0,
        "win_rate": 0.0,
        "net_expectancy_r": 0.0,
        "profit_factor": 0.0,
        "max_drawdown_r": 0.0,
        "avg_win_r": 0.0,
        "avg_loss_r": 0.0,
        "by_symbol": {},
        "assumptions": {
            "entry_reference": "next_bar_open",
            "funding_model": f"fixed_approx_{funding_bps_per_8h}_bps_per_8h",
            "funding_is_historical_exchange_data": False,
        },
    }
    if df is None or df.empty or len(df) != len(probs):
        return empty_result

    sim_df = df.copy().reset_index(drop=True)
    sim_df["_prob_up"] = np.asarray(probs, dtype=float)
    sim_df["timestamp_utc"] = pd.to_datetime(sim_df["timestamp_utc"], utc=True)
    if "symbol" not in sim_df.columns:
        sim_df["symbol"] = "UNKNOWN"

    cost_rate_rt = 2.0 * (fee_bps_per_side + slippage_bps_per_side) / 10000.0
    funding_per_hour = (funding_bps_per_8h / 10000.0) / 8.0
    has_open = "open" in sim_df.columns

    trade_results: list[tuple[str, float]] = []

    for sym, grp in sim_df.groupby("symbol", sort=False):
        grp = grp.sort_values("timestamp_utc").reset_index(drop=True)
        n = len(grp)
        idx = 0
        while idx < n - 1:
            row = grp.iloc[idx]
            p_up = float(row["_prob_up"])
            if p_up >= long_threshold:
                direction = "LONG"
            elif p_up <= short_threshold:
                direction = "SHORT"
            else:
                idx += 1
                continue

            entry_bar = grp.iloc[idx + 1]
            sig_ts = row["timestamp_utc"]
            entry_ts = entry_bar["timestamp_utc"]
            if (entry_ts - sig_ts).total_seconds() > 3600 * 1.5:
                # Hindari entry melompati gap candle besar
                idx += 1
                continue

            entry = float(entry_bar["open"]) if has_open else float(entry_bar["close"])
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

            window_end_ts = entry_ts + pd.Timedelta(hours=horizon_bars)
            ts_series = grp["timestamp_utc"]
            hold_bars = grp[(ts_series >= entry_ts) & (ts_series <= window_end_ts)]
            if hold_bars.empty:
                idx += 1
                continue

            exit_price = float(hold_bars.iloc[-1]["close"])
            exit_ts = hold_bars.iloc[-1]["timestamp_utc"]
            hours_held = max(1.0, (exit_ts - entry_ts).total_seconds() / 3600.0)
            exit_pos_idx = int(hold_bars.index[-1])

            for bar_idx, bar in hold_bars.iterrows():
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
                    exit_ts = bar["timestamp_utc"]
                    hours_held = max(1.0, (exit_ts - entry_ts).total_seconds() / 3600.0)
                    exit_pos_idx = int(bar_idx)
                    break
                if tp_hit:
                    exit_price = tp
                    exit_ts = bar["timestamp_utc"]
                    hours_held = max(1.0, (exit_ts - entry_ts).total_seconds() / 3600.0)
                    exit_pos_idx = int(bar_idx)
                    break

            raw_ret = (exit_price - entry) / entry if direction == "LONG" else (entry - exit_price) / entry
            net_ret = raw_ret - cost_rate_rt - (funding_per_hour * hours_held)
            r_multiple = net_ret / (risk_dist / entry)
            trade_results.append((str(sym), r_multiple))
            idx = max(idx + 1, exit_pos_idx + 1)  # hindari overlapping position pada simbol yang sama

    if not trade_results:
        return empty_result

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
        "assumptions": {
            "entry_reference": "next_bar_open" if has_open else "next_bar_close_fallback",
            "funding_model": f"fixed_approx_{funding_bps_per_8h}_bps_per_8h",
            "funding_is_historical_exchange_data": False,
        },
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
    Menolak secara ketat bukti yang hilang, None, NaN, atau non-finite.
    """
    reasons: list[str] = []
    if not isinstance(metrics, dict) or not metrics:
        return False, ["metrics kosong atau tidak valid"]

    def _safe_float(key: str) -> float | None:
        val = metrics.get(key)
        if val is None or val == "":
            return None
        try:
            fval = float(val)
            return fval if np.isfinite(fval) else None
        except (TypeError, ValueError):
            return None

    windows_eval = _safe_float("walk_forward_windows")
    if windows_eval is None or int(windows_eval) < min_windows:
        reasons.append(f"walk_forward_windows ({windows_eval}) < {min_windows}")

    trades = _safe_float("trades")
    if trades is None or int(trades) < min_trades:
        reasons.append(f"trades ({trades}) < {min_trades}")

    net_exp = _safe_float("net_expectancy_r")
    if net_exp is None or net_exp <= 0.0:
        reasons.append(f"net_expectancy_r ({net_exp}) <= 0")

    pf = _safe_float("profit_factor")
    if pf is None or pf <= 1.0:
        reasons.append(f"profit_factor ({pf}) <= 1.0")

    max_dd_r = _safe_float("max_drawdown_r")
    max_allowed_dd_r = (
        cfg.max_total_drawdown_pct / cfg.risk_per_trade_pct
        if cfg.risk_per_trade_pct > 0
        else 20.0
    )
    if max_dd_r is None or max_dd_r < 0.0 or max_dd_r > max_allowed_dd_r:
        reasons.append(f"max_drawdown_r ({max_dd_r}) > limit ({max_allowed_dd_r:.2f}R)")

    brier = _safe_float("brier_score")
    if brier is None or brier < 0.0 or brier >= 0.250:
        reasons.append(f"brier_score ({brier}) >= 0.250")

    roc_auc = _safe_float("roc_auc")
    if roc_auc is None or roc_auc < 0.52:
        reasons.append(f"roc_auc ({roc_auc}) < 0.52")

    return (len(reasons) == 0), reasons



class LearningEngine:
    """
    Mesin evaluasi outcome sinyal & retraining LightGBM tervalidasi:
    - Mendukung timestamp WIB maupun UTC dari Google Sheets
    - Time-based purge >= horizon + 1 jam pada split multi-simbol agar bebas data leakage
    - Isolasi sample_weight per window training berdasarkan waktu matang outcome
    - Isolasi final OOS holdout terpisah dari validation windows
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

        horizon_hours = int(self.cfg.prediction_horizon_hours)
        for sig in signals:
            sig_id = str(sig.get("Signal_ID", "")).strip()
            direction = str(sig.get("Predicted_Direction", "NEUTRAL")).strip().upper()
            if not sig_id or sig_id in existing_outcomes or direction == "NEUTRAL":
                continue

            sig_time = parse_signal_candle_timestamp_utc(sig_id, sig.get("Timestamp_UTC", ""))
            if sig_time is None:
                continue

            window_end_utc = sig_time + pd.Timedelta(hours=horizon_hours)
            # Pastikan candle penutup pada window_end_utc sudah benar-benar tutup (+1 jam)
            if (now_utc - sig_time).total_seconds() < (horizon_hours + 1) * 3600:
                continue

            symbol = str(sig.get("Symbol", "")).strip()
            if symbol not in kline_cache:
                df, _ = fetch_bybit_perpetual_klines(
                    base_url,
                    symbol,
                    interval="60",
                    limit=max(200, horizon_hours + 50),
                )
                kline_cache[symbol] = df if df is not None else pd.DataFrame()

            df = kline_cache[symbol]
            if df.empty or "timestamp_utc" not in df.columns:
                continue

            ts_series = pd.to_datetime(df["timestamp_utc"], utc=True)
            future_bars = df[(ts_series > sig_time) & (ts_series <= window_end_utc)].copy()
            if future_bars.empty:
                continue

            future_bars["timestamp_utc"] = pd.to_datetime(future_bars["timestamp_utc"], utc=True)
            future_bars = future_bars.sort_values("timestamp_utc")

            # Wajib memiliki candle tepat di batas akhir horizon (elapsed time eksak)
            end_bar_rows = future_bars[future_bars["timestamp_utc"] == window_end_utc]
            if end_bar_rows.empty:
                continue

            entry = _parse_float(sig.get("Entry_Price"), 0.0)
            sl = _parse_float(sig.get("Stop_Loss"), 0.0)
            tp = _parse_float(sig.get("Take_Profit"), 0.0)
            actual_exit = _parse_float(end_bar_rows.iloc[-1]["close"])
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

    def _build_window_sample_weights(
        self,
        train_df: pd.DataFrame,
        outcome_events: list[tuple[str, str, datetime, float]],
        train_cutoff_utc: datetime,
    ) -> np.ndarray:
        """
        Menghitung sample_weight khusus untuk satu window training.
        Hanya outcome yang sudah matang SEBELUM atau TEPAT PADA train_cutoff_utc
        yang boleh memberi bobot > 1.0 guna mencegah temporal leakage.
        """
        eligible_map: dict[tuple[str, str], float] = {}
        for sym, hour_key, matured_at_utc, weight in outcome_events:
            if matured_at_utc <= train_cutoff_utc:
                eligible_map[(sym, hour_key)] = weight

        if not eligible_map:
            return np.ones(len(train_df), dtype=float)

        hour_keys = pd.to_datetime(train_df["timestamp_utc"], utc=True).dt.strftime("%Y-%m-%d %H:00")
        symbols = train_df["symbol"].astype(str).values
        return np.array(
            [eligible_map.get((sym, hk), 1.0) for sym, hk in zip(symbols, hour_keys)],
            dtype=float,
        )

    def _extract_outcome_events(self, horizon_hours: int) -> list[tuple[str, str, datetime, float]]:
        """
        Mengumpulkan event outcome beserta estimasi waktu matang (matured_at_utc)
        agar dapat difilter secara ketat berdasarkan cutoff tiap window training.
        """
        events: list[tuple[str, str, datetime, float]] = []

        outcomes = self.storage.read_recent_records("SIGNAL_OUTCOME", limit=500)
        for out in outcomes:
            sym = str(out.get("Symbol", "")).strip()
            label = str(out.get("Outcome", "")).strip().upper()
            sig_id = str(out.get("Signal_ID", "")).strip()
            dt_utc = parse_signal_candle_timestamp_utc(sig_id, out.get("Timestamp_UTC", ""))
            if sym and label in ("WIN", "LOSS") and dt_utc is not None:
                matured_at = dt_utc + pd.Timedelta(hours=horizon_hours)
                events.append((sym, dt_utc.strftime("%Y-%m-%d %H:00"), matured_at, 1.5 if label == "WIN" else 1.0))

        trades = self.storage.read_recent_records("TRADE_HISTORY", limit=500)
        for tr in trades:
            sym = str(tr.get("Symbol", "")).strip()
            net_pnl = _parse_float(tr.get("Net_PnL"), 0.0)
            opened_utc = parse_sheet_timestamp_to_utc(tr.get("Opened_At_UTC", ""))
            closed_utc = parse_sheet_timestamp_to_utc(tr.get("Closed_At_UTC", ""))
            if sym and net_pnl != 0.0 and opened_utc is not None:
                matured_at = closed_utc if closed_utc is not None else (opened_utc + pd.Timedelta(hours=horizon_hours))
                events.append((sym, opened_utc.strftime("%Y-%m-%d %H:00"), matured_at, 1.5 if net_pnl > 0 else 1.0))

        return events

    def run_walk_forward_retraining(self, base_url: str, execution_id: str) -> dict:
        horizon_hours = int(self.cfg.prediction_horizon_hours)
        purge_hours = max(int(self.cfg.purge_hours), horizon_hours + 1)
        outcome_events = self._extract_outcome_events(horizon_hours=horizon_hours)
        frames: list[pd.DataFrame] = []

        for sym in self.cfg.watchlist:
            df_1h, _ = fetch_bybit_perpetual_klines(base_url, sym, interval="60", limit=999)
            df_4h, _ = fetch_bybit_perpetual_klines(base_url, sym, interval="240", limit=400)
            if df_1h is not None and len(df_1h) >= max(200, horizon_hours + 80):
                feat = compute_technical_features(df_1h, df_4h, horizon_hours=horizon_hours)
                feat = feat.dropna(subset=FEATURE_COLUMNS + ["target"]).copy()
                feat["symbol"] = sym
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

        # Pisahkan final OOS holdout terisolasi dengan purge_hours
        dev_df, final_holdout_df = split_final_oos_holdout(
            full_df,
            holdout_ratio=0.15,
            purge_hours=purge_hours,
        )
        if len(dev_df) < 300:
            dev_df = full_df
            final_holdout_df = pd.DataFrame()

        # Chronological expanding-window walk-forward dengan purge gap >= horizon + 1 jam
        splits = build_walk_forward_splits(
            dev_df,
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
        last_win_weighted = 0

        fee_bps = self.cfg.estimated_fee_rate * 10000.0
        slippage_bps = self.cfg.estimated_slippage_rate * 10000.0
        long_thr = self.cfg.long_prob_threshold / 100.0
        short_thr = self.cfg.short_prob_threshold / 100.0

        for idx, (train_df, val_df) in enumerate(splits, start=1):
            if len(train_df) < 200 or len(val_df) < 50 or val_df["target"].nunique() < 2:
                continue

            X_train, y_train = train_df[FEATURE_COLUMNS], train_df["target"].astype(int)
            train_cutoff_utc = pd.to_datetime(train_df["timestamp_utc"], utc=True).max().to_pydatetime()
            w_train = self._build_window_sample_weights(train_df, outcome_events, train_cutoff_utc)
            last_win_weighted = int((w_train == 1.5).sum())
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

        win_learned_count = last_win_weighted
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

        # Hanya simpan artefak .pkl dan perbarui registry.json jika kandidat LOLOS gate promosi
        if promote:
            os.makedirs("models", exist_ok=True)
            artifact_path = f"models/{version_tag}.pkl"
            tmp_artifact_path = f"{artifact_path}.tmp"
            with open(tmp_artifact_path, "wb") as f:
                pickle.dump(last_candidate, f)
            os.replace(tmp_artifact_path, artifact_path)

            registry = {"active_version": "lgbm-baseline-v1.0", "previous_version": "", "models": {}}
            if os.path.exists(self.registry_path):
                with open(self.registry_path, "r", encoding="utf-8") as rf:
                    registry = json.load(rf)

            registry["previous_version"] = registry.get("active_version", "")
            registry["active_version"] = version_tag
            registry["models"][version_tag] = {
                "artifact_path": artifact_path,
                "trained_at_utc": now_wib,
                "samples": len(full_df),
                "metrics": metrics,
                "status": status,
            }

            reg_dir = os.path.dirname(self.registry_path) or "."
            os.makedirs(reg_dir, exist_ok=True)
            tmp_reg_path = f"{self.registry_path}.tmp"
            with open(tmp_reg_path, "w", encoding="utf-8") as wf:
                json.dump(registry, wf, indent=2)
            os.replace(tmp_reg_path, self.registry_path)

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
