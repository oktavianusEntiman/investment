from dataclasses import dataclass
import json
import os
import pickle
import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import TradingConfig
from .logging_config import get_logger

logger = get_logger("crypto_bot.predictor")

FEATURE_COLUMNS: list[str] = [
    "ret_1",
    "ret_3",
    "ret_6",
    "roc_12",
    "dist_ema9",
    "dist_ema21",
    "ema_cross",
    "rsi_14",
    "macd_hist_pct",
    "atr_pct",
    "bb_width",
    "bb_pos",
    "vol_ratio",
    "sr_position",
    "htf_4h_trend",
]


@dataclass
class SignalPrediction:
    signal_id: str
    timestamp_utc: str
    symbol: str
    timeframe: str
    current_price: float
    prob_up: float
    prob_down: float
    predicted_direction: str   # "LONG", "SHORT", "NEUTRAL"
    trend_classification: str  # "UPTREND", "DOWNTREND", "SIDEWAYS"
    market_regime: str         # "TRENDING_LOW_VOL", "TRENDING_HIGH_VOL", "RANGING", "HIGH_VOL_CHOP"
    signal_strength: str       # "STRONG", "MODERATE", "WEAK" (turunan edge prob_up, bukan sinyal independen)
    confidence_score: float    # Linear edge dari prob_up (0..100), bukan probabilitas independen
    recommended_entry: float
    stop_loss: float
    take_profit: float
    risk_reward: float
    atr_14: float
    rsi_14: float
    vol_ratio: float
    rank_score: float
    model_version: str


class CryptoPredictor:
    """
    Mesin prediksi LightGBM & Crypto Ranking.
    Mengutamakan model tervalidasi dari models/registry.json serta menerapkan
    Hard Regime, Trend Alignment, Counter-Momentum SIDEWAYS guard, Impulse Candle guard,
    dan Volatility-Shock guard.
    """

    def __init__(self, cfg: TradingConfig, registry_path: str = "models/registry.json"):
        self.cfg = cfg
        self.registry_path = registry_path
        self.active_model = None
        self.active_calibrator = None
        self.model_version = "lgbm-baseline-v1.0"
        self._load_active_model()

    def _load_active_model(self) -> None:
        if not os.path.exists(self.registry_path):
            return
        try:
            with open(self.registry_path, "r", encoding="utf-8") as f:
                registry = json.load(f)
            active_ver = registry.get("active_version")
            models = registry.get("models", {})
            meta = models.get(active_ver, {})
            artifact_path = meta.get("artifact_path", "")
            if artifact_path and os.path.exists(artifact_path):
                with open(artifact_path, "rb") as mf:
                    self.active_model = pickle.load(mf)
                self.model_version = active_ver

            calibrator_path = meta.get("calibrator_path", "")
            if calibrator_path and os.path.exists(calibrator_path):
                with open(calibrator_path, "rb") as cf:
                    self.active_calibrator = pickle.load(cf)
        except Exception as exc:
            logger.warning("Gagal memuat model dari registry (%s), gunakan baseline fallback.", exc)

    def _apply_calibration(self, raw_prob: float) -> float:
        """Menerapkan kalibrator opsional (fitted di train/val) jika tersedia."""
        prob = float(np.clip(raw_prob, 0.0, 1.0))
        cal = self.active_calibrator
        if cal is None:
            return prob
        try:
            if hasattr(cal, "predict_proba"):
                return float(np.clip(cal.predict_proba(np.array([[prob]]))[0][1], 0.0, 1.0))
            if hasattr(cal, "predict"):
                return float(np.clip(cal.predict(np.array([prob]))[0], 0.0, 1.0))
        except Exception as exc:
            logger.warning("Kalibrator gagal diterapkan (%s), fallback ke raw probability.", exc)
        return prob

    def _classify_regime(self, row: pd.Series) -> tuple[str, str]:
        ema_cross = float(row["ema_cross"])
        htf_trend = float(row["htf_4h_trend"])
        atr_pct = float(row["atr_pct"])
        bb_width = float(row["bb_width"])

        if ema_cross > 0.002 and htf_trend >= 0:
            trend = "UPTREND"
        elif ema_cross < -0.002 and htf_trend <= 0:
            trend = "DOWNTREND"
        else:
            trend = "SIDEWAYS"

        high_vol = atr_pct > 0.018 or bb_width > 0.06
        if trend != "SIDEWAYS" and not high_vol:
            regime = "TRENDING_LOW_VOL"
        elif trend != "SIDEWAYS" and high_vol:
            regime = "TRENDING_HIGH_VOL"
        elif high_vol:
            regime = "HIGH_VOL_CHOP"
        else:
            regime = "RANGING"

        return trend, regime

    def _detect_impulse_candle(self, row: pd.Series) -> tuple[bool, bool]:
        """
        Mendeteksi candle impuls kuat untuk menahan entri berlawanan arah momentum.
        Mengembalikan (bullish_impulse, bearish_impulse).
        """
        ret_1 = float(row.get("ret_1", 0.0) or 0.0)
        atr_pct = max(1e-9, float(row.get("atr_pct", 0.0) or 0.0))

        body_dominance = False
        if all(k in row.index for k in ("open", "high", "low", "close")):
            op = float(row["open"])
            hi = float(row["high"])
            lo = float(row["low"])
            cl = float(row["close"])
            candle_range = max(1e-9, hi - lo)
            body_dominance = (abs(cl - op) / candle_range) >= 0.70

        strong_return = abs(ret_1) >= (1.5 * atr_pct)
        moderate_body_impulse = body_dominance and abs(ret_1) >= atr_pct

        bullish_impulse = ret_1 > 0 and (strong_return or moderate_body_impulse)
        bearish_impulse = ret_1 < 0 and (strong_return or moderate_body_impulse)
        return bullish_impulse, bearish_impulse

    def _is_volatility_shock(self, clean_df: pd.DataFrame) -> bool:
        """
        Mendeteksi transisi lonjakan volatilitas mendadak dibanding median 20 bar sebelumnya.
        """
        if len(clean_df) < 21 or "atr_pct" not in clean_df.columns:
            return False
        hist_atr = clean_df["atr_pct"].iloc[-21:-1].astype(float)
        baseline_median = float(hist_atr.median())
        current_atr = float(clean_df["atr_pct"].iloc[-1])
        if baseline_median <= 0:
            return False
        return current_atr > (2.0 * baseline_median)

    def predict_symbol(self, symbol: str, featured_df: pd.DataFrame) -> SignalPrediction | None:
        clean_df = featured_df.dropna(subset=FEATURE_COLUMNS).copy()
        if len(clean_df) < 60:
            return None

        latest = clean_df.iloc[-1]
        X_latest = clean_df.iloc[[-1]][FEATURE_COLUMNS]

        if self.active_model is not None:
            raw_prob = float(self.active_model.predict_proba(X_latest)[0][1])
            prob_up = self._apply_calibration(raw_prob) * 100.0
            version_used = self.model_version
        else:
            horizon_hours = int(getattr(self.cfg, "prediction_horizon_hours", 72))
            if "timestamp_utc" not in clean_df.columns:
                logger.warning(
                    "predict_symbol(%s): kolom timestamp_utc tidak tersedia untuk online fallback training.",
                    symbol,
                )
                return None
            latest_ts = pd.to_datetime(latest["timestamp_utc"], utc=True)
            cutoff_ts = latest_ts - pd.Timedelta(hours=horizon_hours)
            ts_series = pd.to_datetime(clean_df["timestamp_utc"], utc=True)
            train_df = clean_df[ts_series <= cutoff_ts].dropna(subset=FEATURE_COLUMNS + ["target"])
            if len(train_df) < 50 or train_df["target"].nunique() < 2:
                return None
            model = lgb.LGBMClassifier(
                n_estimators=80,
                learning_rate=0.05,
                max_depth=4,
                num_leaves=15,
                subsample_for_bin=200,
                random_state=42,
                verbose=-1,
            )
            model.fit(train_df[FEATURE_COLUMNS], train_df["target"])
            raw_prob = float(model.predict_proba(X_latest)[0][1])
            prob_up = self._apply_calibration(raw_prob) * 100.0
            version_used = "lgbm-online-fallback-v1.0"

        prob_up = round(prob_up, 2)
        prob_down = round(100.0 - prob_up, 2)

        trend_class, market_regime = self._classify_regime(latest)
        bullish_impulse, bearish_impulse = self._detect_impulse_candle(latest)
        vol_shock = self._is_volatility_shock(clean_df)

        close_price = float(latest["close"])
        atr = float(latest["atr_14"])
        rsi = float(latest["rsi_14"])
        vol_ratio = float(latest["vol_ratio"])
        ema_cross = float(latest["ema_cross"])
        htf_trend = float(latest["htf_4h_trend"])

        # Hard Regime, Trend Alignment, Counter-Momentum SIDEWAYS & Impulse Filters
        # Catatan: RSI sengaja TIDAK dipakai sebagai veto tunggal (>70 / <30).
        is_chop_blocked = self.cfg.block_high_vol_chop and (
            market_regime == "HIGH_VOL_CHOP" or vol_shock
        )

        sideways_long_ok = trend_class != "SIDEWAYS" or ema_cross >= 0.0
        sideways_short_ok = trend_class != "SIDEWAYS" or ema_cross <= 0.0

        allow_long = (
            htf_trend >= -0.005
            and (not self.cfg.require_trend_alignment or trend_class != "DOWNTREND")
            and (not self.cfg.require_trend_alignment or sideways_long_ok)
            and not bearish_impulse
        )
        allow_short = (
            htf_trend <= 0.005
            and (not self.cfg.require_trend_alignment or trend_class != "UPTREND")
            and (not self.cfg.require_trend_alignment or sideways_short_ok)
            and not bullish_impulse
        )

        if is_chop_blocked:
            direction = "NEUTRAL"
            sl = close_price - (1.2 * atr)
            tp = close_price + (2.0 * atr)
        elif prob_up >= self.cfg.long_prob_threshold and allow_long:
            direction = "LONG"
            sl = close_price - (1.2 * atr)
            tp = close_price + (2.0 * atr)
        elif prob_up <= self.cfg.short_prob_threshold and allow_short:
            direction = "SHORT"
            sl = close_price + (1.2 * atr)
            tp = close_price - (2.0 * atr)
        else:
            direction = "NEUTRAL"
            sl = close_price - (1.2 * atr)
            tp = close_price + (2.0 * atr)

        risk_dist = abs(close_price - sl)
        reward_dist = abs(tp - close_price)
        rr_ratio = round(reward_dist / (risk_dist + 1e-9), 2)

        # Derived probability edge (BUKAN validasi/probabilitas independen)
        edge_distance = abs(prob_up - 50.0)
        confidence = round(min(100.0, (edge_distance / 50.0) * 100.0), 1)
        if edge_distance >= 18.0:
            strength = "STRONG"
        elif edge_distance >= 12.0:
            strength = "MODERATE"
        else:
            strength = "WEAK"

        regime_bonus = 10.0 if market_regime in ("TRENDING_LOW_VOL", "TRENDING_HIGH_VOL") else -5.0
        vol_bonus = min(15.0, max(-5.0, (vol_ratio - 1.0) * 10.0))
        rank_score = round((confidence * 0.55) + (rr_ratio * 10.0) + regime_bonus + vol_bonus, 2)

        bar_dt = pd.to_datetime(latest["timestamp_utc"], utc=True)
        bar_ts = bar_dt.strftime("%Y%m%d%H%M")
        signal_candle_utc = bar_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        signal_id = f"SIG-{symbol}-{bar_ts}-{direction}"

        return SignalPrediction(
            signal_id=signal_id,
            timestamp_utc=signal_candle_utc,
            symbol=symbol,
            timeframe="1h",
            current_price=close_price,
            prob_up=prob_up,
            prob_down=prob_down,
            predicted_direction=direction,
            trend_classification=trend_class,
            market_regime=market_regime,
            signal_strength=strength,
            confidence_score=confidence,
            recommended_entry=close_price,
            stop_loss=sl,
            take_profit=tp,
            risk_reward=rr_ratio,
            atr_14=atr,
            rsi_14=round(rsi, 2),
            vol_ratio=round(vol_ratio, 2),
            rank_score=rank_score,
            model_version=version_used,
        )

    def rank_signals(self, predictions: list[SignalPrediction]) -> list[SignalPrediction]:
        return sorted(predictions, key=lambda s: s.rank_score, reverse=True)
