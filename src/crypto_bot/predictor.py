from dataclasses import dataclass
from datetime import datetime
import json
import os
import pickle
import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import UTC, TradingConfig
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
    signal_strength: str       # "STRONG", "MODERATE", "WEAK"
    confidence_score: float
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
    Hard Regime & Trend Alignment filter agar tidak melawan tren utama / masuk di chop.
    """

    def __init__(self, cfg: TradingConfig, registry_path: str = "models/registry.json"):
        self.cfg = cfg
        self.registry_path = registry_path
        self.active_model = None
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
        except Exception as exc:
            logger.warning("Gagal memuat model dari registry (%s), gunakan baseline fallback.", exc)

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

    def predict_symbol(self, symbol: str, featured_df: pd.DataFrame) -> SignalPrediction | None:
        clean_df = featured_df.dropna(subset=FEATURE_COLUMNS).copy()
        if len(clean_df) < 60:
            return None

        latest = clean_df.iloc[-1]
        X_latest = clean_df.iloc[[-1]][FEATURE_COLUMNS]

        if self.active_model is not None:
            prob_up = float(self.active_model.predict_proba(X_latest)[0][1]) * 100.0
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
            prob_up = float(model.predict_proba(X_latest)[0][1]) * 100.0
            version_used = "lgbm-online-fallback-v1.0"


        prob_down = round(100.0 - prob_up, 2)
        prob_up = round(prob_up, 2)

        trend_class, market_regime = self._classify_regime(latest)
        close_price = float(latest["close"])
        atr = float(latest["atr_14"])
        rsi = float(latest["rsi_14"])
        vol_ratio = float(latest["vol_ratio"])
        htf_trend = float(latest["htf_4h_trend"])

        # Hard Regime & Trend Filter
        is_chop_blocked = self.cfg.block_high_vol_chop and market_regime == "HIGH_VOL_CHOP"
        allow_long = htf_trend >= -0.005 and (
            not self.cfg.require_trend_alignment or trend_class != "DOWNTREND"
        )
        allow_short = htf_trend <= 0.005 and (
            not self.cfg.require_trend_alignment or trend_class != "UPTREND"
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
