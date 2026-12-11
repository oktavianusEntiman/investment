from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .config import UTC, enforce_ipv4

enforce_ipv4()


def _create_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1.2, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def get_usd_to_idr() -> float:
    """Mengambil kurs USD ke IDR terkini dengan fallback."""
    try:
        resp = _create_session().get("https://open.er-api.com/v6/latest/USD", timeout=10).json()
        rate = resp.get("rates", {}).get("IDR")
        if rate:
            return float(rate)
    except Exception:
        pass
    return 16200.0


def fetch_bybit_perpetual_klines(
    base_url: str,
    symbol: str,
    interval: str = "60",
    limit: int = 300,
) -> tuple[pd.DataFrame | None, str | None]:
    """
    Mengambil data OHLCV USDT Perpetual langsung dari Bybit V5 (/v5/market/kline)
    agar 100% konsisten dengan instrumen eksekusi.
    Membuang candle terakhir yang belum close agar tidak ada look-ahead bias.
    """
    url = f"{base_url}/v5/market/kline"
    params = {
        "category": "linear",
        "symbol": symbol,
        "interval": interval,
        "limit": limit + 1,  # +1 untuk kompensasi candle berjalan yang akan dibuang
    }

    try:
        resp = _create_session().get(url, params=params, timeout=15).json()
        if resp.get("retCode") != 0:
            return None, f"Bybit Kline Error ({resp.get('retCode')}): {resp.get('retMsg')}"

        raw_list = resp.get("result", {}).get("list", [])
        if not raw_list or len(raw_list) < 60:
            return None, f"Data candle {symbol} ({interval}) tidak mencukupi."

        # Bybit mengembalikan urutan terbaru -> terlama: [startTime, open, high, low, close, volume, turnover]
        df = pd.DataFrame(
            raw_list,
            columns=["start_ms", "open", "high", "low", "close", "volume", "turnover"],
        )
        df["start_ms"] = pd.to_numeric(df["start_ms"], errors="coerce")
        for col in ["open", "high", "low", "close", "volume", "turnover"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["start_ms", "open", "high", "low", "close"])
        df = df.drop_duplicates(subset=["start_ms"]).sort_values("start_ms").reset_index(drop=True)
        df["timestamp_utc"] = pd.to_datetime(df["start_ms"], unit="ms", utc=True)

        # Validasi completed candle: buang candle yang waktu tutupnya > waktu sekarang UTC
        interval_ms = int(interval) * 60 * 1000
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        df = df[(df["start_ms"] + interval_ms) <= now_ms].reset_index(drop=True)

        if len(df) < 60:
            return None, f"Completed candle {symbol} kurang dari 60 bar."

        # Validasi stale data: candle close terakhir tidak boleh tertinggal > 2x interval
        last_close_ms = int(df.iloc[-1]["start_ms"]) + interval_ms
        if (now_ms - last_close_ms) > (2 * interval_ms):
            return None, f"Stale data terdeteksi pada {symbol} (tertinggal > 2 interval)."

        return df, None

    except Exception as e:
        return None, f"Exception fetch_bybit_perpetual_klines({symbol}): {str(e)}"


def compute_technical_features(df_1h: pd.DataFrame, df_4h: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Menghitung indikator teknikal (EMA 9/21, RSI 14, MACD, Momentum, ATR 14, Bollinger Bands,
    Volume, Support/Resistance, Regime) serta konfirmasi Multi-Timeframe 4h tanpa look-ahead bias.
    """
    data = df_1h.copy()

    # Returns / Momentum
    data["ret_1"] = data["close"].pct_change(1)
    data["ret_3"] = data["close"].pct_change(3)
    data["ret_6"] = data["close"].pct_change(6)
    data["roc_12"] = data["close"].pct_change(12)

    # Trend: EMA 9 & 21
    data["ema_9"] = data["close"].ewm(span=9, adjust=False).mean()
    data["ema_21"] = data["close"].ewm(span=21, adjust=False).mean()
    data["dist_ema9"] = (data["close"] - data["ema_9"]) / (data["ema_9"] + 1e-9)
    data["dist_ema21"] = (data["close"] - data["ema_21"]) / (data["ema_21"] + 1e-9)
    data["ema_cross"] = (data["ema_9"] - data["ema_21"]) / (data["ema_21"] + 1e-9)

    # RSI 14
    delta = data["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    data["rsi_14"] = 100 - (100 / (1 + (gain / (loss + 1e-9))))

    # MACD (12, 26, 9)
    ema_12 = data["close"].ewm(span=12, adjust=False).mean()
    ema_26 = data["close"].ewm(span=26, adjust=False).mean()
    data["macd"] = ema_12 - ema_26
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
    data["macd_hist_pct"] = (data["macd"] - data["macd_signal"]) / (data["close"] + 1e-9)

    # ATR 14 & Volatility
    tr = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - data["close"].shift()).abs(),
            (data["low"] - data["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["atr_14"] = tr.rolling(14).mean()
    data["atr_pct"] = data["atr_14"] / (data["close"] + 1e-9)

    # Bollinger Bands (20, 2)
    bb_mid = data["close"].rolling(20).mean()
    bb_std = data["close"].rolling(20).std()
    data["bb_upper"] = bb_mid + (2 * bb_std)
    data["bb_lower"] = bb_mid - (2 * bb_std)
    data["bb_width"] = (data["bb_upper"] - data["bb_lower"]) / (bb_mid + 1e-9)
    data["bb_pos"] = (data["close"] - data["bb_lower"]) / (
        (data["bb_upper"] - data["bb_lower"]) + 1e-9
    )

    # Volume & Support/Resistance 24h
    data["vol_ratio"] = data["volume"] / (data["volume"].rolling(20).mean() + 1e-9)
    res_24 = data["high"].rolling(24).max()
    sup_24 = data["low"].rolling(24).min()
    data["sr_position"] = (data["close"] - sup_24) / ((res_24 - sup_24) + 1e-9)

    # Multi-Timeframe 4H alignment (hanya menggunakan candle 4h yang SUDAH tutup sebelum candle 1h)
    if df_4h is not None and len(df_4h) >= 30:
        htf = df_4h.copy()
        htf["htf_ema9"] = htf["close"].ewm(span=9, adjust=False).mean()
        htf["htf_ema21"] = htf["close"].ewm(span=21, adjust=False).mean()
        htf["htf_trend"] = (htf["htf_ema9"] - htf["htf_ema21"]) / (htf["htf_ema21"] + 1e-9)
        # Waktu tutup candle 4h = start_ms + 4 jam
        htf["htf_close_time"] = htf["timestamp_utc"] + pd.Timedelta(hours=4)
        data["bar_close_time"] = data["timestamp_utc"] + pd.Timedelta(hours=1)

        merged = pd.merge_asof(
            data.sort_values("bar_close_time"),
            htf[["htf_close_time", "htf_trend"]].sort_values("htf_close_time"),
            left_on="bar_close_time",
            right_on="htf_close_time",
            direction="backward",
        )
        data["htf_4h_trend"] = merged["htf_trend"].fillna(0.0).values
        data.drop(columns=["bar_close_time"], inplace=True)
    else:
        data["htf_4h_trend"] = 0.0

    # Target Training: Return 3 jam ke depan lebih tinggi dari close saat ini
    data["target"] = (data["close"].shift(-3) > data["close"]).astype(int)
    return data