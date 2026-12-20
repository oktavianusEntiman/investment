from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests

from .config import enforce_ipv4
from .logging_config import get_logger
from .retry import create_retry_session

enforce_ipv4()
logger = get_logger("crypto_bot.market_data")

_SESSION: requests.Session | None = None


def _get_session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        _SESSION = create_retry_session(total_retries=3, backoff_factor=1.2)
    return _SESSION


def get_usd_to_idr() -> float:
    """Mengambil kurs USD ke IDR terkini dengan fallback terlog."""
    fallback_rate = 16200.0
    try:
        resp = _get_session().get("https://open.er-api.com/v6/latest/USD", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        rate = data.get("rates", {}).get("IDR")
        if rate and float(rate) > 0:
            return float(rate)
        logger.warning("Kurs IDR tidak ditemukan pada response API, memakai fallback %.0f", fallback_rate)
    except Exception as exc:
        logger.warning("Gagal mengambil kurs USD/IDR (%s), memakai fallback %.0f", exc, fallback_rate)
    return fallback_rate


def validate_ohlcv_dataframe(
    df: pd.DataFrame,
    symbol: str,
    interval: str,
    min_candles: int = 60,
    max_stale_intervals: int = 2,
    now_ms: int | None = None,
) -> tuple[pd.DataFrame | None, str | None, dict]:
    """
    Validasi ketat OHLCV:
    - Konversi numerik & buang NaN
    - Hapus duplicate timestamp
    - Hapus incomplete candle (waktu tutup > now_ms)
    - Validasi konsistensi harga (high >= low, high >= open/close, low <= open/close, close > 0, volume >= 0)
    - Deteksi missing candle (gap > interval_ms)
    - Validasi stale data (tertinggal > max_stale_intervals)
    """
    quality = {
        "symbol": symbol,
        "interval": interval,
        "duplicates_removed": 0,
        "invalid_ohlc_removed": 0,
        "incomplete_removed": 0,
        "gap_count": 0,
        "volume_available": True,
        "status": "OK",
    }

    if df is None or df.empty:
        quality["status"] = "EMPTY"
        return None, f"Data candle {symbol} ({interval}) kosong.", quality

    clean = df.copy()
    clean["start_ms"] = pd.to_numeric(clean["start_ms"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume", "turnover"]:
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")

    clean = clean.dropna(subset=["start_ms", "open", "high", "low", "close"])

    before_dup = len(clean)
    clean = clean.drop_duplicates(subset=["start_ms"]).sort_values("start_ms").reset_index(drop=True)
    quality["duplicates_removed"] = before_dup - len(clean)

    # Validasi integritas OHLC & volume non-negatif
    valid_ohlc = (
        (clean["open"] > 0)
        & (clean["high"] > 0)
        & (clean["low"] > 0)
        & (clean["close"] > 0)
        & (clean["high"] >= clean["low"])
        & (clean["high"] >= clean[["open", "close"]].max(axis=1))
        & (clean["low"] <= clean[["open", "close"]].min(axis=1))
    )
    if "volume" in clean.columns:
        valid_ohlc = valid_ohlc & (clean["volume"].fillna(-1) >= 0)
        quality["volume_available"] = bool((clean["volume"] > 0).any())
    else:
        quality["volume_available"] = False

    before_ohlc = len(clean)
    clean = clean[valid_ohlc].reset_index(drop=True)
    quality["invalid_ohlc_removed"] = before_ohlc - len(clean)

    if quality["invalid_ohlc_removed"] > 0:
        logger.warning(
            "%s (%s): %d candle OHLC tidak valid dibuang.",
            symbol,
            interval,
            quality["invalid_ohlc_removed"],
        )

    clean["timestamp_utc"] = pd.to_datetime(clean["start_ms"], unit="ms", utc=True)

    # Buang incomplete candle
    interval_ms = int(interval) * 60 * 1000
    if now_ms is None:
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    before_inc = len(clean)
    clean = clean[(clean["start_ms"] + interval_ms) <= now_ms].reset_index(drop=True)
    quality["incomplete_removed"] = before_inc - len(clean)

    if len(clean) < min_candles:
        quality["status"] = "INSUFFICIENT"
        return None, f"Completed candle {symbol} ({interval}) kurang dari {min_candles} bar ({len(clean)}).", quality

    # Deteksi gap / missing candles
    diffs = clean["start_ms"].diff().dropna()
    gap_count = int((diffs > interval_ms).sum())
    quality["gap_count"] = gap_count
    if gap_count > 0:
        logger.warning("%s (%s): terdeteksi %d gap/missing candle pada histori.", symbol, interval, gap_count)

    # Validasi stale data
    last_close_ms = int(clean.iloc[-1]["start_ms"]) + interval_ms
    if (now_ms - last_close_ms) > (max_stale_intervals * interval_ms):
        quality["status"] = "STALE"
        return None, f"Stale data terdeteksi pada {symbol} ({interval}): tertinggal > {max_stale_intervals} interval.", quality

    return clean, None, quality


def fetch_bybit_perpetual_klines(
    base_url: str,
    symbol: str,
    interval: str = "60",
    limit: int = 300,
) -> tuple[pd.DataFrame | None, str | None]:
    """
    Mengambil data OHLCV USDT Perpetual asli langsung dari Bybit V5 (/v5/market/kline).
    Catatan: Volume dan turnover berasal langsung dari market Perpetual Bybit (real volume).
    """
    url = f"{base_url.rstrip('/')}/v5/market/kline"
    params = {
        "category": "linear",
        "symbol": symbol,
        "interval": interval,
        "limit": limit + 1,  # +1 untuk kompensasi candle berjalan yang akan dibuang
    }

    try:
        http_resp = _get_session().get(url, params=params, timeout=15)
        if http_resp.status_code != 200:
            return None, f"Bybit HTTP Error {http_resp.status_code} saat fetch kline {symbol}"

        resp = http_resp.json()
        if resp.get("retCode") != 0:
            return None, f"Bybit Kline Error ({resp.get('retCode')}): {resp.get('retMsg')}"

        raw_list = resp.get("result", {}).get("list", [])
        if not raw_list or len(raw_list) < 60:
            return None, f"Data candle {symbol} ({interval}) tidak mencukupi ({len(raw_list)})."

        df = pd.DataFrame(
            raw_list,
            columns=["start_ms", "open", "high", "low", "close", "volume", "turnover"],
        )
        clean_df, err, _quality = validate_ohlcv_dataframe(
            df=df,
            symbol=symbol,
            interval=interval,
            min_candles=60,
            max_stale_intervals=2,
        )
        return clean_df, err

    except requests.RequestException as exc:
        logger.error("Network error fetch_bybit_perpetual_klines(%s): %s", symbol, exc)
        return None, f"Network error fetch_bybit_perpetual_klines({symbol}): {exc}"
    except Exception as exc:
        logger.error("Exception fetch_bybit_perpetual_klines(%s): %s", symbol, exc)
        return None, f"Exception fetch_bybit_perpetual_klines({symbol}): {exc}"


def compute_technical_features(
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame | None = None,
    horizon_hours: int = 72,
) -> pd.DataFrame:
    """
    Menghitung indikator teknikal (EMA 9/21, RSI 14, MACD, Momentum, ATR 14, Bollinger Bands,
    Volume, Support/Resistance) serta konfirmasi Multi-Timeframe 4h tanpa look-ahead bias.

    PERBAIKAN STEP 1:
    - Horizon prediksi dapat dikonfigurasi (default 72 jam / 3 hari; rentang 24-120 jam).
    - Target training HANYA menggunakan pencocokan timestamp UTC eksak (t + horizon_hours)
      sehingga missing candle maupun incomplete future window selalu menghasilkan NaN.
    - Tidak melakukan positional shift(-horizon_hours) jika timestamp_utc tidak tersedia.
    - Duplicate timestamp dibersihkan dan diurutkan ascending sebelum perhitungan fitur/target.
    """
    if horizon_hours < 24 or horizon_hours > 120:
        raise ValueError(f"horizon_hours harus di rentang 24-120 (1-5 hari), diterima: {horizon_hours}")

    data = df_1h.copy()
    has_ts = "timestamp_utc" in data.columns
    if has_ts:
        data["timestamp_utc"] = pd.to_datetime(data["timestamp_utc"], utc=True)
        data = data.drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc").reset_index(drop=True)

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
    if has_ts and df_4h is not None and len(df_4h) >= 30 and "timestamp_utc" in df_4h.columns:
        htf = df_4h.copy()
        htf["timestamp_utc"] = pd.to_datetime(htf["timestamp_utc"], utc=True)
        htf = htf.drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc").reset_index(drop=True)
        htf["htf_ema9"] = htf["close"].ewm(span=9, adjust=False).mean()
        htf["htf_ema21"] = htf["close"].ewm(span=21, adjust=False).mean()
        htf["htf_trend"] = (htf["htf_ema9"] - htf["htf_ema21"]) / (htf["htf_ema21"] + 1e-9)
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

    # Target Training: HANYA pencocokan timestamp UTC eksak (t + horizon_hours)
    if has_ts:
        close_by_ts = data.set_index("timestamp_utc")["close"]
        future_ts = data["timestamp_utc"] + pd.Timedelta(hours=horizon_hours)
        future_close = future_ts.map(close_by_ts)
        data["target"] = np.where(
            future_close.notna(),
            (future_close > data["close"]).astype(float),
            np.nan,
        )
    else:
        logger.warning(
            "compute_technical_features: kolom timestamp_utc tidak ditemukan; target diset NaN untuk mencegah positional leakage."
        )
        data["target"] = np.nan

    return data

