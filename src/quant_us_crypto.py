from datetime import datetime, timedelta, timezone
import json
import os
import time
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

# ==========================================
# KONFIGURASI & ENVIRONMENT VARIABLES
# ==========================================
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# Watchlist Crypto & US Stocks
CRYPTO_WATCHLIST = ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "BNB/USD"]
US_STOCKS_WATCHLIST = ["NVDA", "TSLA", "AMD", "AAPL", "MSFT"]

TIMEFRAME = "1h"
OUTPUT_SIZE = 250  # Jumlah candle historis untuk training cepat LightGBM
API_SLEEP_SECONDS = 9  # Jeda aman agar tidak tembus limit 8 kredit/menit


# ==========================================
# UTILITAS WAKTU & JAM BURSA AS
# ==========================================
def get_wib_now():
    wib = timezone(timedelta(hours=7))
    return datetime.now(wib)


def get_us_market_status():
    """
    Mengecek apakah bursa saham AS (NYSE/NASDAQ) sedang buka dalam waktu WIB.
    Rentang aman: 20:30 WIB - 04:15 WIB (mencakup Daylight Saving Time & Standard Time).
    """
    now = get_wib_now()
    day = now.weekday()  # 0=Senin, ..., 5=Sabtu, 6=Minggu
    current_minutes = now.hour * 60 + now.minute

    open_minutes = 20 * 60 + 30  # 20:30 WIB
    close_minutes = 4 * 60 + 15  # 04:15 WIB

    if day == 6:
        return (
            False,
            "Akhir Pekan (Minggu). Buka kembali Senin pukul 20:30/21:30 WIB.",
        )

    if day == 5 and current_minutes > close_minutes:
        return (
            False,
            "Akhir Pekan (Sabtu). Buka kembali Senin pukul 20:30/21:30 WIB.",
        )

    if day == 0 and current_minutes < open_minutes:
        return (
            False,
            "Di luar jam bursa AS. Sesi Senin baru buka pukul 20:30/21:30 WIB.",
        )

    if close_minutes < current_minutes < open_minutes:
        return (
            False,
            "Di luar jam bursa AS (Jam Operasional: 20:30/21:30 – 04:00 WIB).",
        )

    return True, "Bursa AS Aktif"


# ==========================================
# PENGAMBILAN DATA & KURS (API LAYER)
# ==========================================
def get_usd_to_idr():
    """Mengambil kurs USD ke IDR terkini dengan fallback jika API gagal."""
    try:
        resp = requests.get(
            "https://open.er-api.com/v6/latest/USD", timeout=10
        ).json()
        rate = resp.get("rates", {}).get("IDR")
        if rate:
            return float(rate)
    except Exception:
        pass
    return 16200.0  # Fallback konservatif jika endpoint kurs tidak merespons


def fetch_twelvedata_ohlcv(symbol, interval=TIMEFRAME, outputsize=OUTPUT_SIZE):
    """Menarik data candle dari Twelve Data dengan penanganan rate limit otomatis."""
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVEDATA_API_KEY,
        "format": "JSON",
    }

    for attempt in range(2):
        try:
            resp = requests.get(url, params=params, timeout=15).json()

            # Cek jika terkena limit 8 kredit/menit
            msg = str(resp.get("message", ""))
            if resp.get("code") == 429 or "run out of API credits" in msg:
                if attempt == 0:
                    print(
                        f"[{symbol}] Limit API per menit tercapai. Menunggu 62 detik..."
                    )
                    time.sleep(62)
                    continue
                return None, "Limit API Twelve Data tercapai (8 kredit/menit)."

            if "values" not in resp:
                err_detail = msg if msg else "Data candle tidak tersedia."
                return None, err_detail

            df = pd.DataFrame(resp["values"])
            df["datetime"] = pd.to_datetime(df["datetime"])
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col].astype(float)
            df["volume"] = pd.to_numeric(
                df.get("volume", 0), errors="coerce"
            ).fillna(0)

            # Urutkan dari terlama ke terbaru dan buang candle terakhir yang belum close
            df = df.sort_values("datetime").reset_index(drop=True)
            if len(df) > 2:
                df = df.iloc[:-1].reset_index(drop=True)

            return df, None

        except Exception as e:
            if attempt == 0:
                time.sleep(5)
                continue
            return None, f"Koneksi error: {str(e)}"

    return None, "Gagal mengambil data setelah percobaan ulang."


# ==========================================
# FEATURE ENGINEERING & MODEL LIGHTGBM
# ==========================================
def build_features(df):
    """Menghitung indikator teknikal sebagai fitur input LightGBM."""
    data = df.copy()

    # Return & Momentum
    data["ret_1"] = data["close"].pct_change(1)
    data["ret_3"] = data["close"].pct_change(3)
    data["ret_6"] = data["close"].pct_change(6)

    # Moving Averages & Rasio Harga
    data["ema_9"] = data["close"].ewm(span=9, adjust=False).mean()
    data["ema_21"] = data["close"].ewm(span=21, adjust=False).mean()
    data["ema_50"] = data["close"].ewm(span=50, adjust=False).mean()
    data["dist_ema9"] = (data["close"] - data["ema_9"]) / data["ema_9"]
    data["dist_ema21"] = (data["close"] - data["ema_21"]) / data["ema_21"]
    data["ema_cross"] = (data["ema_9"] - data["ema_21"]) / data["ema_21"]

    # RSI (14)
    delta = data["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    data["rsi_14"] = 100 - (100 / (1 + rs))

    # ATR (14) untuk manajemen risiko (SL & TP)
    high_low = data["high"] - data["low"]
    high_close = (data["high"] - data["close"].shift()).abs()
    low_close = (data["low"] - data["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    data["atr_14"] = tr.rolling(14).mean()
    data["atr_pct"] = data["atr_14"] / data["close"]

    # Target: Apakah harga close 3 jam ke depan lebih tinggi dari close saat ini?
    data["target"] = (data["close"].shift(-3) > data["close"]).astype(int)

    return data


def predict_signal(symbol, usd_idr):
    """Melatih LightGBM pada data historis terbaru dan menghasilkan sinyal trading."""
    df, err = fetch_twelvedata_ohlcv(symbol)
    if err or df is None or len(df) < 80:
        return f"*{symbol} ({TIMEFRAME})*\n- Skip/Error: {err or 'Data historis kurang.'}\n"

    featured = build_features(df)
    feature_cols = [
        "ret_1",
        "ret_3",
        "ret_6",
        "dist_ema9",
        "dist_ema21",
        "ema_cross",
        "rsi_14",
        "atr_pct",
    ]

    # Baris terakhir untuk prediksi real-time, baris sebelumnya untuk training
    latest_row = featured.iloc[[-1]][feature_cols]
    latest_close = float(featured.iloc[-1]["close"])
    latest_atr = float(featured.iloc[-1]["atr_14"])

    train_df = featured.iloc[:-3].dropna(subset=feature_cols + ["target"])
    if len(train_df) < 50:
        return f"*{symbol} ({TIMEFRAME})*\n- Skip/Error: Sampel training tidak mencukupi.\n"

    X_train = train_df[feature_cols]
    y_train = train_df["target"]

    model = lgb.LGBMClassifier(
        n_estimators=80,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    # Probabilitas kenaikan harga (kelas 1)
    prob_up = float(model.predict_proba(latest_row)[0][1]) * 100
    price_idr = latest_close * usd_idr

    # Penentuan Arah & Manajemen Risiko Berbasis ATR
    if prob_up >= 62.0:
        signal_label = "🟢 STRONG BUY (LONG)"
        sl = latest_close - (1.2 * latest_atr)
        tp = latest_close + (2.0 * latest_atr)
    elif prob_up <= 38.0:
        signal_label = "🔴 STRONG SHORT"
        sl = latest_close + (1.2 * latest_atr)
        tp = latest_close - (2.0 * latest_atr)
    else:
        signal_label = "⚪ NEUTRAL / WAIT"
        sl = None
        tp = None

    lines = [
        f"*{symbol} ({TIMEFRAME})*",
        f"- Harga: `${latest_close:,.2f}` (Rp{price_idr:,.0f})",
        f"- AI Prob (Up): `{prob_up:.2f}%` → *{signal_label}*",
    ]

    if sl is not None and tp is not None:
        sl_idr = sl * usd_idr
        tp_idr = tp * usd_idr
        lines.append(f"- Entry: `${latest_close:,.2f}` (Rp{price_idr:,.0f})")
        lines.append(f"- Stop Loss: `${sl:,.2f}` (Rp{sl_idr:,.0f})")
        lines.append(f"- Take Profit: `${tp:,.2f}` (Rp{tp_idr:,.0f})")

    return "\n".join(lines) + "\n"


# ==========================================
# NOTIFIKASI TELEGRAM
# ==========================================
def send_telegram(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials tidak ditemukan. Output konsol:")
        print(message)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    try:
        requests.post(url, json=payload, timeout=15)
    except Exception as e:
        print(f"Gagal mengirim pesan Telegram: {e}")


# ==========================================
# EKSEKUSI UTAMA
# ==========================================
def main():
    if not TWELVEDATA_API_KEY:
        raise ValueError("Environment variable TWELVEDATA_API_KEY belum diatur!")

    now_wib = get_wib_now().strftime("%d %b %Y %H:%M WIB")
    usd_idr = get_usd_to_idr()

    # ------------------------------------------
    # 1. SCAN CRYPTO (24/7)
    # ------------------------------------------
    crypto_results = []
    for idx, coin in enumerate(CRYPTO_WATCHLIST):
        print(f"Memproses Crypto: {coin}...")
        crypto_results.append(predict_signal(coin, usd_idr))
        if idx < len(CRYPTO_WATCHLIST) - 1:
            time.sleep(API_SLEEP_SECONDS)

    crypto_msg = (
        f"🪙 *AI Quant Signal — CRYPTO*\n"
        f"🕒 Waktu: {now_wib}\n"
        f"💱 Kurs Acuan: $1 = Rp{usd_idr:,.0f}\n"
        f"📋 Watchlist: {', '.join(CRYPTO_WATCHLIST)}\n\n"
        + "\n".join(crypto_results)
        + "\n⚠️ _Sinyal 1h (Model: LightGBM). Tutup posisi jika target tidak tersentuh dalam 3-4 jam._"
    )
    send_telegram(crypto_msg)

    # ------------------------------------------
    # 2. SCAN US STOCKS (Hanya Saat Jam Bursa AS)
    # ------------------------------------------
    is_us_open, us_status_reason = get_us_market_status()

    if not is_us_open:
        print(f"Skip US Stocks: {us_status_reason}")
        us_skip_msg = (
            f"🇺🇸 *AI Quant Signal — US STOCKS*\n"
            f"🕒 Waktu: {now_wib}\n"
            f"⏸️ *Skip Scan:* {us_status_reason}\n"
            f"_(Tidak memanggil API Twelve Data di luar jam bursa untuk menghemat kuota)_"
        )
        send_telegram(us_skip_msg)
        return

    # Beri jeda transisi 9 detik sebelum masuk ke loop saham AS
    time.sleep(API_SLEEP_SECONDS)

    us_results = []
    for idx, stock in enumerate(US_STOCKS_WATCHLIST):
        print(f"Memproses US Stock: {stock}...")
        us_results.append(predict_signal(stock, usd_idr))
        if idx < len(US_STOCKS_WATCHLIST) - 1:
            time.sleep(API_SLEEP_SECONDS)

    us_msg = (
        f"🇺🇸 *AI Quant Signal — US STOCKS*\n"
        f"🕒 Waktu: {now_wib}\n"
        f"💱 Kurs Acuan: $1 = Rp{usd_idr:,.0f}\n"
        f"📋 Watchlist: {', '.join(US_STOCKS_WATCHLIST)}\n\n"
        + "\n".join(us_results)
        + "\n⚠️ _Sinyal 1h (Model: LightGBM). Tutup posisi jika target tidak tersentuh dalam 3-4 jam._"
    )
    send_telegram(us_msg)


if __name__ == "__main__":
    main()