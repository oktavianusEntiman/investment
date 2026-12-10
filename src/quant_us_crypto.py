from datetime import datetime, timedelta, timezone
import json
import os
import socket
import time
import warnings
from zoneinfo import ZoneInfo

from google.oauth2.service_account import Credentials
import gspread
import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import urllib3.util.connection as urllib3_cn
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")

# ==========================================
# KONFIGURASI & ENVIRONMENT VARIABLES
# ==========================================
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
GCP_SA_KEY = os.getenv("GCP_SA_KEY", "").strip()
GSHEET_ID = os.getenv("GSHEET_ID", "").strip()

# Watchlist Crypto & US Stocks
CRYPTO_WATCHLIST = ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "BNB/USD"]
US_STOCKS_WATCHLIST = ["NVDA", "TSLA", "AMD", "AAPL", "MSFT"]

TIMEFRAME = "1h"
OUTPUT_SIZE = 250  # Jumlah candle historis untuk training cepat LightGBM
API_SLEEP_SECONDS = 9  # Jeda aman agar tidak tembus limit 8 kredit/menit

WIB = ZoneInfo("Asia/Jakarta")
US_EASTERN = ZoneInfo("America/New_York")


def allowed_gai_family():
    """Memaksa IPv4 untuk mencegah ConnectionResetError di GitHub Actions."""
    return socket.AF_INET


urllib3_cn.allowed_gai_family = allowed_gai_family


# ==========================================
# INTEGRASI GOOGLE SHEETS UNTUK STATE & CACHE
# ==========================================
def get_state_worksheet():
    """Membuka atau membuat tab 'State' di Google Sheets."""
    if not GCP_SA_KEY or not GSHEET_ID:
        return None
    try:
        creds_dict = json.loads(GCP_SA_KEY)
        if not isinstance(creds_dict, dict):
            print("[Warning] GCP_SA_KEY bukan format JSON dictionary yang valid, skip Google Sheets.")
            return None
        scopes = ["https://" + "www.googleapis.com/auth/spreadsheets"]
        creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
        client = gspread.authorize(creds)
        sheet = client.open_by_key(GSHEET_ID)
        try:
            ws = sheet.worksheet("State")
        except gspread.WorksheetNotFound:
            ws = sheet.add_worksheet(title="State", rows=20, cols=3)
            ws.update(range_name="A1:C1", values=[["Key", "Value", "Updated_At"]])
        return ws
    except Exception as e:
        print(f"[Warning] Gagal terhubung ke Google Sheets ({e})")
        return None


def read_sheet_state(ws) -> dict:
    if not ws:
        return {}
    try:
        records = ws.get_all_records()
        return {
            str(row["Key"]): str(row["Value"])
            for row in records
            if row.get("Key")
        }
    except Exception as e:
        print(f"[Warning] Gagal membaca state dari Sheet ({e})")
        return {}


def write_sheet_state(ws, key: str, value: str):
    if not ws:
        return
    try:
        now_str = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
        cell = ws.find(key, in_column=1)
        if cell:
            ws.update(range_name=f"B{cell.row}:C{cell.row}", values=[[value, now_str]])
        else:
            ws.append_row([key, value, now_str], value_input_option="USER_ENTERED")
    except Exception as e:
        print(f"[Warning] Gagal menulis '{key}' ke Sheet ({e})")


# ==========================================
# UTILITAS WAKTU, HARI LIBUR & JAM BURSA AS
# ==========================================
def get_wib_now() -> datetime:
    return datetime.now(WIB)


def _calculate_good_friday(year: int) -> str:
    """Menghitung tanggal Good Friday (libur resmi NYSE/NASDAQ yang tidak masuk federal holiday)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    easter_sunday = datetime(year, month, day)
    good_friday = easter_sunday - timedelta(days=2)
    return good_friday.strftime("%Y-%m-%d")


def get_us_market_holiday_name(now_et: datetime) -> str | None:
    """Mengecek apakah tanggal di zona waktu New York (ET) merupakan hari libur bursa AS."""
    date_str = now_et.strftime("%Y-%m-%d")
    year = now_et.year

    # Good Friday selalu menjadi hari libur NYSE/NASDAQ
    if date_str == _calculate_good_friday(year):
        return "Good Friday (NYSE/NASDAQ Holiday)"

    # Hari libur Federal AS yang pasar sahamnya TETAP BUKA (hanya pasar obligasi yang tutup)
    bond_only_holidays = {"Columbus Day", "Veterans Day"}

    try:
        url = f"https://date.nager.at/api/v3/PublicHolidays/{year}/US"
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            for h in resp.json():
                if h.get("date") == date_str and h.get("global", True):
                    name = h.get("name", "US Market Holiday")
                    if name not in bond_only_holidays:
                        return name
    except Exception as e:
        print(f"[Info] Gagal cek API hari libur AS ({e}), lanjut pengecekan hari & jam.")

    return None


def get_us_market_status() -> tuple[bool, str, str]:
    """
    Mengecek status bursa saham AS (NYSE/NASDAQ) menggunakan waktu resmi New York (ET)
    sehingga otomatis akurat baik saat Daylight Saving Time maupun Standard Time.
    Mengembalikan: (is_open, reason, us_trading_date_str)
    """
    now_et = datetime.now(US_EASTERN)
    us_date_str = now_et.strftime("%Y-%m-%d")
    weekday = now_et.weekday()  # 0=Senin ... 5=Sabtu, 6=Minggu

    if weekday >= 5:
        hari = "Sabtu" if weekday == 5 else "Minggu"
        return (
            False,
            f"Akhir Pekan di AS ({hari}, {now_et.strftime('%d %b %Y')} ET)",
            us_date_str,
        )

    holiday_name = get_us_market_holiday_name(now_et)
    if holiday_name:
        return (
            False,
            f"Hari Libur Bursa AS ({holiday_name})",
            us_date_str,
        )

    current_minutes = now_et.hour * 60 + now_et.minute
    open_minutes = 9 * 60 + 30   # 09:30 ET
    close_minutes = 16 * 60      # 16:00 ET

    if not (open_minutes <= current_minutes <= close_minutes):
        return (
            False,
            f"Di luar jam bursa AS ({now_et.strftime('%H:%M')} ET | Reguler: 09:30–16:00 ET)",
            us_date_str,
        )

    return True, "Bursa AS Aktif", us_date_str


# ==========================================
# PENGAMBILAN DATA & KURS (API LAYER)
# ==========================================
def get_usd_to_idr() -> float:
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


def fetch_twelvedata_ohlcv(symbol: str, interval: str = TIMEFRAME, outputsize: int = OUTPUT_SIZE):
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
def build_features(df: pd.DataFrame) -> pd.DataFrame:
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


def predict_signal(symbol: str, usd_idr: float) -> str:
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
# NOTIFIKASI TELEGRAM (DENGAN RETRY & IPv4)
# ==========================================
def send_telegram(message: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials tidak ditemukan. Output konsol:")
        print(message)
        return

    url = "https://" + f"api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }

    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))

    for attempt in range(3):
        try:
            resp = session.post(url, json=payload, timeout=15)
            if resp.status_code == 200:
                print("Berhasil terkirim ke Telegram!")
                return
            else:
                print("Gagal kirim Telegram:", resp.text)
                return
        except requests.exceptions.RequestException as e:
            print(f"Percobaan kirim Telegram {attempt + 1} gagal ({e}), mencoba ulang...")
            time.sleep(2)


# ==========================================
# EKSEKUSI UTAMA
# ==========================================
def main():
    if not TWELVEDATA_API_KEY:
        raise ValueError("Environment variable TWELVEDATA_API_KEY belum diatur!")

    ws = get_state_worksheet()
    state = read_sheet_state(ws)

    now_wib_dt = get_wib_now()
    now_wib = now_wib_dt.strftime("%d %b %Y %H:%M WIB")
    today_wib_str = now_wib_dt.strftime("%Y-%m-%d")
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
    # 2. SCAN US STOCKS (Bursa AS Aktif / 1x Jatah After-Hours)
    # ------------------------------------------
    is_us_open, us_status_reason, _ = get_us_market_status()
    is_us_after_hours_trial = False

    if not is_us_open:
        last_us_closed_run = state.get("us_last_closed_run_date", "")
        if last_us_closed_run != today_wib_str:
            is_us_after_hours_trial = True
            print(
                f"[Info] Bursa AS tutup ({us_status_reason}), menjalankan 1x jatah pengecekan hari ini..."
            )
        else:
            print(f"Skip US Stocks: {us_status_reason} (Jatah 1x hari ini sudah terpakai)")
            us_skip_msg = (
                f"🇺🇸 *AI Quant Signal — US STOCKS (Dijeda)*\n"
                f"🕒 Waktu: {now_wib}\n"
                f"⏸️ *Status:* {us_status_reason}\n"
                f"ℹ️ _Jatah 1x scan di luar jam bursa untuk hari ini ({today_wib_str}) sudah terpakai._\n\n"
                f"🕒 *Jam Operasional Bursa AS (NYSE/NASDAQ):*\n"
                f"• Reguler: `09:30 – 16:00 ET` (`20:30 – 03:00 WIB` saat DST / `21:30 – 04:00 WIB` saat Standard Time)"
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

    if is_us_after_hours_trial:
        write_sheet_state(ws, "us_last_closed_run_date", today_wib_str)

    header_us = "🇺🇸 *AI Quant Signal — US STOCKS*"
    if is_us_after_hours_trial:
        header_us = f"🌙 *AI Quant Post-Market — US STOCKS*\n({us_status_reason})"

    us_msg = (
        f"{header_us}\n"
        f"🕒 Waktu: {now_wib}\n"
        f"💱 Kurs Acuan: $1 = Rp{usd_idr:,.0f}\n"
        f"📋 Watchlist: {', '.join(US_STOCKS_WATCHLIST)}\n\n"
        + "\n".join(us_results)
        + "\n⚠️ _Sinyal 1h (Model: LightGBM). Tutup posisi jika target tidak tersentuh dalam 3-4 jam._"
    )
    send_telegram(us_msg)


if __name__ == "__main__":
    main()