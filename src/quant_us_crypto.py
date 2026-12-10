import os
import time
import socket
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import urllib3.util.connection as urllib3_cn
import pandas as pd
import numpy as np
import lightgbm as lgb

# Ambil kredensial dari environment / GitHub Secrets
TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
# TWELVE_DATA_API_KEY = "8502b62f24da419abd3d57b90e6ded41"
# TELEGRAM_BOT_TOKEN = "9142163305:AAGl_bNgEG2S86HMO3Riktzbsp4m0iRyq2k"
# TELEGRAM_CHAT_ID = "987492264"
BASE_URL = "https://api.twelvedata.com"

# Paksa urllib3 memakai IPv4 agar stabil di GitHub Actions
def allowed_gai_family():
    return socket.AF_INET

urllib3_cn.allowed_gai_family = allowed_gai_family

def send_telegram_alert(message: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials tidak ditemukan. Output lokal:\n", message)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }

    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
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
            print(f"Percobaan {attempt + 1} gagal ({e}), mencoba ulang...")
            time.sleep(2)

def get_usd_idr_rate() -> float:
    """Mengambil kurs USD/IDR real-time dari Twelve Data dengan fallback kurs pasar."""
    try:
        resp = requests.get(
            f"{BASE_URL}/price",
            params={"symbol": "USD/IDR", "apikey": TWELVE_DATA_API_KEY},
            timeout=10
        ).json()
        if "price" in resp:
            return float(resp["price"])
    except Exception:
        pass
    return 18390.0  # Fallback kurs acuan USD/IDR

def format_usd_idr(usd_val: float, rate: float) -> str:
    """Memformat nilai menjadi tampilan gabungan USD dan IDR."""
    idr_val = usd_val * rate
    return f"${usd_val:,.2f} (Rp{idr_val:,.0f})"

def fetch_twelvedata(symbol: str, interval: str = "1h", outputsize: int = 1000) -> pd.DataFrame:
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVE_DATA_API_KEY
    }
    resp = requests.get(f"{BASE_URL}/time_series", params=params, timeout=15).json()
    if "values" not in resp:
        raise ValueError(f"Gagal menarik data {symbol}: {resp.get('message', resp)}")
    
    df = pd.DataFrame(resp["values"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df["volume"] = df["volume"].astype(float) if "volume" in df.columns else 0.0
    
    return df.sort_values("datetime").reset_index(drop=True)

def build_features_and_labels(df: pd.DataFrame, horizon: int = 4, threshold: float = 0.006) -> pd.DataFrame:
    df = df.copy()
    
    df["ret_1"] = df["close"].pct_change(1)
    df["ret_4"] = df["close"].pct_change(4)
    df["ret_12"] = df["close"].pct_change(12)
    
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / df["close"]
    
    df["dist_ema20"] = (df["close"] - df["close"].ewm(span=20).mean()) / df["close"]
    df["dist_ema50"] = (df["close"] - df["close"].ewm(span=50).mean()) / df["close"]
    
    if df["volume"].sum() > 0:
        df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-9)
    else:
        df["vol_ratio"] = 1.0

    future_ret = df["close"].shift(-horizon) / df["close"] - 1
    df["target"] = (future_ret > threshold).astype(int)
    
    return df.dropna().reset_index(drop=True)

def run_quant_pipeline(symbol: str, usd_idr: float, interval: str = "1h", threshold: float = 0.006) -> str:
    raw_df = fetch_twelvedata(symbol, interval=interval, outputsize=1000)
    data = build_features_and_labels(raw_df, horizon=4, threshold=threshold)
    
    features = ["ret_1", "ret_4", "ret_12", "atr_pct", "dist_ema20", "dist_ema50", "vol_ratio"]
    split = int(len(data) * 0.8)
    
    X_train, y_train = data[features].iloc[:split], data["target"].iloc[:split]
    
    model = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)
    
    latest_raw = build_features_and_labels(raw_df, horizon=0, threshold=0).iloc[[-1]]
    prob_up = model.predict_proba(latest_raw[features])[0][1]
    
    last_close = latest_raw["close"].values[0]
    atr = latest_raw["atr_14"].values[0]
    
    stop_loss = last_close - (1.5 * atr)
    take_profit = last_close + (3.0 * atr)
    signal = "BUY / LONG" if prob_up >= 0.60 else "WAIT / NEUTRAL"
    
    lines = [
        f"*{symbol}* ({interval})",
        f"• Harga: `{format_usd_idr(last_close, usd_idr)}`",
        f"• Probabilitas AI: `{prob_up:.2%}` -> *{signal}*"
    ]
    if signal == "BUY / LONG":
        lines.extend([
            f"• Entry: `{format_usd_idr(last_close, usd_idr)}`",
            f"• SL: `{format_usd_idr(stop_loss, usd_idr)}` (-{(1 - stop_loss/last_close):.2%})",
            f"• TP: `{format_usd_idr(take_profit, usd_idr)}` (+{(take_profit/last_close - 1):.2%})"
        ])
    return "\n".join(lines)

if __name__ == "__main__":
    kurs_idr = get_usd_idr_rate()
    aset_list = [
        ("BTC/USD", "1h", 0.006),
        ("NVDA", "1h", 0.005)
    ]
    
    laporan = [
        "🤖 *AI Quant Signal (Crypto & US)*",
        f"_Kurs Acuan: $1 = Rp{kurs_idr:,.0f}_\n"
    ]
    for sym, tf, thresh in aset_list:
        try:
            hasil = run_quant_pipeline(sym, kurs_idr, interval=tf, threshold=thresh)
            laporan.append(hasil + "\n")
        except Exception as e:
            laporan.append(f"*{sym}*: Gagal memproses ({e})\n")
            
    pesan_akhir = "\n".join(laporan)
    print(pesan_akhir)
    send_telegram_alert(pesan_akhir)