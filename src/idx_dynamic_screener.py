import os
import json
import time
import socket
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import urllib3.util.connection as urllib3_cn
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Ambil seluruh kredensial dari GitHub Secrets
API_CO_ID_KEY = os.getenv("API_CO_ID_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
# API_CO_ID_KEY = "gTua2TuplZzIPsKc6GqJeGPEXxe134iMNK2gLiDB9pk7aXEKPt"
# TELEGRAM_BOT_TOKEN = "9142163305:AAGl_bNgEG2S86HMO3Riktzbsp4m0iRyq2k"
# TELEGRAM_CHAT_ID = "987492264"

BASE_URL = "https://use.api.co.id/stock/idx"
HEADERS = {
    "x-api-co-id": API_CO_ID_KEY,
    "Accept": "application/json"
}

CACHE_FILE = "lq45_watchlist_cache.json"

DEFAULT_LIQUID_UNIVERSE = [
    "ACES", "ADMR", "ADRO", "AKRA", "AMMN", "AMRT", "ANTM", "ARTO", "ASII",
    "BBCA", "BBNI", "BBRI", "BBTN", "BMRI", "BRIS", "BRPT", "BUKA", "CPIN",
    "CTRA", "ESSA", "EXCL", "GGRM", "GOTO", "HRUM", "ICBP", "INCO", "INDF",
    "INKP", "INTP", "ISAT", "ITMG", "JPFA", "JSMR", "KLBF", "MAPI", "MBMA",
    "MDKA", "MEDC", "MIKA", "MTEL", "PGAS", "PGEO", "PTBA", "SIDO", "SMGR",
    "SMRA", "TLKM", "TOWR", "UNTR", "UNVR"
]

# Paksa urllib3 memakai IPv4 (menghindari ConnectionResetError IPv6 di GitHub Actions)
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

def get_dynamic_lq45_watchlist(force_refresh: bool = False) -> list:
    if not force_refresh and os.path.exists(CACHE_FILE):
        file_age_days = (time.time() - os.path.getmtime(CACHE_FILE)) / 86400
        if file_age_days < 30:
            with open(CACHE_FILE, "r") as f:
                return json.load(f)

    tickers = []
    try:
        resp = requests.get(f"{BASE_URL}/indices/LQ45", headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            tickers = [item["symbol"].replace(".JK", "") for item in data if "symbol" in item]
    except Exception:
        pass

    if not tickers:
        tickers = DEFAULT_LIQUID_UNIVERSE

    with open(CACHE_FILE, "w") as f:
        json.dump(tickers, f, indent=2)
    return tickers

HISTORICAL_ENDPOINT = "https://use.api.co.id/stock/idx/prices"  # Sesuaikan dengan hasil tes Langkah 1

def get_idx_data(ticker: str, days: int = 120) -> pd.DataFrame:
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    
    records = []
    # 1. Coba tarik dari API.co.id
    if API_CO_ID_KEY:
        try:
            resp = requests.get(
                HISTORICAL_ENDPOINT,
                headers=HEADERS,
                params={"symbol": ticker, "start_date": start_date, "end_date": end_date},
                timeout=15
            )
            if resp.status_code == 200:
                payload = resp.json()
                records = payload.get("data", payload) if isinstance(payload, dict) else payload
                if isinstance(records, dict) and "results" in records:
                    records = records["results"]
        except Exception:
            pass

    # 2. Fallback otomatis jika endpoint API.co.id belum sesuai / limit habis
    if not records:
        yf_url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}.JK"
        r = requests.get(yf_url, params={"range": "6mo", "interval": "1d"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        if r.status_code == 200:
            res = r.json()["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({
                "date": pd.to_datetime(res["timestamp"], unit="s"),
                "open": q["open"],
                "high": q["high"],
                "low": q["low"],
                "close": q["close"],
                "volume": q["volume"]
            })
            return df.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
        return pd.DataFrame()

    df = pd.DataFrame(records)
    col_map = {}
    for col in df.columns:
        c = col.lower()
        if c in ["date", "tanggal", "datetime"]: col_map[col] = "date"
        elif c in ["open", "pembukaan"]: col_map[col] = "open"
        elif c in ["high", "tertinggi"]: col_map[col] = "high"
        elif c in ["low", "terendah"]: col_map[col] = "low"
        elif c in ["close", "penutupan", "price"]: col_map[col] = "close"
        elif c in ["volume", "vol"]: col_map[col] = "volume"
    df.rename(columns=col_map, inplace=True)

    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

    return df.dropna(subset=["close"]).reset_index(drop=True)

def round_idx_tick(price: float) -> int:
    if price < 200: return int(round(price))
    elif price < 500: return int(round(price / 2) * 2)
    elif price < 2000: return int(round(price / 5) * 5)
    elif price < 5000: return int(round(price / 10) * 10)
    return int(round(price / 25) * 25)

def scan_liquid_market(min_tx_value_idr: float = 15_000_000_000):
    watchlist = get_dynamic_lq45_watchlist()
    candidates = []
    for ticker in watchlist:
        try:
            df = get_idx_data(ticker, days=120)
            if len(df) < 55:
                continue

            df["tx_value"] = df["close"] * df["volume"]
            avg_tx_20d = df["tx_value"].tail(20).mean()
            if avg_tx_20d < min_tx_value_idr:
                continue

            df["ema20"] = df["close"].ewm(span=20).mean()
            df["ema50"] = df["close"].ewm(span=50).mean()
            
            delta = df["close"].diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            df["rsi"] = 100 - (100 / (1 + (gain / (loss + 1e-9))))
            
            tr = pd.concat([
                df["high"] - df["low"],
                (df["high"] - df["close"].shift()).abs(),
                (df["low"] - df["close"].shift()).abs()
            ], axis=1).max(axis=1)
            df["atr"] = tr.rolling(14).mean()
            df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-9)

            last = df.iloc[-1]
            prev_res = df["high"].tail(20).max()

            is_uptrend = last["ema20"] > last["ema50"]
            dist_ema20 = (last["close"] - last["ema20"]) / last["ema20"]
            is_pullback = -0.015 <= dist_ema20 <= 0.03 and (40 <= last["rsi"] <= 62)
            is_breakout = (last["close"] >= prev_res * 0.99) and (last["vol_ratio"] >= 1.5) and (last["rsi"] <= 72)

            if (is_uptrend and is_pullback) or is_breakout:
                setup_type = "BREAKOUT + VOL" if is_breakout else "PULLBACK UPTREND"
                entry_low = round_idx_tick(last["close"] * 0.992)
                entry_high = round_idx_tick(last["close"])
                cut_loss = round_idx_tick(last["close"] - (1.5 * last["atr"]))
                tp1 = round_idx_tick(last["close"] + (2.0 * last["atr"]))
                tp2 = round_idx_tick(last["close"] + (3.5 * last["atr"]))
                score = round((last["vol_ratio"] * 40) + (last["rsi"] * 0.5), 1)

                candidates.append({
                    "Score": score,
                    "Ticker": ticker,
                    "Setup": setup_type,
                    "Last Price": int(last["close"]),
                    "Avg Val (Miliar)": round(avg_tx_20d / 1e9, 1),
                    "Vol Ratio": f"{last['vol_ratio']:.2f}x",
                    "RSI": round(last["rsi"], 1),
                    "Entry Area": f"Rp{entry_low:,} - Rp{entry_high:,}",
                    "Cut Loss": f"Rp{cut_loss:,} (-{(1 - cut_loss/entry_high)*100:.1f}%)",
                    "TP 1 (50%)": f"Rp{tp1:,} (+{(tp1/entry_high - 1)*100:.1f}%)",
                    "TP 2 (50%)": f"Rp{tp2:,} (+{(tp2/entry_high - 1)*100:.1f}%)"
                })

            time.sleep(0.2)
        except Exception as e:
            print(f"[Skip {ticker}] {e}")

    return sorted(candidates, key=lambda x: x["Score"], reverse=True)

if __name__ == "__main__":
    hasil_scan = scan_liquid_market(min_tx_value_idr=15_000_000_000)
    
    if not hasil_scan:
        msg = "📊 *IDX Screener (LQ45)*\nBelum ada saham likuid yang masuk kriteria entry ideal saat ini."
    else:
        lines = [f"📊 *IDX Screener Top Picks ({len(hasil_scan)} Kandidat)*\n"]
        for item in hasil_scan[:5]:  # Kirim 5 terbaik agar rapi di layar iPhone
            lines.append(
                f"*{item['Ticker']}* ({item['Setup']}) | Skor: {item['Score']}\n"
                f"• Harga: Rp{item['Last Price']:,} (RSI {item['RSI']} | Vol {item['Vol Ratio']})\n"
                f"• Entry: `{item['Entry Area']}`\n"
                f"• CL: `{item['Cut Loss']}`\n"
                f"• TP1: `{item['TP 1 (50%)']}` | TP2: `{item['TP 2 (50%)']}`\n"
            )
        msg = "\n".join(lines)
        
    print(msg)
    send_telegram_alert(msg)