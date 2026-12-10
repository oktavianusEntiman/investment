import os
import json
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

API_CO_ID_KEY = "MASUKKAN_API_KEY_APICOID_ANDA"
BASE_URL = "https://use.api.co.id/stock/idx"
HEADERS = {
    "x-api-co-id": API_CO_ID_KEY,
    "Accept": "application/json"
}

CACHE_FILE = "lq45_watchlist_cache.json"

# Daftar fallback konstituen LQ45 & saham likuid sejenis (IDX30 / IDX80)
DEFAULT_LIQUID_UNIVERSE = [
    "ACES", "ADMR", "ADRO", "AKRA", "AMMN", "AMRT", "ANTM", "ARTO", "ASII",
    "BBCA", "BBNI", "BBRI", "BBTN", "BMRI", "BRIS", "BRPT", "BUKA", "CPIN",
    "CTRA", "ESSA", "EXCL", "GGRM", "GOTO", "HRUM", "ICBP", "INCO", "INDF",
    "INKP", "INTP", "ISAT", "ITMG", "JPFA", "JSMR", "KLBF", "MAPI", "MBMA",
    "MDKA", "MEDC", "MIKA", "MTEL", "PGAS", "PGEO", "PTBA", "SIDO", "SMGR",
    "SMRA", "TLKM", "TOWR", "UNTR", "UNVR"
]

def get_dynamic_lq45_watchlist(force_refresh: bool = False) -> list:
    """
    Mengambil daftar saham LQ45 / IDX80 secara dinamis (dengan cache lokal 30 hari)
    agar selalu mengikuti pembaruan rebalancing bursa tanpa membuang limit API.
    """
    if not force_refresh and os.path.exists(CACHE_FILE):
        file_age_days = (time.time() - os.path.getmtime(CACHE_FILE)) / 86400
        if file_age_days < 30:
            with open(CACHE_FILE, "r") as f:
                return json.load(f)

    tickers = []
    # 1. Coba tarik dari endpoint indeks / daftar saham di API.co.id jika tersedia
    try:
        resp = requests.get(f"{BASE_URL}/indices/LQ45", headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            tickers = [item["symbol"].replace(".JK", "") for item in data if "symbol" in item]
    except Exception:
        pass

    # 2. Fallback ke konstituen likuid default jika endpoint indeks belum diaktifkan di paket API
    if not tickers:
        tickers = DEFAULT_LIQUID_UNIVERSE

    with open(CACHE_FILE, "w") as f:
        json.dump(tickers, f, indent=2)
    return tickers

def get_idx_data(ticker: str, days: int = 120) -> pd.DataFrame:
    """Menarik data OHLCV historis + hari berjalan dari API.co.id."""
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    
    url = f"{BASE_URL}/{ticker}/historical"
    resp = requests.get(
        url,
        headers=HEADERS,
        params={"start_date": start_date, "end_date": end_date},
        timeout=15
    )
    resp.raise_for_status()
    payload = resp.json()
    
    records = payload.get("data", payload) if isinstance(payload, dict) else payload
    if isinstance(records, dict) and "results" in records:
        records = records["results"]
        
    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Normalisasi nama kolom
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
    """Pembulatan sesuai fraksi harga BEI."""
    if price < 200: return int(round(price))
    elif price < 500: return int(round(price / 2) * 2)
    elif price < 2000: return int(round(price / 5) * 5)
    elif price < 5000: return int(round(price / 10) * 10)
    return int(round(price / 25) * 25)

def scan_liquid_market(min_tx_value_idr: float = 15_000_000_000):
    """
    Memindai seluruh watchlist LQ45/sejenis secara real-time, menyaring berdasarkan
    likuiditas transaksi (minimal Rp15 Miliar/hari) dan memberi skor peluang entry.
    """
    watchlist = get_dynamic_lq45_watchlist()
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Memindai {len(watchlist)} saham LQ45 & Likuid...\n")
    
    candidates = []
    for ticker in watchlist:
        try:
            df = get_idx_data(ticker, days=120)
            if len(df) < 55:
                continue

            # Hitung estimasi nilai transaksi harian (Close * Volume)
            df["tx_value"] = df["close"] * df["volume"]
            avg_tx_20d = df["tx_value"].tail(20).mean()
            
            # Filter Likuiditas: Abaikan saham yang rata-rata transaksinya di bawah batas minimal
            if avg_tx_20d < min_tx_value_idr:
                continue

            # Indikator Teknikal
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

            # Cek Setup 1: Pullback Uptrend (Buy on Weakness)
            is_uptrend = last["ema20"] > last["ema50"]
            dist_ema20 = (last["close"] - last["ema20"]) / last["ema20"]
            is_pullback = -0.015 <= dist_ema20 <= 0.03 and (40 <= last["rsi"] <= 62)

            # Cek Setup 2: Breakout dengan Lonjakan Volume (Momentum)
            is_breakout = (last["close"] >= prev_res * 0.99) and (last["vol_ratio"] >= 1.5) and (last["rsi"] <= 72)

            if (is_uptrend and is_pullback) or is_breakout:
                setup_type = "BREAKOUT + VOL" if is_breakout else "PULLBACK UPTREND"
                entry_low = round_idx_tick(last["close"] * 0.992)
                entry_high = round_idx_tick(last["close"])
                cut_loss = round_idx_tick(last["close"] - (1.5 * last["atr"]))
                tp1 = round_idx_tick(last["close"] + (2.0 * last["atr"]))
                tp2 = round_idx_tick(last["close"] + (3.5 * last["atr"]))

                # Skor prioritas berdasarkan lonjakan volume & kekuatan tren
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

            # Jeda ringan 0.2 detik agar tidak terkena rate limit API.co.id
            time.sleep(0.2)

        except Exception as e:
            print(f"[Skip {ticker}] {e}")

    # Urutkan kandidat terbaik berdasarkan Score tertinggi
    candidates = sorted(candidates, key=lambda x: x["Score"], reverse=True)
    return candidates

if __name__ == "__main__":
    hasil_scan = scan_liquid_market(min_tx_value_idr=15_000_000_000)
    if not hasil_scan:
        print("Belum ada saham LQ45/likuid yang memenuhi kriteria entry saat ini.")
    else:
        print(f"Ditemukan {len(hasil_scan)} kandidat saham likuid terbaik:\n")
        for item in hasil_scan[:10]:  # Tampilkan Top 10 kandidat teratas
            print(f"★ {item['Ticker']} [{item['Setup']}] | Skor: {item['Score']} | Likuiditas: Rp{item['Avg Val (Miliar)']}M/hari")
            print(f"  Harga: Rp{item['Last Price']:,} | RSI: {item['RSI']} | Vol: {item['Vol Ratio']}")
            print(f"  Entry: {item['Entry Area']} | CL: {item['Cut Loss']} | TP1: {item['TP 1 (50%)']} | TP2: {item['TP 2 (50%)']}\n")