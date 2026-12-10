import requests
import pandas as pd
import numpy as np

INVEZGO_API_KEY = "MASUKKAN_API_KEY_INVEZGO_ANDA"
BASE_URL = "https://api.invezgo.com"
HEADERS = {
    "Authorization": f"Bearer {INVEZGO_API_KEY}",
    "Accept": "application/json"
}

def get_idx_chart(ticker: str, limit: int = 100) -> pd.DataFrame:
    """Mengambil data candlestick harian saham IDX dari Invezgo."""
    url = f"{BASE_URL}/analysis/chart/stock/{ticker}"
    resp = requests.get(url, headers=HEADERS, params={"limit": limit}, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    
    # Menyesuaikan struktur array data dari response Invezgo
    records = payload.get("data", payload) if isinstance(payload, dict) else payload
    df = pd.DataFrame(records)
    
    # Normalisasi nama kolom standar OHLCV
    col_map = {c: c.lower() for c in df.columns}
    df.rename(columns=col_map, inplace=True)
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            
    return df.dropna(subset=["close"]).reset_index(drop=True)

def round_idx_tick(price: float) -> int:
    """Membulatkan harga sesuai aturan fraksi harga BEI (Tick Size)."""
    if price < 200:
        return int(round(price))
    elif price < 500:
        return int(round(price / 2) * 2)
    elif price < 2000:
        return int(round(price / 5) * 5)
    elif price < 5000:
        return int(round(price / 10) * 10)
    else:
        return int(round(price / 25) * 25)

def analyze_idx_stock(ticker: str):
    df = get_idx_chart(ticker, limit=120)
    if len(df) < 55:
        return None

    # Hitung Indikator Teknikal
    df["ema20"] = df["close"].ewm(span=20).mean()
    df["ema50"] = df["close"].ewm(span=50).mean()
    
    # RSI 14
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["rsi"] = 100 - (100 / (1 + rs))
    
    # ATR 14 untuk mengukur volatilitas harian
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    
    last = df.iloc[-1]
    prev_resistance = df["high"].tail(20).max()
    
    # Kriteria Entry Sehat (Swing / Trend Following):
    # 1. Tren menengah masih naik (EMA20 > EMA50)
    # 2. Harga dekat area support dinamis EMA20 (selisih maksimal 3%)
    # 3. RSI belum overbought (antara 40 - 65)
    is_uptrend = last["ema20"] > last["ema50"]
    near_support = abs(last["close"] - last["ema20"]) / last["ema20"] <= 0.03
    healthy_rsi = 40 <= last["rsi"] <= 65
    
    if is_uptrend and near_support and healthy_rsi:
        entry_low = round_idx_tick(last["ema20"] * 0.995)
        entry_high = round_idx_tick(last["close"])
        cut_loss = round_idx_tick(last["ema50"] - (0.5 * last["atr"]))
        
        # Rencana Take Profit Bertahap
        tp1 = round_idx_tick(max(prev_resistance, entry_high + 1.5 * last["atr"]))
        tp2 = round_idx_tick(entry_high + 3.0 * last["atr"])
        
        risk_pct = (entry_high - cut_loss) / entry_high * 100
        reward_tp2_pct = (tp2 - entry_high) / entry_high * 100
        
        return {
            "Ticker": ticker,
            "Close": int(last["close"]),
            "RSI": round(last["rsi"], 1),
            "Area Entry": f"{entry_low} - {entry_high}",
            "Cut Loss": f"< {cut_loss} (-{risk_pct:.1f}%)",
            "TP 1 (Resistance)": f"{tp1}",
            "TP 2 (Target Utama)": f"{tp2} (+{reward_tp2_pct:.1f}%)"
        }
    return None

if __name__ == "__main__":
    watchlist = ["BBCA", "BBRI", "BMRI", "ASII", "TLKM", "ADRO", "UNTR", "PGAS", "INDF"]
    print("Memindai saham IDX yang ideal untuk entry...\n")
    for kode in watchlist:
        try:
            hasil = analyze_idx_stock(kode)
            if hasil:
                print(hasil)
        except Exception as e:
            print(f"Skip {kode}: {e}")