import os
import time
import requests
import pandas as pd
import numpy as np
import lightgbm as lgb

# Ambil kredensial dari Environment Variables (GitHub Secrets / OS)
TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Ambang batas probabilitas
LONG_THRESHOLD = 0.60   # >= 60% -> STRONG LONG
SHORT_THRESHOLD = 0.35  # <= 35% -> STRONG SHORT

# Jumlah aset dinamis (Total 7 aset agar aman dari limit 8 req/menit Twelve Data)
TOP_N_CRYPTO = 4
TOP_N_US_STOCKS = 3

def get_usd_to_idr():
    """Mengambil kurs USD ke IDR real-time."""
    try:
        res = requests.get("https://open.er-api.com/v6/latest/USD", timeout=10).json()
        return res["rates"]["IDR"]
    except Exception:
        return 16000.0

def get_dynamic_crypto_list(limit=4):
    """Mengambil daftar kripto terbaik berdasarkan Market Cap & Volume 24 jam."""
    stablecoins = {"usdt", "usdc", "dai", "fdusd", "tusd", "usde", "pyusd", "busd", "usdd"}
    url = "https://api.coingecko.com/api/v3/coins/markets"
    params = {
        "vs_currency": "usd",
        "order": "market_cap_desc",
        "per_page": 20,
        "page": 1,
        "sparkline": "false"
    }
    try:
        res = requests.get(url, params=params, timeout=10).json()
        dynamic_cryptos = []
        for coin in res:
            sym = coin["symbol"].lower()
            if sym not in stablecoins and coin.get("total_volume", 0) > 500_000_000:
                dynamic_cryptos.append(f"{sym.upper()}/USD")
            if len(dynamic_cryptos) >= limit:
                break
        return dynamic_cryptos if dynamic_cryptos else ["BTC/USD", "ETH/USD", "SOL/USD"]
    except Exception:
        return ["BTC/USD", "ETH/USD", "SOL/USD"]

def get_dynamic_us_stocks(limit=3):
    """Memilih saham AS paling aktif hari ini dari kumpulan saham berlikuiditas tinggi."""
    liquid_pool = ["NVDA", "AAPL", "MSFT", "TSLA", "AMD", "META", "AMZN", "GOOGL", "AVGO", "NFLX"]
    symbols_str = ",".join(liquid_pool)
    url = f"https://api.twelvedata.com/quote?symbol={symbols_str}&apikey={TWELVE_DATA_API_KEY}"
    
    try:
        res = requests.get(url, timeout=15).json()
        scored_stocks = []
        for sym in liquid_pool:
            data = res.get(sym, {})
            if "percent_change" in data and "volume" in data:
                pct_move = abs(float(data["percent_change"]))
                vol = float(data["volume"])
                if vol > 10_000_000:
                    scored_stocks.append((sym, pct_move))
        
        scored_stocks.sort(key=lambda x: x[1], reverse=True)
        selected = [x[0] for x in scored_stocks[:limit]]
        return selected if selected else ["NVDA", "TSLA", "AMD"]
    except Exception:
        return ["NVDA", "TSLA", "AMD"]

def fetch_data(symbol, interval="1h", outputsize=500, tz="UTC"):
    """Mengambil data historis OHLCV dari Twelve Data dan membuang candle yang belum tutup."""
    url = f"https://api.twelvedata.com/time_series?symbol={symbol}&interval={interval}&outputsize={outputsize}&timezone={tz}&apikey={TWELVE_DATA_API_KEY}"
    res = requests.get(url, timeout=15).json()
    if "values" not in res:
        raise ValueError(f"{res.get('message', 'Data tidak tersedia')}")
    
    df = pd.DataFrame(res["values"])
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(tz)
    df = df.sort_values("datetime").reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)

    # Buang baris terakhir hanya jika usia candle kurang dari 1 jam (masih berjalan)
    now_tz = pd.Timestamp.now(tz=tz)
    last_candle_open = df.iloc[-1]["datetime"]
    if (now_tz - last_candle_open) < pd.Timedelta(hours=1):
        df = df.iloc[:-1].reset_index(drop=True)

    return df

def add_features(df):
    """Menghitung indikator teknikal dan ATR."""
    df["return_1"] = df["close"].pct_change(1)
    df["return_3"] = df["close"].pct_change(3)
    df["sma_10"] = df["close"].rolling(10).mean()
    df["sma_30"] = df["close"].rolling(30).mean()
    df["dist_sma10"] = (df["close"] - df["sma_10"]) / df["sma_10"]
    df["dist_sma30"] = (df["close"] - df["sma_30"]) / df["sma_30"]

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()

    df["target"] = np.where(df["close"].shift(-1).isna(), np.nan, (df["close"].shift(-1) > df["close"]).astype(float))
    return df

def train_and_predict(df):
    """Melatih model LightGBM per aset dan memprediksi probabilitas candle terakhir."""
    features = ["return_1", "return_3", "dist_sma10", "dist_sma30", "rsi_14", "atr_14"]
    train_df = df.dropna().copy()

    model = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
        verbose=-1
    )
    model.fit(train_df[features], train_df["target"])

    latest_row = df.iloc[[-1]][features]
    prob_up = model.predict_proba(latest_row)[0][1]
    return prob_up, df.iloc[-1]["close"], df.iloc[-1]["atr_14"]

def format_price(usd_val, idr_rate):
    idr_val = usd_val * idr_rate
    if usd_val < 1:
        return f"${usd_val:,.4f} (Rp{idr_val:,.0f})"
    return f"${usd_val:,.2f} (Rp{idr_val:,.0f})"

def analyze_asset(symbol, idr_rate, tz="UTC"):
    df = fetch_data(symbol, interval="1h", tz=tz)
    df = add_features(df)
    prob_up, price, atr = train_and_predict(df)
    prob_pct = prob_up * 100

    sl_dist = 1.5 * atr
    tp1_dist = 2.5 * atr
    tp2_dist = 4.0 * atr

    msg = f"*{symbol} (1h)*\n"
    msg += f"• Harga: {format_price(price, idr_rate)}\n"
    msg += f"• Probabilitas AI: *{prob_pct:.2f}%*\n"

    if prob_up >= LONG_THRESHOLD:
        sl = price - sl_dist
        tp1 = price + tp1_dist
        tp2 = price + tp2_dist
        msg += f"• Sinyal: 🟢 *STRONG LONG (BUY)*\n"
        msg += f"• Entry: {format_price(price, idr_rate)}\n"
        msg += f"• Stop Loss: {format_price(sl, idr_rate)} (-{(sl_dist/price)*100:.2f}%)\n"
        msg += f"• TP 1: {format_price(tp1, idr_rate)} (+{(tp1_dist/price)*100:.2f}%)\n"
        msg += f"• TP 2: {format_price(tp2, idr_rate)} (+{(tp2_dist/price)*100:.2f}%)\n"

    elif prob_up <= SHORT_THRESHOLD:
        sl = price + sl_dist
        tp1 = price - tp1_dist
        tp2 = price - tp2_dist
        msg += f"• Sinyal: 🔴 *STRONG SHORT (SELL)* (Turun {100-prob_pct:.2f}%)\n"
        msg += f"• Entry: {format_price(price, idr_rate)}\n"
        msg += f"• Stop Loss: {format_price(sl, idr_rate)} (+{(sl_dist/price)*100:.2f}%)\n"
        msg += f"• TP 1: {format_price(tp1, idr_rate)} (-{(tp1_dist/price)*100:.2f}%)\n"
        msg += f"• TP 2: {format_price(tp2, idr_rate)} (-{(tp2_dist/price)*100:.2f}%)\n"

    else:
        msg += f"• Sinyal: ⚪ *WAIT / NEUTRAL*\n"

    return msg

def send_telegram(text):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}, timeout=10)

def build_and_send_report(title, emoji, asset_list, idr_rate, tz="UTC"):
    """Memproses daftar aset untuk satu kategori dan mengirimkannya sebagai pesan terpisah."""
    report = f"{emoji} *{title}*\n"
    report += f"Kurs Acuan: $1 = Rp{idr_rate:,.0f}\n"
    report += f"Watchlist Aktif: `{', '.join(asset_list)}`\n\n"

    for idx, asset in enumerate(asset_list):
        try:
            report += analyze_asset(asset, idr_rate, tz=tz) + "\n"
        except Exception as e:
            report += f"*{asset} (1h)*\n• Skip/Error: {str(e)}\n\n"
        
        # Jeda 8 detik antar aset untuk menjaga limit API Twelve Data
        if idx < len(asset_list) - 1:
            time.sleep(8)

    report += "⚠️ _Sinyal 1h (Model: LightGBM). Tutup posisi jika target tidak tersentuh dalam 3-4 jam._"
    send_telegram(report)
    print(report)
    print("-" * 40)

if __name__ == "__main__":
    idr_rate = get_usd_to_idr()
    
    # 1. Proses & Kirim Pesan Khusus CRYPTO (Zona Waktu UTC)
    crypto_assets = get_dynamic_crypto_list(limit=TOP_N_CRYPTO)
    build_and_send_report("AI Quant Signal — CRYPTO", "🪙", crypto_assets, idr_rate, tz="UTC")
    
    # Jeda 8 detik sebelum lanjut ke batch Saham AS
    time.sleep(8)
    
    # 2. Proses & Kirim Pesan Khusus SAHAM AS (Zona Waktu Bursa New York)
    us_assets = get_dynamic_us_stocks(limit=TOP_N_US_STOCKS)
    build_and_send_report("AI Quant Signal — US STOCKS", "🇺🇸", us_assets, idr_rate, tz="America/New_York")