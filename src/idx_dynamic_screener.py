from datetime import datetime, timedelta
import html
import json
import os
import re
import socket
import time
import urllib.parse
import xml.etree.ElementTree as ET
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

# ==========================================
# KONFIGURASI & ENVIRONMENT VARIABLES
# ==========================================
API_CO_ID_KEY = os.getenv("API_CO_ID_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
GCP_SA_KEY = os.getenv("GCP_SA_KEY", "").strip()
GSHEET_ID = os.getenv("GSHEET_ID", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

BASE_URL = "https://" + "use.api.co.id/stock/idx"
HISTORICAL_ENDPOINT = "https://" + "use.api.co.id/stock/idx/prices"
HEADERS = {"x-api-co-id": API_CO_ID_KEY, "Accept": "application/json"}

WIB = ZoneInfo("Asia/Jakarta")

# Urutan prioritas model: gemini-4-hydrogen sebagai default, lalu turun ke versi di bawahnya
GEMINI_MODEL_CHAIN = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]
_AVAILABLE_GEMINI_MODELS: list[str] | None = None

DEFAULT_LIQUID_UNIVERSE = [
    "ACES", "ADMR", "ADRO", "AKRA", "AMMN", "AMRT", "ANTM", "ARTO", "ASII",
    "BBCA", "BBNI", "BBRI", "BBTN", "BMRI", "BRIS", "BRPT", "BUKA", "CPIN",
    "CTRA", "ESSA", "EXCL", "GGRM", "GOTO", "HRUM", "ICBP", "INCO", "INDF",
    "INKP", "INTP", "ISAT", "ITMG", "JPFA", "JSMR", "KLBF", "MAPI", "MBMA",
    "MDKA", "MEDC", "MIKA", "MTEL", "PGAS", "PGEO", "PTBA", "SIDO", "SMGR",
    "SMRA", "TLKM", "TOWR", "UNTR", "UNVR",
]

BULLISH_KEYWORDS = {
    "laba naik", "melonjak", "dividen", "buyback", "akuisisi", "ekspansi",
    "rekor", "tumbuh", "positif", "menguat", "rekomendasi beli", "target harga",
    "prospek cerah", "prospek", "kontrak baru", "kontrak triliunan", "surplus",
    "untung", "cuan", "borong", "akumulasi", "net buy", "beli bersih", "serok",
}

BEARISH_KEYWORDS = {
    "rugi", "anjlok", "merosot", "turun", "gagal bayar", "pailit", "pkpu",
    "suspen", "suspensi", "uma", "unusual market activity", "jual bersih",
    "net sell", "ramai-ramai jual", "aksi jual", "tekanan jual", "jual",
    "lepas", "obral", "buang", "koreksi", "tertekan", "negatif", "denda",
    "sanksi", "utang", "melemah",
}

NEWS_ANALYST_SYSTEM_PROMPT = """ROLE: SENIOR INSTITUTIONAL IDX EQUITY ANALYST (DEEP MULTI-FACTOR SYNTHESIS)
Tugas Anda adalah melakukan analisa mendalam yang fokus HANYA pada satu emiten target (target_ticker) dengan mensintesiskan berita korporasi/aliran dana dan konteks teknikal/kuantitatif saham tersebut.

ATURAN KETAT:
1. Fokus Mutlak pada target_ticker:
   - Nilai dampak berita dan aliran modal HANYA terhadap target_ticker.
   - Jangan melebar ke sentimen IHSG secara umum kecuali mempengaruhi arus dana asing/institusi langsung ke target_ticker.
   - Jika investor asing melakukan rotasi keluar (net foreign sell) dari target_ticker ke saham lain, sentiment untuk target_ticker adalah NEGATIVE.
2. Analisa Mendalam (Fundamental/Katalis + Teknikal):
   - Jadikan BERITA UTAMA (#1) sebagai pemicu utama, didukung konteks berita #2-#5 jika relevan dengan peristiwa yang sama.
   - Evaluasi apakah berita mendukung setup teknikal saat ini (Breakout/Pullback) atau justru berpotensi memicu 'sell on news' / bull trap (misal: harga sudah naik tinggi atau RSI mendekati jenuh beli tanpa katalis baru).
   - Identifikasi katalis utama (dividen, kinerja kuartalan, kontrak, aksi korporasi, arus asing, komoditas) dan risiko utama yang harus diwaspadai trader swing 1-5 hari.
3. Larangan:
   - Jangan mengarang angka laporan keuangan yang tidak ada di konteks.
   - Output HARUS berupa JSON valid tanpa blok Markdown dengan struktur persis seperti berikut:
{
  "target_ticker": "KODE_SAHAM",
  "sentiment": "Positive | Negative | Neutral",
  "confidence": 0.90,
  "catalyst": "Frasa singkat katalis utama (maks 8 kata)",
  "risk_note": "Peringatan risiko utama atau konfirmasi teknikal-berita (1 kalimat singkat)",
  "summary": "Analisa mendalam 2 kalimat yang menjelaskan dampak berita terhadap target_ticker serta keselarasan dengan momentum teknikalnya."
}"""


def allowed_gai_family():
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
            ws.append_row([key, value, now_str], value_input_option="RAW")
    except Exception as e:
        print(f"[Warning] Gagal menulis '{key}' ke Sheet ({e})")


# ==========================================
# NOTIFIKASI TELEGRAM (FALLBACK + CHUNKING)
# ==========================================
def _split_telegram_message(text: str, max_len: int = 3800) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for block in text.split("\n\n"):
        block_len = len(block) + 2
        if current and (current_len + block_len) > max_len:
            chunks.append("\n\n".join(current))
            current = [block]
            current_len = block_len
        else:
            current.append(block)
            current_len += block_len
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _escape_md(text: str) -> str:
    """Membersihkan karakter Markdown agar pesan berita/AI tidak memecah parse_mode Telegram."""
    return (
        str(text)
        .replace("_", " ")
        .replace("*", "")
        .replace("`", "'")
        .replace("[", "(")
        .replace("]", ")")
    )


def send_telegram_alert(message: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials tidak ditemukan. Output lokal:\n", message)
        return

    url = "https://" + f"api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))

    for chunk in _split_telegram_message(message):
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": chunk,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }
        sent = False
        for attempt in range(3):
            try:
                resp = session.post(url, json=payload, timeout=15)
                if resp.status_code == 200:
                    print("Berhasil terkirim ke Telegram!")
                    sent = True
                    break
                print("Gagal kirim Telegram (Markdown), mencoba plain text:", resp.text)
                payload.pop("parse_mode", None)
                fallback_resp = session.post(url, json=payload, timeout=15)
                if fallback_resp.status_code == 200:
                    print("Berhasil terkirim ke Telegram (plain text fallback)!")
                    sent = True
                    break
                print("Gagal kirim Telegram fallback:", fallback_resp.text)
                break
            except requests.exceptions.RequestException as e:
                print(f"Percobaan {attempt + 1} gagal ({e}), mencoba ulang...")
                time.sleep(2)
        if not sent:
            print("[Warning] Satu bagian pesan Telegram gagal terkirim.")
        time.sleep(0.5)


# ==========================================
# PENGECEKAN JAM BURSA & HARI LIBUR BEI
# ==========================================
def get_national_holiday_name(now_wib: datetime) -> str | None:
    today_str = now_wib.strftime("%Y-%m-%d")
    try:
        url = "https://" + f"api-harilibur.vercel.app/api?month={now_wib.month}&year={now_wib.year}"
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            holidays = resp.json()
            for h in holidays:
                h_date = datetime.strptime(
                    h["holiday_date"], "%Y-%m-%d"
                ).strftime("%Y-%m-%d")
                if h_date == today_str and h.get("is_national_holiday", True):
                    return h.get("holiday_name", "Hari Libur Nasional")
    except Exception as e:
        print(
            f"[Info] Gagal cek API hari libur ({e}), lanjut pengecekan hari & jam."
        )
    return None


def check_idx_market_status() -> tuple[bool, str]:
    now = datetime.now(WIB)
    weekday = now.weekday()
    current_time = now.time()

    if weekday >= 5:
        hari = "Sabtu" if weekday == 5 else "Minggu"
        return False, f"Akhir Pekan ({hari}, {now.strftime('%d %b %Y')})"

    holiday_name = get_national_holiday_name(now)
    if holiday_name:
        return False, f"Hari Libur Nasional / Bursa ({holiday_name})"

    market_open = datetime.strptime("09:00", "%H:%M").time()
    market_close = datetime.strptime("16:15", "%H:%M").time()

    if not (market_open <= current_time <= market_close):
        return False, f"Di Luar Jam Perdagangan ({now.strftime('%H:%M')} WIB)"

    if weekday in [0, 1, 2, 3]:
        break_start = datetime.strptime("12:01", "%H:%M").time()
        break_end = datetime.strptime("13:29", "%H:%M").time()
        if break_start <= current_time <= break_end:
            return False, f"Jeda Istirahat Sesi I ({now.strftime('%H:%M')} WIB)"
    elif weekday == 4:
        break_start = datetime.strptime("11:31", "%H:%M").time()
        break_end = datetime.strptime("13:59", "%H:%M").time()
        if break_start <= current_time <= break_end:
            return (
                False,
                f"Jeda Istirahat Salat Jumat ({now.strftime('%H:%M')} WIB)",
            )

    return True, "Bursa Buka"


def build_closed_market_message(reason: str) -> str:
    now_str = datetime.now(WIB).strftime("%d %b %Y, %H:%M WIB")
    return (
        f"⏸️ *IDX Screener Dijeda (Hemat Kuota API)*\n"
        f"• *Status:* {reason}\n"
        f"• *Waktu Cek:* {now_str}\n\n"
        f"🕒 *Jam Operasional Bursa Efek Indonesia (BEI):*\n"
        f"• *Senin – Kamis:*\n"
        f"  - Sesi I: `09:00 – 12:00 WIB`\n"
        f"  - Sesi II: `13:30 – 15:49 WIB` (Post-Closing s.d. `16:15 WIB`)\n"
        f"• *Jumat:*\n"
        f"  - Sesi I: `09:00 – 11:30 WIB`\n"
        f"  - Sesi II: `14:00 – 15:49 WIB` (Post-Closing s.d. `16:15 WIB`)\n"
        f"• *Sabtu, Minggu & Hari Libur Nasional:* Tutup"
    )


# ==========================================
# PENGAMBILAN DATA WATCHLIST, IHSG & SAHAM
# ==========================================
def get_dynamic_lq45_watchlist(
    ws, state: dict, force_refresh: bool = False
) -> list:
    now_ts = time.time()
    cached_tickers = state.get("lq45_watchlist")
    cached_ts = float(state.get("lq45_updated_ts", 0))

    if not force_refresh and cached_tickers and (now_ts - cached_ts) < (30 * 86400):
        try:
            parsed = json.loads(cached_tickers)
            if isinstance(parsed, list) and parsed:
                return parsed
        except Exception:
            pass

    tickers = []
    try:
        resp = requests.get(
            f"{BASE_URL}/indices/LQ45", headers=HEADERS, timeout=10
        )
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            tickers = [
                item["symbol"].replace(".JK", "")
                for item in data
                if "symbol" in item
            ]
    except Exception:
        pass

    if not tickers:
        tickers = DEFAULT_LIQUID_UNIVERSE

    write_sheet_state(ws, "lq45_watchlist", json.dumps(tickers))
    write_sheet_state(ws, "lq45_updated_ts", str(int(now_ts)))
    return tickers


def get_ihsg_context() -> tuple[pd.DataFrame, str]:
    """Mengambil data IHSG 2 tahun terakhir dari Yahoo Finance untuk fitur AI & status pasar."""
    yf_url = "https://" + "query1.finance.yahoo.com/v8/finance/chart/%5EJKSE"
    try:
        r = requests.get(
            yf_url,
            params={"range": "2y", "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        if r.status_code == 200:
            res = r.json()["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            df = (
                pd.DataFrame({
                    "date": pd.to_datetime(res["timestamp"], unit="s")
                    .tz_localize("UTC")
                    .tz_convert(WIB)
                    .strftime("%Y-%m-%d"),
                    "ihsg_close": q["close"],
                })
                .dropna()
                .drop_duplicates(subset=["date"])
                .sort_values("date")
                .reset_index(drop=True)
            )

            df["ihsg_ret_5d"] = df["ihsg_close"].pct_change(5)
            df["ihsg_ema20"] = df["ihsg_close"].ewm(span=20).mean()
            df["ihsg_above_ema20"] = (
                df["ihsg_close"] > df["ihsg_ema20"]
            ).astype(int)

            last_ihsg = df.iloc[-1]
            regime = (
                "🟢 BULLISH"
                if last_ihsg["ihsg_above_ema20"] == 1
                else "🔴 BEARISH"
            )
            summary = f"{int(last_ihsg['ihsg_close']):,} ({regime}, 5D: {last_ihsg['ihsg_ret_5d']*100:+.2f}%)"
            return df[["date", "ihsg_ret_5d", "ihsg_above_ema20"]], summary
    except Exception as e:
        print(f"[Warning] Gagal mengambil data IHSG ({e})")

    return pd.DataFrame(), "Data IHSG Tidak Tersedia"


def get_idx_data(ticker: str, days: int = 730) -> pd.DataFrame:
    """Mengambil data historis 2 tahun (730 hari) agar cukup untuk melatih LightGBM."""
    now_wib = datetime.now(WIB)
    end_date = now_wib.strftime("%Y-%m-%d")
    start_date = (now_wib - timedelta(days=days)).strftime("%Y-%m-%d")

    records = []
    if API_CO_ID_KEY:
        try:
            resp = requests.get(
                HISTORICAL_ENDPOINT,
                headers=HEADERS,
                params={
                    "symbol": ticker,
                    "start_date": start_date,
                    "end_date": end_date,
                },
                timeout=15,
            )
            if resp.status_code == 200:
                payload = resp.json()
                records = (
                    payload.get("data", payload)
                    if isinstance(payload, dict)
                    else payload
                )
                if isinstance(records, dict) and "results" in records:
                    records = records["results"]
        except Exception:
            pass

    if not records:
        yf_url = "https://" + f"query1.finance.yahoo.com/v8/finance/chart/{ticker}.JK"
        r = requests.get(
            yf_url,
            params={"range": "2y", "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        if r.status_code == 200:
            res = r.json()["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({
                "date": pd.to_datetime(res["timestamp"], unit="s")
                .tz_localize("UTC")
                .tz_convert(WIB)
                .strftime("%Y-%m-%d"),
                "open": q["open"],
                "high": q["high"],
                "low": q["low"],
                "close": q["close"],
                "volume": q["volume"],
            })
            return (
                df.dropna(subset=["close"])
                .drop_duplicates(subset=["date"])
                .sort_values("date")
                .reset_index(drop=True)
            )
        return pd.DataFrame()

    df = pd.DataFrame(records)
    col_map = {}
    for col in df.columns:
        c = col.lower()
        if c in ["date", "tanggal", "datetime"]:
            col_map[col] = "date"
        elif c in ["open", "pembukaan"]:
            col_map[col] = "open"
        elif c in ["high", "tertinggi"]:
            col_map[col] = "high"
        elif c in ["low", "terendah"]:
            col_map[col] = "low"
        elif c in ["close", "penutupan", "price"]:
            col_map[col] = "close"
        elif c in ["volume", "vol"]:
            col_map[col] = "volume"
    df.rename(columns=col_map, inplace=True)

    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = (
            df.drop_duplicates(subset=["date"])
            .sort_values("date")
            .reset_index(drop=True)
        )

    return df.dropna(subset=["close"]).reset_index(drop=True)


# ==========================================
# MODEL AI LIGHTGBM & ANALISIS SENTIMEN BERITA
# ==========================================
def _compute_triple_barrier_target(data: pd.DataFrame, horizon: int = 5, tp_mult: float = 1.5, sl_mult: float = 1.5) -> pd.Series:
    """
    Triple-barrier target:
    - 1 jika TP (close + tp_mult * ATR) tersentuh lebih dulu daripada SL (close - sl_mult * ATR) dalam `horizon` hari.
    - 0 jika SL tersentuh lebih dulu atau keduanya tidak tercapai (atau keduanya kena di bar yang sama -> konservatif 0).
    - NaN jika data masa depan belum lengkap.
    """
    n = len(data)
    target = np.full(n, np.nan, dtype=float)
    closes = data["close"].to_numpy(dtype=float)
    highs = data["high"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    atrs = data["atr"].to_numpy(dtype=float)

    for i in range(n - horizon):
        if np.isnan(closes[i]) or np.isnan(atrs[i]) or atrs[i] <= 0:
            continue
        tp_price = closes[i] + (tp_mult * atrs[i])
        sl_price = closes[i] - (sl_mult * atrs[i])
        label = 0.0
        for j in range(i + 1, i + 1 + horizon):
            hit_sl = lows[j] <= sl_price
            hit_tp = highs[j] >= tp_price
            if hit_sl:
                label = 0.0
                break
            if hit_tp:
                label = 1.0
                break
        target[i] = label

    return pd.Series(target, index=data.index)


def predict_ai_swing_prob(df: pd.DataFrame, ihsg_df: pd.DataFrame) -> tuple[float, float | None]:
    """
    Melatih LightGBM dengan triple-barrier target (SL dicek sebelum TP) + validasi out-of-sample 80/20.
    Mengembalikan (prob_win_pct, oos_accuracy_pct | None).
    """
    data = df.copy()
    data["ret_1d"] = data["close"].pct_change(1)
    data["ret_5d"] = data["close"].pct_change(5)
    data["dist_ema20"] = (data["close"] - data["ema20"]) / (
        data["ema20"] + 1e-9
    )
    data["dist_ema50"] = (data["close"] - data["ema50"]) / (
        data["ema50"] + 1e-9
    )
    data["atr_pct"] = data["atr"] / (data["close"] + 1e-9)

    high_20 = data["high"].rolling(20).max()
    low_20 = data["low"].rolling(20).min()
    data["pos_20d"] = (data["close"] - low_20) / ((high_20 - low_20) + 1e-9)

    features = [
        "ret_1d",
        "ret_5d",
        "dist_ema20",
        "dist_ema50",
        "rsi",
        "vol_ratio",
        "atr_pct",
        "pos_20d",
    ]
    if not ihsg_df.empty:
        data = pd.merge(data, ihsg_df, on="date", how="left")
        data["ihsg_ret_5d"] = data["ihsg_ret_5d"].ffill().fillna(0)
        data["ihsg_above_ema20"] = data["ihsg_above_ema20"].ffill().fillna(1)
        data["rel_strength_5d"] = data["ret_5d"] - data["ihsg_ret_5d"]
        features.extend(["ihsg_ret_5d", "ihsg_above_ema20", "rel_strength_5d"])

    data["target"] = _compute_triple_barrier_target(
        data, horizon=5, tp_mult=1.5, sl_mult=1.5
    )

    train_df = data.dropna(subset=features + ["target"]).copy()
    if len(train_df) < 100 or train_df["target"].nunique() < 2:
        return 50.0, None

    # Validasi out-of-sample kronologis (80% train / 20% test dengan purge 5 bar)
    oos_acc: float | None = None
    split_idx = int(len(train_df) * 0.8)
    purge_idx = max(0, split_idx - 5)
    val_train = train_df.iloc[:purge_idx]
    val_test = train_df.iloc[split_idx:]
    if len(val_train) >= 60 and len(val_test) >= 15 and val_train["target"].nunique() >= 2:
        val_model = lgb.LGBMClassifier(
            n_estimators=60,
            learning_rate=0.05,
            max_depth=3,
            min_child_samples=20,
            random_state=42,
            verbose=-1,
        )
        val_model.fit(val_train[features], val_train["target"])
        val_preds = (val_model.predict_proba(val_test[features])[:, 1] >= 0.5).astype(float)
        oos_acc = round(float((val_preds == val_test["target"].to_numpy()).mean()) * 100, 1)

    model = lgb.LGBMClassifier(
        n_estimators=60,
        learning_rate=0.05,
        max_depth=3,
        min_child_samples=20,
        random_state=42,
        verbose=-1,
    )
    model.fit(train_df[features], train_df["target"])

    latest_row = data.iloc[[-1]][features]
    prob_win = model.predict_proba(latest_row)[0][1] * 100
    return round(prob_win, 1), oos_acc


def _get_gemini_fallback_models() -> list[str]:
    """Mengembalikan urutan model mulai dari gemini-4-hydrogen diikuti versi di bawahnya yang tersedia di API key."""
    global _AVAILABLE_GEMINI_MODELS
    if _AVAILABLE_GEMINI_MODELS is not None:
        return _AVAILABLE_GEMINI_MODELS

    try:
        list_url = (
            "https://"
            + "generativelanguage.googleapis.com/v1beta/models?key="
            + GEMINI_API_KEY
        )
        resp = requests.get(list_url, timeout=10)
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            valid_set = {
                m["name"].replace("models/", "")
                for m in models
                if "generateContent" in m.get("supportedGenerationMethods", [])
            }
            ordered = [m for m in GEMINI_MODEL_CHAIN if m in valid_set]
            if ordered:
                _AVAILABLE_GEMINI_MODELS = ordered
                print(f"[Info] Urutan fallback Gemini aktif: {_AVAILABLE_GEMINI_MODELS}")
                return _AVAILABLE_GEMINI_MODELS
    except Exception as e:
        print(f"[Warning] Error cek daftar model Gemini: {e}")

    _AVAILABLE_GEMINI_MODELS = list(GEMINI_MODEL_CHAIN)
    return _AVAILABLE_GEMINI_MODELS


def _analyze_news_with_gemini(
    ticker: str,
    news_items: list[dict],
    tech_context: dict | None = None,
    ihsg_summary: str = "",
) -> tuple[dict | None, str | None]:
    """
    Menganalisis berita & konteks teknikal saham secara mendalam.
    Menggunakan gemini-4-hydrogen sebagai default dan otomatis fallback ke model di bawahnya jika 429/503/404.
    """
    if not GEMINI_API_KEY or not news_items:
        return None, None

    model_candidates = _get_gemini_fallback_models()
    top_news = news_items[:5]
    news_lines = []
    for i, item in enumerate(top_news):
        label = (
            "BERITA UTAMA (ACUAN)" if i == 0 else f"Berita Pendukung #{i + 1}"
        )
        snippet_part = (
            f" | Ringkasan: {item['snippet']}" if item.get("snippet") else ""
        )
        news_lines.append(
            f"- [{label}] [{item['pub_date']}] {item['title']} (Sumber: {item['source']}){snippet_part}"
        )

    tech_block = ""
    if tech_context:
        tech_block = (
            f"\nKonteks Teknikal & Kuantitatif {ticker}:\n"
            f"- Setup: {tech_context.get('Setup', '-')}\n"
            f"- Harga Terakhir: Rp{tech_context.get('Last Price', 0):,}\n"
            f"- AI Swing Win Prob (LightGBM 5D): {tech_context.get('AI_Prob', 50)}%\n"
            f"- RSI(14): {tech_context.get('RSI', '-')} | Volume Ratio: {tech_context.get('Vol Ratio', '-')}\n"
            f"- Kondisi IHSG: {ihsg_summary}\n"
        )

    user_prompt = (
        f"Target Emiten: {ticker}\n"
        f"{tech_block}\n"
        f"Daftar Berita Terbaru:\n"
        + "\n".join(news_lines)
        + f"\n\nLakukan analisa mendalam terhadap dampak BERITA UTAMA bagi saham {ticker} serta keselarasan dengan data teknikalnya. "
        f"Kembalikan HANYA JSON valid."
    )

    payload = {
        "system_instruction": {"parts": [{"text": NEWS_ANALYST_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    MAX_AI_ATTEMPTS = 3
    attempts = 0

    for model_name in model_candidates:
        if attempts >= MAX_AI_ATTEMPTS:
            break
        attempts += 1

        url = (
            "https://"
            + "generativelanguage.googleapis.com/v1beta/models/"
            + model_name
            + ":generateContent?key="
            + GEMINI_API_KEY
        )
        try:
            resp = requests.post(url, json=payload, timeout=25)
            if resp.status_code == 200:
                raw_text = resp.json()["candidates"][0]["content"]["parts"][0][
                    "text"
                ].strip()
                raw_text = re.sub(
                    r"^```json\s*|\s*```$", "", raw_text, flags=re.MULTILINE
                ).strip()
                parsed = json.loads(raw_text)
                return parsed, model_name

            print(
                f"[Fallback] Percobaan {attempts}/{MAX_AI_ATTEMPTS} ({model_name}) status {resp.status_code} untuk {ticker}"
            )
        except Exception as e:
            print(
                f"[Fallback] Percobaan {attempts}/{MAX_AI_ATTEMPTS} ({model_name}) error untuk {ticker}: {e}"
            )

    return None, None


def _clean_html_text(raw_html: str) -> str:
    if not raw_html:
        return ""
    no_tags = re.sub(r"<[^>]+>", " ", html.unescape(raw_html))
    return re.sub(r"\s+", " ", no_tags).strip()


def _parse_rss_pubdate(raw_date: str) -> tuple[datetime | None, str]:
    from email.utils import parsedate_to_datetime
    if not raw_date:
        return None, "UNKNOWN"
    try:
        dt = parsedate_to_datetime(raw_date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=WIB)
        return dt.astimezone(WIB), dt.astimezone(WIB).strftime("%d %b %Y")
    except Exception:
        return None, raw_date[:16]


def _fetch_rss_items(
    rss_url: str, ticker_upper: str | None = None, max_age_days: int = 14
) -> list[dict]:
    """Mengambil item berita terbaru (+ filter umur berita) & snippet deskripsi dari URL RSS."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
        "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    resp = requests.get(rss_url, headers=headers, timeout=12)
    if resp.status_code != 200:
        print(f"[Warning] RSS status {resp.status_code} untuk URL: {rss_url}")
        return []

    root = ET.fromstring(resp.content)
    items = root.findall(".//item")
    now_wib = datetime.now(WIB)
    results = []
    for item in items:
        title_el = item.find("title")
        pub_el = item.find("pubDate")
        desc_el = item.find("description")
        if title_el is None or not title_el.text:
            continue

        raw_title = title_el.text.strip()
        if ticker_upper and not re.search(
            rf"\b{re.escape(ticker_upper)}\b", raw_title.upper()
        ):
            continue

        raw_pub = pub_el.text.strip() if pub_el is not None and pub_el.text else ""
        pub_dt, pub_short = _parse_rss_pubdate(raw_pub)
        if pub_dt is not None and (now_wib - pub_dt).days > max_age_days:
            continue

        parts = raw_title.rsplit(" - ", 1)
        clean_title = parts[0].strip()
        source = parts[1].strip() if len(parts) > 1 else "Media Pasar Modal"
        snippet = _clean_html_text(desc_el.text if desc_el is not None else "")
        if snippet.lower().startswith(clean_title.lower()[:30]):
            snippet = ""

        results.append({
            "title": clean_title,
            "source": source,
            "pub_date": pub_short,
            "snippet": snippet[:220],
        })
        if len(results) >= 5:
            break

    return results


def _score_clause_fallback(clause_lower: str) -> int:
    has_bearish = any(
        re.search(rf"\b{re.escape(kw)}\b", clause_lower)
        for kw in BEARISH_KEYWORDS
    )
    has_bullish = any(
        re.search(rf"\b{re.escape(kw)}\b", clause_lower)
        for kw in BULLISH_KEYWORDS
    )
    if has_bearish:
        return -1
    if has_bullish:
        return 1
    return 0


def get_news_sentiment(
    ticker: str,
    tech_context: dict | None = None,
    ihsg_summary: str = "",
) -> dict:
    """Mengambil 5 berita terbaru emiten & melakukan analisa mendalam via Gemini (default: gemini-4-hydrogen)."""
    ticker_upper = ticker.upper()
    query = urllib.parse.quote(f"{ticker_upper} saham")
    google_rss = (
        "https://"
        + "news.google.com/rss/search?q="
        + query
        + "&hl=id&gl=ID&ceid=ID:id"
    )

    default_result = {
        "badge": "⚪ Neutral (Berita Tidak Tersedia)",
        "sentiment": "Neutral",
        "headline": "",
        "pub_date": "",
        "catalyst": "",
        "risk_note": "",
        "analysis": "",
        "model_used": "-",
        "raw_json": None,
    }

    try:
        news_items = _fetch_rss_items(google_rss)

        if not news_items:
            backup_feeds = [
                "https://" + "www.cnbcindonesia.com/market/rss",
                "https://" + "rss.kontan.co.id/news/investasi",
            ]
            for feed_url in backup_feeds:
                try:
                    news_items.extend(
                        _fetch_rss_items(feed_url, ticker_upper=ticker_upper)
                    )
                    if len(news_items) >= 3:
                        break
                except Exception as fe:
                    print(f"[Warning] Gagal backup RSS {feed_url}: {fe}")

        if not news_items:
            print(f"[Info] Tidak ada berita ditemukan untuk {ticker_upper}.")
            return default_result

        top_headline = news_items[0]["title"][:75] + (
            "..." if len(news_items[0]["title"]) > 75 else ""
        )
        top_pub_date = news_items[0].get("pub_date", "")

        # 1. Analisa mendalam dengan gemini-4-hydrogen (fallback otomatis ke versi di bawahnya)
        ai_analysis, used_model = _analyze_news_with_gemini(
            ticker_upper,
            news_items,
            tech_context=tech_context,
            ihsg_summary=ihsg_summary,
        )
        if ai_analysis and isinstance(ai_analysis, dict):
            ticker_sent = str(ai_analysis.get("sentiment", "Neutral")).strip()
            conf = int(round(float(ai_analysis.get("confidence", 0.85)) * 100))
            catalyst = str(ai_analysis.get("catalyst", "")).strip()
            risk_note = str(ai_analysis.get("risk_note", "")).strip()
            summary = str(ai_analysis.get("summary", "")).strip()

            if ticker_sent.lower() == "positive":
                badge = f"🟢 Positive ({conf}%)"
                norm_sent = "Positive"
            elif ticker_sent.lower() == "negative":
                badge = f"🔴 Negative ({conf}%)"
                norm_sent = "Negative"
            else:
                badge = f"⚪ Neutral ({conf}%)"
                norm_sent = "Neutral"

            return {
                "badge": badge,
                "sentiment": norm_sent,
                "headline": top_headline,
                "pub_date": top_pub_date,
                "catalyst": catalyst,
                "risk_note": risk_note,
                "analysis": summary,
                "model_used": used_model or "-",
                "raw_json": ai_analysis,
            }

        # 2. Fallback rule-based jika semua model Gemini limit/unavailable
        total_score = 0
        for idx, n in enumerate(news_items):
            weight = 2 if idx == 0 else 1
            clauses = re.split(
                r"[,;:|—–]|\b(?:sementara|sedangkan|namun|tapi|tetapi|saat)\b",
                n["title"],
                flags=re.IGNORECASE,
            )
            ticker_clauses = [
                c
                for c in clauses
                if re.search(rf"\b{re.escape(ticker_upper)}\b", c.upper())
            ]
            target_clauses = ticker_clauses if ticker_clauses else clauses
            for c in target_clauses:
                total_score += _score_clause_fallback(c.lower()) * weight

        if total_score > 0:
            badge = f"🟢 Positive (+{total_score})"
            norm_sent = "Positive"
        elif total_score < 0:
            badge = f"🔴 Negative ({total_score})"
            norm_sent = "Negative"
        else:
            badge = "⚪ Neutral"
            norm_sent = "Neutral"

        return {
            "badge": badge,
            "sentiment": norm_sent,
            "headline": top_headline,
            "pub_date": top_pub_date,
            "catalyst": "",
            "risk_note": "",
            "analysis": "Rule-based sentiment (Gemini quota/503 fallback)",
            "model_used": "rule-based",
            "raw_json": None,
        }

    except Exception as e:
        print(f"[Error] get_news_sentiment({ticker_upper}): {e}")
        return default_result


# ==========================================
# SCREENING UTAMA & MANAJEMEN RISIKO
# ==========================================
def round_idx_tick(price: float) -> int:
    if price < 200:
        return int(round(price))
    elif price < 500:
        return int(round(price / 2) * 2)
    elif price < 2000:
        return int(round(price / 5) * 5)
    elif price < 5000:
        return int(round(price / 10) * 10)
    return int(round(price / 25) * 25)


def scan_liquid_market(
    ws,
    state: dict,
    ihsg_df: pd.DataFrame,
    ihsg_summary: str = "",
    min_tx_value_idr: float = 15_000_000_000,
):
    watchlist = get_dynamic_lq45_watchlist(ws, state)
    candidates = []

    for ticker in watchlist:
        try:
            df = get_idx_data(ticker, days=730)
            if len(df) < 120:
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

            tr = pd.concat(
                [
                    df["high"] - df["low"],
                    (df["high"] - df["close"].shift()).abs(),
                    (df["low"] - df["close"].shift()).abs(),
                ],
                axis=1,
            ).max(axis=1)
            df["atr"] = tr.rolling(14).mean()
            df["vol_ratio"] = df["volume"] / (
                df["volume"].rolling(20).mean() + 1e-9
            )

            last = df.iloc[-1]
            prev = df.iloc[-2]
            prev_res = df["high"].iloc[-21:-1].max()

            is_uptrend = last["ema20"] > last["ema50"]
            is_bullish_candle = (last["close"] > last["open"]) or (last["close"] > prev["close"])
            dist_ema20 = (last["close"] - last["ema20"]) / last["ema20"]
            is_pullback = -0.015 <= dist_ema20 <= 0.03 and (
                40 <= last["rsi"] <= 62
            )
            is_breakout = (
                is_bullish_candle
                and (last["close"] >= prev_res * 0.99)
                and (last["vol_ratio"] >= 1.5)
                and (last["rsi"] <= 72)
            )

            if (is_uptrend and is_pullback) or is_breakout:
                ai_prob, oos_acc = predict_ai_swing_prob(df, ihsg_df)

                setup_type = (
                    "BREAKOUT + VOL" if is_breakout else "PULLBACK UPTREND"
                )
                entry_low = round_idx_tick(last["close"] * 0.992)
                entry_high = max(1, round_idx_tick(last["close"]))
                cut_loss = max(1, round_idx_tick(last["close"] - (1.5 * last["atr"])))
                tp1 = round_idx_tick(last["close"] + (1.5 * last["atr"]))
                tp2 = round_idx_tick(last["close"] + (3.0 * last["atr"]))

                # Filter manajemen risiko: buang risiko terlalu lebar (> 12%) atau R/R terlalu tipis
                cl_pct = (1 - cut_loss / entry_high) * 100
                tp1_pct = (tp1 / entry_high - 1) * 100
                tp2_pct = (tp2 / entry_high - 1) * 100
                if cl_pct <= 0 or cl_pct > 12.0:
                    continue
                rr_tp1 = round(tp1_pct / cl_pct, 2)
                rr_tp2 = round(tp2_pct / cl_pct, 2)
                if rr_tp2 < 1.5:
                    continue

                # Estimasi biaya transaksi round-trip BEI (~0.40%)
                fee_rt_pct = 0.40
                net_tp1_pct = tp1_pct - fee_rt_pct
                net_tp2_pct = tp2_pct - fee_rt_pct

                # Cap vol_ratio agar lonjakan volume sesaat tidak mendominasi AI_Prob
                capped_vol_ratio = min(float(last["vol_ratio"]), 3.0)
                tech_score = (capped_vol_ratio * 20) + (float(last["rsi"]) * 0.4)
                final_score = round((tech_score * 0.4) + (ai_prob * 0.6), 1)

                candidates.append({
                    "FinalScore": final_score,
                    "AI_Prob": ai_prob,
                    "OOS_Acc": oos_acc,
                    "Ticker": ticker,
                    "Setup": setup_type,
                    "Last Price": int(last["close"]),
                    "Vol Ratio": f"{last['vol_ratio']:.2f}x",
                    "RSI": round(last["rsi"], 1),
                    "RR_TP1": rr_tp1,
                    "RR_TP2": rr_tp2,
                    "CL_Pct": round(cl_pct, 1),
                    "Entry Area": f"Rp{entry_low:,} - Rp{entry_high:,}",
                    "Cut Loss": (
                        f"Rp{cut_loss:,} (-{cl_pct:.1f}%)"
                    ),
                    "TP 1 (50%)": (
                        f"Rp{tp1:,} (+{tp1_pct:.1f}% | net +{net_tp1_pct:.1f}%)"
                    ),
                    "TP 2 (50%)": (
                        f"Rp{tp2:,} (+{tp2_pct:.1f}% | net +{net_tp2_pct:.1f}%)"
                    ),
                })

            time.sleep(0.2)
        except Exception as e:
            print(f"[Skip {ticker}] {e}")

    top_candidates = sorted(
        candidates, key=lambda x: x["FinalScore"], reverse=True
    )

    # Analisa sentimen hingga 8 kandidat teratas, lalu sesuaikan ranking sebelum dipotong Top 5
    for item in top_candidates[:8]:
        news_res = get_news_sentiment(
            item["Ticker"],
            tech_context=item,
            ihsg_summary=ihsg_summary,
        )
        sent = news_res.get("sentiment", "Neutral")
        sent_adj = 5.0 if sent == "Positive" else (-15.0 if sent == "Negative" else 0.0)
        item["AdjustedScore"] = round(item["FinalScore"] + sent_adj, 1)
        item["Sentiment"] = sent
        item["SentimentBadge"] = news_res["badge"]
        item["Headline"] = news_res["headline"]
        item["NewsDate"] = news_res.get("pub_date", "")
        item["Catalyst"] = news_res["catalyst"]
        item["RiskNote"] = news_res["risk_note"]
        item["NewsAnalysis"] = news_res["analysis"]
        item["ModelUsed"] = news_res["model_used"]
        if news_res["raw_json"]:
            print(
                f"[JSON Deep Analysis {item['Ticker']} ({news_res['model_used']})]:",
                json.dumps(news_res["raw_json"], ensure_ascii=False),
            )
        time.sleep(1.5)

    for item in top_candidates[8:]:
        item["AdjustedScore"] = item["FinalScore"]

    return sorted(top_candidates, key=lambda x: x["AdjustedScore"], reverse=True)


# ==========================================
# EKSEKUSI UTAMA
# ==========================================
if __name__ == "__main__":
    ws = get_state_worksheet()
    state = read_sheet_state(ws)
    today_str = datetime.now(WIB).strftime("%Y-%m-%d")

    is_open, reason = check_idx_market_status()
    is_after_hours_trial = False

    if not is_open:
        last_closed_run = state.get("last_closed_run_date", "")
        if last_closed_run != today_str:
            is_after_hours_trial = True
            print(
                f"[Info] Bursa tutup ({reason}), menjalankan 1x jatah pengecekan hari ini..."
            )
        else:
            msg = (
                f"{build_closed_market_message(reason)}\n\n"
                f"ℹ️ _Jatah 1x scan di luar jam bursa untuk hari ini ({today_str}) sudah terpakai._"
            )
            print(msg)
            send_telegram_alert(msg)
            raise SystemExit(0)

    ihsg_df, ihsg_summary = get_ihsg_context()
    hasil_scan = scan_liquid_market(
        ws,
        state,
        ihsg_df,
        ihsg_summary=ihsg_summary,
        min_tx_value_idr=15_000_000_000,
    )

    if is_after_hours_trial:
        write_sheet_state(ws, "last_closed_run_date", today_str)

    run_time_str = datetime.now(WIB).strftime("%d %b %Y, %H:%M WIB")
    data_src_label = "API.co.id (fallback YF)" if API_CO_ID_KEY else "Yahoo Finance (.JK)"
    is_ihsg_bearish = "BEARISH" in ihsg_summary.upper()

    header_status = "📊 *IDX Hybrid AI Screener"
    if is_after_hours_trial:
        header_status = (
            f"🌙 *IDX Post-Market Hybrid AI* ({reason})\n📊 *Top Picks"
        )

    regime_warning = (
        "\n⚠️ _Peringatan: IHSG sedang BEARISH — pertimbangkan ukuran posisi lebih kecil / selektif._"
        if is_ihsg_bearish
        else ""
    )

    if not hasil_scan:
        msg = (
            f"{header_status} (LQ45)*\n"
            f"🕒 *Waktu:* {run_time_str} | *Sumber:* {data_src_label}\n"
            f"📈 *IHSG:* {ihsg_summary}{regime_warning}\n\n"
            f"Belum ada saham likuid yang masuk kriteria entry ideal saat ini."
        )
    else:
        lines = [
            f"{header_status} ({len(hasil_scan)} Kandidat)*\n"
            f"🕒 *Waktu:* {run_time_str} | *Sumber:* {data_src_label}\n"
            f"📈 *IHSG:* {ihsg_summary}{regime_warning}\n"
        ]
        for rank_idx, item in enumerate(hasil_scan[:5], start=1):
            ai_badge = (
                "🔥"
                if item["AI_Prob"] >= 65
                else ("✅" if item["AI_Prob"] >= 55 else "⚠️")
            )
            oos_text = (
                f" | OOS Acc: {item['OOS_Acc']}%"
                if item.get("OOS_Acc") is not None
                else ""
            )
            skip_flag = ""
            if item.get("Sentiment") == "Negative":
                skip_flag = " `⛔ HATI-HATI: BERITA NEGATIF`"
            elif item["AI_Prob"] < 50:
                skip_flag = " `⚠️ AI < 50%`"

            date_tag = f" ({item['NewsDate']})" if item.get("NewsDate") else ""
            news_block = f"• Sentimen ({_escape_md(item.get('ModelUsed', '-'))}): {_escape_md(item.get('SentimentBadge', '-'))}"
            if item.get("Catalyst"):
                news_block += f" | Katalis: *{_escape_md(item['Catalyst'])}*"
            if item.get("Headline"):
                news_block += f"\n  ↳ _Berita{date_tag}:_ {_escape_md(item['Headline'])}"
            if item.get("NewsAnalysis"):
                news_block += f"\n  ↳ _Analisa:_ {_escape_md(item['NewsAnalysis'])}"
            if item.get("RiskNote"):
                news_block += f"\n  ↳ _Risiko:_ {_escape_md(item['RiskNote'])}"

            score_shown = item.get("AdjustedScore", item["FinalScore"])
            lines.append(
                f"*#{rank_idx} {item['Ticker']}* ({item['Setup']}){skip_flag}\n"
                f"• AI Win Prob: {ai_badge} *{item['AI_Prob']}%*{oos_text} | Skor: {score_shown}\n"
                f"• Harga: Rp{item['Last Price']:,} (RSI {item['RSI']} | Vol {item['Vol Ratio']})\n"
                f"• Entry: `{item['Entry Area']}` | R/R: `1:{item['RR_TP1']} / 1:{item['RR_TP2']}`\n"
                f"• CL: `{item['Cut Loss']}`\n"
                f"• TP1: `{item['TP 1 (50%)']}`\n"
                f"• TP2: `{item['TP 2 (50%)']}`\n"
                f"{news_block}\n"
            )
        lines.append("_Catatan: Net TP sudah dikurangi estimasi fee round-trip BEI ~0.40%._")
        msg = "\n".join(lines)

    print(msg)
    send_telegram_alert(msg)