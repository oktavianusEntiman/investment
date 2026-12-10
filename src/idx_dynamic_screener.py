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
from zoneinfo import ZoneInfo
import gspread
from google.oauth2.service_account import Credentials

# Ambil seluruh kredensial dari GitHub Secrets
API_CO_ID_KEY = os.getenv("API_CO_ID_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
GCP_SA_KEY = os.getenv("GCP_SA_KEY")
GSHEET_ID = os.getenv("GSHEET_ID")

BASE_URL = "https://use.api.co.id/stock/idx"
HISTORICAL_ENDPOINT = "https://use.api.co.id/stock/idx/prices"
HEADERS = {
    "x-api-co-id": API_CO_ID_KEY,
    "Accept": "application/json"
}

WIB = ZoneInfo("Asia/Jakarta")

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


# --- INTEGRASI GOOGLE SHEETS UNTUK STATE & CACHE ---
def get_state_worksheet():
    """Membuka atau membuat tab 'State' di Google Sheets."""
    if not GCP_SA_KEY or not GSHEET_ID:
        return None
    try:
        creds_dict = json.loads(GCP_SA_KEY)
        scopes = ["https://www.googleapis.com/auth/spreadsheets"]
        creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
        client = gspread.authorize(creds)
        sheet = client.open_by_key(GSHEET_ID)
        try:
            ws = sheet.worksheet("State")
        except gspread.WorksheetNotFound:
            ws = sheet.add_worksheet(title="State", rows=20, cols=3)
            ws.update("A1:C1", [["Key", "Value", "Updated_At"]])
        return ws
    except Exception as e:
        print(f"[Warning] Gagal terhubung ke Google Sheets ({e})")
        return None


def read_sheet_state(ws) -> dict:
    """Membaca seluruh pasangan Key-Value dari tab State."""
    if not ws:
        return {}
    try:
        records = ws.get_all_records()
        return {str(row["Key"]): str(row["Value"]) for row in records if row.get("Key")}
    except Exception as e:
        print(f"[Warning] Gagal membaca state dari Sheet ({e})")
        return {}


def write_sheet_state(ws, key: str, value: str):
    """Menyimpan atau memperbarui satu Key di tab State."""
    if not ws:
        return
    try:
        now_str = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
        cell = ws.find(key, in_column=1)
        if cell:
            ws.update(f"B{cell.row}:C{cell.row}", [[value, now_str]])
        else:
            ws.append_row([key, value, now_str])
    except Exception as e:
        print(f"[Warning] Gagal menulis '{key}' ke Sheet ({e})")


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


def get_national_holiday_name(now_wib: datetime) -> str | None:
    """Cek apakah tanggal hari ini merupakan hari libur nasional / cuti bersama Indonesia."""
    today_str = now_wib.strftime("%Y-%m-%d")
    try:
        url = f"https://api-harilibur.vercel.app/api?month={now_wib.month}&year={now_wib.year}"
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            holidays = resp.json()
            for h in holidays:
                h_date = datetime.strptime(h["holiday_date"], "%Y-%m-%d").strftime("%Y-%m-%d")
                if h_date == today_str and h.get("is_national_holiday", True):
                    return h.get("holiday_name", "Hari Libur Nasional")
    except Exception as e:
        print(f"[Info] Gagal cek API hari libur ({e}), lanjut pengecekan hari & jam.")
    return None


def check_idx_market_status() -> tuple[bool, str]:
    """Validasi apakah BEI sedang dalam jam operasional perdagangan reguler."""
    now = datetime.now(WIB)
    weekday = now.weekday()  # 0 = Senin, ..., 5 = Sabtu, 6 = Minggu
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

    if weekday in [0, 1, 2, 3]:  # Senin - Kamis
        break_start = datetime.strptime("12:01", "%H:%M").time()
        break_end = datetime.strptime("13:29", "%H:%M").time()
        if break_start <= current_time <= break_end:
            return False, f"Jeda Istirahat Sesi I ({now.strftime('%H:%M')} WIB)"
    elif weekday == 4:  # Jumat
        break_start = datetime.strptime("11:31", "%H:%M").time()
        break_end = datetime.strptime("13:59", "%H:%M").time()
        if break_start <= current_time <= break_end:
            return False, f"Jeda Istirahat Salat Jumat ({now.strftime('%H:%M')} WIB)"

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


def get_dynamic_lq45_watchlist(ws, state: dict, force_refresh: bool = False) -> list:
    """Mengambil watchlist LQ45 dari cache Google Sheets (refresh tiap 30 hari)."""
    now_ts = time.time()
    cached_tickers = state.get("lq45_watchlist")
    cached_ts = float(state.get("lq45_updated_ts", 0))

    if not force_refresh and cached_tickers and (now_ts - cached_ts) < (30 * 86400):
        try:
            return json.loads(cached_tickers)
        except Exception:
            pass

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

    write_sheet_state(ws, "lq45_watchlist", json.dumps(tickers))
    write_sheet_state(ws, "lq45_updated_ts", str(int(now_ts)))
    return tickers


def get_idx_data(ticker: str, days: int = 120) -> pd.DataFrame:
    now_wib = datetime.now(WIB)
    end_date = now_wib.strftime("%Y-%m-%d")
    start_date = (now_wib - timedelta(days=days)).strftime("%Y-%m-%d")

    records = []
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


def scan_liquid_market(ws, state: dict, min_tx_value_idr: float = 15_000_000_000):
    watchlist = get_dynamic_lq45_watchlist(ws, state)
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
    ws = get_state_worksheet()
    state = read_sheet_state(ws)
    today_str = datetime.now(WIB).strftime("%Y-%m-%d")

    is_open, reason = check_idx_market_status()
    is_after_hours_trial = False

    if not is_open:
        last_closed_run = state.get("last_closed_run_date", "")
        if last_closed_run != today_str:
            is_after_hours_trial = True
            print(f"[Info] Bursa tutup ({reason}), menjalankan 1x jatah pengecekan hari ini...")
        else:
            msg = (
                f"{build_closed_market_message(reason)}\n\n"
                f"ℹ️ _Jatah 1x scan di luar jam bursa untuk hari ini ({today_str}) sudah terpakai._"
            )
            print(msg)
            send_telegram_alert(msg)
            raise SystemExit(0)

    # Jalankan pemindaian
    hasil_scan = scan_liquid_market(ws, state, min_tx_value_idr=15_000_000_000)

    # Catat ke Google Sheets jika ini 1x eksekusi di luar jam bursa
    if is_after_hours_trial:
        write_sheet_state(ws, "last_closed_run_date", today_str)

    header_status = "📊 *IDX Screener Top Picks"
    if is_after_hours_trial:
        header_status = f"🌙 *IDX Post-Market Screener* ({reason})\n📊 *Top Picks"

    if not hasil_scan:
        msg = f"{header_status} (LQ45)*\nBelum ada saham likuid yang masuk kriteria entry ideal saat ini."
    else:
        lines = [f"{header_status} ({len(hasil_scan)} Kandidat)*\n"]
        for item in hasil_scan[:5]:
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