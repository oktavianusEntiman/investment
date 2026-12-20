# CURRENT_ARCHITECTURE.md

Tanggal Audit: 2026-12-20  
Repository: `d:\Kaisar\Project\Investment\investment` (`oktavianusEntiman/investment`)  
Runtime Lokal: Windows, Python 3.10.2 (`py -m unittest discover -s tests -p "test_*.py" -v` — 17/17 OK)  
Runtime CI: GitHub Actions (`.github/workflows/quant_crypto_enhance.yml`, `crypto_retrain.yml`, Python 3.11)

## 1. Gambaran Umum Arsitektur

Repositori ini memiliki dua jalur sinyal crypto yang terpisah:
1. **Legacy Crypto Signal (Twelve Data -> Telegram):**
   - `src/quant_crypto.py`
   - Mengambil OHLCV 1H spot dari Twelve Data (`BTC/USD`, `ETH/USD`, `SOL/USD`, `XRP/USD`, `BNB/USD`), melatih LightGBM *on-the-fly* per run, lalu mengirim sinyal ke Telegram.
2. **Enhanced Crypto Trading Engine (Bybit Demo V5 + Google Sheets + Telegram + AI Risk Guard):**
   - Orchestrator utama: `src/quant_crypto_enhance.py`
   - Retraining orchestrator: `src/retrain_crypto.py`
   - Modul inti di `src/crypto_bot/`:
     - `config.py` — Konfigurasi `TradingConfig`, isolasi Demo/Live, `enforce_ipv4()`.
     - `market_data.py` — Pengambilan kline Bybit V5 (`/v5/market/kline`), validasi OHLCV (`validate_ohlcv_dataframe`), feature engineering + 4H MTF alignment (`compute_technical_features`), kurs USD/IDR.
     - `predictor.py` — `CryptoPredictor` yang memuat model aktif dari `models/registry.json` (fallback ke online LightGBM bila tidak ada), klasifikasi regime/trend, dan ranking sinyal.
     - `risk_manager.py` — `RiskManager` untuk `evaluate_circuit_breaker()` dan `validate_and_size_trade()`.
     - `ai_risk_guard.py` — `AIRiskGuard` berbasis Gemini API + Google News RSS dengan cache 3 jam di `RISK_STATE`.
     - `bybit_client.py` — `BybitV5Client` (HMAC-SHA256, `/v5/account/wallet-balance`, `/v5/position/list`, `/v5/order/create`, `/v5/position/trading-stop`, `/v5/order/realtime`, `/v5/order/history`, `/v5/position/closed-pnl`).
     - `execution_engine.py` — `ExecutionEngine` untuk idempotent `orderLinkId`, time-based exit (4 jam), rekonsiliasi posisi, dan penulisan `ORDER_HISTORY`.
     - `learning_engine.py` — `LearningEngine` untuk evaluasi outcome sinyal matang (`SIGNAL_OUTCOME`) dan walk-forward retraining (`run_walk_forward_retraining`).
     - `sheets_storage.py` — `SheetsStorage` mengelola 13 tab Google Sheets dengan range lock `A:C` (`RISK_STATE`) / `A:D` (`CONFIG`) dan proteksi duplikasi ID.
     - `notifier.py` — `TelegramNotifier` dengan retry dan format USD/IDR.
     - `logging_config.py`, `retry.py` — Logging & HTTP retry session.

Modul non-crypto di repositori (tidak diubah): `src/quant_us_stocks.py`, `src/idx_dynamic_screener.py`, `lq45_watchlist_cache.json`.

## 2. Alur Eksekusi `src/quant_crypto_enhance.py`

1. Validasi environment & safety guard (`cfg.validate_environment()`).
2. Inisialisasi `BybitV5Client` dan `SheetsStorage` (pastikan 13 tab tersedia).
3. Rekonsiliasi posisi aktif & time-based exit (`max_holding_time_hours = 4`).
4. Sinkronisasi wallet balance, `RISK_STATE`, dan closed trades (`TRADE_HISTORY`).
5. Evaluasi outcome sinyal historis yang sudah matang (`SIGNAL_OUTCOME`).
6. Fetch kline 1H & 4H dari Bybit V5, hitung fitur teknikal, prediksi & ranking.
7. Evaluasi Circuit Breaker (`evaluate_circuit_breaker`).
8. Untuk tiap sinyal `LONG`/`SHORT` (jika CB tidak aktif):
   - Validasi & position sizing di `RiskManager`.
   - Evaluasi `AIRiskGuard` (Gemini + Google News RSS).
   - Eksekusi order via `ExecutionEngine` ke Bybit Demo.
9. Simpan `SIGNAL_HISTORY`, update `RISK_STATE`, kirim ringkasan ke Telegram, tulis `SYSTEM_LOG`.

## 3. Persistensi & Integrasi

- **Google Sheets (13 tab):** `CONFIG`, `MARKET_DATA`, `SIGNAL_HISTORY`, `ORDER_HISTORY`, `TRADE_HISTORY`, `POSITION_HISTORY`, `DAILY_PERFORMANCE`, `RISK_STATE`, `SIGNAL_OUTCOME`, `AI_PERFORMANCE`, `MODEL_REGISTRY`, `LEARNING_LOG`, `SYSTEM_LOG`.
- **Model Registry Lokal:** `models/registry.json` dan artefak `.pkl` (di-commit oleh workflow `crypto_retrain.yml`).
  - `active_version`: `lgbm-v20261215.1857`
  - `previous_version`: `lgbm-v20261214.2020`
  - Kandidat terakhir (`lgbm-v20261219.1115` dan `lgbm-v20261220.0230`): `REJECTED_CANDIDATE`.
- **Unit Tests (`tests/`):** 4 file test, 17 test case menggunakan `unittest` (semua lulus).

## 4. Dependensi (`requirements.txt`)

- `lightgbm>=4.3.0`
- `scikit-learn>=1.4.0`
- `pandas>=2.2.0`
- `numpy>=1.26.0`
- `requests>=2.31.0`
- `gspread>=6.1.0`
- `google-auth>=2.29.0`
