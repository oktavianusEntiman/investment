# IMPLEMENTATION_PLAN.md (Final Phase 1 Design Review)

Tanggal: 2026-12-20  
Prinsip: Inkremental, *capital preservation first*, **Bybit Demo-only** (live trading tetap nonaktif), infrastruktur gratis, mempertahankan arsitektur dan konvensi `unittest`.

---

## 0. Interpretasi Baseline Model Saat Ini (`models/registry.json`)

- **Model aktif:** `lgbm-v20261215.1857` tetap dipertahankan sebagai **baseline** sampai kandidat pengganti lolos evaluasi ketat.
- Model ini **tidak boleh** diklaim profitable hanya berdasarkan `expectancy_r` (+0.4398) di registry, karena:
  1. `brier_score = 0.2509` (lebih buruk dari baseline tebakan konstan 0.50 yaitu `0.2500`).
  2. ROC-AUC historis belum tercatat saat model dipromosikan.
  3. `expectancy_r` dihitung hardcoded `(win_rate * 1.85) - ((1 - win_rate) * 1.35)`.
  4. Mismatch horizon: target 3 jam (`shift(-3)`) vs tujuan swing 1–5 hari.

---

## 1. Desain Keamanan Exchange & Validasi Endpoint (Demo-Only)

- Allowlist endpoint eksplisit di `src/crypto_bot/config.py`:
  - `ALLOWED_DEMO_ENDPOINTS = ("https://api-demo.bybit.com",)`
  - Menolak endpoint live (`https://api.bybit.com`), testnet (`https://api-testnet.bybit.com`), dan endpoint tidak dikenal pada mode `BYBIT_DEMO`.
  - Testnet dan Demo Trading **tidak** dianggap saling menggantikan.
  - Tidak ada fallback diam-diam ke endpoint production.
- Validasi konfigurasi dijalankan **sebelum setiap jalur order placement**.

---

## 2. Desain Persistensi Circuit Breaker & Distributed Execution Lock

### 2.1 Persistensi Circuit Breaker (`RISK_STATE`)
- Disimpan di tab Google Sheets `RISK_STATE` (range lock `A:C`) agar bertahan lintas restart Python, GitHub Actions, dan cron-job.org.
- Field terstruktur:
  - `trading_status`: `ACTIVE | PAUSED | RECOVERY_REVIEW | ACTIVE_AFTER_APPROVAL`
  - `circuit_breaker_tripped`: `true | false`
  - `state_version`: integer monoton naik
  - `state_updated_at_utc`: timestamp ISO-8601 UTC
  - `pause_reason`: alasan eksplisit
  - `recovery_approved_by` / `recovery_approved_at_utc`
- Sebelum menulis update `RISK_STATE`, sistem membaca ulang `state_version` terbaru dan menolak overwrite jika versi berubah di luar dugaan (*optimistic version check*).
- **Tidak pernah auto-reset** hanya karena kondisi pemicu sesaat sudah hilang.

### 2.2 Distributed Execution Lock (Shared Across All Entry Points)
GitHub Actions `concurrency` **tidak** melindungi eksekusi paralel yang dipicu terpisah oleh cron-job.org atau eksekusi manual lokal.
Oleh karena itu, seluruh entry point eksekusi (saat ini `src/quant_crypto_enhance.py`) wajib memperoleh lock bersama di `RISK_STATE`:
- Field lock:
  - `exec_lock_owner`: `execution_id` unik
  - `exec_lock_acquired_at_utc`: timestamp UTC
  - `exec_lock_expires_at_utc`: timestamp UTC (lease default 120 detik)
- Prosedur akuisisi:
  1. Baca `RISK_STATE`. Jika lock aktif (owner berbeda & belum expired) → **tolak entry baru** dan keluar aman.
  2. Jika lock kosong atau sudah expired → tulis `exec_lock_owner`, `exec_lock_acquired_at_utc`, `exec_lock_expires_at_utc` melalui `batch_update`.
  3. **Re-read verification** setelah jeda singkat (mis. 0.5 detik) untuk memastikan `exec_lock_owner == execution_id` sebelum melanjutkan.
- Prosedur rilis:
  - Verifikasi `exec_lock_owner == execution_id` sebelum mengosongkan lock (jangan pernah melepas lock milik proses lain).
- **Garansi & Keterbatasan Jujur:**
  - Google Sheets `batch_update` **tidak** menyediakan *compare-and-swap* (CAS) atomik di sisi server.
  - Mekanisme *lease + re-read verification + optimistic `state_version` check* adalah proteksi *best-effort* terbaik pada infrastruktur gratis tanpa database/Redis tambahan.
  - Jika verifikasi kepemilikan lock gagal atau tidak dapat dipastikan → **tolak order baru** dan catat peringatan.

---

## 3. Kebijakan Terpisah Kegagalan Stop-Loss (SL) vs Take-Profit (TP)

Kegagalan SL dan TP **tidak** diperlakukan sama:

| Kondisi Exchange Setelah Posisi Terbuka | Perilaku Wajib |
|---|---|
| **SL terverifikasi & TP terverifikasi** | Posisi aman, catat ID & lanjut normal. |
| **SL gagal dipasang** | Retry terbatas (`set_trading_stop`, maks. 3x) → verifikasi ulang di exchange → jika masih gagal, **emergency close** wajib. |
| **SL tidak dapat diverifikasi** (error/timeout/data kosong) | Perlakukan sebagai **unprotected** → retry terbatas → jika tetap tidak terverifikasi, **emergency close** wajib. |
| **TP gagal dipasang, tetapi SL terverifikasi** | Terapkan kebijakan fallback eksplisit: **jangan** tutup posisi hanya karena TP gagal; catat insiden, kirim alert Telegram, dan tandai status `SL_ONLY_TP_MISSING` untuk rekonsiliasi berikutnya. |
| **SL dan TP keduanya tidak tersedia** | Retry terbatas → jika gagal, **emergency close** wajib. |

Tidak pernah menganggap respons HTTP 200 dari API sama dengan proteksi exchange yang berhasil tanpa re-fetch posisi aktual.

---

## 4. Urutan Keamanan Emergency Close

**Sebelum** mengirim emergency close:
1. Fetch posisi aktual dari exchange (`get_open_positions(symbol)`).
2. Pastikan posisi belum tertutup (`size > 0`).
3. Gunakan **actual exchange position quantity** (bukan `qty` order awal).
4. Validasi `side` aktual (close side = kebalikan), `reduceOnly=True`, dan `positionIdx` yang sesuai.
5. Gunakan `orderLinkId` deterministik berbasis `EMRG-<symbol>-<createdTime>-<size>` untuk mencegah duplicate emergency close.

**Sesudah** mengirim emergency close:
1. Reconcile ulang posisi aktual di exchange (`get_open_positions(symbol)`).
2. Deteksi **partial close** dan **residual position** (`size > 0`).
3. Catat `avgPrice` eksekusi dan estimasi **slippage aktual** (jika tersedia).
4. Aktifkan **circuit breaker** secara persisten jika posisi tetap unprotected atau gagal ditutup penuh.
5. Kirim **critical Telegram alert** beserta detail insiden.
6. Tidak pernah mengklaim posisi tertutup tanpa konfirmasi `size == 0` dari exchange.

---

## 5. Daftar File yang Akan Dimodifikasi pada Phase 1

Hasil inspeksi dependensi aktual (tidak menyentuh file non-crypto):
1. `src/crypto_bot/config.py` — Allowlist endpoint Demo, penolakan Live/Testnet/unknown, konfigurasi `max_aggregate_open_risk_pct` & execution guard.
2. `src/crypto_bot/bybit_client.py` — Validasi endpoint sebelum order placement, pemisahan field saldo/margin, parameter `positionIdx` & `reduceOnly` pada `close_position_market`.
3. `src/crypto_bot/ai_risk_guard.py` — State eksplisit `APPROVED`, `REJECTED`, `NEWS_UNAVAILABLE`, `API_ERROR`, `SKIPPED_BY_CONFIGURATION` tanpa *implicit approval*.
4. `src/crypto_bot/risk_manager.py` — State machine circuit breaker persisten, aggregate open SL risk (1.0%), notional/directional/BTC/altcoin exposure, fallback korelasi konservatif, tanpa fallback `wallet_balance`.
5. `src/crypto_bot/sheets_storage.py` — Helper *optimistic lock / execution lock* (`acquire_execution_lock`, `release_execution_lock`, `state_version` check) di atas tab `RISK_STATE` yang sudah ada.
6. `src/crypto_bot/execution_engine.py` — Kebijakan terpisah SL vs TP, emergency close safety sequence berbasis actual qty, partial fill & residual detection, execution protection.
7. `src/quant_crypto_enhance.py` — Akuisisi & pelepasan distributed execution lock, persistensi circuit breaker tanpa auto-reset, alert kritis Telegram.
8. `.github/workflows/quant_crypto_enhance.yml` — Tetap mempertahankan `concurrency` group yang sudah ada (tidak perlu perubahan besar kecuali env var baru bila diperlukan).
9. `tests/test_safety_and_risk.py` — Update/tambah test allowlist, margin, aggregate risk, korelasi, dan circuit breaker persistence.
10. `tests/test_ai_risk_guard_and_execution.py` (baru) — Test AI guard fail-closed, execution lock (owner/lease/expired/release), SL vs TP failure policy, emergency close (actual qty, residual, duplicate prevention), partial fill.

File yang **tidak** diubah pada Phase 1: `src/quant_us_stocks.py`, `src/idx_dynamic_screener.py`, `src/quant_crypto.py`, `src/crypto_bot/predictor.py`, `src/crypto_bot/learning_engine.py`.

---

## 6. Urutan Phase 2–10 (Ringkas)

- **Phase 2 (Model):** audit label & leakage → audit data & timestamp → redesign target 1–5 hari → walk-forward validation → simulasi SL/TP/fee/slippage/funding → evaluasi net expectancy & breakdown → kalibrasi probabilitas (temporal terpisah) → promotion & rollback.
- **Phase 3 (Swing Strategy):** multi-timeframe `1H` / `4H` / `1D`.
- **Phase 4 (Trade Management):** trailing stop, break-even, partial TP, holding period 1–5 hari.
- **Phase 5 (Data Quality):** metadata sinyal lengkap.
- **Phase 6 (Monitoring):** alert kritis terpisah & skema Sheets kompatibel.
- **Phase 7–10:** full regression test & controlled Bybit Demo evaluation (live tetap mati).
