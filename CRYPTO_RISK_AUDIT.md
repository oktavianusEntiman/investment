# CRYPTO_RISK_AUDIT.md

Tanggal Audit: 2026-12-20  
Cakupan: `config.py`, `risk_manager.py`, `ai_risk_guard.py`, `bybit_client.py`, `execution_engine.py`, `quant_crypto_enhance.py`.

## Ringkasan Temuan

| ID | Severitas | File | Ringkasan |
|---|---|---|---|
| R-01 | CRITICAL | `src/crypto_bot/ai_risk_guard.py` | Missing `GEMINI_API_KEY` dan kegagalan API secara diam-diam mengembalikan `approved=True` (`SKIPPED_FALLBACK`) dengan `risk_multiplier=1.0` (saat key kosong) atau `0.5` (saat error). |
| R-02 | CRITICAL | `src/crypto_bot/execution_engine.py` | Jika pemasangan ulang SL/TP (`set_trading_stop`) gagal setelah posisi terbuka, tidak ada retry terbatas maupun emergency reduce-only close otomatis. |
| R-03 | CRITICAL | `src/crypto_bot/risk_manager.py` & `src/quant_crypto_enhance.py` | Circuit breaker tidak di-persist secara eksplisit (`circuit_breaker_tripped` tidak pernah di-set `true` di `quant_crypto_enhance.py`), sehingga saat run berikutnya kondisi sudah berubah ia otomatis reset ke `ACTIVE`. |
| R-04 | HIGH | `src/crypto_bot/risk_manager.py` | Tidak ada validasi *aggregate open risk* (mis. 1.0% equity) di seluruh posisi aktif. Tiga posisi masing-masing 0.5% dapat mencapai 1.5% risiko terbuka. |
| R-05 | HIGH | `src/crypto_bot/risk_manager.py` & `src/crypto_bot/bybit_client.py` | Fallback `available_margin = wallet_balance` saat `available_to_withdraw <= 0` berisiko memakai saldo yang tidak benar-benar tersedia sebagai margin. |
| R-06 | HIGH | `src/crypto_bot/config.py` | `validate_environment()` hanya memeriksa `https://` untuk `BYBIT_DEMO_URL`, belum memvalidasi bahwa URL benar-benar endpoint Demo (`api-demo.bybit.com`) dan menolak URL live (`api.bybit.com`) di mode Demo. |
| R-07 | HIGH | `src/crypto_bot/execution_engine.py` | Tidak ada pengecekan apakah `order_status` adalah partial fill atau verifikasi pasca-`set_trading_stop()` apakah SL/TP benar-benar aktif di exchange. |
| R-08 | MEDIUM | `src/crypto_bot/risk_manager.py` | Korelasi antar aset hanya dibatasi berdasarkan jumlah posisi searah (`same_dir_count >= 2`), belum menghitung eksposur altcoin agregat atau eksposur directional dalam USD/% equity. |
| R-09 | MEDIUM | `src/crypto_bot/ai_risk_guard.py` | Kegagalan fetch Google News RSS (`_fetch_crypto_headlines`) diam-diam mengembalikan list kosong lalu diperlakukan sebagai `"Tidak ada berita besar terbaru."` (`NEWS_UNAVAILABLE` tidak dibedakan). |
| R-10 | MEDIUM | `src/quant_crypto_enhance.py` | Saat `cb_tripped=True`, tidak ada state `RECOVERY_REVIEW` / `ACTIVE_AFTER_APPROVAL`. Sistem hanya menulis `trading_status = PAUSED` yang mudah tertimpa menjadi `ACTIVE` di run berikutnya. |
| R-11 | LOW | `src/crypto_bot/config.py` | `max_holding_time_hours` saat ini `4` jam (intraday pendek), belum disesuaikan untuk konfigurasi swing 1–5 hari (Phase 3/4). |

---

## Detail Temuan

### R-01 [CRITICAL] — Fail-open pada `AIRiskGuard`
- **File:** `src/crypto_bot/ai_risk_guard.py`
- **Fungsi/Kelas:** `AIRiskGuard.evaluate_trade`
- **Perilaku Saat Ini:**
  - Jika `GEMINI_API_KEY` kosong, mengembalikan `AIGuardVerdict(approved=True, decision="SKIPPED_FALLBACK", risk_multiplier=1.0, ...)`.
  - Jika 3 percobaan Gemini gagal, mengembalikan `approved=True, decision="SKIPPED_FALLBACK", risk_multiplier=0.5`.
- **Masalah:** Tidak membedakan bypass konfigurasi yang disengaja vs API error vs missing key, dan melakukan *implicit approval fallback*.
- **Dampak:** Trade dapat dieksekusi tanpa validasi katalis/risiko saat API atau key bermasalah.
- **Perbaikan yang Diusulkan:** Tambahkan state eksplisit `APPROVED`, `REJECTED`, `NEWS_UNAVAILABLE`, `API_ERROR`, `SKIPPED_BY_CONFIGURATION` dengan kebijakan fallback yang konservatif dan dapat dikonfigurasi (default menolak/menahan trade saat error wajib atau key kosong tanpa bypass eksplisit).
- **Test yang Diperlukan:** Missing API key, Gemini HTTP 500/timeout, RSS news unavailable, bypass eksplisit via config, validasi AI tidak pernah menaikkan risk budget.

### R-02 [CRITICAL] — Tidak Ada Emergency Close Saat SL/TP Gagal Dipasang
- **File:** `src/crypto_bot/execution_engine.py`
- **Fungsi/Kelas:** `ExecutionEngine.execute_signal`
- **Perilaku Saat Ini:** Jika posisi terbuka terdeteksi tanpa SL/TP, hanya memanggil `self.client.set_trading_stop(...)` sekali tanpa retry terbatas, tanpa verifikasi ulang, dan tanpa reduce-only emergency close jika gagal.
- **Masalah:** Kegagalan API saat memasang SL dapat meninggalkan posisi futures tanpa proteksi stop-loss.
- **Dampak:** Potensi kerugian tidak terkendali hingga likuidasi.
- **Perbaikan yang Diusulkan:** Retry terbatas `set_trading_stop`, verifikasi ulang posisi di exchange, dan jika tetap gagal segera lakukan `close_position_market` (reduce-only), verifikasi penutupan, aktifkan circuit breaker, dan kirim alert kritis Telegram.
- **Test yang Diperlukan:** SL hilang lalu retry berhasil, SL gagal semua retry -> emergency close berhasil, emergency close gagal -> incident kritis & CB tripped.

### R-03 [CRITICAL] — Circuit Breaker Tidak Persistent Antar Run
- **File:** `src/quant_crypto_enhance.py`, `src/crypto_bot/risk_manager.py`
- **Fungsi/Kelas:** `main()`, `RiskManager.evaluate_circuit_breaker`
- **Perilaku Saat Ini:** Saat `cb_tripped=True`, orchestrator hanya menulis `risk_state["trading_status"] = "PAUSED"`, **tidak** pernah menulis `risk_state["circuit_breaker_tripped"] = "true"`. Pada run berikutnya, jika kondisi sesaat tidak lagi terdeteksi, blok `else:` menimpa `trading_status = "ACTIVE"`.
- **Masalah:** Circuit breaker otomatis reset tanpa review/approval manual.
- **Dampak:** Trading dapat berlanjut setelah insiden drawdown, daily loss, atau unprotected position.
- **Perbaikan yang Diusulkan:** Implementasi state machine persisten di `RISK_STATE` (`ACTIVE`, `PAUSED`, `RECOVERY_REVIEW`, `ACTIVE_AFTER_APPROVAL`) yang tidak pernah auto-reset tanpa approval eksplisit.
- **Test yang Diperlukan:** Simulasi trip CB -> restart/run berikutnya -> tetap `PAUSED`; transisi ke `RECOVERY_REVIEW` -> `ACTIVE_AFTER_APPROVAL`.

### R-04 [HIGH] — Tidak Ada Aggregate Open Risk Limit
- **File:** `src/crypto_bot/risk_manager.py`
- **Fungsi/Kelas:** `RiskManager.validate_and_size_trade`
- **Perilaku Saat Ini:** Memeriksa `risk_per_trade_pct` (0.5%) per posisi baru dan `max_open_positions` (3), tetapi tidak menjumlahkan risiko seluruh posisi terbuka.
- **Masalah:** 3 posisi valid secara individual bisa menumpuk risiko 1.5% equity (melebihi target demo 1.0%).
- **Perbaikan yang Diusulkan:** Tambahkan konfigurasi `max_aggregate_open_risk_pct` (default 1.0%), hitung risiko estimasi dari semua posisi terbuka yang memiliki SL, dan tolak order jika total melebihi batas.
- **Test yang Diperlukan:** 2 posisi terbuka 0.4% -> posisi ke-3 0.5% ditolak karena total 1.3% > 1.0%.

### R-05 [HIGH] — Fallback `available_margin = wallet_balance`
- **File:** `src/crypto_bot/risk_manager.py`, `src/crypto_bot/bybit_client.py`
- **Fungsi/Kelas:** `RiskManager.validate_and_size_trade`, `BybitV5Client.get_usdt_wallet_balance`
- **Perilaku Saat Ini:** Jika `available_to_withdraw <= 0`, `RiskManager` memakai `wallet_balance` sebagai `available_margin`.
- **Masalah:** `wallet_balance` dapat terikat sebagai initial/maintenance margin posisi lain.
- **Perbaikan yang Diusulkan:** Pisahkan field `wallet_balance`, `equity`, `available_margin`, `initial_margin`, `maintenance_margin`, `unrealized_pnl`. Tolak order baru jika `equity` atau `available_margin` tidak valid/hilang.
- **Test yang Diperlukan:** Akun dengan `available_margin = 0` tetapi `wallet_balance = 1000` -> order wajib ditolak.

### R-06 [HIGH] — Validasi Endpoint Demo Kurang Ketat
- **File:** `src/crypto_bot/config.py`
- **Fungsi/Kelas:** `TradingConfig.validate_environment`
- **Perilaku Saat Ini:** Pada mode `BYBIT_DEMO`, hanya memeriksa `startswith("https://")`.
- **Masalah:** Jika `BYBIT_DEMO_URL` salah diisi `https://api.bybit.com`, tidak ditolak.
- **Perbaikan yang Diusulkan:** Tolak secara eksplisit `api.bybit.com` di mode Demo dan pastikan URL sesuai daftar/pola endpoint Demo yang diharapkan (`api-demo.bybit.com`).
- **Test yang Diperlukan:** `BYBIT_DEMO_URL=https://api.bybit.com` pada mode `BYBIT_DEMO` harus melempar `LiveTradingGuardError`.

### R-07 [HIGH] — Verifikasi Pasca-Order & Partial Fill
- **File:** `src/crypto_bot/execution_engine.py`
- **Fungsi/Kelas:** `ExecutionEngine.execute_signal`
- **Perilaku Saat Ini:** Setelah `set_trading_stop`, tidak melakukan re-fetch posisi untuk memastikan SL/TP benar-benar terpasang, dan status `PartiallyFilled` tidak ditangani secara eksplisit.
- **Perbaikan yang Diusulkan:** Tambahkan verifikasi ulang SL/TP pasca-install serta penanganan eksplisit untuk partial fill/cancelled/rejected.
- **Test yang Diperlukan:** Mock order `PartiallyFilled` dan verifikasi ulang `get_open_positions` pasca-`set_trading_stop`.
