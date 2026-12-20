# CRYPTO_MODEL_AUDIT.md

Tanggal Audit: 2026-12-20  
Cakupan: `src/crypto_bot/predictor.py`, `src/crypto_bot/learning_engine.py`, `src/crypto_bot/market_data.py`, `models/registry.json`, `src/quant_crypto.py`.

## 1. Status Model Saat Ini (`models/registry.json`)

| Versi | Status | Samples | Accuracy | ROC-AUC | Brier | High-Conf WR | Expectancy (R) |
|---|---|---:|---:|---:|---:|---:|---:|
| `lgbm-v20261214.2020` | `PROMOTED_ACTIVE` (prev) | 4865 | 0.5694 | - | 0.2460 | 0.6063 | +0.5902 |
| `lgbm-v20261215.1857` | `PROMOTED_ACTIVE` (active) | 4865 | 0.5550 | - | 0.2509 | 0.5593 | +0.4398 |
| `lgbm-v20261219.1115` | `REJECTED_CANDIDATE` | 4865 | 0.5128 | 0.4955 | 0.2712 | 0.4091 | -0.0409 |
| `lgbm-v20261220.0230` | `REJECTED_CANDIDATE` | 4865 | 0.4964 | 0.5082 | 0.2754 | 0.4367 | +0.0475 |

**Catatan Penting:** Model aktif (`lgbm-v20261215.1857`) dipromosikan **sebelum** metrik `roc_auc` dan `baseline_accuracy` ditambahkan, dengan `brier_score = 0.2509` (lebih buruk dari baseline tebakan konstan 0.5 yang memiliki Brier 0.250). Dua kandidat terbaru sudah benar ditolak oleh aturan promosi.

## 2. Ringkasan Temuan

| ID | Severitas | File | Ringkasan |
|---|---|---|---|
| M-01 | HIGH | `src/crypto_bot/learning_engine.py` | Evaluasi promosi model hanya memakai 1 split chronological 80/20 (bukan rolling/expanding walk-forward multi-periode). |
| M-02 | HIGH | `src/crypto_bot/predictor.py` & `learning_engine.py` | Tidak ada kalibrasi probabilitas (Platt / Isotonic). Probabilitas mentah LightGBM diperlakukan seolah-olah win probability aktual. |
| M-03 | HIGH | `src/crypto_bot/learning_engine.py` | Estimasi `expectancy_r` hardcoded `(win_rate * 1.85) - ((1 - win_rate) * 1.35)` alih-alih disimulasikan dari SL/TP, fee, slippage, dan funding aktual. |
| M-04 | MEDIUM | `src/crypto_bot/learning_engine.py` | Evaluasi belum dipecah per simbol, LONG vs SHORT, market regime, volatility regime, atau holding period. |
| M-05 | MEDIUM | `src/crypto_bot/learning_engine.py` | `loss_learned_count` hardcoded `0` karena bobot `LOSS` diubah menjadi `1.0`, tetapi log/registry masih melaporkan angka yang bisa membingungkan. |
| M-06 | MEDIUM | `src/crypto_bot/market_data.py` | Target `future_close > data["close"]` (horizon 3 jam) belum memperhitungkan fee + slippage buffer seperti di `quant_crypto.py` (`1.0015`), dan terlalu pendek untuk tujuan swing 1–5 hari. |
| M-07 | LOW | `src/crypto_bot/predictor.py` | Jika `models/registry.json` gagal dimuat, predictor diam-diam fallback ke online training per simbol di dalam run produksi. |

## 3. Hal yang Sudah Baik (Dipertahankan)
- `compute_technical_features` sudah menggunakan `pd.merge_asof(..., direction="backward")` pada `htf_close_time` vs `bar_close_time` (bebas look-ahead bias pada 4H alignment).
- 3 baris terakhir diberi `target = NaN` agar tidak terkonversi menjadi `0`.
- `validate_ohlcv_dataframe` sudah membuang duplicate, OHLC invalid, incomplete candle, dan menolak stale data.
- Split train/test di `learning_engine.py` sudah menggunakan purge 4 jam antar timestamp.
