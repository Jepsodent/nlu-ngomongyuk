# NgomongYuk — Deep Learning NLU

Pipeline eksperimen **Joint Intent Classification (12 intent)** + **Slot Filling (5 slot / 11 BIO tag)** menggunakan custom PyTorch **`JointIndoBERT`** (`indobenchmark/indobert-base-p1`) untuk **Final Project Deep Learning**.

---

## 1. Skenario Eksperimen (Variabel Terkontrol)

Arsitektur: **Shared IndoBERT Encoder** + `Intent Head` (`[CLS]` → 12 kelas) + `Slot Head` (token-level → 11 tag BIO).

| Run | Skenario | Encoder | Learning Rate | Trainable Params | Tujuan |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`baseline`** | Frozen Encoder | Dibekukan (`freeze`) | `1e-3` | `17,687` | Pembanding bawah (hanya latih 2 head) |
| **`e1_finetune`** | Full Fine-Tuning | Dibuka semua | `3e-5` | `124,459,031` | Kandidat utama (adaptasi penuh & stabil) |
| **`e2_high_lr`** | Full Fine-Tuning High LR | Dibuka semua | `5e-4` | `124,459,031` | Uji efek LR kebesaran (*gradient shock*) |

**Konfigurasi Training Tetap (di semua run, tercatat untuk Bab 3 & 5):**
- **Optimizer & Scheduler**: `AdamW` (`weight_decay = 0.1`) + Linear Schedule with `10%` Warmup (`warmup_ratio = 0.1`)
- **Stabilitas & Regularisasi**: Gradient Clipping `max_grad_norm = 1.0`, `dropout = 0.3`, `label_smoothing = 0.1` (intent loss), `--fp16` otomatis saat pakai GPU CUDA
- **Loss Function**: `L_total = CrossEntropy(intent, label_smoothing=0.1) + 1.0 * CrossEntropy(slot, ignore_index=-100)`
- **Training Setup**: `epochs = 5`, `batch_size = 32` (`eval = 64`), `max_length = 64`, `seed = 42`
- **Pemilihan Best Checkpoint**: disimpan otomatis berdasarkan `(val_exact_match, val_slot_f1, val_intent_accuracy)` tertinggi per run; `best_run` di `comparison.md` dipilih dari `(test_exact_match, test_slot_f1)` tertinggi.

---

## 2. Panduan Setup & Run (Untuk Tim / PC GPU RTX 3060 Ti)

### A. Setup Environment
```bash
python -m venv .venv

# Aktifkan venv:
# Windows (PowerShell/CMD): .venv\Scripts\activate
# Linux/macOS            : source .venv/bin/activate

# Install PyTorch (WAJIB pilih salah satu):
# 1) PC GPU NVIDIA (RTX 3060 Ti):
pip install torch --index-url https://download.pytorch.org/whl/cu124
# 2) Laptop CPU-only:
# pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt

# Pastikan CUDA terbaca True kalau pakai GPU:
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

### B. Generate Dataset
Pastikan `data/structures.json` sudah terisi lengkap 12 intent:
```bash
python scripts/build_dataset.py
```
Cek output di terminal / `data/processed/dataset_stats.json`: semua angka di `leakage_check` harus **`0`**.

### C. Jalankan Semua Eksperimen + Export Model Terbaik
```bash
# Otomatis jalankan baseline -> e1_finetune -> e2_high_lr berurutan:
python -m src.run_experiments

# Export model terbaik (berdasarkan runs/comparison.json) ke artifacts/nlu-model/:
python -m src.export
```


