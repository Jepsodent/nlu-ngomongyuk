# Perbandingan Eksperimen Joint IndoBERT

| Skenario | LR | Trainable / Total Params | Test Intent Acc | Test Macro F1 | Test Slot F1 | Test Exact Match | OOV Slot F1 | Slang Exact Match | VRAM (MB) | Time (s) | Latency mean/p50/p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Frozen Encoder) (`baseline`) | `1e-3` | 17,687 / 124,459,031 | 0.7940 | 0.7884 | 0.9304 | **0.7160** | 0.7834 | 0.6533 | 524.4 | 60.6 | 11.01 / 9.48 / 15.31 |
| Eksperimen 1 (Full Fine-Tuning) (`e1_finetune`) | `3e-5` | 124,459,031 / 124,459,031 | 0.8590 | 0.8496 | 0.9610 | **0.8100** | 0.6695 | 0.76 | 2388.5 | 170.8 | 11.41 / 9.96 / 15.48 |
| Eksperimen 2 (Full Fine-Tuning High LR) (`e2_high_lr`) | `5e-4` | 124,459,031 / 124,459,031 | 0.7620 | 0.7471 | 0.8847 | **0.6830** | 0.5429 | 0.54 | 2388.5 | 167.3 | 11.35 / 9.98 / 15.58 |

**Model terbaik (berdasarkan Test Exact Match):** `e1_finetune`
