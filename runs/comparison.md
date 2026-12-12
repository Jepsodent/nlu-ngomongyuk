# Perbandingan Eksperimen Joint IndoBERT

| Skenario | LR | Trainable / Total Params | Test Intent Acc | Test Macro F1 | Test Slot F1 | Test Exact Match | OOV Slot F1 | Slang Exact Match | VRAM (MB) | Time (s) | Latency mean/p50/p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Frozen Encoder) (`baseline`) | `1e-3` | 17,687 / 124,459,031 | 0.7590 | 0.7593 | 0.9278 | **0.6990** | 0.7511 | 0.6533 | - | 257.8 | 26.06 / 24.36 / 36.45 |
| Eksperimen 1 (Full Fine-Tuning) (`e1_finetune`) | `3e-5` | 124,459,031 / 124,459,031 | 0.9140 | 0.9140 | 0.9564 | **0.8560** | 0.6337 | 0.7733 | - | 623.4 | 20.43 / 19.96 / 23.98 |
| Eksperimen 2 (Full Fine-Tuning High LR) (`e2_high_lr`) | `5e-4` | 124,459,031 / 124,459,031 | 0.7980 | 0.7700 | 0.9407 | **0.7430** | 0.7048 | 0.6067 | - | 496.9 | 20.28 / 19.85 / 22.96 |

**Model terbaik (berdasarkan Test Exact Match):** `e1_finetune`
