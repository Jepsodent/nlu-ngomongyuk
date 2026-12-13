# Perbandingan Eksperimen Joint IndoBERT

| Skenario | LR | Trainable / Total Params | Test Intent Acc | Test Macro F1 | Test Slot F1 | Test Exact Match | OOV Slot F1 | Slang Exact Match | VRAM (MB) | Time (s) | Latency mean/p50/p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Frozen Encoder) (`baseline`) | `1e-3` | 17,687 / 124,459,031 | 0.7550 | 0.7572 | 0.9279 | **0.6930** | 0.7706 | 0.64 | 524.4 | 51.3 | 10.6 / 9.02 / 15.0 |
| Eksperimen 1 (Full Fine-Tuning) (`e1_finetune`) | `3e-5` | 124,459,031 / 124,459,031 | 0.8460 | 0.8319 | 0.9688 | **0.8030** | 0.7639 | 0.74 | 2388.5 | 80.8 | 10.69 / 9.38 / 15.4 |
| Eksperimen 2 (Full Fine-Tuning High LR) (`e2_high_lr`) | `5e-4` | 124,459,031 / 124,459,031 | 0.8080 | 0.7962 | 0.8477 | **0.6710** | 0.5691 | 0.5333 | 2388.5 | 81.9 | 11.13 / 10.18 / 15.9 |

**Model terbaik (berdasarkan Test Exact Match):** `e1_finetune`
