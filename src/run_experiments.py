from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

EXPERIMENTS = [
    {
        "run_name": "baseline",
        "label": "Baseline (Frozen Encoder)",
        "lr": "1e-3",
        "freeze_encoder": True,
    },
    {
        "run_name": "e1_finetune",
        "label": "Eksperimen 1 (Full Fine-Tuning)",
        "lr": "3e-5",
        "freeze_encoder": False,
    },
    {
        "run_name": "e2_high_lr",
        "label": "Eksperimen 2 (Full Fine-Tuning High LR)",
        "lr": "5e-4",
        "freeze_encoder": False,
    },
]


def fmt_num(val: float | int | None, suffix: str = "") -> str:
    return f"{val}{suffix}" if val is not None else "-"


def build_summary_row(exp: dict, report: dict, rob: dict) -> dict:
    m = report["metrics"]
    oov = rob.get("test_oov_menu", {})
    slang = rob.get("test_slang", {})
    return {
        "run_name": exp["run_name"],
        "label": exp["label"],
        "lr": exp["lr"],
        "freeze_encoder": exp["freeze_encoder"],
        "total_params": report["parameters"]["total"],
        "trainable_params": report["parameters"]["trainable"],
        "model_size_mb": report["model_size_mb"],
        "peak_vram_mb": report["peak_vram_mb"],
        "train_seconds": report["train_seconds"],
        "best_epoch": report["best_epoch"],
        "latency_ms": report["latency_ms"],
        "test_intent_acc": m["intent_accuracy"],
        "test_macro_f1": m["intent_macro_f1"],
        "test_slot_f1": m["slot_f1"],
        "test_exact_match": m["exact_match"],
        "oov_slot_f1": oov.get("slot_f1"),
        "oov_exact_match": oov.get("exact_match"),
        "slang_intent_acc": slang.get("intent_accuracy"),
        "slang_exact_match": slang.get("exact_match"),
    }


def render_markdown(rows: list[dict], best_run: str) -> str:
    lines = [
        "# Perbandingan Eksperimen Joint IndoBERT",
        "",
        "| Skenario | LR | Trainable / Total Params | Test Intent Acc | Test Macro F1 | Test Slot F1 | Test Exact Match | OOV Slot F1 | Slang Exact Match | VRAM (MB) | Time (s) | Latency mean/p50/p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lat = r["latency_ms"]
        lat_str = f"{fmt_num(lat['mean'])} / {fmt_num(lat['p50'])} / {fmt_num(lat['p95'])}"
        params = f"{r['trainable_params']:,} / {r['total_params']:,}"
        lines.append(
            f"| {r['label']} (`{r['run_name']}`) | `{r['lr']}` | {params} | "
            f"{r['test_intent_acc']:.4f} | {r['test_macro_f1']:.4f} | "
            f"{r['test_slot_f1']:.4f} | **{r['test_exact_match']:.4f}** | "
            f"{fmt_num(r['oov_slot_f1'])} | {fmt_num(r['slang_exact_match'])} | "
            f"{fmt_num(r['peak_vram_mb'])} | {r['train_seconds']} | {lat_str} |"
        )
    lines.extend(["", f"**Model terbaik (berdasarkan Test Exact Match):** `{best_run}`", ""])
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Jalankan 3 skenario eksperimen & buat tabel perbandingan")
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--skip-existing", action="store_true", help="lewati run yang sudah punya test_metrics.json")
    args = p.parse_args()

    use_fp16 = torch.cuda.is_available()
    rows: list[dict] = []

    for exp in EXPERIMENTS:
        run_dir = args.output / exp["run_name"]
        metrics_path = run_dir / "test_metrics.json"
        if args.skip_existing and metrics_path.exists():
            print(f"[SKIP] {exp['run_name']} sudah ada.")
        else:
            cmd = [
                sys.executable, "-m", "src.train",
                "--run-name", exp["run_name"],
                "--data", str(args.data),
                "--output", str(args.output),
                "--epochs", str(args.epochs),
                "--lr", exp["lr"],
                "--seed", str(args.seed),
            ]
            if exp["freeze_encoder"]:
                cmd.append("--freeze-encoder")
            if use_fp16:
                cmd.append("--fp16")
            if args.max_train_samples:
                cmd.extend(["--max-train-samples", str(args.max_train_samples)])
            print(f"\n>>> Menjalankan: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)

        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        rob_path = run_dir / "robustness.json"
        rob = json.loads(rob_path.read_text(encoding="utf-8")) if rob_path.exists() else {}
        rows.append(build_summary_row(exp, report, rob))

    best = max(rows, key=lambda r: (r["test_exact_match"], r["test_slot_f1"]))
    comp = {
        "best_run": best["run_name"],
        "shared_hyperparameters": {
            "optimizer": "AdamW",
            "weight_decay": 0.1,
            "lr_scheduler": "linear_with_warmup (10%)",
            "max_grad_norm": 1.0,
            "dropout": 0.3,
            "label_smoothing": 0.1,
            "batch_size": 32,
            "eval_batch_size": 64,
            "max_length": 64,
            "epochs": args.epochs,
            "slot_loss_weight": 1.0,
            "seed": args.seed,
            "best_checkpoint_criterion": "(val_exact_match, val_slot_f1, val_intent_accuracy)",
        },
        "runs": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "comparison.md").write_text(render_markdown(rows, best["run_name"]), encoding="utf-8")
    print(f"\nTabel perbandingan disimpan ke {args.output / 'comparison.md'}")


if __name__ == "__main__":
    main()