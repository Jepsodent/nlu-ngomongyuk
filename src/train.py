from __future__ import annotations

import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .dataset import Collator, JointDataset, LabelSet, read_jsonl
from .metrics import (
    collect_errors,
    compute_metrics,
    plot_confusion_matrix,
    plot_training_curves,
)
from .model import BASE_MODEL_NAME, JointIndoBERT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def train_epoch(
    model: JointIndoBERT,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_fp16: bool,
    desc: str,
) -> float:
    model.train()
    running_loss = 0.0
    bar = tqdm(loader, desc=desc, leave=False)
    for batch in bar:
        batch.pop("index")
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_fp16):
            out = model(**batch)
        scaler.scale(out.loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running_loss += float(out.loss.item())
        bar.set_postfix(loss=f"{out.loss.item():.4f}")
    return running_loss / max(1, len(loader))


@torch.no_grad()
def evaluate(
    model: JointIndoBERT,
    loader: DataLoader,
    dataset: JointDataset,
    labels: LabelSet,
    device: torch.device,
) -> tuple[dict, float, list[str], list[str], list[float], list[list[str]]]:
    model.eval()
    id_to_intent = labels.id_to_intent
    id_to_tag = labels.id_to_tag

    gold_intents, pred_intents, pred_confs = [], [], []
    gold_tags, pred_tags = [], []
    total_loss, batches = 0.0, 0

    for batch in loader:
        indices = batch.pop("index")
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        if out.loss is not None:
            total_loss += float(out.loss.item())
            batches += 1

        probs = torch.softmax(out.intent_logits, dim=-1)
        confs, intent_pred = probs.max(dim=-1)
        slot_pred = out.slot_logits.argmax(dim=-1).tolist()

        for row, (idx, pi, cf) in enumerate(zip(indices.tolist(), intent_pred.tolist(), confs.tolist())):
            ex = dataset.examples[idx]
            gold_intents.append(ex.intent)
            pred_intents.append(id_to_intent[pi])
            pred_confs.append(float(cf))

            # Ambil prediksi BIO pada subword pertama tiap kata
            word_ids = dataset.word_ids_for(idx)
            per_word = ["O"] * len(ex.tokens)
            seen: set[int] = set()
            for pos, word_id in enumerate(word_ids):
                if word_id is None or word_id in seen or pos >= len(slot_pred[row]):
                    continue
                seen.add(word_id)
                per_word[word_id] = id_to_tag[slot_pred[row][pos]]
            gold_tags.append(ex.tags)
            pred_tags.append(per_word)

    metrics = compute_metrics(gold_intents, pred_intents, gold_tags, pred_tags, labels.intents)
    avg_loss = total_loss / batches if batches else 0.0
    return metrics, avg_loss, gold_intents, pred_intents, pred_confs, pred_tags


@torch.no_grad()
def benchmark_latency(
    model: JointIndoBERT,
    dataset: JointDataset,
    collate: Collator,
    device: torch.device,
) -> dict:
    model.eval()
    loader = DataLoader(dataset, batch_size=1, collate_fn=collate)
    warmup = min(10, max(1, len(dataset) // 5))
    latencies: list[float] = []

    for i, batch in enumerate(loader):
        if i >= warmup + 200:
            break
        batch.pop("index")
        batch = {k: v.to(device) for k, v in batch.items()}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        model(**batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if i >= warmup:
            latencies.append((time.perf_counter() - t0) * 1000.0)

    if not latencies:
        return {"mean": None, "p50": None, "p95": None}
    latencies.sort()
    p95_idx = min(int(len(latencies) * 0.95), len(latencies) - 1)
    return {
        "mean": round(sum(latencies) / len(latencies), 2),
        "p50": round(latencies[len(latencies) // 2], 2),
        "p95": round(latencies[p95_idx], 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train JointIndoBERT untuk NLU NgomongYuk")
    p.add_argument("--run-name", required=True, help="mis. baseline, e1_finetune, e2_high_lr")
    p.add_argument("--model-name", default=BASE_MODEL_NAME)
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--slot-loss-weight", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--max-train-samples", type=int, default=None, help="uji cepat CPU")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_fp16 = bool(args.fp16 and device.type == "cuda")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else (platform.processor() or "CPU")

    print(
        f"[{args.run_name}] Device: {device} ({gpu_name}) | "
        f"freeze_encoder={args.freeze_encoder} | lr={args.lr} | fp16={use_fp16}"
    )

    run_dir = args.output / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    labels = LabelSet.from_file(args.data / "dataset_stats.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collate = Collator(pad_token_id=tokenizer.pad_token_id or 0)

    train_ex = read_jsonl(args.data / "train.jsonl")
    if args.max_train_samples:
        train_ex = train_ex[: args.max_train_samples]
    val_ex = read_jsonl(args.data / "val.jsonl")
    test_ex = read_jsonl(args.data / "test.jsonl")

    train_ds = JointDataset(train_ex, tokenizer, labels, args.max_length)
    val_ds = JointDataset(val_ex, tokenizer, labels, args.max_length)
    test_ds = JointDataset(test_ex, tokenizer, labels, args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    train_eval_loader = DataLoader(train_ds, batch_size=args.eval_batch_size, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, collate_fn=collate)

    model = JointIndoBERT(
        model_name=args.model_name,
        num_intents=labels.num_intents,
        num_tags=labels.num_tags,
        dropout=args.dropout,
        slot_loss_weight=args.slot_loss_weight,
        label_smoothing=args.label_smoothing,
        freeze_encoder=args.freeze_encoder,
    ).to(device)

    param_stats = model.parameter_stats()
    print(f"Parameters -> total: {param_stats['total']:,} | trainable: {param_stats['trainable']:,}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict] = []
    best_score: tuple[float, float, float] | None = None
    best_epoch = 0
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, use_fp16,
            desc=f"{args.run_name} ep {epoch}/{args.epochs}",
        )
        tr_m, *_ = evaluate(model, train_eval_loader, train_ds, labels, device)
        va_m, val_loss, *_ = evaluate(model, val_loader, val_ds, labels, device)

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "train_intent_acc": tr_m["intent_accuracy"],
            "val_intent_acc": va_m["intent_accuracy"],
            "train_slot_f1": tr_m["slot_f1"],
            "val_slot_f1": va_m["slot_f1"],
            "train_exact_match": tr_m["exact_match"],
            "val_exact_match": va_m["exact_match"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d} | loss {row['train_loss']:.4f}/{row['val_loss']:.4f} | "
            f"intent {row['train_intent_acc']:.4f}/{row['val_intent_acc']:.4f} | "
            f"slot_f1 {row['train_slot_f1']:.4f}/{row['val_slot_f1']:.4f} | "
            f"exact {row['train_exact_match']:.4f}/{row['val_exact_match']:.4f}"
        )

        score = (va_m["exact_match"], va_m["slot_f1"], va_m["intent_accuracy"])
        if best_score is None or score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
            tokenizer.save_pretrained(run_dir / "tokenizer")
            labels.save(run_dir / "labels.json")

    train_seconds = round(time.perf_counter() - started, 1)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda"
        else None
    )

    write_json(run_dir / "history.json", history)
    plot_training_curves(history, run_dir / "training_curves.png", title=args.run_name)

    # Evaluasi checkpoint terbaik pada Test Set
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    test_m, _, gold_i, pred_i, pred_cf, pred_t = evaluate(model, test_loader, test_ds, labels, device)
    plot_confusion_matrix(
        gold_i, pred_i, labels.intents, run_dir / "confusion_matrix.png", title=f"{args.run_name} — Test"
    )

    error_dump: dict[str, object] = {
        "test": collect_errors(test_ex, pred_i, pred_cf, pred_t, limit=100),
    }

    # Evaluasi 2 set Robustness (jika file tersedia)
    robustness: dict[str, dict] = {}
    for rob_name in ("test_oov_menu", "test_slang"):
        rob_path = args.data / f"{rob_name}.jsonl"
        if not rob_path.exists():
            continue
        rob_ex = read_jsonl(rob_path)
        if not rob_ex:
            continue
        rob_ds = JointDataset(rob_ex, tokenizer, labels, args.max_length)
        rob_loader = DataLoader(rob_ds, batch_size=args.eval_batch_size, collate_fn=collate)
        rob_m, _, _, r_pi, r_cf, r_pt = evaluate(model, rob_loader, rob_ds, labels, device)
        robustness[rob_name] = rob_m
        error_dump[rob_name] = collect_errors(rob_ex, r_pi, r_cf, r_pt, limit=50)

    error_dump["counts"] = {k: len(v) for k, v in error_dump.items() if isinstance(v, list)}
    
    write_json(run_dir / "errors.json", error_dump)
    write_json(run_dir / "robustness.json", robustness)

    latency_ms = benchmark_latency(model, test_ds, collate, device)
    model_size_mb = round((run_dir / "best.pt").stat().st_size / (1024 ** 2), 1)

    report = {
        "run_name": args.run_name,
        "model_name": args.model_name,
        "freeze_encoder": args.freeze_encoder,
        "args": {k: str(v) for k, v in vars(args).items()},
        "device": str(device),
        "gpu": gpu_name,
        "parameters": param_stats,
        "model_size_mb": model_size_mb,
        "peak_vram_mb": peak_vram_mb,
        "train_seconds": train_seconds,
        "best_epoch": best_epoch,
        "best_val_exact_match": best_score[0] if best_score else 0.0,
        "latency_ms": latency_ms,
        "metrics": test_m,
    }
    write_json(run_dir / "test_metrics.json", report)

    print(
        f"\n=== Selesai {args.run_name} (best epoch {best_epoch}) ===\n"
        f"Test Intent Acc : {test_m['intent_accuracy']} | Macro F1: {test_m['intent_macro_f1']}\n"
        f"Test Slot F1    : {test_m['slot_f1']} | Exact Match: {test_m['exact_match']}\n"
        f"Latency (p50/95): {latency_ms['p50']} / {latency_ms['p95']} ms | Time: {train_seconds}s"
    )


if __name__ == "__main__":
    main()