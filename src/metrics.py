from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .dataset import Example


def spans_from_tags(tags: list[str]) -> set[tuple[str, int, int]]:
    """Ubah BIO tags ke set span: ['B-menu', 'I-menu', 'O'] -> {('menu', 0, 2)}."""
    spans: set[tuple[str, int, int]] = set()
    start: int | None = None
    kind: str | None = None
    for i, tag in enumerate([*tags, "O"]):
        if tag.startswith("B-") or tag == "O" or (tag.startswith("I-") and tag[2:] != kind):
            if kind is not None and start is not None:
                spans.add((kind, start, i))
            if tag.startswith("B-"):
                start, kind = i, tag[2:]
            else:
                start, kind = None, None
    return spans


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


#gold (kunci jwbn) vs pred (tebakan)
def compute_metrics(
    gold_intents: list[str],
    pred_intents: list[str],
    gold_tags: list[list[str]],
    pred_tags: list[list[str]],
    intent_names: list[str],
) -> dict:
    n = len(gold_intents)
    intent_hits = sum(g == p for g, p in zip(gold_intents, pred_intents))
    intent_acc = round(intent_hits / n, 4) if n else 0.0

    # Pakai kelas yang muncul di gold agar Macro F1 tetap adil saat uji subset (OOV / parsial)
    present_labels = [name for name in intent_names if name in set(gold_intents)]
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        gold_intents,
        pred_intents,
        labels=present_labels or intent_names,
        average="macro",
        zero_division=0,
    )
    cls_p, cls_r, cls_f1, cls_sup = precision_recall_fscore_support(
        gold_intents,
        pred_intents,
        labels=intent_names,
        average=None,
        zero_division=0,
    )
    cls_p_arr = np.asarray(cls_p, dtype=float)
    cls_r_arr = np.asarray(cls_r, dtype=float)
    cls_f1_arr = np.asarray(cls_f1, dtype=float)
    cls_sup_arr = np.asarray(cls_sup, dtype=int)

    intent_per_class = {
        name: {
            "precision": round(float(cls_p_arr[i]), 4),
            "recall": round(float(cls_r_arr[i]), 4),
            "f1": round(float(cls_f1_arr[i]), 4),
            "support": int(cls_sup_arr[i]),
        }
        for i, name in enumerate(intent_names)
    }

    # Slot Span-Level P/R/F1 & Joint Exact Match
    tp = fp = fn = 0
    per_type: dict[str, Counter] = {}
    exact = 0
    for gi, pi, gt, pt in zip(gold_intents, pred_intents, gold_tags, pred_tags):
        gold_spans = spans_from_tags(gt)
        pred_spans = spans_from_tags(pt)
        tp += len(gold_spans & pred_spans)
        fp += len(pred_spans - gold_spans)
        fn += len(gold_spans - pred_spans)
        for kind, *_ in gold_spans | pred_spans:
            per_type.setdefault(kind, Counter())
        for span in gold_spans & pred_spans:
            per_type[span[0]]["tp"] += 1
        for span in pred_spans - gold_spans:
            per_type[span[0]]["fp"] += 1
        for span in gold_spans - pred_spans:
            per_type[span[0]]["fn"] += 1
        if gi == pi and gold_spans == pred_spans:
            exact += 1

    slot_p, slot_r, slot_f1 = prf(tp, fp, fn)
    slot_per_type = {}
    for kind, c in sorted(per_type.items()):
        sp, sr, sf = prf(c["tp"], c["fp"], c["fn"])
        slot_per_type[kind] = {
            "precision": round(sp, 4),
            "recall": round(sr, 4),
            "f1": round(sf, 4),
            "support": int(c["tp"] + c["fn"]),
        }

    intent_errors = Counter(
        (g, p) for g, p in zip(gold_intents, pred_intents) if g != p
    )

    return {
        "n": n,
        "intent_accuracy": intent_acc,
        "intent_macro_precision": round(float(macro_p), 4),
        "intent_macro_recall": round(float(macro_r), 4),
        "intent_macro_f1": round(float(macro_f1), 4),
        "slot_precision": round(slot_p, 4),
        "slot_recall": round(slot_r, 4),
        "slot_f1": round(slot_f1, 4),
        "exact_match": round(exact / n, 4) if n else 0.0,
        "intent_per_class": intent_per_class,
        "slot_per_type": slot_per_type,
        "top_intent_confusions": [
            {"gold": g, "pred": p, "count": c} for (g, p), c in intent_errors.most_common(10)
        ],
    }

#buat laporan bab 7
def collect_errors(
    examples: list[Example],
    pred_intents: list[str],
    pred_confs: list[float],
    pred_tags: list[list[str]],
    limit: int = 100,
) -> list[dict]:
    """Kumpulkan sampel prediksi salah (intent/slot) untuk analisis error Bab 7."""
    errors: list[dict] = []
    for ex, pi, conf, pt in zip(examples, pred_intents, pred_confs, pred_tags):
        intent_wrong = ex.intent != pi
        slot_wrong = spans_from_tags(ex.tags) != spans_from_tags(pt)
        if not (intent_wrong or slot_wrong):
            continue
        err_type = "both" if (intent_wrong and slot_wrong) else ("intent" if intent_wrong else "slot")
        errors.append(
            {
                "text": ex.text,
                "structure_id": ex.structure_id,
                "error_type": err_type,
                "true_intent": ex.intent,
                "pred_intent": pi,
                "intent_confidence": round(conf, 4),
                "tokens": ex.tokens,
                "true_tags": ex.tags,
                "pred_tags": pt,
            }
        )
        if len(errors) >= limit:
            break
    return errors

#Plot training 
def plot_training_curves(history: list[dict], out_path: Path | str, title: str = "") -> None:
    """Plot grafik 2x2 train vs val (Loss, Intent Acc, Slot F1, Exact Match) per epoch."""
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    panels = [
        ("loss", "Loss"),
        ("intent_acc", "Intent Accuracy"),
        ("slot_f1", "Slot BIO F1"),
        ("exact_match", "Joint Exact Match"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (metric, label) in zip(axes.flat, panels):
        ax.plot(epochs, [row[f"train_{metric}"] for row in history], marker="o", label="Train")
        ax.plot(epochs, [row[f"val_{metric}"] for row in history], marker="s", label="Val")
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    gold_intents: list[str],
    pred_intents: list[str],
    intent_names: list[str],
    out_path: Path | str,
    title: str = "Intent Confusion Matrix",
) -> None:
    """Simpan heatmap confusion matrix untuk evaluasi test set."""
    if not gold_intents:
        return
    present = set(gold_intents) | set(pred_intents)
    labels = intent_names if len(present) > 2 else [n for n in intent_names if n in present]
    cm = confusion_matrix(gold_intents, pred_intents, labels=labels)

    size = max(5, len(labels) * 0.7)
    fig, ax = plt.subplots(figsize=(size + 1.5, size))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks, labels=labels, rotation=45, ha="right")
    ax.set_yticks(ticks, labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(j, i, str(val), ha="center", va="center", color="white" if val > thresh else "black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)