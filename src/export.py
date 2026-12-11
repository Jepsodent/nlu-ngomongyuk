from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .dataset import LabelSet
from .model import JointIndoBERT


def resolve_run_dir(run_arg: Path | None, runs_root: Path) -> Path:
    if run_arg is not None:
        return run_arg
    comp_path = runs_root / "comparison.json"
    if not comp_path.exists():
        raise FileNotFoundError(
            "Berikan --run (mis. runs/e1_finetune) atau jalankan run_experiments.py terlebih dahulu."
        )
    best_run = json.loads(comp_path.read_text(encoding="utf-8"))["best_run"]
    return runs_root / best_run


def main() -> None:
    p = argparse.ArgumentParser(description="Export checkpoint terbaik ke format services/nlu")
    p.add_argument("--run", type=Path, default=None, help="folder run (default: best_run di comparison.json)")
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("artifacts/nlu-model"))
    args = p.parse_args()

    run_dir = resolve_run_dir(args.run, args.runs_root)
    report = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    rob_path = run_dir / "robustness.json"
    robustness = json.loads(rob_path.read_text(encoding="utf-8")) if rob_path.exists() else {}
    labels = LabelSet.from_file(run_dir / "labels.json")
    model_name = report["model_name"]

    model = JointIndoBERT(
        model_name=model_name,
        num_intents=labels.num_intents,
        num_tags=labels.num_tags,
    )
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.eval()

    args.out.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(args.out / "encoder")
    torch.save(
        {
            "intent_head": model.intent_head.state_dict(),
            "slot_head": model.slot_head.state_dict(),
        },
        args.out / "heads.pt",
    )
    labels.save(args.out / "labels.json")

    if (run_dir / "tokenizer").exists():
        shutil.copytree(run_dir / "tokenizer", args.out / "tokenizer", dirs_exist_ok=True)
    else:
        AutoTokenizer.from_pretrained(model_name).save_pretrained(args.out / "tokenizer")

    card = {
        "base_model": model_name,
        "run_name": report["run_name"],
        "task": "joint intent classification + slot filling",
        "intents": labels.intents,
        "bio_tags": labels.bio_tags,
        "parameters": report["parameters"],
        "test_metrics": report["metrics"],
        "robustness": robustness,
        "latency_ms": report["latency_ms"],
        "trained_with": report["args"],
    }
    (args.out / "model_card.json").write_text(
        json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Model dari '{run_dir}' berhasil diekspor ke '{args.out}'")


if __name__ == "__main__":
    main()