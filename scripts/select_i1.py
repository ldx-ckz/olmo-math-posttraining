"""原论文方法：RFT 作者使用最后一轮。工程适配：复用逐轮 adapter 和离线报告。
项目研究改动：按固定 2-shot dev 正确率选择 I1，平局选较早轮次，再按路径排序。
"""
import argparse
import json
from pathlib import Path

from compare_ift import EVAL_MATCH_KEYS, TRAIN_MATCH_KEYS, load_run, require_match
from prepare_gsm8k import load_jsonl, sha256_file


def select_checkpoint(runs: list[Path]) -> dict:
    manifest = json.loads(Path("splits/gsm8k-v1.json").read_text(encoding="utf-8"))
    dev_path = Path("data/processed/dev.jsonl")
    if sha256_file(dev_path) != manifest["dev_sha256"]:
        raise ValueError("Dev dataset hash mismatch")
    ids = [row["id"] for row in load_jsonl(dev_path)]
    fixed = tuple(k for k in TRAIN_MATCH_KEYS if k not in {
        "learning_rate", "scheduler", "warmup_ratio", "epochs", "updates", "example_exposures",
    })
    candidates = []
    reference = None
    for run in runs:
        final = json.loads((run / "train_metrics.json").read_text(encoding="utf-8"))
        planned = final["epochs"]
        for epoch in range(1, planned + 1):
            path = run if epoch == planned else run / f"epoch-{epoch}"
            entry = load_run(path, "dev", "I1")
            train, evaluation = entry["train"], entry["eval"]
            if train["epochs"] != epoch or train["planned_epochs"] != planned:
                raise ValueError(f"{path}: inconsistent epoch")
            if (train["train_limit"] is not None or train["examples_per_epoch"] != manifest["train_count"]
                    or train["train_sha256"] != manifest["train_sha256"]):
                raise ValueError(f"{path}: expected the complete train split")
            if (evaluation["dev_sha256"] != manifest["dev_sha256"]
                    or [p["id"] for p in entry["predictions"]] != ids):
                raise ValueError(f"{path}: expected the complete dev split in fixed order")
            if (evaluation["prompt_version"] != "gsm8k-2shot-v1" or evaluation["do_sample"]
                    or evaluation["batch_size"] != 12 or evaluation["num_beams"] != 1
                    or evaluation["max_new_tokens"] != 256):
                raise ValueError(f"{path}: expected the primary greedy evaluation")
            digest = sha256_file(path / "adapter/adapter_model.safetensors")
            if train.get("adapter_sha256") != digest:
                raise ValueError(f"{path}: checkpoint does not match its report")
            if reference is None:
                reference = entry
            require_match(reference["train"], train, fixed, str(path))
            require_match(reference["eval"], evaluation, EVAL_MATCH_KEYS, str(path))
            candidates.append({
                "adapter": (path / "adapter").as_posix(), "adapter_sha256": digest,
                "accuracy": evaluation["accuracy"], "epoch": epoch,
                "training_config": {k: train[k] for k in (
                    "seed", "micro_batch_size", "grad_accum", "gradient_checkpointing",
                    "learning_rate", "scheduler", "warmup_ratio", "planned_epochs",
                )},
            })

    best = min(candidates, key=lambda row: (-row["accuracy"], row["epoch"], row["adapter"]))
    return {"selected": best, "candidates": candidates}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+", help="I1 training directories")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = select_checkpoint(args.runs)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["selected"], indent=2))


if __name__ == "__main__":
    main()
