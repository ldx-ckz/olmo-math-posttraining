import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from compare_ift import EVAL_MATCH_KEYS, paired_accuracy, paired_interval, require_match
from lora_protocol import I1_SHA256
from prepare_gsm8k import load_jsonl, sha256_file
from gsm8k_eval import behavior_metrics, summarize


CONDITIONS = tuple(f"R{i}" for i in range(1, 7))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoint(path, mode, condition):
    train = read(path / "train_metrics.json")
    evaluation = read(path / mode / "metrics.json")
    predictions = load_jsonl(path / mode / "predictions.jsonl")
    digest = sha256_file(path / "adapter/adapter_model.safetensors")
    if train["condition"] != condition or evaluation["split"] != "dev":
        raise ValueError(f"Unexpected run: {path}")
    if digest != train["adapter_sha256"] or digest != evaluation["adapter_sha256"]:
        raise ValueError(f"Adapter mismatch: {path}")
    keys = ("model", "revision", "split_version", "train_sha256")
    require_match(train, evaluation, keys, condition)
    calculated = summarize(predictions)
    require_match(calculated, evaluation, tuple(calculated), condition)
    evaluation.update(behavior_metrics(predictions))
    return train, evaluation, predictions


def compare(root, i1_root, seeds, shots):
    mode = "dev" if shots == 2 else "dev_0shot"
    selected = read(i1_root / "outputs/i1-selection.json")["selected"]
    baseline = (i1_root / selected["adapter"]).parent
    shared, base, predictions = load_checkpoint(baseline, mode, "I1")
    if selected["epoch"] != 2 or not selected["adapter_sha256"] == shared["adapter_sha256"] == I1_SHA256:
        raise ValueError("Unexpected I1 checkpoint")
    manifest = read(Path("splits/gsm8k-v1.json"))
    expected = {
        "num_examples": manifest["dev_count"], "dev_sha256": manifest["dev_sha256"],
        "train_sha256": manifest["train_sha256"], "batch_size": 12,
        "prompt_version": f"gsm8k-{shots}shot-v1", "max_new_tokens": 256,
        "do_sample": False, "num_beams": 1,
        "demo_ids": ["gsm8k-train-00000", "gsm8k-train-00002"] if shots else [],
    }
    require_match(expected, base, tuple(expected), "I1")
    per_seed = {}
    reference = {}
    common = None
    for seed in seeds:
        rows = {}
        for condition in CONDITIONS:
            path = root / f"seed-{seed}" / condition
            train, evaluation, answers = load_checkpoint(path, mode, condition)
            config = train["config"]
            if train["init_adapter_sha256"] != I1_SHA256 or config["seed"] != seed:
                raise ValueError(f"Wrong seed or initialization: {path}")
            require_match(base, evaluation, EVAL_MATCH_KEYS, condition)
            settings = ("budget", "g", "micro", "accum", "temperature", "precision")
            expected_dtype = {"fp32": "torch.float32", "bf16": "torch.bfloat16"}[config["precision"]]
            if (train["base_dtype"] != expected_dtype or train["adapter_dtype"] != "torch.float32"
                    or train["tf32_matmul"] or train["tf32_cudnn"]):
                raise ValueError(f"Inconsistent RL precision: {path}")
            if common is None:
                common = config
            require_match(common, config, settings, condition)
            require_match(reference.setdefault(condition, config), config,
                          ("lr", "beta", "ppo_epochs"), condition)
            if train["stop_reason"] != "budget" or train["updates"] < 1:
                raise ValueError(f"Incomplete run: {path}")
            paired = paired_accuracy(predictions, answers)
            rows[condition] = {
                "train": train, "eval": evaluation, **paired,
                "ci95_pp": paired_interval(paired, len(answers), 5000, 42),
            }
        per_seed[seed] = rows
    summary = {}
    for condition in CONDITIONS:
        deltas = [r[condition]["delta_pp"] for r in per_seed.values()]
        scores = [100 * r[condition]["eval"]["accuracy"] for r in per_seed.values()]
        summary[condition] = {
            "accuracy_mean_percent": mean(scores), "delta_mean_pp": mean(deltas),
            "accuracy_sd_pp": stdev(scores) if len(scores) > 1 else None,
            "delta_sd_pp": stdev(deltas) if len(deltas) > 1 else None,
        }
    return {"baseline": base, "shared_train_gpu_hours": shared["train_gpu_hours"],
            "per_seed": per_seed, "across_seeds": summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--i1-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--num-shots", type=int, choices=(0, 2), required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    result = compare(args.root, args.i1_root, args.seeds, args.num_shots)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.report)


if __name__ == "__main__":
    main()
