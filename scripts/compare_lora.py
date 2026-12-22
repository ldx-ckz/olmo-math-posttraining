import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

from compare_ift import (
    EVAL_MATCH_KEYS, TRAIN_MATCH_KEYS, load_run, paired_accuracy, paired_interval, require_match
)
from eval_base import DEMO_IDS, MAX_NEW_TOKENS, MODEL_NAME, PROMPT_VERSION
from lora_protocol import (
    I1_SHA256, LORA_CONDITIONS, MATCHED_EPOCH, PLANNED_EPOCHS, SFT_DEFAULTS,
    check_epoch_exposure
)
from prepare_gsm8k import sha256_file
from train_ift import MODEL_REVISION


MATCH_TRAIN = tuple(key for key in TRAIN_MATCH_KEYS if key not in {
    "lora_rank", "lora_alpha", "target_modules", "trainable_params",
    "base_dtype", "adapter_dtype", "lora_initialization",
}) + ("input_tokens", "supervised_tokens", "planned_updates")
BOOTSTRAP_REPEATS = 5_000


def loss_curve(checkpoint, train):
    planned = train["planned_epochs"]
    root = checkpoint if train["epochs"] == planned else checkpoint.parent
    rows = []
    last_epoch = last_tokens = 0
    last_nll = 0.0
    for epoch in range(1, planned + 1):
        path = (root if epoch == planned else root /
                f"epoch-{epoch}") / "train_metrics.json"
        if not path.is_file():
            continue
        current = json.loads(path.read_text(encoding="utf-8"))
        require_match(train, current, ("condition", "seed",
                      "revision", "train_sha256"), str(path))
        if current["epochs"] != epoch:
            raise ValueError(f"Wrong epoch in {path}")
        tokens = current["supervised_tokens"]
        nll = current["mean_train_loss"] * tokens
        if tokens <= last_tokens:
            raise ValueError(f"Non-increasing supervised tokens in {path}")
        rows.append({
            "from_epoch": last_epoch + 1, "to_epoch": epoch,
            "supervised_tokens": tokens,
            "interval_mean_loss": (nll - last_nll) / (tokens - last_tokens),
            "train_gpu_hours": current["train_gpu_hours"],
        })
        last_epoch, last_tokens, last_nll = epoch, tokens, nll
    return rows


def load_lora_run(path, eval_dir, condition):
    ref_path = path / "l1_reference.json"
    shared = condition == "L1" and ref_path.is_file()
    if shared:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        path = Path(ref["checkpoint"])
    run = load_run(path, eval_dir, "I1" if shared else condition)
    digest = sha256_file(path / "adapter" / "adapter_model.safetensors")
    if run["train"]["adapter_sha256"] != digest:
        raise ValueError(f"{path}: adapter does not match training report")
    if shared and not digest == ref["adapter_sha256"] == I1_SHA256:
        raise ValueError(f"{path}: wrong shared I1 adapter")
    run["shared_i1"] = shared
    run["loss_curve"] = loss_curve(path, run["train"])
    return run


def check_formal(run, manifest, shots):
    train, evaluation = run["train"], run["eval"]
    expected_train = {
        **SFT_DEFAULTS,
        "model": MODEL_NAME, "revision": MODEL_REVISION,
        "split_version": manifest["split_version"],
        "train_sha256": manifest["train_sha256"],
        "train_prompt": "gsm8k-0shot",
        "examples_per_epoch": manifest["train_count"], "train_limit": None,
        "epochs": MATCHED_EPOCH, "planned_epochs": PLANNED_EPOCHS,
        "optimizer": "AdamW", "gradient_checkpointing": True,
    }
    expected_eval = {
        "dev_sha256": manifest["dev_sha256"], "num_examples": manifest["dev_count"],
        "prompt_version": PROMPT_VERSION if shots == 2 else "gsm8k-0shot-v1",
        "demo_ids": list(DEMO_IDS) if shots == 2 else [],
        "batch_size": 12, "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False, "num_beams": 1,
    }
    require_match(expected_train, train, tuple(
        expected_train), train["condition"])
    require_match(expected_eval, evaluation, tuple(
        expected_eval), train["condition"])
    budget = SimpleNamespace(epochs=PLANNED_EPOCHS, **SFT_DEFAULTS)
    check_epoch_exposure(train, manifest["train_count"], budget)
    if train["condition"] == "L5":
        from dora_norm import DORA_SETTINGS

        for record in (train, evaluation):
            require_match(DORA_SETTINGS, record, tuple(DORA_SETTINGS), "L5")
    if train["condition"] == "L4":
        if evaluation.get("base_precision") != "nf4":
            raise ValueError("L4 primary analysis requires NF4 evaluation")
        require_match(
            train, evaluation, ("base_precision",
                                "quantization_config", "base_dtype"), "L4"
        )


def compare_seed(runs, bootstrap_seed=42):
    if set(runs) != set(LORA_CONDITIONS):
        raise ValueError("A seed must contain all six conditions")
    baseline = runs["L1"]
    rows = {}
    for condition in LORA_CONDITIONS:
        run = runs[condition]
        train, evaluation = run["train"], run["eval"]
        require_match(baseline["train"], train, MATCH_TRAIN, condition)
        require_match(baseline["eval"], evaluation, EVAL_MATCH_KEYS, condition)
        paired = paired_accuracy(baseline["predictions"], run["predictions"])
        interval = paired_interval(
            paired, evaluation["num_examples"], BOOTSTRAP_REPEATS, bootstrap_seed
        )
        gpu_hours = train["train_gpu_hours"]
        shared = run["shared_i1"]
        rows[condition] = {
            "train": train, "eval": evaluation, **paired, "ci95_pp": list(interval),
            "shared_train_gpu_hours": gpu_hours if shared else 0.0,
            "new_train_gpu_hours": 0.0 if shared else gpu_hours,
            "loss_curve": run["loss_curve"],
        }
    return rows


def across_seeds(per_seed):
    if len(per_seed) < 2:
        return {}
    summary = {}
    for condition in LORA_CONDITIONS:
        accuracy = [100 * rows[condition]["eval"]["accuracy"]
                    for rows in per_seed.values()]
        delta = [rows[condition]["delta_pp"] for rows in per_seed.values()]
        summary[condition] = {
            "accuracy_mean_percent": mean(accuracy), "accuracy_sd_pp": stdev(accuracy),
            "delta_mean_pp": mean(delta), "delta_sd_pp": stdev(delta),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    for condition in LORA_CONDITIONS:
        parser.add_argument(f"--{condition.lower()}",
                            type=Path, nargs="+", required=True)
    parser.add_argument("--num-shots", type=int, choices=(0, 2), default=2)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(
        Path("splits/gsm8k-v1.json").read_text(encoding="utf-8"))
    eval_dir = "dev" if args.num_shots == 2 else "dev_0shot"
    by_seed = {}
    for condition in LORA_CONDITIONS:
        for path in getattr(args, condition.lower()):
            run = load_lora_run(path, eval_dir, condition)
            check_formal(run, manifest, args.num_shots)
            seed = run["train"]["seed"]
            runs = by_seed.setdefault(seed, {})
            if condition in runs:
                raise ValueError(f"Duplicate {condition} for seed {seed}")
            runs[condition] = run

    per_seed = {}
    anchor = None
    cross_seed_keys = tuple(key for key in MATCH_TRAIN if key != "seed")
    for seed, runs in sorted(by_seed.items()):
        rows = compare_seed(runs, bootstrap_seed=args.bootstrap_seed)
        baseline = runs["L1"]
        if anchor is not None:
            require_match(anchor["train"], baseline["train"],
                          cross_seed_keys, f"seed {seed}")
            require_match(anchor["eval"], baseline["eval"],
                          EVAL_MATCH_KEYS, f"seed {seed}")
            paired_accuracy(anchor["predictions"], baseline["predictions"])
        else:
            anchor = baseline
        per_seed[seed] = rows

    report = {
        "num_shots": args.num_shots, "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "bootstrap_seed": args.bootstrap_seed, "matched_epoch": MATCHED_EPOCH,
        "per_seed": per_seed, "across_seeds": across_seeds(per_seed),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(
        report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(per_seed)} paired seed(s) to {args.report}")


if __name__ == "__main__":
    main()
