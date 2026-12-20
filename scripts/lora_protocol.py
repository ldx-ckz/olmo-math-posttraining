import json
from math import ceil

from compare_ift import load_run
from eval_base import DEMO_IDS, MAX_NEW_TOKENS, MODEL_NAME, PROMPT_VERSION
from prepare_gsm8k import sha256_file
from train_ift import LEARNING_RATE, MODEL_REVISION

LORA_CONDITIONS = ("L1", "L2", "L3", "L4", "L5", "L6")
SHARED_I1_SEED = 42
PLANNED_EPOCHS = 3
MATCHED_EPOCH = 2
I1_SHA256 = "c727ea9d5a44e39d6e99c4205afc4b6fa7b90b67080ab1e439d660ca4cf386b6"

SFT_DEFAULTS = {
    "micro_batch_size": 4,
    "grad_accum": 4,
    "learning_rate": LEARNING_RATE,
    "scheduler": "constant",
    "warmup_ratio": 0.0,
}


def check_epoch_exposure(metrics, examples, args):
    batches = ceil(examples/args.micro_batch_size)
    updates_per_epoch = ceil(batches/args.grad_accum)
    epoch = metrics["epochs"]
    expected = {
        "example_exposures": examples*epoch,
        "updates": updates_per_epoch*epoch,
        "planned_updates": updates_per_epoch * args.epochs,
    }
    for key, value in expected.items():
        if metrics[key] != value:
            raise ValueError(
                f"Epoch {epoch}: expected {key}={value}, got {metrics[key]}")


def load_shared_l1(root, manifest, args):
    root = root.resolve()
    selected = json.loads(
        (root / "outputs" / "i1-selection.json").read_text(encoding="utf-8")
    )["selected"]
    adapter = root / selected["adapter"]
    digest = sha256_file(adapter / "adapter_model.safetensors")
    if not digest == selected["adapter_sha256"] == I1_SHA256:
        raise ValueError("Unexpected shared I1 adapter hash")
    if selected["epoch"] != MATCHED_EPOCH:
        raise ValueError("Expected the selected I1 epoch-2 checkpoint")
    checkpoint = adapter.parent
    primary = load_run(checkpoint, "dev", "I1")
    zero_shot = load_run(checkpoint, "dev_0shot", "I1")
    training = primary["train"]
    expected = {
        **SFT_DEFAULTS,
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "seed": SHARED_I1_SEED,
        "epochs": MATCHED_EPOCH,
        "planned_epochs": PLANNED_EPOCHS,
        "train_limit": None,
        "examples_per_epoch": manifest["train_count"],
        "train_sha256": manifest["train_sha256"],
        "gradient_checkpointing": True,
        "optimizer": "AdamW",
        "adapter_sha256": digest,
    }
    for key, value in expected.items():
        if training[key] != value:
            raise ValueError(f"Shared I1 training report differs in {key}")
    check_epoch_exposure(training, manifest["train_count"], args)

    for run, prompt, demos in (
        (primary, PROMPT_VERSION, list(DEMO_IDS)),
        (zero_shot, "gsm8k-0shot-v1", []),
    ):
        evaluation = run["eval"]
        if (
            evaluation["dev_sha256"] != manifest["dev_sha256"]
            or evaluation["num_examples"] != manifest["dev_count"]
            or evaluation["prompt_version"] != prompt
            or evaluation["demo_ids"] != demos
            or evaluation["batch_size"] != 12
            or evaluation["max_new_tokens"] != MAX_NEW_TOKENS
            or evaluation["do_sample"]
            or evaluation["num_beams"] != 1
        ):
            raise ValueError(f"Shared I1 evaluation differs from {prompt}")

    return {
        "condition": "L1",
        "source_condition": "I1",
        "seed": SHARED_I1_SEED,
        "epoch": MATCHED_EPOCH,
        "checkpoint": str(checkpoint),
        "adapter_sha256": digest,
        "eval_dirs": {"2shot": "dev", "0shot": "dev_0shot"},
        "shared_train_gpu_hours": training["train_gpu_hours"],
    }
