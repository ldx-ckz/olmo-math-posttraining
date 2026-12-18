import argparse
import json
import random
import time

from collections import Counter
from pathlib import Path

import peft
import torch
import transformers

from transformers import StopStringCriteria

from eval_base import (
    MAX_NEW_TOKENS,
    MODEL_NAME,
    STOP_STRING,
)

from grpo_loop import (
    I1_SHA,
    load_actor,
    rollout,
    train_windows,
)

from prepare_gsm8k import sha256_file

from run_cost import (
    add_cost_argument,
    wall_metrics,
)

from train_ift import (
    MODEL_REVISION,
    load_train_split,
)


def budgeted(groups, budget):
    total = 0
    for group in groups:
        total += group[2]["tokens"]
        yield group

        if total >= budget:
            return


def save_actor(model, path):
    model.save_pretrained(
        path,
        selected_adapters=["default"],
        save_embedding_layers=False,
    )

    return sha256_file(
        path / "adapter_model.safetensors"
    )


def main():
    wall = time.perf_counter()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ift-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--out",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--budget",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--g",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--micro",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--accum",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-6,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--condition",
        choices=("R2", "R3"),
        default="R2",
    )

    add_cost_argument(parser)

    a = parser.parse_args()

    scale_std = a.condition == "R2"

    fixed_length = (
        MAX_NEW_TOKENS
        if a.condition == "R3"
        else None
    )

    if a.beta is None:
        a.beta = (
            0.04
            if a.condition == "R2"
            else 0.0
        )

    if (
        a.g < 2
        or min(a.micro, a.accum, a.budget) < 1
        or a.save_every < 0
    ):
        parser.error("Invalid batch, budget or save interval")

    if a.temperature <= 0 or a.beta < 0 or a.lr <= 0:
        parser.error("Invalid temperature, beta or learning rate")

    rows, manifest = load_train_split(None)

    random.Random(a.seed).shuffle(rows)

    model, tok, params = load_actor(
        a.ift_root
    )

    stop = StopStringCriteria(
        tok,
        [STOP_STRING],
    )

    optimizer = torch.optim.AdamW(
        params,
        lr=a.lr,
        weight_decay=0.,
    )

    torch.manual_seed(a.seed)

    a.out.mkdir(
        parents=True,
        exist_ok=False,
    )

    groups = (
        rollout(
            model,
            tok,
            stop,
            row,
            a.g,
            a.micro,
            a.temperature,
        )
        for row in rows
    )

    stream = train_windows(
        model,
        optimizer,
        budgeted(groups, a.budget),
        a.accum,
        a.temperature,
        a.beta,
        scale_std=scale_std,
        fixed_length=fixed_length,
    )

    counts = Counter()

    tokens = 0
    correct = 0
    truncated = 0

    entropy_sum = 0.
    kl_sum = 0.

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    with (a.out / "steps.jsonl").open(
        "w",
        encoding="utf-8",
    ) as log:

        for s in stream:
            step = s["step"]

            tokens += s["tokens"]

            entropy_sum += (
                s["entropy"] * s["tokens"]
            )

            kl_sum += (
                s["kl"] * len(s["groups"])
            )

            for group in s["groups"]:
                counts[group["kind"]] += 1

                correct += sum(
                    group["rewards"]
                )

                truncated += group["truncated"]

            if a.save_every and step % a.save_every == 0:
                path = (
                    a.out
                    / f"step-{step}"
                    / "adapter"
                )

                s["adapter_sha256"] = save_actor(
                    model,
                    path,
                )

            log.write(
                json.dumps(
                    dict(s, rollout_tokens=tokens),
                    allow_nan=False,
                ) + "\n"
            )

            log.flush()

            print(
                step,
                tokens,
                s["loss"],
                s["grad_norm"],
                flush=True,
            )

    torch.cuda.synchronize()

    seconds = time.perf_counter() - start

    peak = (
        torch.cuda.max_memory_allocated()
        / 2**30
    )

    digest = save_actor(
        model,
        a.out / "adapter",
    )

    n = counts.total()

    report = {
        "condition": a.condition,
        "scale_std": scale_std,
        "fixed_length": fixed_length,
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "split_version": manifest["split_version"],
        "train_sha256": manifest["train_sha256"],
        "init_adapter_sha256": I1_SHA,
        "adapter_sha256": digest,
        "config": vars(a),

        "prompt_version": "gsm8k-0shot-v1",
        "max_new_tokens": MAX_NEW_TOKENS,
        "stop_string": STOP_STRING,
        "top_k": 0,
        "top_p": 1.0,

        "eps": 0.2,
        "updates_per_rollout": 1,
        "optimizer": "AdamW",
        "weight_decay": 0.,
        "max_grad_norm": 1.,

        "updates": step,
        "questions": n,
        "rollout_tokens": tokens,
        "budget_delta": tokens - a.budget,

        "stop_reason": (
            "budget"
            if tokens >= a.budget
            else "train_end"
        ),

        "reward": correct / (n * a.g),
        "truncation_rate": truncated / (n * a.g),

        "all_correct_rate": counts["all_correct"] / n,
        "all_wrong_rate": counts["all_wrong"] / n,
        "mixed_rate": counts["mixed"] / n,

        "entropy": entropy_sum / tokens,
        "kl": kl_sum / n,

        "gpu": torch.cuda.get_device_name(),
        "peak_allocated_gib": peak,
        "train_seconds": seconds,
        "train_gpu_hours": seconds / 3600,
        "rollout_tokens_per_second": tokens / seconds,

        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,

        **wall_metrics(wall, a.hourly_rate),
    }

    text = json.dumps(
        report,
        indent=2,
        default=str,
        allow_nan=False,
    )

    (a.out / "train_metrics.json").write_text(
        text + "\n",
        encoding="utf-8",
    )

    print(text)


if __name__ == "__main__":
    main()
