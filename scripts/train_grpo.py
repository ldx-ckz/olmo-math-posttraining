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

from ppo_loop import train_ppo_windows
from ppo_value import build_value_head

from prepare_gsm8k import sha256_file

from run_cost import (
    add_cost_argument,
    wall_metrics,
)

from train_ift import (
    MODEL_REVISION,
    load_train_split,
)
from grpo import GSPO_LOW, GSPO_HIGH
from grpo_step import DAPO_HIGH


def timed_rollouts(groups, counts, device):
    while True:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        group = next(groups, None)
        if group is None:
            return
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        counts["rollout_seconds"] += time.perf_counter() - start
        yield group


def budgeted(groups, budget):
    total = 0
    for group in groups:
        total += group[2]["tokens"]
        yield group

        if total >= budget:
            return


def select_groups(groups, budget, dynamic, counts, log):
    for group in budgeted(groups, budget):
        info = group[2]
        keep = (
            not dynamic
            or info["kind"] == "mixed"
        )

        counts["questions"] += 1

        counts[info["kind"]] += 1

        counts["tokens"] += info["tokens"]

        counts["correct"] += sum(
            info["rewards"]
        )

        counts["truncated"] += info["truncated"]

        log.write(
            json.dumps(
                dict(info, kept=keep)
            ) + "\n"
        )

        if keep:
            yield group


def save_actor(model, path):
    model.save_pretrained(
        path,
        selected_adapters=["default"],
        save_embedding_layers=False,
    )

    return sha256_file(
        path / "adapter_model.safetensors"
    )


def save_checkpoint(model, head, path):
    digest = save_actor(model, path)
    if head is not None:
        torch.save(head.state_dict(), path.parent / "value_head.pt")
    return digest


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
        choices=("R1", "R2", "R3", "R4", "R5", "R6"),
        default="R2",
    )

    parser.add_argument("--ppo-epochs", type=int, default=None)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")

    add_cost_argument(parser)

    a = parser.parse_args()

    ppo = a.condition == "R1"
    if a.ppo_epochs is not None and (not ppo or a.ppo_epochs < 1):
        parser.error("--ppo-epochs requires R1 and a positive value")
    epochs = (a.ppo_epochs or 2) if ppo else 1

    dapo = a.condition == "R4"

    policy = {
        "R5": "gspo",
        "R6": "rloo",
    }.get(a.condition, "token")

    scale_std = None if ppo else a.condition not in ("R3", "R6")

    if (dapo or policy != "token") and a.beta not in (None, 0.0):
        parser.error(f"{a.condition} requires --beta 0")

    fixed_length = (MAX_NEW_TOKENS if a.condition == "R3" else None)

    if a.beta is None:
        a.beta = (0.04 if a.condition == "R2" else 0.0)

    if (
        a.g < (1 if ppo else 2)
        or min(a.micro, a.accum, a.budget) < 1
        or a.save_every < 0
    ):
        parser.error("Invalid batch, budget or save interval")

    if a.temperature <= 0 or a.beta < 0 or a.lr <= 0:
        parser.error("Invalid temperature, beta or learning rate")

    rows, manifest = load_train_split(None)

    random.Random(a.seed).shuffle(rows)

    model, tok, params = load_actor(
        a.ift_root, a.precision
    )

    stop = StopStringCriteria(
        tok,
        [STOP_STRING],
    )

    head = build_value_head(model) if ppo else None
    if head is not None:
        params = [*params, *head.parameters()]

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
            limit=MAX_NEW_TOKENS,
        )
        for row in rows
    )

    counts = Counter()

    step = 0
    used_tokens = 0
    used_questions = 0
    clip_hits = 0

    entropy_sum = 0.
    kl_sum = 0.
    value_clip_sum = 0.
    windows = 0
    optimized_tokens = 0

    device = model.device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()

    with (
        (a.out / "groups.jsonl").open(
            "w",
            encoding="utf-8",
        ) as group_log,

        (a.out / "steps.jsonl").open(
            "w",
            encoding="utf-8",
        ) as log,
    ):
        selected = select_groups(
            timed_rollouts(groups, counts, device),
            a.budget,
            dapo,
            counts,
            group_log,
        )

        if ppo:
            stream = train_ppo_windows(
                model, head, optimizer, selected, a.accum, a.temperature,
                epochs=epochs, beta=a.beta
            )
        else:
            stream = train_windows(
                model, optimizer, selected, a.accum, a.temperature, a.beta,
                scale_std=scale_std, fixed_length=fixed_length,
                dapo=dapo, policy=policy
            )

        for s in stream:
            previous_step = step
            step = s["step"]
            windows += 1
            n_tokens = s["tokens"]
            n_groups = len(s["groups"])
            used_tokens += n_tokens
            used_questions += n_groups
            update_tokens = n_tokens * (step - previous_step)
            optimized_tokens += update_tokens

            if ppo:
                updates = s["updates"]
                for name in ("loss", "entropy", "kl", "value_clip"):
                    s[name] = sum(u[name] for u in updates) / len(updates)
                s["ratio_error"] = max(u["ratio_error"] for u in updates)
                s["clip_hits"] = sum(
                    round(n_tokens * u["actor_clip"]) for u in updates
                )
                value_clip_sum += s["value_clip"] * update_tokens

            updates = s["updates"] if ppo else [s]
            counts["nonzero_grad_windows"] += any(u["grad_norm"] > 0 for u in updates)
            counts["zero_advantage_windows"] += s["zero_advantage"]
            counts["parameter_change_updates"] += sum(u["parameters_changed"] for u in updates)
            counts["max_ratio_error"] = max(counts["max_ratio_error"], s["ratio_error"])
            counts["max_initial_ratio_error"] = max(counts["max_initial_ratio_error"], updates[0]["ratio_error"])
            clip_hits += s["clip_hits"]
            entropy_sum += s["entropy"] * update_tokens
            kl_sum += s["kl"] * (update_tokens if ppo else n_groups)

            s["rollout_tokens"] = counts["tokens"]

            s["used_tokens"] = used_tokens

            if a.save_every and step // a.save_every > previous_step // a.save_every:
                path = a.out / f"step-{step}" / "adapter"
                s["adapter_sha256"] = save_checkpoint(model, head, path)

            log.write(
                json.dumps(
                    s,
                    allow_nan=False,
                ) + "\n"
            )

            log.flush()

            group_log.flush()

            print(
                step,
                counts["tokens"],
                used_tokens,
                s["loss"],
                flush=True,
            )

    if cuda:
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None
    digest = save_checkpoint(model, head, a.out / "adapter") if step else None

    n = counts["questions"]

    tokens = counts["tokens"]

    correct = counts["correct"]

    truncated = counts["truncated"]

    low, high = 0.2, DAPO_HIGH if dapo else 0.2
    clip_unit, clip_count = "token", optimized_tokens

    if policy == "gspo":
        low, high = GSPO_LOW, GSPO_HIGH
        clip_unit, clip_count = "response", used_questions*a.g

    if policy == "rloo":
        low = high = clip_unit = None
        clip_count = 0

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
        "base_load_dtype": "torch.bfloat16",
        "base_dtype": str(model.get_input_embeddings().weight.dtype),
        "adapter_dtype": str(params[0].dtype),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,

        "prompt_version": "gsm8k-0shot-v1",
        "max_new_tokens": MAX_NEW_TOKENS,
        "stop_string": STOP_STRING,
        "top_k": 0,
        "top_p": 1.0,

        "eps": low,
        "eps_high": high,
        "clip_unit": clip_unit,

        "dynamic_sampling": dapo,

        "loss_reduction": {
            "R1": "token",
            "R2": "response",
            "R3": "fixed",
            "R4": "token",
            "R5": "sequence",
            "R6": "sequence_sum"
        }[a.condition],

        "updates_per_rollout": epochs,
        "ppo": {
            "gamma": 1.0,
            "lam": 0.95,
            "value_eps": 0.2,
            "vf_coef": 0.5,
            "ent_coef": 0.0,
            "advantage_normalization": "window_token",
        } if ppo else None,
        "optimizer": "AdamW",
        "weight_decay": 0.,
        "max_grad_norm": 1.,

        "updates": step,
        "rollout_windows": windows,
        "nonzero_grad_windows": counts["nonzero_grad_windows"],
        "zero_advantage_windows": counts["zero_advantage_windows"],
        "parameter_change_updates": counts["parameter_change_updates"],
        "max_initial_ratio_error": counts["max_initial_ratio_error"] if windows else None,
        "max_ratio_error": counts["max_ratio_error"] if windows else None,
        "clip_hits": clip_hits if clip_count else None,
        "optimized_tokens": optimized_tokens,

        "questions": n,
        "used_questions": used_questions,

        "rollout_tokens": tokens,
        "used_tokens": used_tokens,
        "discarded_tokens": tokens - used_tokens,

        "budget_delta": tokens - a.budget,

        "stop_reason": (
            "budget"
            if tokens >= a.budget
            else "train_end"
        ),

        "reward": correct / (n * a.g),

        "truncation_rate": (
            truncated / (n * a.g)
        ),

        "all_correct_rate": (
            counts["all_correct"] / n
        ),

        "all_wrong_rate": (
            counts["all_wrong"] / n
        ),

        "mixed_rate": counts["mixed"] / n,

        "clip_fraction": (
            clip_hits / clip_count
            if clip_count
            else None
        ),

        "entropy": entropy_sum / optimized_tokens if optimized_tokens else None,
        "kl": (
            kl_sum / (optimized_tokens if ppo else used_questions)
            if used_questions else None
        ),
        "kl_reduction": "update_token" if ppo else "response",
        "value_clip_fraction": (
            value_clip_sum / optimized_tokens if ppo and optimized_tokens else None
        ),
        "gpu": torch.cuda.get_device_name(device) if cuda else None,

        "peak_allocated_gib": peak,

        "train_seconds": seconds,
        "rollout_seconds": counts["rollout_seconds"],
        "sampling_tokens_per_second": tokens / counts["rollout_seconds"],
        "train_gpu_hours": seconds / 3600 if cuda else None,

        "rollout_tokens_per_second": (
            tokens / seconds
        ),

        "torch_version": torch.__version__,

        "transformers_version": transformers.__version__,

        "peft_version": peft.__version__,

        **wall_metrics(
            wall,
            a.hourly_rate,
        ),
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
