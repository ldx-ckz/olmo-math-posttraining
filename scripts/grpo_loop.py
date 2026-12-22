import json

from itertools import batched
from pathlib import Path

import torch

from eval_base import (
    MAX_NEW_TOKENS,
    build_prompt,
    describe_generation,
)

from grpo import group_advantages
from grpo_reference import freeze_reference
from grpo_rollout import sample_group
from grpo_step import group_objective

from prepare_gsm8k import sha256_file
from rl_metrics import measured_step

from rollout_rft import (
    classify_group,
    compute_reward,
)

from train_ift import EXPECTED_TRAINABLE_PARAMS, build_lora_model


I1_SHA = (
    "c727ea9d5a44e39d6e99c4205afc4b6f"
    "a7b90b67080ab1e439d660ca4cf386b6"
)


def load_actor(root, precision="fp32"):
    if precision not in ("fp32", "bf16"):
        raise ValueError("Expected fp32 or bf16")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    selection = Path(root) / "outputs/i1-selection.json"

    selected = json.loads(
        selection.read_text(encoding="utf-8")
    )["selected"]

    if selected["epoch"] != 2:
        raise ValueError("Expected I1 epoch 2")
    adapter = Path(root) / selected["adapter"]

    digest = sha256_file(
        adapter / "adapter_model.safetensors"
    )

    if digest != I1_SHA or digest != selected["adapter_sha256"]:
        raise ValueError("I1 SHA-256 mismatch")

    model, tok, _ = build_lora_model(
        init_adapter=adapter,
    )

    freeze_reference(model)
    if model.get_input_embeddings().weight.dtype != torch.bfloat16:
        raise ValueError("Expected a BF16 base before RL precision conversion")
    if precision == "fp32":
        model.float()
        if any(p.dtype != torch.float32 for p in model.parameters() if p.is_floating_point()):
            raise ValueError("Incomplete FP32 conversion")
    params = [p for p in model.parameters() if p.requires_grad]
    if (sum(p.numel() for p in params) != EXPECTED_TRAINABLE_PARAMS
            or any(p.dtype != torch.float32 for p in params)):
        raise ValueError("Unexpected I1 actor parameters")

    return model, tok, params


def rollout(
    model,
    tok,
    stop,
    row,
    g,
    micro,
    temperature,
    limit=MAX_NEW_TOKENS,
):
    text = build_prompt(
        row["question"],
        [],
    )

    prompt = tok(
        text,
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids.to(model.device)

    p = prompt.size(1)

    if p + limit > model.config.max_position_embeddings:
        raise ValueError("Context limit exceeded")

    chunks = []
    rewards = []
    truncated = 0

    for start in range(0, g, micro):
        size = min(micro, g - start)

        ids, lengths, old = sample_group(
            model,
            prompt,
            stop,
            temperature,
            limit,
            size,
        )

        chunks.append(
            (ids, lengths, old)
        )

        for tokens, n in zip(
            ids[:, p:].tolist(),
            lengths.tolist(),
            strict=True,
        ):
            gen = describe_generation(
                tok,
                tokens[:n],
                p,
                model.config.eos_token_id,
                limit,
            )

            reward = compute_reward(
                gen["response"],
                row["answer"],
            )["reward"]

            rewards.append(reward)

            truncated += int(
                gen["finish_reason"] == "length"
            )

    info = {
        "id": row["id"],
        "kind": classify_group(rewards),
        "rewards": rewards,
        "tokens": sum(
            int(chunk[1].sum())
            for chunk in chunks
        ),
        "truncated": truncated,
    }

    return (
        chunks,
        torch.tensor(rewards, device=model.device),
        info,
    )


def update_window(model, optimizer, window, temperature, beta,
                  *, scale_std=True, fixed_length=None, dapo=False, policy="token"):
    if policy not in ("token", "gspo", "rloo"):
        raise ValueError("Unknown policy")
    if policy != "token" and (
       dapo or beta != 0 or fixed_length is not None):
        raise ValueError("Invalid sequence policy configuration")

    if policy == "gspo" and not scale_std:
        raise ValueError("GSPO requires standardized rewards")

    if dapo and (beta != 0 or not scale_std or fixed_length is not None):
        raise ValueError(
            "R4 requires beta=0, standardized rewards and token mean"
        )
    model.train()

    optimizer.zero_grad(set_to_none=True)

    samples = sum(len(rewards) for _, rewards, _ in window)
    tokens = sum(info["tokens"] for _, _, info in window)

    metrics = {
        "loss": 0.,
        "kl": 0.,
        "entropy": 0.,
        "clip_hits": 0,
        "ratio_error": 0.
    }
    active_groups = []
    for chunks, rewards, _ in window:
        advantages = group_advantages(
            rewards[None, :], scale_std=scale_std, leave_one_out=policy == "rloo")[0]
        active_groups.append(advantages.any())
        start = 0
        for ids, lengths, old in chunks:
            n = ids.size(0)
            part = slice(start, start+n)
            loss, stats = group_objective(
                model,
                ids,
                lengths,
                old,
                rewards[part],
                temperature,
                beta,
                advantages=advantages[part],
                fixed_length=fixed_length,
                dapo=dapo,
                policy=policy
            )
            weight = stats["tokens"]/tokens if dapo else n/samples
            (loss*weight).backward()
            metrics["loss"] += stats["loss"]*weight
            metrics["kl"] += stats["kl"]*n/samples
            metrics["entropy"] += (stats["entropy"]*stats["tokens"]/tokens)
            metrics["clip_hits"] += stats["clip_hits"]
            metrics["ratio_error"] = max(
                metrics["ratio_error"], stats["ratio_error"])
            start += n

    params = [p for p in model.parameters()
              if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(
        params, 1.0, error_if_nonfinite=True
    )
    changed = measured_step(optimizer)

    return {
        **metrics,
        "parameters_changed": changed,
        "zero_advantage": not torch.stack(active_groups).any().item(),
        "grad_norm": norm.item(),
        "tokens": tokens,
        "groups": [info for _, _, info in window]
    }


def train_windows(
    model,
    optimizer,
    groups,
    accum,
    temperature,
    beta,
    *,
    scale_std=True,
    fixed_length=None,
    dapo=False,
    policy="token"
):
    for step, window in enumerate(
        batched(groups, accum),
        1,
    ):
        stats = update_window(
            model,
            optimizer,
            window,
            temperature,
            beta,
            scale_std=scale_std,
            fixed_length=fixed_length,
            dapo=dapo,
            policy=policy
        )

        yield {
            "step": step,
            **stats,
        }
