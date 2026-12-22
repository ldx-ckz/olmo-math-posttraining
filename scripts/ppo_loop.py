from dataclasses import dataclass
from itertools import batched

import torch

from grpo_reference import reference_logps
from ppo_gae import compute_gae

from ppo_loss import (
    normalize_advantages,
    ppo_loss,
)

from ppo_value import actor_critic
from rl_metrics import measured_step


@dataclass
class PPOBatch:
    ids: torch.Tensor
    lengths: torch.Tensor
    p: int
    old: torch.Tensor
    reference: torch.Tensor
    old_values: torch.Tensor
    mask: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    tokens: int


@torch.no_grad()
def prepare_window(model, head, window, temperature, gamma, lam):
    model.eval()

    batches = []

    for chunks, rewards, _ in window:
        sizes = [
            ids.size(0) for ids, _, _ in chunks
        ]
        for chunk, scores in zip(chunks, rewards.split(sizes), strict=True):
            ids, lengths, old = chunk
            p = ids.size(1)-old.size(1)
            pos = torch.arange(ids.size(1), device=ids.device)
            attention = (pos < p+lengths[:, None]).long()

            ref = reference_logps(model, ids, attention, temperature)[:, p-1:]

            _, v0, mask = actor_critic(
                model, head, ids, lengths, p, temperature)

            adv, returns = compute_gae(scores, v0, mask, gamma=gamma, lam=lam)

            batches.append(
                PPOBatch(ids, lengths, p, old.detach(), ref, v0, mask,
                         adv, returns, int(lengths.sum()))
            )

    normalized = normalize_advantages((b.advantages, b.mask) for b in batches)
    for b, a in zip(batches, normalized, strict=True):
        b.advantages = a

    return batches


def update_epoch(model, head, optimizer, batches, temperature, **loss_options):
    model.train()

    optimizer.zero_grad(set_to_none=True)
    total = sum(b.tokens for b in batches)
    metrics = {}
    ratio_error = 0.

    for b in batches:
        current, values, mask, logits = actor_critic(model, head, b.ids, b.lengths,
                                                     b.p, temperature, return_logits=True)
        loss, stats = ppo_loss(current, b.old, b.reference, values, b.old_values,
                               b.advantages, b.returns, mask, logits, temperature,
                               **loss_options)

        weight = b.tokens/total
        (loss*weight).backward()

        delta = current.detach()[mask].float()-b.old[mask].float()
        ratio_error = max(ratio_error, delta.expm1().abs().max().item())

        stats["loss"] = loss.detach()
        for name, value in stats.items():
            metrics[name] = (
                metrics.get(name, 0.0) + value*weight
            )
        del logits, current, values, loss

    params = [p for group in optimizer.param_groups
              for p in group["params"]]

    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)

    changed = measured_step(optimizer)

    return {
        **{
            k: v.item() for k, v in metrics.items()
        },
        "parameters_changed": changed,
        "grad_norm": norm.item(),
        "ratio_error": ratio_error
    }


def train_ppo_windows(model, head, optimizer, groups, accum, temperature, *,
                      epochs=2, gamma=1., lam=.95, **loss_options):
    if epochs < 1 or accum < 1:
        raise ValueError(
            "Expected positive epochs and accum"
        )

    step = 0

    for index, window in enumerate(batched(groups, accum), 1):
        batches = prepare_window(model, head, window, temperature, gamma, lam)
        tokens = sum(b.tokens for b in batches)
        if tokens != sum(
            info["tokens"]
            for _, _, info in window
        ):
            raise ValueError(
                "Rollout token count mismatch"
            )
        updates = []

        for epoch in range(1, epochs+1):
            stats = update_epoch(model, head, optimizer, batches,
                                 temperature, **loss_options)
            step += 1
            updates.append({
                "step": step,
                "epoch": epoch,
                **stats
            })

        yield {
            "window": index,
            "step": step,
            "tokens": tokens,
            "zero_advantage": not torch.stack([
                b.advantages[b.mask].any() for b in batches
            ]).any().item(),
            "groups": [
                info for _, _, info in window
            ],
            "updates": updates,
        }
