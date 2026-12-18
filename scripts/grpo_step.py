import torch

from grpo import (
    group_advantages,
    grpo_loss,
    policy_entropy,
    response_mask,
    token_logps,
)

from grpo_reference import reference_logps

DAPO_HIGH = 0.28


def group_objective(model, ids, lengths, old, rewards, temperature, beta, eps=0.2,
                    *, advantages=None, fixed_length=None, scale_std=True, dapo=False):
    g, width = ids.shape
    p = width-old.size(1)

    if rewards.shape != (g,) or old.size(0) != g:
        raise ValueError("Expected one complete question group")

    pos = torch.arange(width, device=ids.device)
    attention = (pos < p+lengths[:, None]).long()
    full_mask = response_mask(ids, torch.full_like(lengths, p), lengths)
    mask = full_mask[:, p-1:]

    if advantages is None:
        advantages = group_advantages(
            rewards[None, :], scale_std=scale_std
        )[0]

    ref = reference_logps(model, ids, attention, temperature)[:, p-1:]
    logits = model(input_ids=ids, attention_mask=attention,
                   use_cache=False).logits
    current = token_logps(logits, ids, temperature)[:, p-1:]
    high = DAPO_HIGH if dapo else eps
    loss, kl, ratio = grpo_loss(current, old, ref, advantages, mask,
                                beta, eps, fixed_length=fixed_length,
                                eps_high=high, token_mean=dapo)

    a = advantages[:, None]
    hits = (
        ((a > 0) & (ratio > 1+high))
        | ((a < 0) & (ratio < 1-eps))
    )

    stats = {
        "clip_hits": (hits & mask).sum().item(),
        "tokens": lengths.sum().item(),
        "reward": rewards.float().mean().item(),
        "entropy": policy_entropy(
            logits,
            full_mask,
            temperature,
        ).item(),
        "kl": kl.item(),
        "ratio_error": (
            ratio[mask] - 1
        ).abs().max().item(),
        "loss": loss.item(),
    }
    return loss, stats


def grpo_step(model, optimizer, ids, lengths, old, rewards, temperature, beta):
    model.train()

    optimizer.zero_grad(set_to_none=True)

    loss, stats = group_objective(
        model, ids, lengths, old, rewards, temperature, beta)
    loss.backward()

    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    norm = torch.nn.utils.clip_grad_norm_(
        params, 1.0, error_if_nonfinite=True
    )

    optimizer.step()

    stats["grad_norm"] = norm.item()
    return stats
