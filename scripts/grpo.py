import torch


def group_advantages(rewards, *, scale_std=True, leave_one_out=False):
    if rewards.ndim != 2 or rewards.size(1) < 2:
        raise ValueError("Expected [B, G] with G >= 2")

    r = rewards.detach().float()
    if leave_one_out:
        baseline = (r.sum(1, keepdim=True)-r)/(r.size(1)-1)
        return r-baseline
    corrected = r-r.mean(dim=1, keepdim=True)
    if not scale_std:
        return corrected
    std = r.std(dim=1, correction=0, keepdim=True)
    return corrected/std.clamp_min(1e-8)


def response_mask(ids, prompt_len, response_len):
    n, length = ids.shape

    if prompt_len.shape != (n,) or response_len.shape != (n,):
        raise ValueError("Expected lengths of shape [N]")

    end = prompt_len + response_len

    if ((prompt_len < 1) | (response_len < 1) | (end > length)).any():
        raise ValueError("Invalid lengths")

    pos = torch.arange(1, length, device=ids.device)
    return (pos >= prompt_len[:, None]) & (pos < end[:, None])


def token_logps(logits, ids, temperature=1.0):
    if temperature <= 0:
        raise ValueError("Expected positive temperature")

    scores = logits[:, :-1].float()/temperature
    targets = ids[:, 1:].unsqueeze(-1)

    return scores.log_softmax(-1).gather(-1, targets).squeeze(-1)


def grpo_policy_loss(current, old, advantages, mask, eps=0.2,
                     *, fixed_length=None, eps_high=None, token_mean=False):

    if current.shape != old.shape or current.shape != mask.shape:
        raise ValueError("Inconsistent token shapes")

    if advantages.shape != (current.size(0),):
        raise ValueError("Expected one advantage per response")

    lengths = mask.sum(dim=1)

    if (lengths == 0).any():
        raise ValueError("Empty response")

    log_ratio = (current.float()-old.detach().float()).masked_fill(~mask, 0)

    ratio = log_ratio.exp()

    a = advantages.detach()[:, None]
    raw = ratio*a
    high = eps if eps_high is None else eps_high
    clipped = ratio.clamp(1-eps, 1+high)*a
    objective = torch.minimum(raw, clipped).masked_fill(~mask, 0)

    if token_mean and fixed_length is not None:
        raise ValueError("Conflicting loss denominators")

    if token_mean:
        loss = -objective.sum()/lengths.sum()

    elif fixed_length is not None:
        if fixed_length < 1 or (lengths > fixed_length).any():
            raise ValueError("Invalid fixed response length")
        loss = -objective.sum()/(current.size(0)*fixed_length)
    else:
        loss = -(objective.sum(dim=1)/lengths).mean()

    return loss, ratio.detach()


def grpo_loss(current, old, reference, advantages, mask, beta, eps=0.2,
              *, fixed_length=None, eps_high=None, token_mean=False):
    if reference.shape != current.shape or beta < 0:
        raise ValueError("Invalid reference shape or beta")

    policy, ratio = grpo_policy_loss(
        current, old, advantages, mask, eps, fixed_length=fixed_length,
        eps_high=eps_high, token_mean=token_mean)

    kl = reference_kl(current, reference, mask)
    loss = policy+beta*kl if beta else policy

    return loss, kl.detach(), ratio


@torch.no_grad()
def policy_entropy(logits, mask, temperature=1.0):
    if temperature <= 0 or logits[:, :-1].shape[:2] != mask.shape:
        raise ValueError("Invalid temperature or mask shape")
    rows, cols = mask.nonzero(as_tuple=True)
    if rows.numel() == 0:
        raise ValueError("Empty response mask")

    total = logits.new_zeros(
        (), dtype=torch.float32
    )
    for i in range(0, rows.numel(), 64):
        scores = logits[
            rows[i:i+64],
            cols[i:i+64]
        ].float()/temperature
        logp = scores.log_softmax(-1)
        total -= (logp.exp()*logp).sum()

    return total/rows.numel()


GSPO_LOW = 3e-4
GSPO_HIGH = 4e-4


def gspo_loss(current, old, advantages, mask):
    lengths = mask.sum(1)
    if (lengths == 0).any():
        raise ValueError("Empty response")
    delta = (current.float()-old.detach().float()).masked_fill(~mask, 0)
    ratio = (delta.sum(1)/lengths).exp()

    a = advantages.detach()
    clipped = ratio.clamp(1-GSPO_LOW, 1+GSPO_HIGH)

    loss = -torch.minimum(ratio*a, clipped*a).mean()

    hits = (
        ((a > 0) & (ratio > 1+GSPO_HIGH))
        | ((a < 0) & (ratio < 1-GSPO_LOW))
    )
    return loss, ratio.detach(), hits.sum().item()


def reference_kl(current, reference, mask):
    d = (reference.detach().float()-current.float()).masked_fill(~mask, 0)
    return ((torch.expm1(d)-d).sum(1)/mask.sum(1)).mean()


def rloo_loss(current, advantages, mask):
    logp = current.float().masked_fill(~mask, 0).sum(1)

    return -(advantages.detach()*logp).mean()
