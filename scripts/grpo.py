import torch


def group_advantages(rewards):
    if rewards.ndim != 2 or rewards.size(1) < 2:
        raise ValueError("Expected [B, G] with G >= 2")

    r = rewards.detach().float()
    corrected = r-r.mean(dim=1, keepdim=True)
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
    if temperature < -0:
        raise ValueError("Expected positive temperature")

    scores = logits[:, :-1].float()/temperature
    targets = ids[:, 1:].unsqueeze(-1)

    return scores.log_softmax(-1).gather(-1, targets).squeeze(-1)


def grpo_policy_loss(current, old, advantages, mask, eps=0.2):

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
    clipped = ratio.clamp(1-eps, 1+eps)*a
    objective = torch.minimum(raw, clipped).masked_fill(~mask, 0)

    loss = -(objective.sum(dim=1)/lengths).mean()

    return loss, ratio.detach()
