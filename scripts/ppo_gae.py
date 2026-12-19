import torch

from torch.nn import functional as F


@torch.no_grad()
def compute_gae(scores, old_values, mask, *, gamma=1.0, lam=0.95):
    if old_values.ndim != 2 or mask.shape != old_values.shape:
        raise ValueError(
            "Expected values and mask with shape [N, T]"
        )

    if mask.dtype != torch.bool or scores.shape != (mask.size(0),):
        raise ValueError(
            "Expected a boolean mask and scores of shape [N]"
        )
    if not (0 <= gamma <= 1 and 0 <= lam <= 1):
        raise ValueError("Invalid gamma or lambda")

    lengths = mask.sum(1)

    pos = torch.arange(mask.size(1), device=mask.device)

    if (lengths == 0).any() or not torch.equal(mask, pos < lengths[:, None]):
        raise ValueError(
            "Expected nonempty right-padded responses"
        )

    values = old_values.float().masked_fill(~mask, 0.0)
    rewards = torch.zeros_like(values)
    rewards.scatter_(1, (lengths-1)[:, None], scores.float()[:, None])

    next_values = F.pad(values[:, 1:], (0, 1))

    deltas = rewards+gamma*next_values-values
    advantages = torch.zeros_like(values)
    carry = values.new_zeros(values.size(0))

    for t in reversed(range(values.size(1))):
        carry = (deltas[:, t]+gamma*lam*carry)
        carry = carry.masked_fill(~mask[:, t], 0.0)
        advantages[:, t] = carry

    returns = advantages+values
    return advantages, returns
