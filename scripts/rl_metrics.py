import torch


@torch.no_grad()
def measured_step(optimizer):
    params = [p for group in optimizer.param_groups for p in group["params"]
              if p.grad is not None]
    before = [p.clone() for p in params]
    optimizer.step()
    return bool(params) and torch.stack([
        (p != old).any() for p, old in zip(params, before, strict=True)
    ]).any().item()
