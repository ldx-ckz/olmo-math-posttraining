import torch


@torch.no_grad()
def normalize_advantages(chunks):
    chunks = list(chunks)
    x = torch.cat([a[m].float() for a, m in chunks])
    var, mean = torch.var_mean(x, correction=0)
    scale = torch.rsqrt(var+1e-8)

    return [
        ((a.float()-mean)*scale).masked_fill(~m, 0)
        for a, m in chunks]


def ppo_loss(current, old, reference, values, old_values, advantages, returns, mask, logits,
             temperature, *, eps=0.2, value_eps=0.2, vf_coef=0.5, beta=0.0, ent_coef=0.0):
    tensors = (current, old, reference, values,
               old_values, advantages, returns)

    if mask.ndim != 2 or mask.dtype != torch.bool or not mask.any():
        raise ValueError("Expected a nonempty boolean mask")

    if any(x.shape != mask.shape for x in tensors):
        raise ValueError("Expected token tensors of shape [N, T]")

    if (
        logits.ndim != 3
        or logits.shape[:2] != mask.shape
        or temperature <= 0
    ):
        raise ValueError("Invalid response logits or temperature")

    logp = current[mask].float()
    ratio = (logp-old.detach()[mask].float()).exp()

    a = advantages.detach()[mask].float()
    raw = ratio*a
    clipped = ratio.clamp(1-eps, 1+eps)*a
    actor = -torch.minimum(raw, clipped).mean()

    v = values[mask].float()
    v0 = old_values.detach()[mask].float()
    target = returns.detach()[mask].float()
    vc = v0+(v-v0).clamp(-value_eps, value_eps)
    err = (v-target).square()
    err_c = (vc-target).square()
    critic = 0.5*torch.maximum(err, err_c).mean()

    d = reference.detach()[mask].float()-logp
    kl = (torch.expm1(d)-d).mean()

    with torch.set_grad_enabled(torch.is_grad_enabled() and ent_coef != 0):
        rows, cols = mask.nonzero(as_tuple=True)
        h = logp.new_zeros(())

        for i in range(0, rows.numel(), 64):
            z = logits[
                rows[i:i+64],
                cols[i:i+64]
            ].float()/temperature
            lp = z.log_softmax(-1)
            h = h-(lp.exp()*lp).sum()
        entropy = h/rows.numel()

    loss = actor+vf_coef*critic

    if beta:
        loss = loss+beta*kl

    if ent_coef:
        loss = loss-ent_coef*entropy

    return loss, {
        "actor": actor.detach(),
        "critic": critic.detach(),
        "kl": kl.detach(),
        "entropy": entropy.detach(),
        "actor_clip": (raw > clipped).float().mean(),
        "value_clip": (err_c > err).float().mean(),
    }
