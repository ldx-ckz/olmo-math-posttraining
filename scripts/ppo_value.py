import torch

from torch import nn

from grpo import (
    response_mask,
    token_logps,
)


def build_value_head(model):
    head = nn.Linear(
        model.config.hidden_size,
        1,
        device=model.device,
        dtype=torch.float32,
    )

    nn.init.zeros_(head.weight)

    nn.init.zeros_(head.bias)

    return head


def state_values(head, hidden, p, mask):
    states = hidden[:, p-1:-1].float()
    values = head(states).squeeze(-1)
    return values.masked_fill(~mask, 0)


def actor_critic(model, head, ids, lengths, p, temperature, *, return_logits=False):
    prompts = torch.full_like(lengths, p)
    mask = response_mask(ids, prompts, lengths)[:, p-1:]
    pos = torch.arange(ids.size(1), device=ids.device)
    attention = (pos < p+lengths[:, None]).long()
    out = model(input_ids=ids, attention_mask=attention,
                use_cache=False, output_hidden_states=True,
                return_dict=True)
    logps = token_logps(out.logits, ids, temperature)[:, p-1:]
    values = state_values(head, out.hidden_states[-1], p, mask)
    result = logps.masked_fill(~mask, 0.0), values, mask

    if return_logits:
        return (*result, out.logits[:, p-1:-1])
    return result
