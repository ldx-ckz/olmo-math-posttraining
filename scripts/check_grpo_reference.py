import math

import torch
from peft import LoraConfig, get_peft_model
from torch.testing import assert_close
from transformers import Olmo2Config, Olmo2ForCausalLM

from grpo import (
    grpo_loss,
    policy_entropy,
    token_logps,
)

from grpo_reference import (
    freeze_reference,
    reference_logps,
)


def main():
    mask = torch.tensor([
        [True, False],
        [True, True],
    ])

    current = torch.full(
        (2, 2), 0.25
    ).log().requires_grad_()

    old = current.detach().clone()

    ref = torch.tensor([
        [0.5, 0.25],
        [0.25, 0.25],
    ]).log()

    ref[0, 1] = 1000.

    ref.requires_grad_()

    adv = torch.zeros(2)

    loss, kl, ratio = grpo_loss(
        current,
        old,
        ref,
        adv,
        mask,
        beta=0.2,
    )

    assert_close(
        kl,
        torch.tensor((1 - math.log(2)) / 2),
    )

    assert_close(loss, 0.2 * kl)

    assert_close(ratio[mask], torch.ones(3))

    loss.backward()

    assert_close(
        current.grad,
        torch.tensor([
            [-0.1, 0.],
            [0., 0.],
        ]),
    )

    assert ref.grad is None

    print(
        f"PASS KL={kl.item():.6f} "
        f"loss={loss.item():.6f}"
    )

    logits = torch.zeros(2, 3, 4)

    logits[0, 1, 0] = 1000.

    entropy = policy_entropy(
        logits,
        mask,
        0.7,
    )

    assert_close(
        entropy,
        torch.tensor(math.log(4)),
    )

    print(f"PASS entropy={entropy.item():.6f}")

    torch.manual_seed(42)

    base = Olmo2ForCausalLM(
        Olmo2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=63,
        )
    )

    config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["v_proj"],
        task_type="CAUSAL_LM",
        init_lora_weights=False,
    )

    model = get_peft_model(base, config).eval()

    ids = torch.tensor([
        [1, 4, 7],
        [1, 3, 6],
    ])

    attention = torch.ones_like(ids)

    def actor():
        out = model(
            input_ids=ids,
            attention_mask=attention,
            use_cache=False,
        )

        return token_logps(
            out.logits,
            ids,
            0.7,
        )

    before = actor().detach()

    freeze_reference(model)

    frozen = reference_logps(
        model,
        ids,
        attention,
        0.7,
    )

    assert_close(frozen, before)

    assert not frozen.requires_grad

    _, kl0, _ = grpo_loss(
        before,
        before,
        frozen,
        adv,
        mask,
        beta=0.2,
    )

    assert_close(kl0, torch.tensor(0.))

    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.1)

    model.train()

    after = reference_logps(
        model,
        ids,
        attention,
        0.7,
    )

    assert_close(after, before)

    assert model.active_adapter == "default"

    assert model.training

    loss, kl1, _ = grpo_loss(
        actor(),
        before,
        after,
        adv,
        mask,
        beta=0.2,
    )

    assert kl1 > 0

    loss.backward()

    grads = [
        p.grad
        for p in model.parameters()
        if p.grad is not None
    ]

    assert any(g.abs().sum() > 0 for g in grads)

    assert all(
        ".default." in n
        for n, p in model.named_parameters()
        if p.grad is not None
    )

    print(
        "PASS frozen reference, "
        "adapter restore and actor gradients"
    )


if __name__ == "__main__":
    main()
