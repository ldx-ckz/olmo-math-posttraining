import torch

from peft import LoraConfig, get_peft_model
from transformers import Olmo2Config, Olmo2ForCausalLM

from check_grpo_rollout import sample_group

from grpo_reference import freeze_reference

from grpo_step import (
    group_objective,
    grpo_step,
)

from rollout_rft import compute_reward

from train_ift import TARGET_MODULES


def main():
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
        lora_dropout=0.0,
        target_modules=TARGET_MODULES,
        task_type="CAUSAL_LM",
        init_lora_weights=False,
    )

    model = get_peft_model(base, config)

    freeze_reference(model)

    trainable = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable,
        lr=1e-4,
        weight_decay=0.0,
    )

    prompt = torch.tensor([
        [1, 4, 7],
    ])

    temperature = 0.7
    beta = 0.04

    def stop(ids, scores):
        return (
            (torch.arange(ids.size(0)) % 2 == 0)
            & (ids.size(1) == 5)
        )

    ids, lengths, old = sample_group(
        model,
        prompt,
        stop,
        temperature,
        limit=6,
        g=8,
    )

    answers = [
        f"#### {t % 2}"
        for t in ids[:, prompt.size(1)].tolist()
    ]

    rewards = torch.tensor([
        compute_reward(a, "#### 1")["reward"]
        for a in answers
    ])

    assert 0 < rewards.sum() < rewards.numel()

    saved = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
    }

    old_copy = old.clone()

    batch = (
        ids,
        lengths,
        old,
        rewards,
        temperature,
        beta,
    )

    before = grpo_step(
        model,
        optimizer,
        *batch,
    )

    assert before["ratio_error"] < 1e-5

    assert abs(before["kl"]) < 1e-6

    assert before["grad_norm"] > 0

    assert torch.equal(old, old_copy)

    assert all(
        state["step"].item() == 1
        for state in optimizer.state.values()
    )

    changed = [
        n
        for n, p in model.named_parameters()
        if not torch.equal(p, saved[n])
    ]

    assert changed

    assert all(
        ".default." in n
        for n in changed
    )

    assert all(
        p.grad is None
        for p in model.parameters()
        if not p.requires_grad
    )

    with torch.no_grad():
        _, after = group_objective(
            model,
            *batch,
        )

    assert after["kl"] > 0

    assert after["loss"] < before["loss"]

    print(
        "rewards",
        rewards.tolist(),
        "lengths",
        lengths.tolist(),
    )

    print("before", before)

    print("after", after)

    print(
        "PASS one GRPO step, changed tensors:",
        len(changed),
    )


if __name__ == "__main__":
    main()
