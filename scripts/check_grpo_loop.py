from types import SimpleNamespace
from unittest.mock import Mock

import torch

from peft import LoraConfig, get_peft_model

from transformers import (
    Olmo2Config,
    Olmo2ForCausalLM,
)

from grpo_loop import (
    freeze_reference,
    rollout,
    train_windows,
)

from train_ift import (
    TARGET_MODULES,
    load_train_split,
)


def fixture():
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

    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False,
        }
    )

    model = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=TARGET_MODULES,
            task_type="CAUSAL_LM",
            init_lora_weights=False,
        ),
    )

    freeze_reference(model)

    tok = Mock(
        return_value=SimpleNamespace(
            input_ids=torch.tensor([[1, 4, 7]])
        )
    )

    tok.decode.side_effect = (
        lambda ids, **kw: f"#### {ids[0] % 2}"
    )

    def stop(ids, scores):
        return torch.zeros(
            ids.size(0),
            dtype=torch.bool,
            device=ids.device,
        )

    rows = [
        {
            "id": str(i),
            "question": "1+0?",
            "answer": "#### 1",
        }
        for i in range(3)
    ]

    return model, tok, stop, rows


def main():
    rows, _ = load_train_split(None)

    assert len(rows) == 6973

    model, tok, stop, rows = fixture()

    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        params,
        lr=1e-4,
        weight_decay=0.,
    )

    groups = (
        rollout(
            model,
            tok,
            stop,
            row,
            5,
            2,
            0.7,
            6,
        )
        for row in rows
    )

    logs = list(
        train_windows(
            model,
            optimizer,
            groups,
            2,
            0.7,
            0.04,
        )
    )

    assert [
        len(s["groups"])
        for s in logs
    ] == [2, 1]

    assert [
        g["id"]
        for s in logs
        for g in s["groups"]
    ] == ["0", "1", "2"]

    assert all(
        s["ratio_error"] < 1e-5
        for s in logs
    )

    assert logs[0]["grad_norm"] > 0

    assert logs[1]["kl"] > 0

    assert all(
        optimizer.state[p]["step"].item() == 2
        for p in params
    )

    print(
        "PASS train=6973 windows=[2, 1] updates=2",
        [s["tokens"] for s in logs],
    )


if __name__ == "__main__":
    main()
