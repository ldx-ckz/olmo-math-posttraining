from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Olmo2Config, Olmo2ForCausalLM

from ift_data import IGNORE_INDEX, compute_sft_loss
from lora_model import build_standard_lora_model
from train_ift import MODEL_REVISION


def backward(model, input_ids, labels):
    logits = model(input_ids=input_ids, use_cache=False).logits
    loss = compute_sft_loss(logits, labels)
    assert torch.isfinite(loss).item()
    loss.backward()


def check_update(condition):
    config = Olmo2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    base = Olmo2ForCausalLM(config).eval()
    base_before = [(p, p.detach().clone()) for p in base.parameters()]
    tokenizer = SimpleNamespace(padding_side="left")

    with patch("lora_model.load_model", return_value=(base, tokenizer)) as load:
        model, tokenizer, trainable = build_standard_lora_model(condition)

    load.assert_called_once_with(MODEL_REVISION)
    assert model.training and model.is_gradient_checkpointing
    assert tokenizer.padding_side == "right"
    assert model.peft_config["default"].revision == MODEL_REVISION

    a_weights = [p for name, p in model.named_parameters()
                 if ".lora_A." in name]
    b_weights = [p for name, p in model.named_parameters()
                 if ".lora_B." in name]
    assert a_weights and b_weights
    assert {id(p) for p in trainable} == {id(p) for p in a_weights + b_weights}
    a_before = [p.detach().clone() for p in a_weights]
    b_before = [p.detach().clone() for p in b_weights]

    input_ids = torch.tensor([[5, 7, 11, 2]])
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 11, 2]])
    optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.0)

    backward(model, input_ids, labels)
    assert all(p.grad is not None and p.grad.count_nonzero().item()
               == 0 for p in a_weights)
    assert any(p.grad is not None and p.grad.count_nonzero().item()
               > 0 for p in b_weights)
    optimizer.step()
    assert all(torch.equal(p, old)
               for p, old in zip(a_weights, a_before, strict=True))
    assert any(not torch.equal(p, old)
               for p, old in zip(b_weights, b_before, strict=True))

    optimizer.zero_grad(set_to_none=True)
    backward(model, input_ids, labels)
    assert any(p.grad is not None and p.grad.count_nonzero().item()
               > 0 for p in a_weights)
    optimizer.step()
    assert any(not torch.equal(p, old)
               for p, old in zip(a_weights, a_before, strict=True))
    assert all(
        not p.requires_grad and p.grad is None and torch.equal(p, old)
        for p, old in base_before
    )
    print(f"{condition}: first_step=B second_step=A base_unchanged=yes")


def main():
    torch.manual_seed(42)
    for condition in ("L2", "L3"):
        check_update(condition)


if __name__ == "__main__":
    main()
