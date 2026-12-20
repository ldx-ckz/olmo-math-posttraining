from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Olmo2Config, Olmo2ForCausalLM

from eval_base import MODEL_NAME
from ift_data import IGNORE_INDEX, compute_sft_loss
from qlora_model import build_qlora_model, load_qlora_base
from train_ift import MODEL_REVISION, TARGET_MODULES


def check_loading():
    base = SimpleNamespace(is_loaded_in_4bit=True)
    tokenizer = SimpleNamespace(padding_side="left")
    with (
        patch("transformers.utils.quantization_config.importlib.metadata.version",
              return_value="0.48.2"),
        patch("qlora_model.torch.cuda.is_available", return_value=True),
        patch("qlora_model.torch.cuda.is_bf16_supported", return_value=True),
        patch("qlora_model.torch.cuda.current_device", return_value=0),
        patch("qlora_model.AutoTokenizer.from_pretrained", return_value=tokenizer) as load_tok,
        patch("qlora_model.AutoModelForCausalLM.from_pretrained", return_value=base) as load_base,
    ):
        loaded_base, loaded_tokenizer = load_qlora_base()

    assert loaded_base is base and loaded_tokenizer is tokenizer
    load_tok.assert_called_once_with(
        MODEL_NAME, revision=MODEL_REVISION, padding_side="left"
    )
    load_base.assert_called_once()
    assert load_base.call_args.args == (MODEL_NAME,)
    kwargs = load_base.call_args.kwargs
    assert kwargs["revision"] == MODEL_REVISION
    assert kwargs["device_map"] == {"": 0}
    assert kwargs["dtype"] == torch.bfloat16
    assert kwargs["use_safetensors"]
    quantization = kwargs["quantization_config"]
    assert quantization.load_in_4bit
    assert quantization.bnb_4bit_quant_type == "nf4"
    assert quantization.bnb_4bit_compute_dtype == torch.bfloat16
    assert quantization.bnb_4bit_use_double_quant
    print("[PASS] L4: pinned base, 4-bit NF4, BF16 compute, double quantization")


def check_training_preparation():
    config = Olmo2Config(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    base = Olmo2ForCausalLM(config).to(torch.bfloat16)
    base.is_loaded_in_4bit = True
    base_params = tuple(base.parameters())
    tokenizer = SimpleNamespace(padding_side="left")
    with patch("qlora_model.load_qlora_base", return_value=(base, tokenizer)):
        model, tokenizer, trainable = build_qlora_model()

    assert model.training and model.is_gradient_checkpointing
    assert tokenizer.padding_side == "right"
    assert all(not p.requires_grad and p.dtype ==
               torch.float32 for p in base_params)
    adapter = model.peft_config["default"]
    assert adapter.revision == MODEL_REVISION
    assert (adapter.r, adapter.lora_alpha) == (8, 16)
    assert set(adapter.target_modules) == set(TARGET_MODULES)
    adapter_params = [p for name, p in model.named_parameters()
                      if ".lora_A." in name or ".lora_B." in name]
    assert {id(p) for p in trainable} == {id(p) for p in adapter_params}
    assert sum(p.numel() for p in trainable) == 7_936
    input_ids = torch.tensor([[5, 7, 11, 2]])
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 11, 2]])
    logits = model(input_ids=input_ids, use_cache=False).logits
    loss = compute_sft_loss(logits, labels)
    assert torch.isfinite(loss).item()
    loss.backward()
    assert all(p.grad is None for p in base_params)
    assert any(p.grad is not None and p.grad.count_nonzero().item()
               > 0 for p in trainable)
    print("[PASS] L4 CPU fixture: 7,936 adapter parameters, frozen base, adapter gradients")


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    check_loading()
    check_training_preparation()


if __name__ == "__main__":
    main()
