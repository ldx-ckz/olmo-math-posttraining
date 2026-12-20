import torch
from peft import get_peft_model
from peft.tuners.lora.layer import LoraLayer
from torch import nn
from transformers import AutoConfig, Olmo2Config, Olmo2ForCausalLM

from eval_base import MODEL_NAME
from lora_conditions import build_standard_lora_config
from train_ift import MODEL_REVISION


EXPECTED = {
    "L1": (8, 112, 6_029_312),
    "L2": (32, 112, 24_117_248),
    "L3": (46, 32, 6_029_312),
}


def check_injection(base, condition):
    rank, _, _ = EXPECTED[condition]
    targets = {"q_proj", "v_proj"}
    if condition != "L3":
        targets.update(("k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))

    config = build_standard_lora_config(condition)
    assert set(config.target_modules) == targets
    assert (config.r, config.lora_alpha) == (rank, 2 * rank)

    shapes = {
        name: (layer.in_features, layer.out_features)
        for name, layer in base.named_modules()
        if isinstance(layer, nn.Linear) and name.rsplit(".", 1)[-1] in targets
    }
    model = get_peft_model(base, config, revision=MODEL_REVISION)
    adapters = {
        name: layer
        for name, layer in model.get_base_model().named_modules()
        if isinstance(layer, LoraLayer)
    }
    assert adapters.keys() == shapes.keys()

    adapter_params = []
    for name, (d_in, d_out) in shapes.items():
        layer = adapters[name]
        a = layer.lora_A["default"].weight
        b = layer.lora_B["default"].weight
        assert a.shape == (rank, d_in)
        assert b.shape == (d_out, rank)
        assert layer.scaling["default"] == 2
        adapter_params.extend((a, b))

    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable_ids == {id(p) for p in adapter_params}
    by_formula = sum(rank * (d_in + d_out) for d_in, d_out in shapes.values())
    trainable, _ = model.get_nb_trainable_parameters()
    assert trainable == by_formula
    return model, adapters, trainable


def check_tiny(condition):
    config = Olmo2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    base = Olmo2ForCausalLM(config).eval()
    input_ids = torch.tensor([[5, 7, 11]])
    with torch.no_grad():
        before = base(input_ids=input_ids, use_cache=False).logits
        model, adapters, trainable = check_injection(base, condition)
        for layer in adapters.values():
            delta = layer.get_delta_weight("default")
            assert torch.count_nonzero(delta).item() == 0
        after = model.eval()(input_ids=input_ids, use_cache=False).logits

    torch.testing.assert_close(after, before, rtol=0, atol=0)
    return trainable


def main():
    torch.manual_seed(42)
    config = AutoConfig.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, local_files_only=True
    )
    for condition, (_, expected_layers, expected_params) in EXPECTED.items():
        with torch.device("meta"):
            base = Olmo2ForCausalLM(config)
            _, adapters, trainable = check_injection(base, condition)
        assert len(adapters) == expected_layers
        assert trainable == expected_params
        tiny_params = check_tiny(condition)
        print(
            f"{condition}: layers={len(adapters)} trainable={trainable:,} "
            f"tiny_trainable={tiny_params:,} scaling=2 frozen_base=yes zero_delta=yes"
        )


if __name__ == "__main__":
    main()
