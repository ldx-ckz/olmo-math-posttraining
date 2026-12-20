import torch
from peft import get_peft_model
from torch import nn
from transformers import Olmo2Config, Olmo2ForCausalLM

from lora_conditions import build_pissa_config
from train_ift import MODEL_REVISION


def split_pissa(weight, rank, scale):
    weight = weight.float()
    u, singular_values, vh = torch.linalg.svd(weight, full_matrices=False)
    root = (singular_values[:rank]/scale).sqrt()
    a = root[:, None]*vh[:rank, :]
    b = u[:, :rank]*root[None, :]
    residual = weight-scale*(b@a)
    return residual, a, b


def check_hand_example():
    weight = torch.diag(torch.tensor([4.0, 1.0]))
    residual, a, b = split_pissa(weight, rank=1, scale=2.0)
    torch.testing.assert_close(
        2.0*(b@a), torch.diag(torch.tensor([4.0, 0.0])))
    torch.testing.assert_close(residual, torch.diag(torch.tensor([0.0, 1.0])))
    torch.testing.assert_close(residual+2.0*(b@a), weight)


def make_tiny_base(dtype):
    config = Olmo2Config(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    return Olmo2ForCausalLM(config).to(dtype).eval()


@torch.no_grad()
def check_peft_init(dtype, *, weight_atol, logits_atol):
    torch.manual_seed(42)
    base = make_tiny_base(dtype)
    config = build_pissa_config()
    targets = set(config.target_modules)
    original = {
        name: layer.weight.detach().clone().float()
        for name, layer in base.named_modules()
        if isinstance(layer, nn.Linear) and name.rsplit(".", 1)[-1] in targets
    }
    assert len(original) == 7
    input_ids = torch.tensor([[5, 7, 11, 2]])
    before = base(input_ids=input_ids, use_cache=False).logits.float()

    model = get_peft_model(base, config, revision=MODEL_REVISION).eval()
    max_weight_error = 0.0
    adapter_params = []
    for name, weight in original.items():
        layer = model.get_base_model().get_submodule(name)
        frozen = layer.get_base_layer().weight
        a = layer.lora_A["default"].weight
        b = layer.lora_B["default"].weight
        scale = layer.scaling["default"]
        assert scale == 2.0
        assert not frozen.requires_grad
        assert a.requires_grad and b.requires_grad
        assert torch.count_nonzero(a).item() and torch.count_nonzero(b).item()
        adapter_params.extend((a, b))

        expected_residual, _, _ = split_pissa(weight, config.r, scale)
        effective = frozen.float() + scale * (b.float() @ a.float())
        torch.testing.assert_close(
            frozen.float(), expected_residual, rtol=0, atol=weight_atol)
        torch.testing.assert_close(effective, weight, rtol=0, atol=weight_atol)
        error = (effective - weight).abs().max().item()
        max_weight_error = max(max_weight_error, error)

    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in adapter_params}
    assert model.get_nb_trainable_parameters()[0] == 7_936
    after = model(input_ids=input_ids, use_cache=False).logits.float()
    torch.testing.assert_close(after, before, rtol=0, atol=logits_atol)
    max_logits_error = (after - before).abs().max().item()
    print(
        f"[PASS] {dtype}: trainable=7,936 "
        f"weight_error={max_weight_error:.3g} logits_error={max_logits_error:.3g}"
    )


def main():
    torch.set_num_threads(1)
    check_hand_example()
    check_peft_init(torch.float32, weight_atol=3e-7, logits_atol=3e-6)
    check_peft_init(torch.bfloat16, weight_atol=5e-4, logits_atol=2e-2)


if __name__ == "__main__":
    main()
