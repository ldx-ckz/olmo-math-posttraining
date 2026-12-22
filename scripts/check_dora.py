import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from peft import PeftConfig
from transformers import AutoConfig, Olmo2Config, Olmo2ForCausalLM

import train_lora
from check_lora_train import TinyTokenizer
from dora_norm import DORA_SETTINGS, ScaledDoraLinearLayer
from eval_base import MODEL_NAME, load_evaluation_model
from lora_model import build_dora_model
from prepare_gsm8k import sha256_file
from train_ift import MODEL_REVISION


def magnitude_parameters(model):
    return {
        name: p for name, p in model.named_parameters()
        if ".lora_magnitude_vector." in name
    }


def check_full_budget():
    config = AutoConfig.from_pretrained(MODEL_NAME, revision=MODEL_REVISION,
                                        local_files_only=True)
    with torch.device("meta"):
        base = Olmo2ForCausalLM(config)
        with patch("lora_model.load_model", return_value=(base, TinyTokenizer())):
            model, _, trainable = build_dora_model(gradient_checkpointing=False)
    magnitude = magnitude_parameters(model)
    assert len(magnitude) == 112
    assert all(p.requires_grad for p in magnitude.values())
    assert sum(p.numel() for p in magnitude.values()) == 425_984
    assert sum(p.numel() for p in trainable) == 6_455_296
    assert model.get_nb_trainable_parameters()[0] == 6_455_296
    print("[PASS] L5 OLMo budget: direction=6,029,312 magnitude=425,984 total=6,455,296")


def check_underflow():
    weight = torch.randn(5, 2048, dtype=torch.bfloat16)
    weight[:4] *= torch.tensor([1e-27, 1e-26, 1e-25, 1e-24])[:, None]
    assert weight[0].float().norm() == 0
    layer = ScaledDoraLinearLayer(False)
    for w in (weight, weight.float()):
        norm = layer.get_weight_norm(w, torch.zeros_like(w), 2.)
        assert (norm > 0).all()
        torch.testing.assert_close(norm, w.double().norm(dim=1).to(w.dtype),
                                   atol=0, rtol=0.008 if w.dtype == torch.bfloat16 else 1e-5)
    print("[PASS] BF16 and FP32 tiny row norms against FP64")


def check_training_and_reload(output):
    config = Olmo2Config(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    pristine = Olmo2ForCausalLM(config).eval()
    with torch.no_grad():
        pristine.model.layers[0].self_attn.q_proj.weight[:4].mul_(1e-25)
    pristine.name_or_path = MODEL_NAME
    training_base = deepcopy(pristine)
    base_params = tuple(training_base.parameters())
    records = [{"id": "one", "question": "What is it?", "answer": "1"}]
    manifest = {"split_version": "tiny", "train_sha256": "tiny-fixture"}
    argv = [
        "train_lora.py", "--condition", "L5", "--epochs", "1",
        "--output-dir", str(output),
    ]

    with (
        patch("sys.argv", argv),
        patch("train_lora.load_train_split", return_value=(records, manifest)),
        patch("lora_model.load_model", return_value=(
            training_base, TinyTokenizer())),
        patch("train_ift.torch.cuda.synchronize"),
        patch("train_ift.torch.cuda.reset_peak_memory_stats"),
        patch("train_ift.torch.cuda.max_memory_allocated", return_value=0),
        patch("train_lora.save_checkpoint", wraps=train_lora.save_checkpoint) as save,
    ):
        train_lora.main()

    save.assert_called_once()
    trained = save.call_args.args[0].eval()
    magnitude = magnitude_parameters(trained)
    assert len(magnitude) == 7
    assert sum(isinstance(m, ScaledDoraLinearLayer) for m in trained.modules()) == 7
    assert all(torch.isfinite(p.grad).all() for p in trained.parameters() if p.requires_grad)
    assert all(p.requires_grad for p in magnitude.values())
    assert any(
        p.grad is not None and p.grad.count_nonzero().item() > 0
        for p in magnitude.values()
    )
    assert all(not p.requires_grad and p.grad is None for p in base_params)

    adapter = output / "adapter"
    report = json.loads(
        (output / "train_metrics.json").read_text(encoding="utf-8"))
    assert report["condition"] == "L5" and report["updates"] == 1
    assert DORA_SETTINGS.items() <= report.items()
    assert report["lora_use_dora"] and PeftConfig.from_pretrained(
        adapter).use_dora
    assert report["dora_direction_params"] == 7_936
    assert report["dora_magnitude_params"] == 512
    assert report["trainable_params"] == 8_448
    assert report["adapter_sha256"] == sha256_file(
        adapter / "adapter_model.safetensors")

    with patch("eval_base.load_model", return_value=(pristine, TinyTokenizer())) as load:
        reloaded, _, settings = load_evaluation_model(MODEL_REVISION, adapter)
    assert settings == DORA_SETTINGS
    assert sum(isinstance(m, ScaledDoraLinearLayer) for m in reloaded.modules()) == 7

    load.assert_called_once_with(MODEL_REVISION)
    assert all(not p.requires_grad for p in reloaded.parameters())
    restored = magnitude_parameters(reloaded)
    assert restored.keys() == magnitude.keys()
    for name, param in magnitude.items():
        torch.testing.assert_close(restored[name], param, rtol=0, atol=0)

    input_ids = torch.tensor([[5, 7, 11, 2]])
    with torch.inference_mode():
        expected = trained(input_ids=input_ids, use_cache=False).logits
        actual = reloaded(input_ids=input_ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print("[PASS] L5 CPU fixture: magnitude gradients, saved magnitude, identical reload logits")


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    check_full_budget()
    check_underflow()
    with TemporaryDirectory() as folder:
        check_training_and_reload(Path(folder) / "l5")


if __name__ == "__main__":
    main()
