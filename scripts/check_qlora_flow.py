import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers import Olmo2Config, Olmo2ForCausalLM

import train_lora
from check_lora_train import TinyTokenizer
from eval_base import MODEL_NAME, load_evaluation_model
from qlora_model import build_nf4_config
from train_ift import MODEL_REVISION


def check_l4(output):
    config = Olmo2Config(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    with patch("transformers.utils.quantization_config.importlib.metadata.version",
               return_value="0.48.2"):
        config.quantization_config = build_nf4_config()

    pristine = Olmo2ForCausalLM(config).to(torch.bfloat16).eval()
    pristine.name_or_path = MODEL_NAME
    pristine.is_loaded_in_4bit = True
    records = [{"id": "one", "question": "What is it?", "answer": "1"}]
    manifest = {"split_version": "tiny", "train_sha256": "tiny-fixture"}
    argv = [
        "train_lora.py", "--condition", "L4", "--epochs", "1",
        "--output-dir", str(output),
    ]

    with (
        patch("sys.argv", argv),
        patch("train_lora.load_train_split", return_value=(records, manifest)),
        patch("qlora_model.load_qlora_base", side_effect=[
            (deepcopy(pristine), TinyTokenizer()
             ), (deepcopy(pristine), TinyTokenizer())
        ]) as load_nf4,
        patch("qlora_model.version", return_value="0.48.2"),
        patch("eval_base.load_model") as load_bf16,
        patch("train_ift.torch.cuda.synchronize"),
        patch("train_ift.torch.cuda.reset_peak_memory_stats"),
        patch("train_ift.torch.cuda.max_memory_allocated", return_value=0),
        patch("train_lora.save_checkpoint", wraps=train_lora.save_checkpoint) as save,
    ):
        train_lora.main()
        reloaded, tokenizer, precision = load_evaluation_model(
            MODEL_REVISION, output / "adapter"
        )

    assert load_nf4.call_count == 2
    load_bf16.assert_not_called()
    assert tokenizer.padding_side == "left"
    assert not reloaded.is_gradient_checkpointing
    assert all(not p.requires_grad for p in reloaded.parameters())

    report = json.loads(
        (output / "train_metrics.json").read_text(encoding="utf-8"))
    assert report["optimizer"] == "AdamW"
    assert report["updates"] == 1 and report["supervised_tokens"] == 2
    assert report["trainable_params"] == 7_936
    assert precision["base_precision"] == "nf4"
    assert precision["base_dtype"] == "torch.float32"
    assert precision["quantization_config"]["bnb_4bit_compute_dtype"] == "bfloat16"
    assert all(report[key] == value for key, value in precision.items())

    trained = save.call_args.args[0].eval()
    input_ids = torch.tensor([[5, 7, 11, 2]])
    with torch.inference_mode():
        expected = trained(input_ids=input_ids, use_cache=False).logits
        actual = reloaded(input_ids=input_ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print("[PASS] L4 CPU fixture: SFT, NF4 evaluation route, matching reload logits")


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        check_l4(Path(folder) / "l4")


if __name__ == "__main__":
    main()
