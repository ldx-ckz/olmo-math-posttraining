import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from peft import PeftConfig, PeftModel
from transformers import Olmo2Config, Olmo2ForCausalLM

import train_lora
from check_lora_train import TinyTokenizer
from eval_base import MODEL_NAME
from prepare_gsm8k import sha256_file
from train_ift import MODEL_REVISION


def check_checkpoint(condition, output_dir):
    torch.manual_seed(42)
    config = Olmo2Config(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    pristine = Olmo2ForCausalLM(config).eval()
    pristine.name_or_path = MODEL_NAME
    records = [{"id": "one", "question": "What is it?", "answer": "1"}]
    manifest = {"split_version": "tiny", "train_sha256": "tiny-fixture"}
    argv = [
        "train_lora.py", "--condition", condition, "--epochs", "2",
        "--output-dir", str(output_dir),
    ]

    with (
        patch("sys.argv", argv),
        patch("train_lora.load_train_split", return_value=(records, manifest)),
        patch("lora_model.load_model", return_value=(
            deepcopy(pristine), TinyTokenizer())),
        patch("train_ift.torch.cuda.synchronize"),
        patch("train_ift.torch.cuda.reset_peak_memory_stats"),
        patch("train_ift.torch.cuda.max_memory_allocated", return_value=0),
        patch("train_lora.save_checkpoint", wraps=train_lora.save_checkpoint) as save,
    ):
        train_lora.main()

    assert save.call_count == 2
    digests = []
    for epoch, checkpoint in enumerate((output_dir / "epoch-1", output_dir), 1):
        adapter = checkpoint / "adapter"
        report = json.loads(
            (checkpoint / "train_metrics.json").read_text(encoding="utf-8"))
        saved = PeftConfig.from_pretrained(adapter)
        assert (saved.base_model_name_or_path, saved.revision) == (
            MODEL_NAME, MODEL_REVISION)
        assert report["condition"] == condition
        assert report["train_sha256"] == manifest["train_sha256"]
        assert report["epochs"] == report["updates"] == epoch
        assert report["lora_rank"] == saved.r
        assert report["lora_alpha"] == saved.lora_alpha
        digest = sha256_file(adapter / "adapter_model.safetensors")
        assert report["adapter_sha256"] == digest
        digests.append(digest)

    assert digests[0] != digests[1]
    trained = save.call_args.args[0].eval()
    reloaded = PeftModel.from_pretrained(
        pristine, output_dir / "adapter", is_trainable=False
    ).eval()
    assert all(not p.requires_grad for p in reloaded.parameters())

    input_ids = torch.tensor([[5, 7, 11, 2]])
    with torch.inference_mode():
        before = trained(input_ids=input_ids, use_cache=False).logits
        after = reloaded(input_ids=input_ids, use_cache=False).logits
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    print(
        f"[PASS] {condition}: two checkpoints, matching hashes, identical reload logits")


def main():
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        for condition in ("L2", "L3"):
            check_checkpoint(condition, Path(folder) / condition.lower())


if __name__ == "__main__":
    main()
