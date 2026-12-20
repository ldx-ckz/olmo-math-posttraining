import math
from argparse import Namespace
from unittest.mock import patch

import torch
from transformers import Olmo2Config, Olmo2ForCausalLM

from train_ift import LEARNING_RATE
from train_lora import run_sft


class TinyTokenizer:
    padding_side = "left"
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if text.startswith("Question:"):
            return [5, 7]
        return [11] * len(text.split())


def check_sft(condition):
    records = [
        {"id": str(n), "question": "What is it?",
         "answer": " ".join(["1"] * n)}
        for n in range(1, 6)
    ]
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
    base = Olmo2ForCausalLM(config).eval()
    args = Namespace(
        condition=condition,
        seed=42,
        epochs=2,
        limit=None,
        micro_batch_size=2,
        grad_accum=2,
        learning_rate=LEARNING_RATE,
        scheduler="constant",
        warmup_ratio=0.0,
    )
    with (
        patch("lora_model.load_model", return_value=(base, TinyTokenizer())),
        patch("train_ift.torch.cuda.synchronize"),
        patch("train_ift.torch.cuda.reset_peak_memory_stats"),
        patch("train_ift.torch.cuda.max_memory_allocated", return_value=0),
    ):
        reports = [metrics for _, metrics in run_sft(records, args)]

    assert len(reports) == 2
    for epoch, report in enumerate(reports, 1):
        assert report["epochs"] == epoch
        assert report["example_exposures"] == 5 * epoch
        assert report["updates"] == 2 * epoch
        assert report["planned_updates"] == 4
        assert report["input_tokens"] == 30 * epoch
        assert report["supervised_tokens"] == 20 * epoch
        assert report["warmup_steps"] == 0
        assert report["last_learning_rate"] == LEARNING_RATE
        assert math.isfinite(report["mean_train_loss"])

    assert any(
        ".lora_B." in name and p.count_nonzero().item() > 0
        for name, p in base.named_parameters()
    )
    print(
        f"[PASS] {condition}: 10 exposures, 4 updates, 60 input tokens, 40 supervised")


def main():
    torch.set_num_threads(1)
    for condition in ("L2", "L3"):
        check_sft(condition)


if __name__ == "__main__":
    main()
