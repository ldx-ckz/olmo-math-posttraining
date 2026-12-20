import json
from contextlib import chdir
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import eval_base
import train_lora
from check_lora_train import TinyTokenizer
from check_pissa_init import make_tiny_base
from compare_lora import check_formal, compare_seed, load_lora_run
from lora_protocol import LORA_CONDITIONS
from prepare_gsm8k import sha256_file
from qlora_model import build_nf4_config
from train_ift import MODEL_REVISION


def write_fixture():
    train = [
        {"id": key, "question": "One plus zero?", "answer": "#### 1"}
        for key in eval_base.DEMO_IDS
    ]
    dev = [
        {"id": f"dev-{i}", "question": f"Question {i}: one plus zero?", "answer": "#### 1"}
        for i in range(2)
    ]
    manifest = {"split_version": "cpu-fixture"}
    Path("data/processed").mkdir(parents=True)
    Path("splits").mkdir()
    for split, rows in (("train", train), ("dev", dev)):
        path = Path("data/processed") / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        manifest[f"{split}_count"] = len(rows)
        manifest[f"{split}_sha256"] = sha256_file(path)
    Path("splits/gsm8k-v1.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def scripted_generation(condition):
    @torch.inference_mode()
    def generate(model, tokenizer, prompts, stop, *, max_new_tokens):
        ids = torch.tensor([[5, 7, 11, 2]]).expand(len(prompts), -1)
        logits = model(input_ids=ids, use_cache=False).logits
        assert torch.isfinite(logits).all().item()
        answers = ("#### 1", "#### 1" if condition == "L2" else "#### 0")
        return [
            {
                "response": answer, "raw_response": answer, "finish_reason": "eos",
                "input_tokens": 4, "output_tokens": 2,
            }
            for answer in answers[:len(prompts)]
        ]

    return generate


def check_six_conditions():
    manifest = write_fixture()
    pristine = make_tiny_base(torch.bfloat16)
    pristine.name_or_path = eval_base.MODEL_NAME
    pristine.config.eos_token_id = 2
    with patch("transformers.utils.quantization_config.importlib.metadata.version",
               return_value="0.48.2"):
        quantization = build_nf4_config()

    def load_plain(revision):
        assert revision == MODEL_REVISION
        return deepcopy(pristine), TinyTokenizer()

    def load_nf4():
        model, tokenizer = load_plain(MODEL_REVISION)
        model.is_loaded_in_4bit = True
        model.config.quantization_config = quantization
        return model, tokenizer

    expected_counts = dict(zip(
        LORA_CONDITIONS, (7_936, 31_744, 11_776, 7_936, 8_448, 7_936), strict=True
    ))
    runs = {}
    with (
        patch("lora_model.load_model", side_effect=load_plain),
        patch("eval_base.load_model", side_effect=load_plain),
        patch("qlora_model.load_qlora_base", side_effect=load_nf4),
        patch("qlora_model.version", return_value="0.48.2"),
        patch("eval_base.StopStringCriteria", return_value=None),
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.reset_peak_memory_stats"),
        patch("torch.cuda.max_memory_allocated", return_value=0),
        patch("torch.cuda.get_device_name", return_value="CPU fixture"),
    ):
        for condition in LORA_CONDITIONS:
            output = Path("runs") / condition.lower()
            train_args = [
                "train_lora.py", "--condition", condition, "--seed", "43",
                "--epochs", "1", "--output-dir", str(output),
            ]
            with patch("sys.argv", train_args):
                train_lora.main()

            eval_args = [
                "eval_base.py", "--revision", MODEL_REVISION, "--batch-size", "12",
                "--adapter", str(output / "adapter"),
            ]
            with (
                patch("sys.argv", eval_args),
                patch("eval_base.generate_batch",
                      side_effect=scripted_generation(condition)),
            ):
                eval_base.main()

            run = load_lora_run(output, "dev", condition)
            training = run["train"]
            assert training["seed"] == 43 and not training["fixed_epoch_candidate"]
            assert training["trainable_params"] == expected_counts[condition]
            assert training["example_exposures"] == 2 and training["updates"] == 1
            if condition == "L4":
                assert run["eval"]["base_precision"] == "nf4"
            if condition == "L5":
                assert training["dora_magnitude_params"] == 512
            if condition == "L6":
                assert training["exported_adapter_params"] == 15_872
            runs[condition] = run

    rows = compare_seed(runs)
    assert (rows["L2"]["gained"], rows["L2"]["lost"],
            rows["L2"]["delta_pp"]) == (1, 0, 50.0)
    assert rows["L1"]["ci95_pp"] == [0.0, 0.0]
    try:
        check_formal(runs["L1"], manifest, shots=2)
    except ValueError:
        pass
    else:
        raise AssertionError("Formal protocol accepted a CPU fixture")
    print("[PASS] L1-L6: CPU training, adapter reload, scoring, and paired report")


def main():
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder, chdir(folder):
        check_six_conditions()


if __name__ == "__main__":
    main()
