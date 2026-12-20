import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import train_lora
from check_lora_train import TinyTokenizer
from check_pissa_init import make_tiny_base


def check_shared(root, output):
    argv = [
        "train_lora.py", "--condition", "L1", "--i1-root", str(root),
        "--output-dir", str(output),
    ]
    with (
        patch("sys.argv", argv),
        patch("train_lora.load_train_split") as load_data,
        patch("train_lora.run_sft") as run_sft,
    ):
        train_lora.main()
    load_data.assert_not_called()
    run_sft.assert_not_called()

    ref = json.loads(
        (output / "l1_reference.json").read_text(encoding="utf-8"))
    assert (ref["condition"], ref["source_condition"], ref["seed"], ref["epoch"]) == (
        "L1", "I1", 42, 2
    )
    assert ref["eval_dirs"] == {"2shot": "dev", "0shot": "dev_0shot"}
    assert ref["shared_train_gpu_hours"] > 0
    print("[PASS] L1 seed 42: verified and reused the original I1 checkpoint")


def check_new_seed(output):
    torch.manual_seed(43)
    base = make_tiny_base(torch.float32)
    records = [{"id": "one", "question": "What is it?", "answer": "1"}]
    manifest = {"split_version": "tiny", "train_sha256": "tiny-fixture"}
    argv = [
        "train_lora.py", "--condition", "L1", "--seed", "43", "--limit", "1",
        "--epochs", "1", "--output-dir", str(output),
    ]
    with (
        patch("sys.argv", argv),
        patch("train_lora.load_train_split", return_value=(records, manifest)),
        patch("lora_model.load_model", return_value=(base, TinyTokenizer())),
        patch("train_ift.torch.cuda.synchronize"),
        patch("train_ift.torch.cuda.reset_peak_memory_stats"),
        patch("train_ift.torch.cuda.max_memory_allocated", return_value=0),
    ):
        train_lora.main()

    report = json.loads(
        (output / "train_metrics.json").read_text(encoding="utf-8"))
    assert (report["condition"], report["seed"], report["trainable_params"]) == (
        "L1", 43, 7_936
    )
    assert report["example_exposures"] == report["updates"] == 1
    assert report["supervised_tokens"] == 2
    assert not report["fixed_epoch_candidate"]
    print("[PASS] L1 seed 43: trained from Base with matching exposure")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--i1-root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        output = Path(folder)
        check_shared(args.i1_root, output / "shared")
        check_new_seed(output / "seed-43")


if __name__ == "__main__":
    main()
