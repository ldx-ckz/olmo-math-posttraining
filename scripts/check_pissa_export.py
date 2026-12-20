import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from peft import PeftConfig

import train_lora
from check_lora_train import TinyTokenizer
from check_pissa_init import make_tiny_base
from eval_base import MODEL_NAME, load_evaluation_model
from prepare_gsm8k import sha256_file
from train_ift import MODEL_REVISION


@torch.inference_mode()
def predict(model, input_ids):
    return model.eval()(input_ids=input_ids, use_cache=False).logits.float()


def check_export(dtype, output, logits_atol):
    torch.manual_seed(42)
    pristine = make_tiny_base(dtype)
    pristine.name_or_path = MODEL_NAME
    records = [{"id": "one", "question": "What is it?", "answer": "1"}]
    manifest = {"split_version": "tiny", "train_sha256": "tiny-fixture"}
    argv = [
        "train_lora.py", "--condition", "L6", "--epochs", "2",
        "--output-dir", str(output),
    ]
    input_ids = torch.tensor([[5, 7, 11, 2]])
    initial_path = output / "pissa_init" / "adapter_model.safetensors"
    snapshots = {}
    initial_digests = []
    save_checkpoint = train_lora.save_checkpoint

    def capture_and_save(model, args, split, metrics, wall_start):
        config = model.peft_config["default"]
        assert (config.r, config.lora_alpha,
                config.init_lora_weights) == (8, 16, "pissa")
        initial_digests.append(sha256_file(initial_path))
        snapshots[metrics["epochs"]] = predict(model, input_ids)
        model.train()
        save_checkpoint(model, args, split, metrics, wall_start)
        live_config = model.peft_config["default"]
        assert (live_config.r, live_config.lora_alpha,
                live_config.init_lora_weights) == (8, 16, "pissa")
        assert model.get_nb_trainable_parameters()[0] == 7_936

    with (
        patch("sys.argv", argv),
        patch("train_lora.load_train_split", return_value=(records, manifest)),
        patch("lora_model.load_model", return_value=(
            deepcopy(pristine), TinyTokenizer())),
        patch("train_ift.torch.cuda.synchronize"),
        patch("train_ift.torch.cuda.reset_peak_memory_stats"),
        patch("train_ift.torch.cuda.max_memory_allocated", return_value=0),
        patch("train_lora.save_checkpoint", side_effect=capture_and_save),
    ):
        train_lora.main()

    initial_digest = sha256_file(initial_path)
    assert initial_digests == [initial_digest, initial_digest]
    exported_digests = []
    max_error = 0.0

    for epoch, checkpoint in enumerate((output / "epoch-1", output), 1):
        adapter = checkpoint / "adapter"
        exported = PeftConfig.from_pretrained(adapter)
        report = json.loads(
            (checkpoint / "train_metrics.json").read_text(encoding="utf-8"))
        assert (exported.r, exported.lora_alpha,
                exported.init_lora_weights) == (16, 32, True)
        assert report["condition"] == "L6" and report["updates"] == epoch
        assert report["lora_initialization"] == "pissa"
        assert (report["lora_rank"], report["trainable_params"]) == (8, 7_936)
        assert (report["exported_lora_rank"],
                report["exported_lora_alpha"]) == (16, 32)
        assert report["exported_adapter_params"] == 15_872
        assert report["pissa_initial_adapter_sha256"] == initial_digest
        digest = sha256_file(adapter / "adapter_model.safetensors")
        assert report["adapter_sha256"] == digest
        exported_digests.append(digest)

        with patch("eval_base.load_model", return_value=(deepcopy(pristine), TinyTokenizer())):
            reloaded, _, _ = load_evaluation_model(MODEL_REVISION, adapter)

        actual = predict(reloaded, input_ids)
        torch.testing.assert_close(
            actual, snapshots[epoch], rtol=0, atol=logits_atol)
        max_error = max(
            max_error, (actual - snapshots[epoch]).abs().max().item())

    assert exported_digests[0] != exported_digests[1]
    print(
        f"[PASS] {dtype}: 2 exports, r8 to r16, 7,936 to 15,872 parameters, "
        f"max_reload_error={max_error:.3g}"
    )


def main():
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        check_export(torch.float32, root / "float32", logits_atol=3e-6)
        check_export(torch.bfloat16, root / "bfloat16", logits_atol=2e-2)


if __name__ == "__main__":
    main()
