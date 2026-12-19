import io
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import train_grpo as cli
from check_grpo_loop import fixture


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def run_case(root, condition):
    model, tok, stop, rows = fixture()
    order = list(range(len(rows)))
    random.Random(42).shuffle(order)
    rows[order[0]]["answer"] = "#### 2"

    params = [p for p in model.parameters() if p.requires_grad]
    out = root / condition
    argv = [
        "train_grpo.py", "--condition", condition, "--ift-root", str(root),
        "--out", str(out), "--budget", "61", "--g", "5", "--micro", "2",
        "--accum", "2", "--seed", "42", "--lr", "0.001",
        "--save-every", "1",
    ]

    with (
        patch.object(sys, "argv", argv),
        patch.object(cli, "load_actor", return_value=(model, tok, params)),
        patch.object(cli, "load_train_split", return_value=(
            rows, {"split_version": "cpu-fixture", "train_sha256": "fixture"},
        )),
        patch.object(cli, "StopStringCriteria", return_value=stop),
        patch.object(cli, "MAX_NEW_TOKENS", 6),
        redirect_stdout(io.StringIO()),
    ):
        cli.main()

    report = json.loads(
        (out / "train_metrics.json").read_text(encoding="utf-8")
    )
    groups = read_jsonl(out / "groups.jsonl")
    steps = read_jsonl(out / "steps.jsonl")
    kept = [g for g in groups if g["kept"]]
    tokens = sum(g["tokens"] for g in groups)
    used = sum(g["tokens"] for g in kept)
    epochs = 2 if condition == "R1" else 1

    assert len(groups) == 3 and groups[0]["kind"] == "all_wrong"
    assert sum(g["tokens"] for g in groups[:-1]) < 61 <= tokens
    assert report["condition"] == condition
    assert report["stop_reason"] == "budget"
    assert report["rollout_tokens"] == tokens
    assert report["used_tokens"] == used == sum(s["tokens"] for s in steps)
    assert report["discarded_tokens"] == tokens - used
    assert report["optimized_tokens"] == epochs * used
    assert report["updates"] == epochs * len(steps)
    assert report["rollout_windows"] == len(steps)
    assert [s["step"] for s in steps] == list(
        range(epochs, report["updates"] + 1, epochs)
    )
    assert report["train_gpu_hours"] is None
    assert report["peak_allocated_gib"] is None
    assert report["reward"] == sum(sum(g["rewards"]) for g in groups) / 15
    assert (out / "adapter" / "adapter_model.safetensors").is_file()

    if condition == "R4":
        assert len(kept) == 2 and all(g["kind"] == "mixed" for g in kept)
        assert report["discarded_tokens"] > 0
    else:
        assert len(kept) == 3 and report["discarded_tokens"] == 0

    if condition == "R1":
        updates = [u for s in steps for u in s["updates"]]
        assert [u["step"] for u in updates] == [1, 2, 3, 4]
        assert all(s["updates"][0]["ratio_error"] < 1e-5 for s in steps)
        assert (out / "step-2" / "value_head.pt").is_file()
        state = torch.load(
            out / "value_head.pt", map_location="cpu", weights_only=True,
        )
        assert state["weight"].shape == (1, model.config.hidden_size)
        assert state["weight"].norm() > 0
    else:
        assert not (out / "value_head.pt").exists()

    expected_clip = {
        "R1": "token", "R2": "token", "R3": "token",
        "R4": "token", "R5": "response", "R6": None,
    }
    assert report["clip_unit"] == expected_clip[condition]
    print(
        f'PASS {condition}: rollout={tokens} used={used} '
        f'updates={report["updates"]}'
    )


def main():
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="olmo-rl-cpu-") as tmp:
        for index in range(1, 7):
            run_case(Path(tmp), f"R{index}")


if __name__ == "__main__":
    main()
