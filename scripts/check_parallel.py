import json
import os
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

import run_parallel as runner


def check_workers(tmp):
    gpus = runner.devices([0, 1, 2], 3, "7,2,5")
    assert gpus == ["7", "2", "5"]
    for invalid in ([0, 0], [3], [-1]):
        try:
            runner.devices(invalid, 3, None)
        except ValueError:
            continue
        raise AssertionError(invalid)

    barrier = Barrier(3, timeout=30)
    results = []
    (tmp / "scripts").mkdir()
    (tmp / "scripts/probe.py").write_text(
        'import os\nprint(os.environ["CUDA_VISIBLE_DEVICES"])\n', encoding="utf-8"
    )

    def run(job, gpu):
        if job < 3:
            barrier.wait()
        if job == 4:
            raise RuntimeError("test failure")
        log = tmp / f"{job}.log"
        runner.launch(["probe.py"], gpu, log)
        assert log.read_text(encoding="utf-8").splitlines()[-1] == gpu
        return {"status": "done"}

    def report(job, gpu, seconds, result):
        results.append((job, gpu, result["status"]))

    original = os.getenv("CUDA_VISIBLE_DEVICES")
    with chdir(tmp):
        runner.schedule(range(9), gpus, run, report)
    assert os.getenv("CUDA_VISIBLE_DEVICES") == original
    assert sorted(i for i, _, _ in results) == list(range(9))
    assert {g for i, g, _ in results if i < 3} == set(gpus)
    assert [i for i, _, s in results if s == "failed"] == [4]
    print("PASS three workers, GPU isolation and simulated failure")


def check_resume(tmp, track, condition, phase):
    from gsm8k_eval import summarize
    from lora_protocol import I1_SHA256
    from prepare_gsm8k import sha256_file
    from train_ift import MODEL_REVISION

    argv = ["run_parallel.py", "--out", str(tmp), "--track", track, "--phase", phase]
    if track == "rl":
        argv.extend(["--budget", "4096"])
    with patch.object(sys, "argv", argv):
        args = runner.parse_args()
    root = tmp / phase / track
    job = (42, condition)
    folder = root / "seed-42" / condition
    calls = []
    count = 12 if phase == "pilot" else 500
    common = dict(model="fixture", revision=MODEL_REVISION,
                  split_version="fixture", train_sha256="fixture")

    def fake(cmd, gpu, log):
        calls.append(cmd[0])
        if cmd[0] != "eval_base.py":
            assert not folder.exists()
            paths = [folder]
            if track == "lora" and phase == "formal":
                paths.append(folder / "epoch-2")
            for path in paths:
                adapter = path / "adapter"
                adapter.mkdir(parents=True)
                weights = adapter / "adapter_model.safetensors"
                weights.write_bytes(b"fixture")
                runner.write(adapter / "adapter_config.json", {})
                train = dict(common, condition=condition, train_gpu_hours=.1, updates=2,
                             adapter_sha256=sha256_file(weights))
                if track == "rl":
                    assert cmd[cmd.index("--precision") + 1] == "fp32"
                    train.update(config=dict(seed=42, budget=4096, precision="fp32"), init_adapter_sha256=I1_SHA256,
                                 stop_reason="budget")
                    (path / "value_head.pt").write_bytes(b"fixture")
                else:
                    train.update(seed=42, epochs=1 if count == 12 else (3 if path == folder else 2))
                runner.write(path / "train_metrics.json", train)
            return
        path = Path(cmd[cmd.index("--adapter") + 1]).parent
        shots = int(cmd[cmd.index("--num-shots") + 1])
        if track == "lora" and phase == "formal":
            assert path.name == "epoch-2"
        mode = "dev" if count == 500 else "dev_smoke_12_batch_12"
        target = path / (mode if shots else mode + "_0shot")
        target.mkdir()
        if len(calls) == 3:
            raise InterruptedError("test interrupted eval")
        rows = [dict(id=str(i), correct=True, parsed=True, output_tokens=5,
                     finish_reason="eos", response="#### 1") for i in range(count)]
        (target / "predictions.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
        digest = runner.read(path / "train_metrics.json")["adapter_sha256"]
        runner.write(target / "metrics.json", dict(
            common, split="dev", adapter="fixture", adapter_sha256=digest, num_shots=shots,
            batch_size=12, max_new_tokens=256, do_sample=False, eval_gpu_hours=.02,
            **summarize(rows),
        ))

    def run():
        return runner.run_job(args, root, job, "0", tmp / "test.log")

    with patch.object(runner, "launch", fake):
        try:
            run()
        except InterruptedError:
            pass
        else:
            raise AssertionError("interruption not reached")
        assert run()["executed"] == ["dev_0shot" if count == 500 else "dev_smoke_12_batch_12_0shot"]
        assert run()["status"] == "skipped"
        assert len(calls) == 4
        (folder / "adapter/adapter_model.safetensors").write_bytes(b"damaged")
        try:
            run()
        except ValueError as exc:
            assert "hash mismatch" in str(exc)
        else:
            raise AssertionError("accepted damaged adapter")
    print(f"PASS {track} {phase}: eval retry, skip, hash rejection")


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        check_workers(root)
        for phase in ("pilot", "formal"):
            check_resume(root, "rl", "R1", phase)
            check_resume(root, "lora", "L2", phase)
    print("PASS parallel scheduler")


if __name__ == "__main__":
    main()
