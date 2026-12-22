import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from types import SimpleNamespace
from uuid import uuid4


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def devices(indices, count, visible):
    selected = list(range(count)) if indices is None else indices
    if not selected or min(selected) < 0 or max(selected) >= count:
        raise ValueError(f"Requested {selected}, visible GPU count is {count}")
    labels = [str(i) for i in range(count)] if visible is None else [
        item.strip() for item in visible.split(",")
    ]
    result = [labels[i] for i in selected]
    if len(set(result)) != len(result) or not all(result):
        raise ValueError("Invalid or duplicate GPU assignment")
    return result


def schedule(jobs, gpus, run, report):
    pending = Queue()
    for job in jobs:
        pending.put(job)

    def worker(gpu):
        while True:
            try:
                job = pending.get_nowait()
            except Empty:
                return
            start = time.monotonic()
            print(f"[{gpu}] START {job}", flush=True)
            try:
                result = run(job, gpu)
            except Exception:
                result = {"status": "failed", "error": traceback.format_exc()}
            report(job, gpu, time.monotonic() - start, result)
            print(f"[{gpu}] {result['status']} {job}", flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker, gpus))


def plan(args, seed, condition):
    from run_cloud import commands

    phases = ["pilot"] if args.phase == "pilot" else ["train", "eval"]
    for phase in phases:
        config = SimpleNamespace(**vars(args))
        config.phase = phase
        config.seeds = [seed]
        config.conditions = [condition]
        for cmd in commands(config):
            yield list(map(str, cmd))


def launch(cmd, gpu, log):
    args = [sys.executable, "-u", "scripts/" + cmd[0], *cmd[1:]]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    with log.open("a", encoding="utf-8") as f:
        print(shlex.join(args), file=f, flush=True)
        subprocess.run(args, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def verify_train(args, path, seed, condition):
    from prepare_gsm8k import sha256_file
    from lora_protocol import I1_SHA256, PLANNED_EPOCHS
    from train_ift import MODEL_REVISION

    result = read(path / "train_metrics.json")
    if result["condition"] != condition or result["revision"] != MODEL_REVISION:
        raise ValueError(f"Wrong training condition or revision in {path}")
    if not result["updates"] or not result["adapter_sha256"]:
        raise ValueError(f"No updates in {path}, inspect groups.jsonl")
    if args.track == "rl":
        config = result["config"]
        if config["precision"] != args.precision:
            raise ValueError("RL precision mismatch")
        if config["seed"] != seed or result["init_adapter_sha256"] != I1_SHA256:
            raise ValueError("RL seed or I1 mismatch")
        if result["stop_reason"] != "budget" or config["budget"] != args.budget:
            raise ValueError("RL budget mismatch")
    else:
        epochs = 1 if args.phase == "pilot" else PLANNED_EPOCHS
        if result["seed"] != seed or result["epochs"] != epochs:
            raise ValueError("LoRA seed or final epoch mismatch")
    adapter = path / "adapter"
    if sha256_file(adapter / "adapter_model.safetensors") != result["adapter_sha256"]:
        raise ValueError(f"Adapter hash mismatch in {path}")
    read(adapter / "adapter_config.json")
    if condition == "R1" and not (path / "value_head.pt").is_file():
        raise ValueError("Missing PPO value head")
    return result["train_gpu_hours"]


def run_job(args, root, job, gpu, log):
    from compare_ift import load_run
    from compare_rl import load_checkpoint
    from eval_base import evaluation_name
    from lora_protocol import SHARED_I1_SEED, load_shared_l1, SFT_DEFAULTS, PLANNED_EPOCHS
    from prepare_gsm8k import sha256_file
    from run_cloud import checkpoint

    seed, condition = job
    folder = root / f"seed-{seed}" / condition
    folder.parent.mkdir(parents=True, exist_ok=True)
    pilot = args.phase == "pilot"
    selected = checkpoint(root, seed, condition, pilot)
    shared = condition == "L1" and seed == SHARED_I1_SEED
    signature = folder.parent / f".{condition}.plan.json"
    steps = list(plan(args, seed, condition))
    if signature.exists():
        if read(signature) != steps:
            raise ValueError(f"Changed settings for {folder}, choose a new --out")
    elif folder.exists():
        raise ValueError(f"Existing unmanaged output: {folder}. Choose another --out")
    else:
        write(signature, steps)

    executed = []
    hours = 0.
    marker = "l1_reference.json" if shared else "train_metrics.json"
    if not (folder / marker).is_file():
        if folder.exists():
            folder.rename(folder.with_name(f"{condition}.partial-{uuid4().hex}"))
        launch(steps[0], gpu, log)
        executed.append("train")
    if shared:
        expected = load_shared_l1(args.i1_root, read(Path("splits/gsm8k-v1.json")),
                                  SimpleNamespace(epochs=PLANNED_EPOCHS, **SFT_DEFAULTS))
        if read(folder / marker) != expected:
            raise ValueError("Shared I1 reference mismatch")
    else:
        training_hours = verify_train(args, folder, seed, condition)
        if executed:
            hours += training_hours
        digest = sha256_file(selected / "adapter/adapter_model.safetensors")
        if digest != read(selected / "train_metrics.json")["adapter_sha256"]:
            raise ValueError(f"Selected checkpoint mismatch: {selected}")
        for cmd in steps[1:]:
            shots = int(cmd[cmd.index("--num-shots") + 1])
            mode = evaluation_name(SimpleNamespace(
                limit=12 if pilot else None, batch_size=12, num_shots=shots, max_new_tokens=256,
            ))
            target = selected / mode
            fresh = not (target / "metrics.json").is_file()
            if fresh:
                if target.exists():
                    target.rename(target.with_name(f"{mode}.partial-{uuid4().hex}"))
                launch(cmd, gpu, log)
                executed.append(mode)
            if args.track == "rl":
                _, metrics, predictions = load_checkpoint(selected, mode, condition)
            else:
                run = load_run(selected, mode, condition)
                metrics, predictions = run["eval"], run["predictions"]
            if (metrics["num_examples"] != (12 if pilot else 500)
                    or metrics["num_shots"] != shots or metrics["batch_size"] != 12
                    or metrics["max_new_tokens"] != 256 or metrics["do_sample"]
                    or len({r["id"] for r in predictions}) != metrics["num_examples"]):
                raise ValueError(f"Invalid evaluation: {target}")
            if fresh:
                hours += metrics["eval_gpu_hours"]
    return {"status": "done" if executed else "skipped", "executed": executed,
            "new_loop_gpu_hours": hours}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=("lora", "rl"), required=True)
    parser.add_argument("--phase", choices=("pilot", "formal"), default="pilot")
    parser.add_argument("--gpus", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--i1-root", type=Path, default=Path("i1"))
    parser.add_argument("--out", type=Path, default=Path("outputs/parallel"))
    parser.add_argument("--budget", type=int)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--g", type=int, default=4)
    parser.add_argument("--micro", type=int, default=1)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--r2-beta", type=float, default=.04)
    parser.add_argument("--hourly-rate", type=float)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    args.i1_root = args.i1_root.resolve()
    args.out = args.out.resolve()
    prefix = "L" if args.track == "lora" else "R"
    args.all_conditions = [prefix + str(i) for i in range(1, 7)]
    args.conditions = args.conditions or args.all_conditions
    if not set(args.conditions) <= set(args.all_conditions):
        parser.error("Invalid condition for track")
    for group in (args.gpus or [], args.seeds, args.conditions):
        if len(set(group)) != len(group):
            parser.error("Duplicate GPU, seed or condition")
    if args.track == "rl":
        if args.phase == "pilot" and args.budget is None:
            args.budget = 4096
        if not args.budget or min(args.budget, args.micro, args.accum, args.ppo_epochs) < 1:
            parser.error("Positive budget, micro, accum and epochs required")
        if args.g < 2 or args.lr <= 0 or args.r2_beta < 0:
            parser.error("Invalid G, learning rate or beta")
    elif args.budget is not None:
        parser.error("LoRA uses epoch budgets")
    return args


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    args = parse_args()
    jobs = [(seed, c) for seed in args.seeds for c in args.conditions]
    if not args.execute:
        for job in jobs:
            for cmd in plan(args, *job):
                print(shlex.join([sys.executable, "-u", "scripts/" + cmd[0], *cmd[1:]]))
        return

    import fcntl
    import torch
    from threading import Lock
    from run_cloud import commands

    gpus = devices(args.gpus, torch.cuda.device_count(), os.getenv("CUDA_VISIBLE_DEVICES"))
    root = args.out / args.phase / args.track
    root.mkdir(parents=True, exist_ok=True)
    logs = root / "logs" / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8])
    logs.mkdir(parents=True)
    print(f"GPU slots: {gpus}, logs: {logs}", flush=True)
    start = time.monotonic()
    summary = {"jobs": {}, "busy_seconds": dict.fromkeys(gpus, 0.), "comparison": "pending"}
    mutex = Lock()

    def run(job, gpu):
        seed, condition = job
        return run_job(args, root, job, gpu, logs / f"{seed}-{condition}.log")

    def save():
        summary["elapsed_seconds"] = time.monotonic() - start
        summary["new_loop_gpu_hours"] = sum(
            job.get("new_loop_gpu_hours", 0.) for job in summary["jobs"].values()
        )
        summary["worker_gpu_hours"] = sum(summary["busy_seconds"].values()) / 3600
        summary["allocated_gpu_hours"] = len(gpus) * summary["elapsed_seconds"] / 3600
        write(logs / "summary.json", summary)

    def report(job, gpu, seconds, result):
        with mutex:
            summary["jobs"][f"{job[0]}-{job[1]}"] = dict(result, gpu=gpu, seconds=seconds)
            summary["busy_seconds"][gpu] += seconds
            save()
            if result["status"] == "failed":
                print(result["error"], file=sys.stderr, flush=True)

    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        schedule(jobs, gpus, run, report)
        if any(r["status"] == "failed" for r in summary["jobs"].values()):
            summary["comparison"] = "blocked"
            save()
            raise SystemExit(f"Failed jobs: inspect {logs}/summary.json")
        if args.phase == "formal" and set(args.conditions) == set(args.all_conditions):
            options = SimpleNamespace(**vars(args))
            options.phase = "compare"
            try:
                for cmd in commands(options):
                    launch(list(map(str, cmd)), "", logs / "compare.log")
            except Exception:
                summary["comparison"] = "failed"
                save()
                raise
            summary["comparison"] = "done"
        else:
            summary["comparison"] = "not_requested"
        save()
        print(logs / "summary.json")


if __name__ == "__main__":
    main()
