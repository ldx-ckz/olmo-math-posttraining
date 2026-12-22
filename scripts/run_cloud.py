import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from lora_protocol import LORA_CONDITIONS, MATCHED_EPOCH, SHARED_I1_SEED
from train_ift import MODEL_REVISION
from compare_rl import CONDITIONS


def checkpoint(root, seed, condition, pilot):
    path = root / f"seed-{seed}" / condition
    if pilot or condition.startswith("R") or (condition == "L1" and seed == SHARED_I1_SEED):
        return path
    return path / f"epoch-{MATCHED_EPOCH}"


def commands(args):
    pilot = args.phase == "pilot"
    root = args.out / ("pilot" if pilot else "formal") / args.track
    lora = args.track == "lora"
    conditions = LORA_CONDITIONS if lora else CONDITIONS
    cost = [] if args.hourly_rate is None else ["--hourly-rate", args.hourly_rate]
    if args.phase == "compare":
        for shots in (2, 0):
            cmd = [f"compare_{args.track}.py", "--num-shots", shots,
                   "--report", root / f"paired-{shots}shot.json"]
            if lora:
                for c in conditions:
                    cmd.extend([f"--{c.lower()}", *(checkpoint(root, s, c, False) for s in args.seeds)])
            else:
                cmd.extend(["--root", root, "--i1-root", args.i1_root, "--seeds", *args.seeds])
            yield cmd
        return

    for seed in args.seeds:
        for c in args.conditions or conditions:
            out = root / f"seed-{seed}" / c
            selected = checkpoint(root, seed, c, pilot)
            shared = c == "L1" and seed == SHARED_I1_SEED
            if args.phase in ("pilot", "train"):
                common = ["--condition", c, "--seed", seed, *cost]
                if lora:
                    cmd = ["train_lora.py", *common, "--output-dir", out]
                    if shared:
                        cmd.extend(["--i1-root", args.i1_root])
                    elif pilot:
                        cmd.extend(["--limit", 32, "--epochs", 1])
                else:
                    cmd = ["train_grpo.py", *common, "--out", out, "--ift-root", args.i1_root,
                           "--precision", args.precision,
                           "--budget", args.budget, "--g", args.g, "--micro", args.micro,
                           "--accum", args.accum, "--temperature", 0.7, "--lr", args.lr,
                           "--beta", args.r2_beta if c == "R2" else 0]
                    if c == "R1":
                        cmd.extend(["--ppo-epochs", args.ppo_epochs])
                yield cmd
            if shared or args.phase == "train":
                continue
            for shots in (2, 0):
                cmd = ["eval_base.py", "--revision", MODEL_REVISION, "--adapter", selected / "adapter",
                       "--batch-size", 12, "--num-shots", shots, *cost]
                if pilot:
                    cmd.extend(["--limit", 12])
                yield cmd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("track", choices=("lora", "rl"))
    parser.add_argument("phase", choices=("pilot", "train", "eval", "compare"))
    parser.add_argument("--i1-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--r2-beta", type=float, default=.04)
    parser.add_argument("--g", type=int, default=4)
    parser.add_argument("--micro", type=int, default=1)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--hourly-rate", type=float)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    allowed = LORA_CONDITIONS if args.track == "lora" else CONDITIONS
    if args.conditions and (args.phase == "compare" or not set(args.conditions) <= set(allowed)):
        parser.error("Choose conditions from the selected track, compare requires all six")
    for values in (args.seeds, args.conditions or []):
        if len(set(values)) != len(values):
            parser.error("Duplicate seed or condition")
    if args.track == "rl" and args.phase in ("pilot", "train"):
        if args.phase == "pilot" and args.budget is None:
            args.budget = 4096
        if not args.budget or args.budget < 1:
            parser.error("Set an explicit positive --budget for formal RL")
    if args.track == "lora" and args.budget is not None:
        parser.error("LoRA training uses epoch budgets")
    for script, *options in commands(args):
        cmd = [sys.executable, "-u", f"scripts/{script}", *map(str, options)]
        print(shlex.join(cmd), flush=True)
        if args.execute:
            if script == "eval_base.py":
                path = Path(cmd[cmd.index("--adapter") + 1]).parent
                metrics = json.loads((path / "train_metrics.json").read_text(encoding="utf-8"))
                if not metrics.get("adapter_sha256"):
                    raise RuntimeError(f"No trained adapter at {path}, inspect groups.jsonl")
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
