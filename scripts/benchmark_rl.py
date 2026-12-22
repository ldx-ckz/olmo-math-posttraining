import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from run_cost import add_cost_argument


CASES = {"B1": (4, 1), "B2": (4, 2), "B3": (4, 4), "B4": (8, 4), "B5": (8, 8)}


def command(args, case):
    g, micro = CASES[case]
    cmd = [sys.executable, "-u", "scripts/train_grpo.py", "--condition", "R5",
           "--ift-root", str(args.i1_root), "--out", str(args.out / case),
           "--budget", str(args.budget), "--precision", "fp32", "--seed", str(args.seed),
           "--g", str(g), "--micro", str(micro), "--accum", "2", "--temperature", "0.7",
           "--lr", "1e-6", "--beta", "0"]
    if args.hourly_rate is not None:
        cmd.extend(["--hourly-rate", str(args.hourly_rate)])
    return cmd


def summarize(report, target, rate):
    row = {key: report[key] for key in (
        "rollout_tokens", "sampling_tokens_per_second", "rollout_tokens_per_second",
        "peak_allocated_gib", "train_seconds", "mixed_rate", "max_initial_ratio_error",
        "clip_hits", "clip_fraction", "updates", "nonzero_grad_windows",
        "zero_advantage_windows", "parameter_change_updates", "estimated_cost_cny",
    )}
    config = report["config"]
    row.update({key: config[key] for key in ("g", "micro", "seed", "precision", "budget")})
    row["passed"] = (
        report["stop_reason"] == "budget" and report["condition"] == "R5"
        and config["precision"] == "fp32" and report["base_dtype"] == "torch.float32"
        and not report["tf32_matmul"] and not report["tf32_cudnn"]
        and bool(report["adapter_sha256"]) and row["mixed_rate"] > 0
        and row["nonzero_grad_windows"] > 0 and row["parameter_change_updates"] > 0
        and row["clip_hits"] == 0 and row["max_initial_ratio_error"] < 3e-4
    )
    if target is not None:
        hours = target / row["rollout_tokens_per_second"] / 3600
        row.update(target_tokens=target, projected_r5_train_hours=hours,
                   projected_r5_cost_cny=hours * rate if rate is not None else None)
    return row


def main():
    parser = argparse.ArgumentParser(description="Single-GPU FP32 GSPO throughput pilot")
    parser.add_argument("--i1-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--target-tokens", type=int)
    parser.add_argument("--execute", action="store_true")
    add_cost_argument(parser)
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("Duplicate cases")
    if args.budget < 1 or (args.target_tokens is not None and args.target_tokens < 1):
        parser.error("Token budgets must be positive")
    if args.execute:
        args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for case in args.cases:
        cmd = command(args, case)
        print(case, shlex.join(cmd), flush=True)
        if not args.execute:
            continue
        with (args.out / f"{case}.log").open("x", encoding="utf-8") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            results[case] = {"passed": False, "exit_code": proc.returncode, "log": log.name}
        else:
            path = args.out / case / "train_metrics.json"
            results[case] = summarize(json.loads(path.read_text(encoding="utf-8")),
                                      args.target_tokens, args.hourly_rate)
        print(case, results[case], flush=True)
        (args.out / "summary.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if any(not row["passed"] for row in results.values()):
        raise SystemExit("Inspect failed cases in summary.json and the corresponding logs")


if __name__ == "__main__":
    main()
