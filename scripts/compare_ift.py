"""原论文方法：逐题单次正确率。工程适配：复用逐题预测，离线重采样。
项目研究改动：以 I1 为配对对照，分别估计题目与随机种子带来的波动。
"""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, stdev

from gsm8k_eval import behavior_metrics, summarize
from prepare_gsm8k import load_jsonl, sha256_file

CONDITIONS = ("I1", "I2", "I3", "I4")
TRAIN_MATCH_KEYS = (
    "model", "revision", "split_version", "train_sha256", "train_prompt",
    "train_limit", "examples_per_epoch", "example_exposures",
    "epochs", "seed", "micro_batch_size", "grad_accum", "updates",
    "optimizer", "learning_rate", "weight_decay", "max_grad_norm",
    "lora_rank", "lora_alpha", "lora_dropout", "target_modules",
    "trainable_params", "base_dtype", "adapter_dtype",
    "scheduler", "warmup_ratio", "planned_epochs", "gradient_checkpointing",
    "lora_initialization",
)
EVAL_MATCH_KEYS = (
    "model", "revision", "split", "split_version", "train_sha256", "dev_sha256",
    "prompt_version", "demo_ids", "max_new_tokens", "do_sample", "num_beams",
    "stop_string", "eos_token_id", "dtype", "batch_size", "num_examples",
)


def paired_accuracy(base: list[dict], variant: list[dict]) -> dict:
    base_by_id = {row["id"]: row["correct"] for row in base}
    variant_by_id = {row["id"]: row["correct"] for row in variant}

    if len(base_by_id) != len(base) or len(variant_by_id) != len(variant):
        raise ValueError("Duplicate prediction IDs")
    if not base_by_id or base_by_id.keys() != variant_by_id.keys():
        raise ValueError("Runs do not contain the same evaluation IDs")

    gained = 0
    lost = 0
    for record_id, base_correct in base_by_id.items():
        variant_correct = variant_by_id[record_id]
        if variant_correct and not base_correct:
            gained += 1
        if base_correct and not variant_correct:
            lost += 1

    return {
        "gained": gained,
        "lost": lost,
        "delta_pp": 100 * (gained - lost) / len(base_by_id),
    }


def paired_interval(paired: dict, n: int, repeats: int, seed: int) -> tuple[float, float]:
    # 按题目有放回抽 n 次。每题的正确性差只可能是 +1、-1、0。
    gained, lost = paired["gained"], paired["lost"]
    rng = random.Random(seed)
    draws = []
    for _ in range(repeats):
        sample = rng.choices((1, -1, 0), cum_weights=(gained, gained + lost, n), k=n)
        draws.append(100 * sum(sample) / n)
    draws.sort()
    tail = int(repeats * 0.025)
    return draws[tail], draws[-tail - 1]


def require_match(
    reference: dict, candidate: dict, keys: tuple[str, ...], label: str
) -> None:
    for key in keys:
        if candidate[key] != reference[key]:
            raise ValueError(f"{label}: mismatch in {key}")


def load_run(run_dir: Path, eval_dir_name: str, condition: str) -> dict:
    train = json.loads(
        (run_dir / "train_metrics.json").read_text(encoding="utf-8"))
    eval_dir = run_dir / eval_dir_name
    evaluation = json.loads(
        (eval_dir / "metrics.json").read_text(encoding="utf-8"))
    predictions = load_jsonl(eval_dir / "predictions.jsonl")

    if train["condition"] != condition:
        raise ValueError(f"{run_dir}: expected condition {condition}")
    if evaluation["split"] != "dev" or not evaluation.get("adapter"):
        raise ValueError(f"{run_dir}: expected an adapter evaluation on dev")
    # 第四、五课历史报告的固定设置。
    train.setdefault("scheduler", "constant")
    train.setdefault("warmup_ratio", 0.0)
    train.setdefault("planned_epochs", train["epochs"])
    train.setdefault("gradient_checkpointing", True)
    train.setdefault("lora_initialization", "peft_default_kaiming_uniform_A_zero_B")
    digest = train.get("adapter_sha256")
    if digest is None and evaluation.get("adapter_sha256") is not None:
        # 用新版评估器重评旧 adapter 时，只能核对当前文件，不能回填历史训练报告。
        digest = sha256_file(run_dir / "adapter/adapter_model.safetensors")
    if digest != evaluation.get("adapter_sha256"):
        raise ValueError(f"{run_dir}: adapter fingerprint mismatch")

    require_match(
        train,
        evaluation,
        ("model", "revision", "split_version", "train_sha256"),
        condition,
    )
    calculated = summarize(predictions)
    require_match(calculated, evaluation, tuple(calculated), condition)
    behavior = behavior_metrics(predictions)
    require_match(behavior, evaluation, tuple(behavior.keys() & evaluation.keys()), condition)
    evaluation.update(behavior)
    return {"train": train, "eval": evaluation, "predictions": predictions}


def check_token_budgets(runs: dict) -> None:
    baseline = runs["I1"]["train"]
    full_sequence = runs["I4"]["train"]

    if full_sequence["input_tokens"] != baseline["input_tokens"]:
        raise ValueError("I1 and I4 must have the same input token count")
    if full_sequence["supervised_tokens"] <= baseline["supervised_tokens"]:
        raise ValueError("I4 must supervise more tokens than I1")

    for condition in ("I2", "I3"):
        if runs[condition]["train"]["supervised_tokens"] >= baseline["supervised_tokens"]:
            raise ValueError(
                f"{condition} must supervise fewer tokens than I1")


def compare_seed(runs: dict, args: argparse.Namespace) -> dict:
    baseline = runs["I1"]
    for condition in CONDITIONS[1:]:
        run = runs[condition]
        require_match(baseline["train"], run["train"],
                      TRAIN_MATCH_KEYS, condition)
        require_match(baseline["eval"], run["eval"],
                      EVAL_MATCH_KEYS, condition)
    check_token_budgets(runs)

    n = baseline["eval"]["num_examples"]
    print(f"seed={baseline['train']['seed']}  {baseline['eval']['prompt_version']}  dev={n}")
    print("| 组别 | 正确率 | 解析率 | 截断率 | 标注率 | 平均输出 | 错转对 | 对转错 | "
          "相对 I1（百分点） | 95% CI | 输入 token | 监督 token | 训练 GPU 小时 | 评估 GPU 小时 |")
    print("|" + "---|" * 14)
    rows = {}
    for condition, run in runs.items():
        train = run["train"]
        evaluation = run["eval"]
        paired = paired_accuracy(baseline["predictions"], run["predictions"])
        lo, hi = paired_interval(paired, n, args.bootstrap, args.bootstrap_seed)
        rows[condition] = {
            "train": train, "eval": evaluation, **paired, "ci95_pp": [lo, hi],
        }
        print(
            f"| {condition} | {evaluation['accuracy']:.2%} | "
            f"{evaluation['parse_rate']:.2%} | {evaluation['truncation_rate']:.2%} | "
            f"{evaluation['annotation_rate']:.2%} | {evaluation['avg_output_tokens']:.2f} | "
            f"{paired['gained']} | {paired['lost']} | {paired['delta_pp']:+.2f} | [{lo:.2f}, {hi:.2f}] | "
            f"{train['input_tokens']:,} | {train['supervised_tokens']:,} | "
            f"{train['train_gpu_hours']:.4f} | {evaluation['eval_gpu_hours']:.4f} |"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    for condition in CONDITIONS:
        parser.add_argument(f"--{condition.lower()}", type=Path, nargs="+", required=True)
    parser.add_argument("--eval-dir", default="dev")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--billed-cost-cny", type=float, help="Actual invoice total for these runs")
    args = parser.parse_args()
    if args.bootstrap < 40:
        parser.error("Use at least 40 bootstrap replicates")
    if args.billed_cost_cny is not None:
        if not math.isfinite(args.billed_cost_cny) or args.billed_cost_cny < 0:
            parser.error("Invalid billed cost")
        if args.report is None:
            parser.error("--billed-cost-cny requires --report")

    by_seed = {}
    for condition in CONDITIONS:
        for path in getattr(args, condition.lower()):
            run = load_run(path, args.eval_dir, condition)
            seed = run["train"]["seed"]
            runs = by_seed.setdefault(seed, {})
            if condition in runs:
                raise ValueError(f"Duplicate {condition} for seed {seed}")
            runs[condition] = run

    per_seed = {}
    reference = None
    fixed = tuple(key for key in TRAIN_MATCH_KEYS if key != "seed")
    for seed, runs in sorted(by_seed.items()):
        if set(runs) != set(CONDITIONS):
            raise ValueError(f"Incomplete paired conditions for seed {seed}")
        baseline = runs["I1"]
        if reference is None:
            reference = baseline
        else:
            require_match(reference["train"], baseline["train"], fixed, str(seed))
            require_match(reference["eval"], baseline["eval"], EVAL_MATCH_KEYS, str(seed))
            paired_accuracy(reference["predictions"], baseline["predictions"])
        per_seed[seed] = compare_seed(runs, args)

    summary = {}
    if len(per_seed) > 1:
        for condition in CONDITIONS:
            accuracies = [100 * rows[condition]["eval"]["accuracy"] for rows in per_seed.values()]
            deltas = [rows[condition]["delta_pp"] for rows in per_seed.values()]
            summary[condition] = {
                "accuracy_mean_percent": mean(accuracies), "accuracy_sd_pp": stdev(accuracies),
                "delta_mean_pp": mean(deltas), "delta_sd_pp": stdev(deltas),
            }
            print(f"{condition} across {len(per_seed)} seeds: accuracy (%) "
                  f"{mean(accuracies):.2f} ± {stdev(accuracies):.2f}, "
                  f"delta (pp) {mean(deltas):+.2f} ± {stdev(deltas):.2f}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        report = {"bootstrap": args.bootstrap, "bootstrap_seed": args.bootstrap_seed,
                  "billed_cost_cny": args.billed_cost_cny,
                  "per_seed": per_seed, "across_seeds": summary}
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
