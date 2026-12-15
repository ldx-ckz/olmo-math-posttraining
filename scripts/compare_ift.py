import argparse
import json
from pathlib import Path

from gsm8k_eval import summarize
from prepare_gsm8k import load_jsonl

CONDITIONS = ("I1", "I2", "I3", "I4")
TRAIN_MATCH_KEYS = (
    "model", "revision", "split_version", "train_sha256", "train_prompt",
    "train_limit", "examples_per_epoch", "example_exposures",
    "epochs", "seed", "micro_batch_size", "grad_accum", "updates",
    "optimizer", "learning_rate", "weight_decay", "max_grad_norm",
    "lora_rank", "lora_alpha", "lora_dropout", "target_modules",
    "trainable_params", "base_dtype", "adapter_dtype",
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
        "delta_pp": 100*(gained-lost)/len(base_by_id)
    }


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

    require_match(
        train,
        evaluation,
        ("model", "revision", "split_version", "train_sha256"),
        condition,
    )
    calculated = summarize(predictions)
    require_match(calculated, evaluation, tuple(calculated), condition)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    for condition in CONDITIONS:
        parser.add_argument(f"--{condition.lower()}", type=Path, required=True)
    parser.add_argument("--eval-dir", default="dev")
    args = parser.parse_args()

    runs = {
        condition: load_run(
            getattr(args, condition.lower()), args.eval_dir, condition
        )
        for condition in CONDITIONS
    }
    baseline = runs["I1"]
    for condition in CONDITIONS[1:]:
        run = runs[condition]
        require_match(baseline["train"], run["train"],
                      TRAIN_MATCH_KEYS, condition)
        require_match(baseline["eval"], run["eval"],
                      EVAL_MATCH_KEYS, condition)
    check_token_budgets(runs)

    print(
        f"Each condition evaluated {baseline['eval']['num_examples']} dev questions.")
    print(
        "| 组别 | 正确率 | 解析率 | 截断率 | 平均输出 token | "
        "由错变对 | 由对变错 | 相对 I1（百分点） | "
        "输入 token | 监督 token | 训练 GPU 小时 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for condition, run in runs.items():
        train = run["train"]
        evaluation = run["eval"]
        paired = paired_accuracy(baseline["predictions"], run["predictions"])
        print(
            f"| {condition} | {evaluation['accuracy']:.2%} | "
            f"{evaluation['parse_rate']:.2%} | {evaluation['truncation_rate']:.2%} | "
            f"{evaluation['avg_output_tokens']:.2f} | "
            f"{paired['gained']} | {paired['lost']} | {paired['delta_pp']:+.2f} | "
            f"{train['input_tokens']:,} | {train['supervised_tokens']:,} | "
            f"{train['train_gpu_hours']:.4f} |"
        )


if __name__ == "__main__":
    main()
