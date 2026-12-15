import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import peft
import torch
import transformers
import ast
import operator
import re
from peft import PeftConfig, PeftModel
from transformers import StopStringCriteria

from eval_base import (
    MODEL_NAME,
    MAX_NEW_TOKENS,
    STOP_STRING,
    build_prompt,
    generate_batch,
    load_model,
)
from run_cost import add_cost_argument, wall_metrics
from gsm8k_eval import score_response
from prepare_gsm8k import sha256_file

from train_ift import (
    MODEL_REVISION,
    load_train_split,
)


def compute_reward(response: str, reference: str) -> dict:
    score = score_response(response, reference)
    reward = int(score["correct"])
    return {
        **score,
        "reward": reward
    }


def classify_group(rewards: list[int]) -> str:
    if not rewards:
        raise ValueError("Empty reward group")
    if any(reward not in (0, 1) for reward in rewards):
        raise ValueError("Rewards must be binary")
    correct_count = sum(rewards)

    if correct_count == 0:
        return "all_wrong"
    if correct_count == len(rewards):
        return "all_correct"
    return "mixed"


def rollout_group(model, tokenizer, record: dict, stop_string, group_size: int,
                  temperature: float,) -> list[dict]:
    prompt = build_prompt(
        record["question"],
        demonstrations=[],
    )

    prompts = [prompt] * group_size

    generations = generate_batch(model, tokenizer, prompts,
                                 stop_string, temperature=temperature,)

    candidates = []

    for sample_id, generation in enumerate(generations):
        reward_info = compute_reward(
            generation["response"],
            record["answer"],
        )

        candidate = {
            "id": record["id"],
            "sample_id": sample_id,
            "question": record["question"],
            **generation,
            **reward_info,
        }

        candidates.append(candidate)

    return candidates


BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def arithmetic(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](arithmetic(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        return BINARY[type(node.op)](arithmetic(node.left), arithmetic(node.right))
    raise ValueError("Unsupported arithmetic")


def check_equation(equation: str) -> bool:
    if len(equation) > 256 or equation.count("=") != 1:
        return False
    left, right = (s.strip() for s in equation.split("="))
    if not re.fullmatch(r"[0-9.+*/() \t-]+", left):
        return False
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", right):
        return False
    try:
        value = arithmetic(ast.parse(left, mode="eval").body)
        expected = float(right)
    except (ArithmeticError, SyntaxError, ValueError, RecursionError):
        return False
    return math.isfinite(value) and abs(value - expected) < 1e-3


def equation_key(response: str) -> tuple[str, ...] | None:
    equations = re.findall(r"<<([^<>]*)>>", response)
    if response.count("<<") != len(equations) or response.count(">>") != len(equations):
        return None
    if not all(check_equation(eq) for eq in equations):
        return None
    return tuple("".join(eq.split()) for eq in equations)


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + int(char_a != char_b),
            ))
        previous = current
    return previous[-1]


def screen(candidate: dict) -> str:
    if not candidate["reward"]:
        return "answer_failed"
    if candidate["finish_reason"] == "length":
        return "truncated_correct"
    key = equation_key(candidate["response"])
    if key is None:
        return "equation_failed"
    return "verified_equations" if key else "no_equations"


def select_rft_candidates(candidates: list[dict]) -> list[dict]:
    if len({c["id"] for c in candidates}) > 1:
        raise ValueError("Expected a single question")
    chosen = {}
    for c in candidates:
        if screen(c) not in ("verified_equations", "no_equations"):
            continue
        key = equation_key(c["response"])
        if key in chosen:
            old = chosen[key]
            if old["response"] == c["response"]:
                continue
            others = [v["response"] for k, v in chosen.items() if k != key]
            old_sum = sum(edit_distance(
                old["response"], ref) for ref in others)
            new_sum = sum(edit_distance(c["response"], ref) for ref in others)
            if new_sum <= old_sum:
                continue
        chosen[key] = c
    return [
        {"id": c["id"], "sample_id": c["sample_id"],
         "question": c["question"], "answer": c["response"].strip()}
        for c in chosen.values()
    ]


def count_group(group: list[dict], selected: list[dict]) -> Counter:
    rewards = [c["reward"] for c in group]
    counts = Counter(screen(c) for c in group)
    counts[classify_group(rewards)] += 1
    counts.update({
        "questions": 1,
        "candidates": len(group),
        "correct": sum(rewards),
        "parsed": sum(c["parsed"] for c in group),
        "truncated": sum(c["finish_reason"] == "length" for c in group),
        "rollout_tokens": sum(c["output_tokens"] for c in group),
        "covered": int(bool(selected)),
        "selected": len(selected),
        "annotated_paths": sum(bool(equation_key(c["answer"])) for c in selected),
    })
    return counts


def summarize_rollouts(counts: Counter) -> dict:
    n, b = counts["candidates"], counts["questions"]
    return {
        "num_questions": b, "num_candidates": n,
        "correct_count": counts["correct"],
        "candidate_accuracy": counts["correct"] / n,
        "parse_rate": counts["parsed"] / n,
        "truncation_rate": counts["truncated"] / n,
        "all_wrong_rate": counts["all_wrong"] / b,
        "all_correct_rate": counts["all_correct"] / b,
        "mixed_rate": counts["mixed"] / b,
        "truncated_correct": counts["truncated_correct"],
        "equation_failed": counts["equation_failed"],
        "no_equations": counts["no_equations"],
        "verified_equations": counts["verified_equations"],
        "num_selected": counts["selected"],
        "selection_rate": counts["selected"] / n,
        "covered_questions": counts["covered"],
        "coverage_rate": counts["covered"] / b,
        "annotated_paths_per_question": counts["annotated_paths"] / b,
        "rollout_tokens": counts["rollout_tokens"],
        "avg_output_tokens": counts["rollout_tokens"] / n,
    }


def load_rollout_model(adapter: Path, manifest: dict, limit: int | None):
    train = json.loads(
        (adapter.parent / "train_metrics.json").read_text(encoding="utf-8"))
    config = PeftConfig.from_pretrained(adapter)
    if train["condition"] != "I1" or train["train_sha256"] != manifest["train_sha256"]:
        raise ValueError("Expected an I1 checkpoint from this train split")
    if (config.base_model_name_or_path, config.revision) != (MODEL_NAME, MODEL_REVISION):
        raise ValueError("Wrong base model or revision")
    if limit in (None, manifest["train_count"]) and train["examples_per_epoch"] != manifest["train_count"]:
        raise ValueError("Full rollout requires a full I1 checkpoint")
    digest = sha256_file(adapter / "adapter_model.safetensors")
    if train.get("adapter_sha256", digest) != digest:
        raise ValueError("Wrong adapter weights")

    model, tokenizer = load_model(MODEL_REVISION)
    model = PeftModel.from_pretrained(
        model, adapter, is_trainable=False).eval()
    return model, tokenizer, digest


def sample_question(model, tokenizer, record, stop, args):
    group = []
    for start in range(0, args.group_size, args.sample_batch_size):
        size = min(args.sample_batch_size, args.group_size - start)
        chunk = rollout_group(model, tokenizer, record,
                              stop, size, args.temperature)
        if len(chunk) != size:
            raise ValueError("Missing generations")
        for c in chunk:
            c["sample_id"] = len(group)
            c["screen"] = screen(c)
            group.append(c)
    return group


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--sample-batch-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    add_cost_argument(parser)
    args = parser.parse_args()
    if args.group_size < 2 or args.sample_batch_size < 1:
        parser.error("Invalid group size or sample batch size")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("Expected a positive finite temperature")
    return args


def write_rows(file, rows):
    for row in rows:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
    file.flush()


def main():
    wall_start = time.perf_counter()
    args = parse_args()
    records, manifest = load_train_split(args.limit)
    model, tokenizer, digest = load_rollout_model(
        args.adapter, manifest, args.limit)
    stop = StopStringCriteria(tokenizer, [STOP_STRING])
    torch.manual_seed(args.seed)

    sizes = [g for g in (4, 8, 16, 32) if g <
             args.group_size] + [args.group_size]
    totals = {g: Counter() for g in sizes}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with (
        (out / "candidates.jsonl").open("w", encoding="utf-8", newline="\n") as raw,
        (out / "selected.jsonl").open("w", encoding="utf-8", newline="\n") as kept,
    ):
        for i, record in enumerate(records, 1):
            group = sample_question(model, tokenizer, record, stop, args)
            write_rows(raw, group)
            for g in sizes:
                prefix = group[:g]
                selected = select_rft_candidates(prefix)
                totals[g].update(count_group(prefix, selected))
                if g == args.group_size:
                    write_rows(kept, selected)
            if i % 10 == 0 or args.limit is not None:
                print(i, [c["reward"] for c in group],
                      "selected", len(selected), flush=True)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    report = {
        "model": MODEL_NAME, "revision": MODEL_REVISION,
        "adapter": str(args.adapter), "adapter_sha256": digest,
        "split": "train", "split_version": manifest["split_version"],
        "train_sha256": manifest["train_sha256"], "limit": args.limit,
        "prompt_version": "gsm8k-0shot-v1", "seed": args.seed,
        "group_size": args.group_size, "sample_batch_size": args.sample_batch_size,
        "temperature": args.temperature, "do_sample": True, "top_p": 1.0, "top_k": 0,
        "max_new_tokens": MAX_NEW_TOKENS, "stop_string": STOP_STRING,
        "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
        "transformers_version": transformers.__version__, "peft_version": peft.__version__,
        "rollout_seconds": elapsed, "rollout_gpu_hours": elapsed / 3600,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "prefixes": {g: summarize_rollouts(totals[g]) for g in sizes},
        **summarize_rollouts(totals[args.group_size]),
        **wall_metrics(wall_start, args.hourly_rate),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (out / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
