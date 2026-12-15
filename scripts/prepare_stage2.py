"""原论文方法：筛选正确且具有不同计算路径的自产解答。
工程适配：复用 IFT 编码和答案核验，按实际监督 token 计数。
项目研究改动：为自产解答配同题人工解答，补齐较小的监督预算。
"""

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from eval_base import MODEL_NAME
from gsm8k_eval import score_response
from ift_data import encode_example
from prepare_gsm8k import load_jsonl, sha256_file
from rollout_rft import equation_key
from train_ift import MODEL_REVISION, load_train_split


def build_paired_records(train_records: list[dict], selected: list[dict]) -> tuple[list[dict], list[dict]]:
    if not selected:
        raise ValueError("No selected RFT candidates")
    train_by_id = {record["id"]: record for record in train_records}
    human_records = []
    generated_records = []

    seen = set()

    for candidate in selected:
        record_id = candidate["id"]

        if record_id not in train_by_id:
            raise ValueError(f"Unknown train ID: {record_id}")

        reference = train_by_id[record_id]

        if candidate["question"] != reference["question"]:
            raise ValueError(f"Question mismatch: {record_id}")

        score = score_response(candidate["answer"], reference["answer"])
        if not score["correct"]:
            raise ValueError(
                f"Incorrect selected answer: {record_id}"
            )
        equations = equation_key(candidate["answer"])

        if equations is None:
            raise ValueError(
                f"Invalid equations: {record_id}"
            )
        key = (record_id, equations)
        if key in seen:
            raise ValueError(
                f"Duplicate reasoning path: {record_id}"
            )
        seen.add(key)
        human_records.append({
            "id": record_id,
            "question": reference["question"],
            "answer": reference["answer"],
        })
        generated_records.append({
            "id": record_id,
            "sample_id": candidate["sample_id"],
            "question": candidate["question"],
            "answer": candidate["answer"],
        })
    return human_records, generated_records


def response_lengths(records: list[dict], tokenizer,) -> list[int]:

    lengths = []

    for record in records:
        example = encode_example(
            record,
            tokenizer,
            variant="I1",
        )

        lengths.append(example["response_length"])

    return lengths


def match_token_budget(records: list[dict], lengths: list[int], target_tokens: int, seed: int,) -> tuple[list[dict], int]:
    if not records or len(records) != len(lengths):
        raise ValueError("Invalid records or lengths")
    if any(length <= 0 for length in lengths):
        raise ValueError("Token lengths must be positive")

    rng = random.Random(seed)
    matched = records.copy()
    current_tokens = sum(lengths)

    if current_tokens > target_tokens:
        raise ValueError("Target is smaller than initial budget")

    indices = list(range(len(records)))
    while current_tokens < target_tokens:
        rng.shuffle(indices)

        for index in indices:
            length = lengths[index]
            next_tokens = current_tokens+length
            current_error = abs(target_tokens - current_tokens)
            next_error = abs(target_tokens - next_tokens)
            if next_error >= current_error:
                return matched, current_tokens
            matched.append(records[index])
            current_tokens = next_tokens
            if current_tokens >= target_tokens:
                return matched, current_tokens

    return matched, current_tokens


def build_stage2_datasets(train_records: list[dict], selected: list[dict],
                          tokenizer, seed: int) -> tuple[list[dict], list[dict], dict]:
    human, generated = build_paired_records(train_records, selected)

    human_lengths = response_lengths(
        human,
        tokenizer,
    )

    generated_lengths = response_lengths(
        generated,
        tokenizer,
    )

    target_tokens = max(
        sum(human_lengths),
        sum(generated_lengths),
    )
    i5, i5_tokens = match_token_budget(
        human,
        human_lengths,
        target_tokens,
        seed,
    )
    i6, i6_tokens = match_token_budget(
        generated,
        generated_lengths,
        target_tokens,
        seed,
    )
    i5_ids = {record["id"] for record in i5}
    i6_ids = {record["id"] for record in i6}
    if i5_ids != i6_ids:
        raise ValueError("Question coverage mismatch")
    metrics = {
        "seed": seed,
        "covered_questions": len(i5_ids),
        "selected_paths": len(selected),
        "target_tokens": target_tokens,
        "i5_original_tokens": sum(human_lengths),
        "i6_original_tokens": sum(generated_lengths),
        "i5_examples": len(i5),
        "i6_examples": len(i6),
        "i5_repeated": len(i5) - len(human),
        "i6_repeated": len(i6) - len(generated),
        "i5_supervised_tokens": i5_tokens,
        "i6_supervised_tokens": i6_tokens,
        "relative_token_gap": (
            abs(i5_tokens - i6_tokens)
            / max(i5_tokens, i6_tokens)
        ),
    }

    return i5, i6, metrics


def save_jsonl(path: Path, records: list[dict]):
    with path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rollout-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    train_records, manifest = load_train_split(None)

    rollout = json.loads(
        (args.rollout_dir / "metrics.json").read_text(
            encoding="utf-8"
        )
    )

    if rollout["split"] != "train":
        raise ValueError("Expected train rollouts")

    if rollout["train_sha256"] != manifest["train_sha256"]:
        raise ValueError("Train split mismatch")

    if (
        rollout["model"] != MODEL_NAME
        or rollout["revision"] != MODEL_REVISION
    ):
        raise ValueError("Model revision mismatch")

    selected_path = args.rollout_dir / "selected.jsonl"

    selected = load_jsonl(selected_path)

    if len(selected) != rollout["num_selected"]:
        raise ValueError("Selected count mismatch")

    if not selected:
        raise ValueError("No selected RFT candidates")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
    )

    i5, i6, metrics = build_stage2_datasets(
        train_records,
        selected,
        tokenizer,
        args.seed,
    )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)

    save_jsonl(out / "i5.jsonl", i5)
    save_jsonl(out / "i6.jsonl", i6)

    report = {
        **metrics,
        "train_sha256": manifest["train_sha256"],
        "i1_adapter_sha256": rollout["adapter_sha256"],
        "selected_sha256": sha256_file(selected_path),
        "i5_sha256": sha256_file(out / "i5.jsonl"),
        "i6_sha256": sha256_file(out / "i6.jsonl"),
        "rollout_dir": str(args.rollout_dir),
        "rollout_tokens": rollout["rollout_tokens"],
        "rollout_gpu_hours": rollout["rollout_gpu_hours"],
        "group_size": rollout["group_size"],
    }

    text = json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    )

    (out / "metrics.json").write_text(
        text + "\n",
        encoding="utf-8",
    )

    print(text)


if __name__ == "__main__":
    main()
