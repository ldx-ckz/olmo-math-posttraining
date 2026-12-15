"""原论文方法：沿用 GSM8K 的题目、答案和计算标注。工程适配：固定来源并校验哈希。
项目研究改动：从官方训练集按规范化题面划分开发集，官方测试集留到最后。
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean


SPLIT_VERSION = "gsm8k-split-v1"
DEV_SIZE = 500
EXPECTED_RECORDS = 7473

SOURCE_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"

SOURCE_SHA256 = (
    "17f347dc51477c50d4efb83959dbb7c5"
    "6297aba886e5544ee2aaed3024813465"
)
GOLD_NUMBER_PATTERN = re.compile(
    r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?"
)


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            records.append(record)
    return records


def validate_records(records: list[dict]) -> None:
    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {idx}: expected a dictionary")

        for key in ("question", "answer"):
            if key not in record:
                raise ValueError(f"Record {idx}: missing {key}")

            if not isinstance(record[key], str):
                raise ValueError(f"Record {idx}: {key} must be a string")

            if not record[key].strip():
                raise ValueError(f"Record {idx}: empty {key}")

        answer = record["answer"]
        last_line = answer.rstrip().splitlines()[-1]

        if not last_line.startswith("#### "):
            raise ValueError(f"Record {idx}: invalid answer format")

        final_answer = last_line.removeprefix("#### ").strip()

        if not final_answer:
            raise ValueError(f"Record {idx}: empty final answer")

        if not GOLD_NUMBER_PATTERN.fullmatch(final_answer):
            raise ValueError(
                f"Record {idx}: invalid numeric answer: {final_answer}")

    print(f"All {len(records)} records passed validation.")


def normalize_question(question: str) -> str:
    return " ".join(question.split())


def print_statistics(records: list[dict]) -> None:
    questions = {
        normalize_question(record["question"])
        for record in records
    }

    question_lengths = [
        len(record["question"])
        for record in records
    ]

    answer_lengths = [
        len(record["answer"])
        for record in records
    ]

    print("\n--- Dataset Statistics ---")
    print(f"Total records: {len(records)}")
    print(f"Unique questions: {len(questions)}")
    print(f"Duplicate records: {len(records) - len(questions)}")
    print(f"Average question length: {mean(question_lengths):.2f}")
    print(f"Average answer length: {mean(answer_lengths):.2f}")
    print(f"Maximum answer length: {max(answer_lengths)}")
    print(f"Minimum answer length: {min(answer_lengths)}")


def make_record_id(index: int) -> str:
    return f"gsm8k-train-{index:05d}"


def split_order(question: str) -> tuple[str, str]:
    payload = f"{SPLIT_VERSION}\n{question}".encode("utf-8")

    digest = hashlib.sha256(payload).hexdigest()

    return digest, question


def split_records(
    records: list[dict],
) -> tuple[list[dict], list[dict]]:

    question_keys = {
        normalize_question(record["question"])
        for record in records
    }

    if len(question_keys) <= DEV_SIZE:
        raise ValueError("Not enough unique questions")

    sorted_questions = sorted(
        question_keys,
        key=split_order,
    )

    dev_questions = set(sorted_questions[:DEV_SIZE])

    train_records = []
    dev_records = []

    for idx, record in enumerate(records):
        question_key = normalize_question(record["question"])

        sample = {
            "id": make_record_id(idx),
            "question": record["question"],
            "answer": record["answer"],
        }

        if question_key in dev_questions:
            dev_records.append(sample)
        else:
            train_records.append(sample)

    return train_records, dev_records


def validate_split(
    records: list[dict],
    train_records: list[dict],
    dev_records: list[dict],
) -> None:

    train_ids = {r["id"] for r in train_records}
    dev_ids = {r["id"] for r in dev_records}

    expected_ids = {
        make_record_id(i)
        for i in range(len(records))
    }

    if len(train_ids) != len(train_records):
        raise ValueError("Duplicate IDs in train")

    if len(dev_ids) != len(dev_records):
        raise ValueError("Duplicate IDs in dev")

    if train_ids & dev_ids:
        raise ValueError("ID leakage between train and dev")

    if (train_ids | dev_ids) != expected_ids:
        raise ValueError("Missing or unexpected record IDs")

    train_questions = {
        normalize_question(r["question"])
        for r in train_records
    }

    dev_questions = {
        normalize_question(r["question"])
        for r in dev_records
    }

    if train_questions & dev_questions:
        raise ValueError("Question leakage between train and dev")

    if len(dev_questions) != DEV_SIZE:
        raise ValueError("Unexpected number of dev questions")

    for sample in train_records + dev_records:
        idx = int(sample["id"].rsplit("-", 1)[1])
        original = records[idx]

        if (
            sample["question"] != original["question"]
            or sample["answer"] != original["answer"]
        ):
            raise ValueError(f"Content mismatch: {sample['id']}")

    print("\n--- Split Validation ---")
    print(f"Train records: {len(train_records)}")
    print(f"Dev records: {len(dev_records)}")
    print(f"ID overlap: {len(train_ids & dev_ids)}")
    print(f"Question overlap: {len(train_questions & dev_questions)}")
    print("Split validation passed.")


def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            line = json.dumps(record, ensure_ascii=False)
            f.write(line + "\n")


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_manifest(
    path: Path,
    raw_path: Path,
    train_path: Path,
    dev_path: Path,
    train_records: list[dict],
    dev_records: list[dict],
) -> None:

    manifest = {
        "dataset": "openai/grade-school-math",
        "source_revision": SOURCE_REVISION,
        "source_sha256": sha256_file(raw_path),
        "split_version": SPLIT_VERSION,
        "split_method": "sha256_sorted_normalized_questions",
        "dev_unique_questions": DEV_SIZE,
        "train_count": len(train_records),
        "dev_count": len(dev_records),
        "train_sha256": sha256_file(train_path),
        "dev_sha256": sha256_file(dev_path),
        "dev_ids": [r["id"] for r in dev_records],
    }

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Manifest saved to {path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare deterministic GSM8K splits."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/train.jsonl"),
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("splits/gsm8k-v1.json"),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    raw_path = args.input
    train_path = args.out_dir / "train.jsonl"
    dev_path = args.out_dir / "dev.jsonl"

    paths = [raw_path, train_path, dev_path, args.manifest]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Input and output paths must be distinct")

    if sha256_file(raw_path) != SOURCE_SHA256:
        raise ValueError("Unexpected source file SHA-256")

    records = load_jsonl(raw_path)

    if len(records) != EXPECTED_RECORDS:
        raise ValueError("Unexpected source record count")

    validate_records(records)
    print_statistics(records)

    train_records, dev_records = split_records(records)

    save_jsonl(train_records, train_path)
    save_jsonl(dev_records, dev_path)

    saved_train = load_jsonl(train_path)
    saved_dev = load_jsonl(dev_path)

    if saved_train != train_records or saved_dev != dev_records:
        raise ValueError("Saved records differ from generated records")

    validate_split(records, saved_train, saved_dev)

    save_manifest(
        args.manifest,
        raw_path,
        train_path,
        dev_path,
        saved_train,
        saved_dev,
    )

    print("\nGSM8K preparation complete.")


if __name__ == "__main__":
    main()
