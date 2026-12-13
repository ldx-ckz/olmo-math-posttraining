from decimal import Decimal
from pathlib import Path

from gsm8k_eval import extract_answer, score_response, summarize
from prepare_gsm8k import load_jsonl


def check_extraction():
    cases = [
        ("#### 72", Decimal("72")),
        ("#### 1,080", Decimal("1080")),
        ("#### -7", Decimal("-7")),
        ("#### 3.50", Decimal("3.5")),
        ("#### 0", Decimal("0")),
        ("Reasoning\n#### 42.0", Decimal("42")),
        ("The answer is 72", None),
        ("#### 12 apples", None),
        ("#### 1,23", None),
        ("#### 5\n#### 7", None),
        ("#### 8\nMore text", None),
        ("", None),
    ]

    for text, expected in cases:
        actual = extract_answer(text)

        assert actual == expected, (
            f"Input: {text!r}, "
            f"expected: {expected}, actual: {actual}"
        )

    print(f"Extraction checks passed: {len(cases)}")


def check_metrics():
    cases = [
        ("#### 8", "#### 8", "eos", 30),
        ("#### 10", "#### 12", "eos", 40),
        ("unfinished", "#### 5", "length", 256),
        ("#### 20", "#### 20", "eos", 50),
        ("unknown", "#### 7", "eos", 24),
    ]

    results = []
    for response, gold, reason, tokens in cases:
        result = score_response(response, gold)
        result["finish_reason"] = reason
        result["output_tokens"] = tokens
        results.append(result)

    metrics = summarize(results)

    assert metrics["accuracy"] == 2 / 5
    assert metrics["parse_rate"] == 3 / 5
    assert metrics["truncation_rate"] == 1 / 5
    assert metrics["avg_output_tokens"] == 80
    assert metrics["accuracy_given_parsed"] == 2 / 3
    assert metrics["wrong_answer_count"] == 1
    assert metrics["parse_error_count"] == 2

    print("Metric checks passed.")


def check_references():
    records = load_jsonl(Path("data/processed/dev.jsonl"))

    assert len(records) == 500

    for record in records:
        gold = extract_answer(record["answer"])

        assert gold is not None, record["id"]

        result = score_response(
            record["answer"],
            record["answer"],
        )

        assert result["correct"], record["id"]

    print(f"Reference checks passed: {len(records)}")


if __name__ == "__main__":
    check_extraction()
    check_metrics()
    check_references()

    print("All evaluator checks passed.")
