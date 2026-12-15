"""原论文方法：最终答案判分。工程适配：Decimal 数值比较。
项目研究改动：唯一末行答案格式，同时报告格式、截断和计算标注行为。
"""
import re
from decimal import Decimal
from statistics import mean

from prepare_gsm8k import GOLD_NUMBER_PATTERN


def behavior_metrics(results: list[dict]) -> dict:
    # 只衡量输出形式。标注出现和算式正确是两个不同的指标。
    annotated = sum(bool(re.search(r"<<[^<>\n]+>>", r["response"])) for r in results)
    truncated = [r for r in results if r["finish_reason"] == "length"]
    return {
        "annotation_rate": annotated / len(results),
        "annotated_count": annotated,
        "truncated_parsed_count": sum(r["parsed"] for r in truncated),
        "truncated_correct_count": sum(r["correct"] for r in truncated),
    }


def extract_answer(text: str) -> Decimal | None:
    if text.count("####") != 1:
        return None

    last_line = text.strip().splitlines()[-1].strip()

    if not last_line.startswith("#### "):
        return None

    value = last_line.removeprefix("#### ").strip()

    if not GOLD_NUMBER_PATTERN.fullmatch(value):
        return None

    value = value.replace(",", "")

    return Decimal(value)


def score_response(response: str, reference: str) -> dict:
    gold = extract_answer(reference)

    if gold is None:
        raise ValueError("Invalid reference answer")

    prediction = extract_answer(response)

    parsed = prediction is not None
    correct = parsed and prediction == gold

    if not parsed:
        status = "parse_error"
    elif correct:
        status = "correct"
    else:
        status = "wrong_answer"

    return {
        "gold": str(gold),
        "prediction": str(prediction) if parsed else None,
        "parsed": parsed,
        "correct": correct,
        "status": status,
    }


def summarize(results: list[dict]) -> dict:
    if not results:
        raise ValueError("No evaluation results")

    total = len(results)

    correct_count = sum(r["correct"] for r in results)
    parsed_count = sum(r["parsed"] for r in results)

    truncated_count = sum(
        r["finish_reason"] == "length"
        for r in results
    )

    return {
        "num_examples": total,
        "correct_count": correct_count,
        "parsed_count": parsed_count,
        "parse_error_count": total - parsed_count,
        "wrong_answer_count": parsed_count - correct_count,
        "truncated_count": truncated_count,
        "accuracy": correct_count / total,
        "parse_rate": parsed_count / total,
        "truncation_rate": truncated_count / total,
        "avg_output_tokens": mean(
            r["output_tokens"] for r in results
        ),
        "accuracy_given_parsed": (
            correct_count / parsed_count
            if parsed_count > 0
            else None
        ),
    }
