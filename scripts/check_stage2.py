from collections import Counter

from transformers import AutoTokenizer

from eval_base import MODEL_NAME
from ift_data import IFTDataset, collate_batch, count_tokens
from train_ift import MODEL_REVISION

from prepare_stage2 import (
    build_paired_records,
    build_stage2_datasets,
    match_token_budget,
)


def main():
    train_records = [
        {
            "id": "q1",
            "question": "What is 3 plus 2?",
            "answer": "Add them. <<3+2=5>>5\n#### 5",
        },
        {
            "id": "q2",
            "question": "What is 4 times 2?",
            "answer": "Multiply. <<4*2=8>>8\n#### 8",
        },
        {
            "id": "q3",
            "question": "What is 10 minus 1?",
            "answer": "Subtract. <<10-1=9>>9\n#### 9",
        },
    ]

    selected = [
        {
            "id": "q1",
            "sample_id": 0,
            "question": "What is 3 plus 2?",
            "answer": "<<3+2=5>>5\n#### 5",
        },
        {
            "id": "q1",
            "sample_id": 1,
            "question": "What is 3 plus 2?",
            "answer": "<<2+3=5>>5\n#### 5",
        },
        {
            "id": "q2",
            "sample_id": 0,
            "question": "What is 4 times 2?",
            "answer": "<<2*4=8>>8\n#### 8",
        },
    ]

    human, generated = build_paired_records(
        train_records,
        selected,
    )

    assert len(human) == len(generated) == 3

    assert Counter(r["id"] for r in human) == {
        "q1": 2,
        "q2": 1,
    }

    assert [r["id"] for r in human] == [
        r["id"] for r in generated
    ]

    assert human[0]["answer"] == train_records[0]["answer"]
    assert generated[0]["answer"] == selected[0]["answer"]

    print("[PASS] Question pairing")

    for invalid in (
        [],
        selected + [selected[0]],
        [{**selected[0], "id": "unknown"}],
        [{**selected[0], "answer": "#### 6"}],
        [{**selected[0], "answer": "<<3+2=6>>\n#### 5"}],
    ):
        try:
            build_paired_records(train_records, invalid)
        except ValueError:
            continue

        raise AssertionError("Invalid data accepted")

    print("[PASS] Invalid data rejection")

    examples = [{"id": "a"}, {"id": "b"}]

    matched, tokens = match_token_budget(
        examples,
        [50, 50],
        target_tokens=200,
        seed=42,
    )

    assert tokens == 200
    assert len(matched) == 4

    matched_again, tokens_again = match_token_budget(
        examples,
        [50, 50],
        target_tokens=200,
        seed=42,
    )

    assert matched == matched_again
    assert tokens == tokens_again

    print("[PASS] Deterministic budget matching")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
    )

    i5, i6, metrics = build_stage2_datasets(
        train_records,
        selected,
        tokenizer,
        seed=42,
    )

    assert metrics["covered_questions"] == 2
    assert metrics["selected_paths"] == 3

    for name, records in (("i5", i5), ("i6", i6)):
        dataset = IFTDataset(
            records,
            tokenizer,
            variant="I1",
        )

        batch = collate_batch(
            list(dataset),
            tokenizer.pad_token_id,
        )

        stats = count_tokens(batch)

        assert (
            stats["supervised_tokens"]
            == metrics[f"{name}_supervised_tokens"]
        )

    print("[PASS] Actual supervised token count")

    print(metrics)

    print("All stage 2 checks passed.")


if __name__ == "__main__":
    main()
