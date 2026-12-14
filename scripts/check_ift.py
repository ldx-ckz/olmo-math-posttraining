import json
import math
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from eval_base import MODEL_NAME
from prepare_gsm8k import load_jsonl, sha256_file
from gsm8k_eval import extract_answer

from ift_data import (
    IGNORE_INDEX,
    IFT_VARIANTS,
    IFTDataset,
    build_response,
    encode_example,
    collate_batch,
    compute_sft_loss,
    count_tokens,
)


MODEL_REVISION = (
    "a1847dff35000b4271fa70afc5db10fd29fedbdf"
)


def check_response_variants() -> None:
    answer = (
        "Tom has 3 apples.\n"
        "He buys 2 more.\n"
        "3 + 2 = <<3+2=5>>5 apples.\n"
        "#### 5"
    )

    expected_i3 = (
        "Tom has 3 apples.\n"
        "He buys 2 more.\n"
        "3 + 2 = 5 apples.\n"
        "#### 5"
    )

    assert build_response(answer, "I1") == answer

    assert build_response(answer, "I2") == "#### 5"

    assert build_response(answer, "I3") == expected_i3

    assert build_response(answer, "I4") == answer

    for variant in IFT_VARIANTS:
        response = build_response(answer, variant)

        assert (
            extract_answer(response)
            == extract_answer(answer)
        )

    print("[PASS] Response variants")


def check_label_mask(
    record: dict,
    tokenizer,
) -> None:
    for variant in IFT_VARIANTS:
        example = encode_example(
            record,
            tokenizer,
            variant,
        )

        input_ids = example["input_ids"]
        labels = example["labels"]

        prompt_length = example["prompt_length"]
        response_length = example["response_length"]

        assert input_ids.shape == labels.shape

        assert len(input_ids) == (
            prompt_length + response_length
        )

        assert input_ids[-1].item() == tokenizer.eos_token_id

        assert labels[-1].item() == tokenizer.eos_token_id

        if variant == "I4":
            assert torch.equal(
                input_ids,
                labels,
            )

        else:
            assert torch.all(
                labels[:prompt_length] == IGNORE_INDEX
            )

            assert torch.equal(
                labels[prompt_length:],
                input_ids[prompt_length:],
            )

            assert (
                labels[prompt_length].item()
                != IGNORE_INDEX
            )

        supervised_tokens = (
            labels[1:] != IGNORE_INDEX
        ).sum().item()

        if variant == "I4":
            assert supervised_tokens == len(input_ids) - 1

        else:
            assert supervised_tokens == response_length

    print("[PASS] Label masks")


def check_padding() -> None:
    examples = [
        {
            "input_ids": torch.tensor(
                [10, 11, 12, 13, 14]
            ),
            "labels": torch.tensor(
                [-100, -100, 12, 13, 14]
            ),
        },
        {
            "input_ids": torch.tensor(
                [20, 21, 22]
            ),
            "labels": torch.tensor(
                [-100, -100, 22]
            ),
        },
    ]

    batch = collate_batch(
        examples,
        pad_token_id=0,
    )

    expected_input_ids = torch.tensor([
        [10, 11, 12, 13, 14],
        [20, 21, 22,  0,  0],
    ])

    expected_attention_mask = torch.tensor([
        [1, 1, 1, 1, 1],
        [1, 1, 1, 0, 0],
    ])

    expected_labels = torch.tensor([
        [-100, -100, 12,   13,   14],
        [-100, -100, 22, -100, -100],
    ])

    assert torch.equal(
        batch["input_ids"],
        expected_input_ids,
    )

    assert torch.equal(
        batch["attention_mask"],
        expected_attention_mask,
    )

    assert torch.equal(
        batch["labels"],
        expected_labels,
    )

    stats = count_tokens(batch)

    assert stats["input_tokens"] == 8
    assert stats["supervised_tokens"] == 4
    assert stats["padding_tokens"] == 2

    print("[PASS] Dynamic padding")


def check_sft_loss() -> None:

    probabilities = torch.tensor([
        [
            [0.3, 0.3, 0.4],
            [0.1, 0.3, 0.6],
            [0.1, 0.7, 0.2],
            [0.8, 0.1, 0.1],
            [0.2, 0.3, 0.5],
        ]
    ])

    logits = probabilities.log()

    labels = torch.tensor([
        [-100, -100, 2, 1, 0]
    ])

    loss = compute_sft_loss(
        logits,
        labels,
    )

    expected_loss = -(
        math.log(0.6)
        + math.log(0.7)
        + math.log(0.8)
    ) / 3

    assert math.isclose(
        loss.item(),
        expected_loss,
        rel_tol=1e-6,
    )

    print(f"Expected loss: {expected_loss:.6f}")
    print(f"Actual loss:   {loss.item():.6f}")

    print("[PASS] SFT loss")


def check_loss_gradient() -> None:

    logits = torch.zeros(
        1,
        6,
        4,
        requires_grad=True,
    )

    labels = torch.tensor([
        [-100, -100, 2, 3, 1, -100]
    ])

    loss = compute_sft_loss(
        logits,
        labels,
    )

    loss.backward()

    gradients = logits.grad

    assert gradients is not None

    gradient_norm = gradients.abs().sum(dim=-1)

    assert gradient_norm[0, 0].item() == 0

    assert gradient_norm[0, 1].item() > 0
    assert gradient_norm[0, 2].item() > 0
    assert gradient_norm[0, 3].item() > 0

    assert gradient_norm[0, 4].item() == 0
    assert gradient_norm[0, 5].item() == 0

    print("Gradient norm:", gradient_norm)

    print("[PASS] Loss gradient mask")


def check_loss_reduction() -> None:

    probabilities = torch.tensor([
        [
            [0.5, 0.5],
            [0.8, 0.2],
            [0.3, 0.7],
            [0.5, 0.5],
        ],
        [
            [0.5, 0.5],
            [0.4, 0.6],
            [0.5, 0.5],
            [0.5, 0.5],
        ],
    ])

    logits = probabilities.log()

    labels = torch.tensor([
        [-100, -100, 0,    1],
        [-100, -100, 1, -100],
    ])

    loss = compute_sft_loss(
        logits,
        labels,
    )

    expected_loss = -(
        math.log(0.8)
        + math.log(0.7)
        + math.log(0.6)
    ) / 3

    assert math.isclose(
        loss.item(),
        expected_loss,
        rel_tol=1e-6,
    )

    print("[PASS] Token-level loss reduction")


def inspect_example(
    record: dict,
    tokenizer,
    variant: str,
) -> None:
    example = encode_example(
        record,
        tokenizer,
        variant,
    )

    input_ids = example["input_ids"]
    labels = example["labels"]

    supervised_ids = labels[
        labels != IGNORE_INDEX
    ]

    full_text = tokenizer.decode(
        input_ids.tolist(),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    supervised_text = tokenizer.decode(
        supervised_ids.tolist(),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    print(f"\n{'=' * 60}")
    print(f"Variant: {variant}")
    print(f"ID: {record['id']}")

    print("\n--- Full Input ---")
    print(full_text)

    print("\n--- Unmasked Labels ---")
    print(supervised_text)

    print("\n--- Token Statistics ---")

    print(
        f"Prompt tokens: "
        f"{example['prompt_length']}"
    )

    print(
        f"Response tokens: "
        f"{example['response_length']}"
    )

    print(
        f"Supervised tokens: "
        f"{(labels[1:] != IGNORE_INDEX).sum().item()}"
    )


def check_dataset(
    records: list[dict],
    tokenizer,
    variant: str,
) -> dict:
    dataset = IFTDataset(
        records,
        tokenizer,
        variant,
    )

    assert len(dataset) == len(records)

    total_input_tokens = 0
    total_supervised_tokens = 0
    max_length = 0

    for record, example in zip(
        records,
        dataset,
        strict=True,
    ):
        input_ids = example["input_ids"]
        labels = example["labels"]

        response = build_response(
            record["answer"],
            variant,
        )

        gold = extract_answer(record["answer"])

        assert gold is not None
        assert extract_answer(response) == gold

        assert input_ids.shape == labels.shape

        assert input_ids[-1].item() == tokenizer.eos_token_id

        supervised_tokens = (
            labels[1:] != IGNORE_INDEX
        ).sum().item()

        assert supervised_tokens > 0

        if variant == "I4":
            assert supervised_tokens == len(input_ids) - 1

        else:
            assert (
                supervised_tokens
                == example["response_length"]
            )

        if variant == "I3":
            assert "<<" not in response
            assert ">>" not in response

        total_input_tokens += len(input_ids)

        total_supervised_tokens += supervised_tokens

        max_length = max(
            max_length,
            len(input_ids),
        )

    report = {
        "variant": variant,
        "num_examples": len(dataset),
        "input_tokens": total_input_tokens,
        "supervised_tokens": total_supervised_tokens,
        "max_length": max_length,
        "avg_input_length": (
            total_input_tokens / len(dataset)
        ),
        "avg_supervised_length": (
            total_supervised_tokens / len(dataset)
        ),
    }

    print(json.dumps(report, indent=2))

    print(f"[PASS] {variant} dataset")

    return report


def main() -> None:
    check_response_variants()
    check_padding()
    check_sft_loss()
    check_loss_gradient()
    check_loss_reduction()

    train_path = Path(
        "data/processed/train.jsonl"
    )

    manifest_path = Path(
        "splits/gsm8k-v1.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if sha256_file(train_path) != manifest["train_sha256"]:
        raise ValueError("Train dataset hash mismatch")

    records = load_jsonl(train_path)

    assert len(records) == manifest["train_count"]

    tokenizer_config = hf_hub_download(
        MODEL_NAME,
        filename="tokenizer_config.json",
        revision=MODEL_REVISION,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        Path(tokenizer_config).parent,
        padding_side="right",
        local_files_only=True,
    )

    check_label_mask(
        records[0],
        tokenizer,
    )

    reports = {}

    for variant in IFT_VARIANTS:
        inspect_example(
            records[0],
            tokenizer,
            variant,
        )

        reports[variant] = check_dataset(
            records,
            tokenizer,
            variant,
        )

    assert (
        reports["I1"]["input_tokens"]
        == reports["I4"]["input_tokens"]
    )

    assert (
        reports["I2"]["supervised_tokens"]
        < reports["I1"]["supervised_tokens"]
    )

    assert (
        reports["I3"]["supervised_tokens"]
        < reports["I1"]["supervised_tokens"]
    )

    assert (
        reports["I4"]["supervised_tokens"]
        > reports["I1"]["supervised_tokens"]
    )

    print("\nAll IFT checks passed.")


if __name__ == "__main__":
    main()
