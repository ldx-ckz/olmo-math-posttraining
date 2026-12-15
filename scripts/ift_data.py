"""原论文方法：RFT 作者的训练实现屏蔽提示，GSM8K 生成器也研究了全序列监督。
工程适配：右补齐并监督 EOS。项目研究改动：I2/I3 改写回答，I4 扩大监督范围。
"""
import re

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from eval_base import build_prompt


IGNORE_INDEX = -100

MAX_SEQ_LENGTH = 4096

IFT_VARIANTS = ("I1", "I2", "I3", "I4")

ANNOTATION_PATTERN = re.compile(r"<<.*?>>")


def build_response(answer: str, variant: str) -> str:
    answer = answer.strip()
    if variant == "I1":
        return answer
    if variant == "I2":
        return answer.splitlines()[-1].strip()
    if variant == "I3":
        return ANNOTATION_PATTERN.sub("", answer)
    if variant == "I4":
        return answer
    raise ValueError(f"Unknown IFT variant: {variant}")


def encode_example(record: dict, tokenizer, variant: str,) -> dict:
    prompt = build_prompt(record["question"], demonstrations=[])

    response = build_response(record["answer"], variant)

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    response_ids = tokenizer.encode(" " + response, add_special_tokens=False)
    response_ids.append(tokenizer.eos_token_id)

    input_ids = prompt_ids+response_ids

    if len(input_ids) > MAX_SEQ_LENGTH:
        raise ValueError(f"{record['id']}: sequence exceeds context length")

    if variant == "I4":
        labels = input_ids.copy()
    else:
        labels = ([IGNORE_INDEX]*len(prompt_ids)+response_ids)

    return {
        "id": record["id"],
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long,),
        "prompt_length": len(prompt_ids),
        "response_length": len(response_ids)
    }


class IFTDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        records: list[dict],
        tokenizer,
        variant: str,
    ):
        if variant not in IFT_VARIANTS:
            raise ValueError(
                f"Unknown IFT variant: {variant}"
            )

        self.variant = variant

        self.examples = [
            encode_example(
                record,
                tokenizer,
                variant,
            )
            for record in records
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        return self.examples[index]


def collate_batch(examples: list[dict], pad_token_id: int) -> dict:
    input_ids = pad_sequence([example["input_ids"] for example in examples],
                             batch_first=True, padding_value=pad_token_id)
    labels = pad_sequence([example["labels"] for example in examples],
                          batch_first=True, padding_value=IGNORE_INDEX)
    lengths = torch.tensor([len(example["input_ids"]) for example in examples],
                           dtype=torch.long)
    positions = torch.arange(input_ids.shape[1]).unsqueeze(0)

    attention_mask = (positions < lengths.unsqueeze(1))

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def compute_sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    vocab_size = shift_logits.shape[-1]

    loss = F.cross_entropy(
        shift_logits.reshape(-1, vocab_size).float(),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="mean"
    )
    return loss


def count_tokens(batch: dict) -> dict:
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]

    input_tokens = attention_mask.sum().item()

    supervised_tokens = (labels[:, 1:] != IGNORE_INDEX).sum().item()

    padding_tokens = (attention_mask == 0).sum().item()

    return {
        "input_tokens": input_tokens,
        "supervised_tokens": supervised_tokens,
        "padding_tokens": padding_tokens,
    }
