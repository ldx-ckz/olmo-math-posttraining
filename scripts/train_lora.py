
import argparse
import json
from functools import partial

import torch
from torch.utils.data import DataLoader

from ift_data import IFTDataset, collate_batch
from lora_model import build_standard_lora_model
from train_ift import LEARNING_RATE, load_train_split, train


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an L2 or L3 SFT model.")
    parser.add_argument("--condition", choices=("L2", "L3"), required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.set_defaults(
        micro_batch_size=4,
        grad_accum=4,
        learning_rate=LEARNING_RATE,
        scheduler="constant",
        warmup_ratio=0.0,
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    return args


def run_sft(records, args):
    torch.manual_seed(args.seed)
    model, tokenizer, trainable = build_standard_lora_model(args.condition)
    dataset = IFTDataset(records, tokenizer, variant="I1")
    loader = DataLoader(dataset, batch_size=args.micro_batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed),
                        collate_fn=partial(collate_batch, pad_token_id=tokenizer.pad_token_id))
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=0.0)
    yield from train(model, loader, optimizer, trainable, args)


def main():
    args = parse_args()
    records, _ = load_train_split(args.limit)
    for metrics in run_sft(records, args):
        print(json.dumps({"condition": args.condition, **metrics}), flush=True)


if __name__ == "__main__":
    main()
