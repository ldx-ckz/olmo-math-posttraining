import argparse
import json
import time
from functools import partial
from pathlib import Path

import peft
import torch
import transformers
from torch.utils.data import DataLoader

from eval_base import MODEL_NAME
from ift_data import IFTDataset, collate_batch
from lora_model import build_dora_model, build_standard_lora_model
from prepare_gsm8k import sha256_file
from qlora_model import build_qlora_model, qlora_precision
from run_cost import add_cost_argument, wall_metrics
from train_ift import LEARNING_RATE, MAX_GRAD_NORM, MODEL_REVISION, load_train_split, train


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an L2, L3, L4 or L5 SFT model."
    )
    parser.add_argument(
        "--condition", choices=("L2", "L3", "L4", "L5"), required=True
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    add_cost_argument(parser)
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
    if args.condition == "L4":
        model, tokenizer, trainable = build_qlora_model()
    elif args.condition == "L5":
        model, tokenizer, trainable = build_dora_model()
    else:
        model, tokenizer, trainable = build_standard_lora_model(args.condition)
    dataset = IFTDataset(records, tokenizer, variant="I1")
    loader = DataLoader(dataset, batch_size=args.micro_batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed),
                        collate_fn=partial(collate_batch, pad_token_id=tokenizer.pad_token_id))
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=0.0)
    for metrics in train(model, loader, optimizer, trainable, args):
        yield model, metrics


def save_checkpoint(model, args, manifest, metrics, wall_start):
    epoch = metrics["epochs"]
    checkpoint = args.output_dir
    if epoch < args.epochs:
        checkpoint = checkpoint/f"epoch-{epoch}"
    adapter = checkpoint/"adapter"
    model.save_pretrained(adapter, safe_serialization=True,
                          save_embedding_layers=False)
    config = model.peft_config["default"]
    trainable = [p for p in model.parameters() if p.requires_grad]
    report = {
        "condition": args.condition,
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "split_version": manifest["split_version"],
        "train_sha256": manifest["train_sha256"],
        "train_prompt": "gsm8k-0shot",
        "train_limit": args.limit,
        "examples_per_epoch": metrics["example_exposures"] // epoch,
        "planned_epochs": args.epochs,
        "seed": args.seed,
        "micro_batch_size": args.micro_batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.micro_batch_size * args.grad_accum,
        "gradient_checkpointing": model.is_gradient_checkpointing,
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "scheduler": args.scheduler,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": 0.0,
        "max_grad_norm": MAX_GRAD_NORM,
        "lora_rank": config.r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "target_modules": sorted(config.target_modules),
        "lora_initialization": "peft_default_kaiming_uniform_A_zero_B",
        "base_dtype": str(model.get_input_embeddings().weight.dtype),
        "adapter_dtype": str(trainable[0].dtype),
        "trainable_params": sum(p.numel() for p in trainable),
        "gpu": torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        **metrics,
        "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
        **wall_metrics(wall_start, args.hourly_rate),
    }
    if args.condition == "L4":
        report.update(qlora_precision(model))
    if config.use_dora:
        magnitude_params = sum(
            p.numel() for name, p in model.named_parameters()
            if p.requires_grad and ".lora_magnitude_vector." in name
        )
        report["lora_use_dora"] = True
        report["dora_magnitude_params"] = magnitude_params
        report["dora_direction_params"] = report["trainable_params"] - \
            magnitude_params
    (checkpoint / "train_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved epoch {epoch}: {adapter}", flush=True)


def main():
    wall_start = time.perf_counter()
    args = parse_args()
    records, manifest = load_train_split(args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    for model, metrics in run_sft(records, args):
        save_checkpoint(model, args, manifest, metrics, wall_start)


if __name__ == "__main__":
    main()
