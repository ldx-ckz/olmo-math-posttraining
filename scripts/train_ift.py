import argparse
import json
import time
from functools import partial
from itertools import batched
from pathlib import Path

import peft
import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader

from eval_base import MODEL_NAME, load_model
from ift_data import IFTDataset, collate_batch, compute_sft_loss, count_tokens, IFT_VARIANTS
from prepare_gsm8k import load_jsonl, sha256_file


MODEL_REVISION = "a1847dff35000b4271fa70afc5db10fd29fedbdf"
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
EXPECTED_TRAINABLE_PARAMS = 6_029_312

LEARNING_RATE = 2e-4
MAX_GRAD_NORM = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one IFT supervision variant with LoRA.")
    parser.add_argument("--variant", choices=IFT_VARIANTS, default="I1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int,
                        help="Use the first N train examples.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.grad_accum < 1:
        parser.error("--epochs and --grad-accum must be positive")

    return args


def load_train_split(limit: int | None) -> tuple[list[dict], dict]:
    manifest = json.loads(
        Path("splits/gsm8k-v1.json").read_text(encoding="utf-8")
    )
    train_path = Path("data/processed/train.jsonl")

    if sha256_file(train_path) != manifest["train_sha256"]:
        raise ValueError("Train dataset hash mismatch")

    records = load_jsonl(train_path)
    if len(records) != manifest["train_count"]:
        raise ValueError("Train dataset count mismatch")

    if limit is not None:
        if not 1 <= limit <= len(records):
            raise ValueError("Invalid training limit")
        records = records[:limit]

    return records, manifest


def build_lora_model():
    model, tokenizer = load_model(MODEL_REVISION)
    tokenizer.padding_side = "right"
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=TARGET_MODULES,
        bias="none",
    )
    model = get_peft_model(model, config, revision=MODEL_REVISION)
    model.train()
    trainable = [
        (name, p)
        for name, p in model.named_parameters() if p.requires_grad
    ]
    num_trainable = sum(p.numel() for _, p in trainable)
    if num_trainable != EXPECTED_TRAINABLE_PARAMS:
        raise RuntimeError(
            f"Unexpected trainable parameter count: {num_trainable}"
        )
    if any(".lora_" not in name for name, _ in trainable):
        raise RuntimeError("Found a trainable parameter outside LoRA")
    print(
        f"Trainable LoRA parameters: {num_trainable:,}",
        flush=True
    )

    return model, tokenizer, [p for _, p in trainable]


def backward_window(model, batches: tuple[dict, ...]):
    stats = [count_tokens(batch) for batch in batches]
    window_tokens = sum(item["supervised_tokens"] for item in stats)
    input_tokens = sum(item["input_tokens"] for item in stats)
    device = next(model.parameters()).device
    nll_sum = torch.zeros((), device=device)
    for batch, item in zip(batches, stats, strict=True):
        token_count = item["supervised_tokens"]
        labels = batch["labels"].to(device)
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            use_cache=False,
        ).logits
        mean_loss = compute_sft_loss(logits, labels)
        token_loss_sum = mean_loss * token_count
        (token_loss_sum / window_tokens).backward()
        nll_sum += token_loss_sum.detach()
        del logits, mean_loss, token_loss_sum
    return nll_sum, input_tokens, window_tokens


def train(model, loader, optimizer, trainable, args: argparse.Namespace) -> dict:
    updates = input_tokens = supervised_tokens = 0
    nll_sum = 0.0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    for epoch in range(args.epochs):
        for window in batched(loader, args.grad_accum):
            optimizer.zero_grad(set_to_none=True)
            window_nll, window_input, window_supervised = backward_window(
                model, window)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, MAX_GRAD_NORM, error_if_nonfinite=True
            )
            if updates == 0 and grad_norm.item() == 0:
                raise RuntimeError("The first update has zero LoRA gradient")
            optimizer.step()
            updates += 1
            input_tokens += window_input
            supervised_tokens += window_supervised
            nll_sum += window_nll.item()
            if updates == 1 or updates % 50 == 0 or args.limit is not None:
                print(
                    f"epoch={epoch + 1} update={updates} "
                    f"loss={window_nll.item() / window_supervised:.4f} "
                    f"grad_norm={grad_norm.item():.4f} "
                    f"supervised_tokens={window_supervised}",
                    flush=True,
                )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "updates": updates,
        "input_tokens": input_tokens,
        "supervised_tokens": supervised_tokens,
        "mean_train_loss": nll_sum / supervised_tokens,
        "train_seconds": elapsed,
        "train_gpu_hours": elapsed / 3600,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }


def main() -> None:
    args = parse_args()
    records, manifest = load_train_split(args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    torch.manual_seed(args.seed)
    model, tokenizer, trainable = build_lora_model()

    dataset = IFTDataset(records, tokenizer, variant=args.variant)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=partial(collate_batch, pad_token_id=tokenizer.pad_token_id),
    )
    optimizer = torch.optim.AdamW(
        trainable, lr=LEARNING_RATE, weight_decay=0.0
    )
    metrics = train(model, loader, optimizer, trainable, args)

    model.save_pretrained(
        args.output_dir / "adapter",
        safe_serialization=True,
        save_embedding_layers=False,
    )

    report = {
        "condition": args.variant,
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "split_version": manifest["split_version"],
        "train_sha256": manifest["train_sha256"],
        "train_prompt": "gsm8k-0shot",
        "train_limit": args.limit,
        "examples_per_epoch": len(dataset),
        "example_exposures": len(dataset) * args.epochs,
        "epochs": args.epochs,
        "seed": args.seed,
        "micro_batch_size": 1,
        "grad_accum": args.grad_accum,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": 0.0,
        "max_grad_norm": MAX_GRAD_NORM,
        "lora_rank": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "target_modules": TARGET_MODULES,
        "trainable_params": sum(p.numel() for p in trainable),
        "base_dtype": str(model.get_input_embeddings().weight.dtype),
        "adapter_dtype": str(trainable[0].dtype),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        **metrics,
    }
    (args.output_dir / "train_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
