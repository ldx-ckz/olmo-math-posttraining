"""原论文方法：冻结基座，用 LoRA 学习低秩更新。
工程适配：PEFT 初始化、BF16、按有效 token 累积和单卡激活重算。
项目研究改动：七类投影，I1–I4 共用优化方案，I5/I6 从同一 I1 分叉。
"""
import argparse
import json
import math
import time
from collections.abc import Iterator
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
from run_cost import add_cost_argument, wall_metrics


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
    parser.add_argument("--variant", choices=IFT_VARIANTS +
                        ("I5", "I6"), default="I1")
    parser.add_argument("--init-adapter", type=Path,)
    parser.add_argument("--stage2-dir", type=Path,)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int,
                        help="Use the first N train examples.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--gradient-checkpointing",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--scheduler", choices=("constant",
                        "cosine"), default="constant")
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    add_cost_argument(parser)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if min(args.epochs, args.grad_accum, args.micro_batch_size) < 1:
        parser.error(
            "epochs, grad-accum and micro-batch-size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")
    if not 0 <= args.warmup_ratio < 1:
        parser.error("warmup-ratio must be in [0, 1)")
    if args.variant in ("I5", "I6"):
        if args.init_adapter is None:
            parser.error("Stage 2 requires --init-adapter")

        if args.stage2_dir is None:
            parser.error("Stage 2 requires --stage2-dir")

        if args.limit is not None:
            parser.error("Stage 2 uses its prepared dataset")

    elif args.init_adapter is not None or args.stage2_dir is not None:
        parser.error("Stage 2 arguments require I5 or I6")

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


def build_lora_model(gradient_checkpointing: bool = True, init_adapter: Path | None = None,):
    model, tokenizer = load_model(MODEL_REVISION)
    tokenizer.padding_side = "right"
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        init_lora_weights=True,  # PEFT 0.18 线性层 A 为 Kaiming uniform，B 为零。
        target_modules=TARGET_MODULES,
        bias="none",
    )
    if init_adapter is None:
        model = get_peft_model(model, config, revision=MODEL_REVISION)
    else:
        saved_config = peft.PeftConfig.from_pretrained(init_adapter)

        if (saved_config.base_model_name_or_path != MODEL_NAME
                or saved_config.revision != MODEL_REVISION):
            raise ValueError("Base model mismatch")

        if (
            saved_config.r != 8
            or saved_config.lora_alpha != 16
            or saved_config.lora_dropout != 0.0
            or set(saved_config.target_modules) != set(TARGET_MODULES)
        ):
            raise ValueError("Unexpected I1 LoRA configuration")

        model = peft.PeftModel.from_pretrained(
            model, init_adapter, is_trainable=True,)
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


def lr_multiplier(step: int, total: int, warmup: int, schedule: str) -> float:
    # step 是已完成的更新数。首个预热步也有非零学习率。
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    progress = (step - warmup) / (total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def train(model, loader, optimizer, trainable, args: argparse.Namespace) -> Iterator[dict]:
    updates = input_tokens = supervised_tokens = 0
    nll_sum = 0.0
    total = args.epochs * math.ceil(len(loader) / args.grad_accum)
    warmup = min(total - 1, math.ceil(args.warmup_ratio * total))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, partial(lr_multiplier, total=total,
                           warmup=warmup, schedule=args.scheduler)
    )

    torch.cuda.reset_peak_memory_stats()
    elapsed = 0.0

    for epoch in range(args.epochs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for window in batched(loader, args.grad_accum):
            optimizer.zero_grad(set_to_none=True)
            window_nll, window_input, window_supervised = backward_window(
                model, window)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, MAX_GRAD_NORM, error_if_nonfinite=True
            )
            if updates == 0 and grad_norm.item() == 0:
                raise RuntimeError("The first update has zero LoRA gradient")
            current_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            updates += 1
            input_tokens += window_input
            supervised_tokens += window_supervised
            nll_sum += window_nll.item()
            if updates == 1 or updates % 50 == 0 or args.limit is not None:
                print(
                    f"epoch={epoch + 1} update={updates} "
                    f"lr={current_lr:.3g} "
                    f"loss={window_nll.item() / window_supervised:.4f} "
                    f"grad_norm={grad_norm.item():.4f} "
                    f"supervised_tokens={window_supervised}",
                    flush=True,
                )

        torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        yield {
            "epochs": epoch + 1,
            "example_exposures": len(loader.dataset) * (epoch + 1),
            "updates": updates,
            "planned_updates": total,
            "warmup_steps": warmup,
            "last_learning_rate": current_lr,
            "input_tokens": input_tokens,
            "supervised_tokens": supervised_tokens,
            "mean_train_loss": nll_sum / supervised_tokens,
            "train_seconds": elapsed,
            "train_gpu_hours": elapsed / 3600,
            "input_tokens_per_second": input_tokens / elapsed,
            "supervised_tokens_per_second": supervised_tokens / elapsed,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        }


def load_stage2_records(args, manifest):
    stage2 = json.loads(
        (args.stage2_dir / "metrics.json").read_text(
            encoding="utf-8"
        )
    )

    parent = json.loads(
        (
            args.init_adapter.parent / "train_metrics.json"
        ).read_text(encoding="utf-8")
    )

    if parent["condition"] != "I1":
        raise ValueError("Expected I1 initialization")

    if (
        stage2["train_sha256"] != manifest["train_sha256"]
        or parent["train_sha256"] != manifest["train_sha256"]
    ):
        raise ValueError("Train split mismatch")

    digest = sha256_file(
        args.init_adapter / "adapter_model.safetensors"
    )

    if digest != stage2["i1_adapter_sha256"]:
        raise ValueError("Rollout and training I1 mismatch")

    if parent.get("adapter_sha256", digest) != digest:
        raise ValueError("Parent adapter mismatch")

    name = args.variant.lower()

    path = args.stage2_dir / f"{name}.jsonl"

    if sha256_file(path) != stage2[f"{name}_sha256"]:
        raise ValueError("Stage 2 data hash mismatch")

    records = load_jsonl(path)

    if not records or len(records) != stage2[f"{name}_examples"]:
        raise ValueError("Stage 2 data count mismatch")

    return records, stage2


def main() -> None:
    wall_start = time.perf_counter()

    args = parse_args()

    records, manifest = load_train_split(args.limit)

    stage2 = None
    encoding_variant = args.variant

    if args.variant in ("I5", "I6"):
        records, stage2 = load_stage2_records(
            args,
            manifest,
        )

        encoding_variant = "I1"

    args.output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    torch.manual_seed(args.seed)

    model, tokenizer, trainable = build_lora_model(
        gradient_checkpointing=args.gradient_checkpointing,
        init_adapter=args.init_adapter,
    )

    dataset = IFTDataset(
        records,
        tokenizer,
        variant=encoding_variant,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.micro_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=partial(collate_batch, pad_token_id=tokenizer.pad_token_id),
    )
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=0.0
    )

    config = {
        "condition": args.variant,
        "model": MODEL_NAME,
        "revision": MODEL_REVISION,
        "split_version": manifest["split_version"],
        "train_sha256": manifest["train_sha256"],
        "train_prompt": "gsm8k-0shot",
        "train_limit": args.limit,
        "examples_per_epoch": len(dataset),
        "planned_epochs": args.epochs,
        "seed": args.seed,
        "micro_batch_size": args.micro_batch_size,
        "gradient_checkpointing": args.gradient_checkpointing,
        "effective_batch_size": args.micro_batch_size * args.grad_accum,
        "grad_accum": args.grad_accum,
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "scheduler": args.scheduler,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": 0.0,
        "max_grad_norm": MAX_GRAD_NORM,
        "lora_rank": 8,
        "lora_initialization": "peft_default_kaiming_uniform_A_zero_B",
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
    }
    if stage2 is not None:
        name = args.variant.lower()

        config.update({
            "init_adapter": str(args.init_adapter),
            "init_adapter_sha256": stage2["i1_adapter_sha256"],
            "lora_initialization": "continued_from_I1",
            "stage2_data_sha256": stage2[f"{name}_sha256"],
            "stage2_pair_sha256": sha256_file(
                args.stage2_dir / "metrics.json"
            ),
            "stage2_seed": stage2["seed"],
            "stage2_covered_questions": stage2["covered_questions"],
            "stage2_token_gap": stage2["relative_token_gap"],
            "stage2_repeated": stage2[f"{name}_repeated"],
            "optimizer_reinitialized": True,
            "rollout_tokens": (
                stage2["rollout_tokens"]
                if args.variant == "I6"
                else 0
            ),
            "rollout_gpu_hours": (
                stage2["rollout_gpu_hours"]
                if args.variant == "I6"
                else 0.0
            ), })
    for metrics in train(model, loader, optimizer, trainable, args):
        epoch = metrics["epochs"]
        if stage2 is not None:
            expected_tokens = (
                stage2[f"{args.variant.lower()}_supervised_tokens"] * epoch)

            if metrics["supervised_tokens"] != expected_tokens:
                raise ValueError("Actual supervised token budget mismatch")
        checkpoint = args.output_dir
        if epoch < args.epochs:
            checkpoint = args.output_dir / f"epoch-{epoch}"
        adapter = checkpoint / "adapter"
        model.save_pretrained(
            adapter, safe_serialization=True, save_embedding_layers=False)
        report = {
            **config, **metrics,
            "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
            **wall_metrics(wall_start, args.hourly_rate),
        }
        (checkpoint / "train_metrics.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved epoch {epoch}: {adapter}", flush=True)


if __name__ == "__main__":
    main()
