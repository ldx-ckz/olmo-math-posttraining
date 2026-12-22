import argparse
import json
import time
from functools import partial
from pathlib import Path

import peft
import torch
import transformers
from torch.utils.data import DataLoader

from dora_norm import DORA_SETTINGS
from eval_base import MODEL_NAME
from ift_data import IFTDataset, collate_batch
from math import prod
from safetensors import safe_open
from lora_model import build_dora_model, build_pissa_model, build_standard_lora_model
from prepare_gsm8k import sha256_file
from qlora_model import build_qlora_model, qlora_precision
from run_cost import add_cost_argument, wall_metrics
from train_ift import MAX_GRAD_NORM, MODEL_REVISION, load_train_split, train
from lora_protocol import (
    LORA_CONDITIONS,
    MATCHED_EPOCH,
    PLANNED_EPOCHS,
    SFT_DEFAULTS,
    SHARED_I1_SEED,
    check_epoch_exposure,
    load_shared_l1,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one LoRA experiment condition.")
    parser.add_argument("--condition", choices=LORA_CONDITIONS, required=True)
    parser.add_argument("--epochs", type=int, default=PLANNED_EPOCHS)
    parser.add_argument("--seed", type=int, default=SHARED_I1_SEED)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--i1-root", type=Path)
    add_cost_argument(parser)
    parser.set_defaults(**SFT_DEFAULTS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.condition == "L1" and args.seed == SHARED_I1_SEED:
        if args.i1_root is None:
            parser.error("L1 seed 42 requires --i1-root")
        if args.limit is not None or args.epochs != PLANNED_EPOCHS:
            parser.error(
                "Shared L1 uses the original full-data three-epoch plan")
    elif args.i1_root is not None:
        parser.error("--i1-root only applies to L1 seed 42")
    return args


def run_sft(records, args):
    torch.manual_seed(args.seed)
    if args.condition == "L4":
        model, tokenizer, trainable = build_qlora_model()
    elif args.condition == "L5":
        model, tokenizer, trainable = build_dora_model()
    elif args.condition == "L6":
        model, tokenizer, trainable = build_pissa_model()
        model.save_pretrained(args.output_dir/"pissa_init",
                              safe_serialization=True,
                              save_embedding_layers=False)
    else:
        model, tokenizer, trainable = build_standard_lora_model(args.condition)
    dataset = IFTDataset(records, tokenizer, variant="I1")
    loader = DataLoader(dataset, batch_size=args.micro_batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed),
                        collate_fn=partial(collate_batch, pad_token_id=tokenizer.pad_token_id))
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=0.0)
    for metrics in train(model, loader, optimizer, trainable, args):
        check_epoch_exposure(metrics, len(dataset), args)
        yield model, metrics


def save_checkpoint(model, args, manifest, metrics, wall_start):
    epoch = metrics["epochs"]
    checkpoint = args.output_dir
    if epoch < args.epochs:
        checkpoint = checkpoint/f"epoch-{epoch}"
    adapter = checkpoint/"adapter"
    initial_adapter = args.output_dir/"pissa_init"
    save_options = {}
    if args.condition == "L6":
        save_options["path_initial_model_for_weight_conversion"] = str(
            initial_adapter)
    model.save_pretrained(
        adapter, safe_serialization=True, save_embedding_layers=False, **save_options
    )
    if args.condition == "L6":
        model.set_adapter("default")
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
        "fixed_epoch_candidate": (
            args.limit is None and args.epochs == PLANNED_EPOCHS and epoch == MATCHED_EPOCH
        ),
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
        report.update(DORA_SETTINGS)
        magnitude_params = sum(
            p.numel() for name, p in model.named_parameters()
            if p.requires_grad and ".lora_magnitude_vector." in name
        )
        report["lora_use_dora"] = True
        report["dora_magnitude_params"] = magnitude_params
        report["dora_direction_params"] = report["trainable_params"] - \
            magnitude_params
    if args.condition == "L6":
        exported = peft.PeftConfig.from_pretrained(adapter)
        with safe_open(adapter / "adapter_model.safetensors", framework="pt") as weights:
            exported_params = sum(prod(weights.get_slice(
                key).get_shape()) for key in weights.keys())
        report.update({
            "lora_initialization": config.init_lora_weights,
            "pissa_initial_adapter_sha256": sha256_file(initial_adapter / "adapter_model.safetensors"),
            "exported_lora_rank": exported.r,
            "exported_lora_alpha": exported.lora_alpha,
            "exported_adapter_params": exported_params,
        })
    (checkpoint / "train_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved epoch {epoch}: {adapter}", flush=True)


def main():
    wall_start = time.perf_counter()
    args = parse_args()
    if args.i1_root is not None:
        manifest = json.loads(
            Path("splits/gsm8k-v1.json").read_text(encoding="utf-8"))
        reference = load_shared_l1(args.i1_root, manifest, args)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        report_path = args.output_dir / "l1_reference.json"
        report_path.write_text(json.dumps(
            reference, indent=2) + "\n", encoding="utf-8")
        print(f"Reused I1 checkpoint: {reference['checkpoint']}", flush=True)
        return
    records, manifest = load_train_split(args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    for model, metrics in run_sft(records, args):
        save_checkpoint(model, args, manifest, metrics, wall_start)


if __name__ == "__main__":
    main()
