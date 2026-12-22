import argparse
import json
import re
import time
from pathlib import Path

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StopStringCriteria,
    StoppingCriteria,
    StoppingCriteriaList,
)

from gsm8k_eval import behavior_metrics, score_response, summarize
from prepare_gsm8k import load_jsonl, sha256_file
from run_cost import add_cost_argument, wall_metrics


MODEL_NAME = "allenai/OLMo-2-0425-1B"
PROMPT_VERSION = "gsm8k-2shot-v1"
DEMO_IDS = ("gsm8k-train-00000", "gsm8k-train-00002")
STOP_STRING = "\nQuestion:"
MAX_NEW_TOKENS = 256
DTYPE = torch.bfloat16


def build_prompt(question: str, demonstrations: list[dict]) -> str:
    examples = [
        f"Question: {demo['question']}\nAnswer: {demo['answer']}"
        for demo in demonstrations
    ]
    examples.append(f"Question: {question}\nAnswer:")
    return "\n\n".join(examples)


def load_model(revision: str):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This evaluation requires a BF16-capable CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=revision, padding_side="left"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        revision=revision,
        dtype=DTYPE,
        use_safetensors=True,
    )
    return model.to("cuda").eval(), tokenizer


class TrackStops(StoppingCriteria):
    def __init__(self, stop_string, eos_id, prompt_width, input_ids):
        self.stop_string = stop_string
        self.eos_id = eos_id
        self.prompt_width = prompt_width
        self.lengths = input_ids.new_zeros(input_ids.shape[0])

    def __call__(self, input_ids, scores, **kwargs):
        stopped = self.stop_string(input_ids, scores)
        ended = stopped | (input_ids[:, -1] == self.eos_id)
        step = input_ids.shape[1] - self.prompt_width
        self.lengths = torch.where(
            (self.lengths == 0) & ended, step, self.lengths
        )
        return stopped


@torch.inference_mode()
def generate_batch(
    model, tokenizer, prompts: list[str], stop_string, *,
    temperature: float | None = None, max_new_tokens: int = MAX_NEW_TOKENS,
) -> list[dict]:
    inputs = tokenizer(
        prompts, padding=True, return_tensors="pt", add_special_tokens=False
    ).to(model.device)
    prompt_width = inputs["input_ids"].shape[1]
    if prompt_width + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt exceeds context budget")

    tracker = TrackStops(
        stop_string, model.config.eos_token_id, prompt_width, inputs["input_ids"]
    )
    sampling_kwargs = {}

    if temperature is not None:
        if temperature <= 0:
            raise ValueError("Temperature must be positive")

        sampling_kwargs = {
            "temperature": temperature,
            "top_k": 0,
            "top_p": 1.0,
        }
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature is not None,
        num_beams=1,
        use_cache=True,
        stopping_criteria=StoppingCriteriaList([tracker]),
        eos_token_id=model.config.eos_token_id,
        pad_token_id=model.config.pad_token_id,
        **sampling_kwargs,
    )
    continuations = output_ids[:, prompt_width:].tolist()
    lengths = tracker.lengths.tolist()
    input_lengths = inputs["attention_mask"].sum(dim=1).tolist()
    return [
        describe_generation(
            tokenizer, ids[:length or len(ids)], input_length,
            model.config.eos_token_id, max_new_tokens,
        )
        for ids, length, input_length in zip(continuations, lengths, input_lengths, strict=True)
    ]


def describe_generation(tokenizer, generated_ids, input_length, eos_id,
                        max_new_tokens=MAX_NEW_TOKENS) -> dict:
    raw_response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    response = raw_response
    if STOP_STRING in raw_response:
        response = raw_response.split(STOP_STRING, 1)[0]
        finish_reason = "next_question"
    elif generated_ids and generated_ids[-1] == eos_id:
        finish_reason = "eos"
    elif len(generated_ids) == max_new_tokens:
        finish_reason = "length"
    else:
        raise RuntimeError(
            "Generation stopped without a recognized stop condition")

    return {
        "response": response.strip(),
        "raw_response": raw_response,
        "input_tokens": input_length,
        "output_tokens": len(generated_ids),
        "finish_reason": finish_reason,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate OLMo Base on GSM8K dev.")
    parser.add_argument("--revision", required=True,
                        help="Full Hugging Face commit SHA")
    parser.add_argument("--limit", type=int,
                        help="Evaluate the first N dev examples")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-shots", type=int, choices=(0, 2), default=2)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    add_cost_argument(parser)
    parser.add_argument("--adapter", type=Path,
                        help="Path to a local LoRA adapter directory",)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a full 40-character commit SHA")
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("--batch-size and --max-new-tokens must be positive")
    return args


def evaluation_name(args: argparse.Namespace) -> str:
    name = "dev" if args.limit is None else f"dev_smoke_{args.limit}"
    default_batch = 12 if args.limit is None else 1
    if args.batch_size != default_batch:
        name += f"_batch_{args.batch_size}"
    if args.num_shots == 0:
        name += "_0shot"
    if args.max_new_tokens != MAX_NEW_TOKENS:
        name += f"_tokens_{args.max_new_tokens}"
    return name


def load_evaluation_model(revision, adapter):
    if adapter is None:
        model, tokenizer = load_model(revision)
        return model, tokenizer, {}

    from peft import PeftConfig, PeftModel
    from dora_norm import DORA_SETTINGS, dora_layers

    config = PeftConfig.from_pretrained(adapter)
    if (config.base_model_name_or_path, config.revision) != (MODEL_NAME, revision):
        raise ValueError(
            "Adapter was trained on a different base model or revision")

    report_path = adapter.parent / "train_metrics.json"
    training = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file() else {}
    )
    precision = {}
    if training.get("condition") == "L5" and not getattr(config, "use_dora", False):
        raise ValueError("L5 requires a DoRA adapter")
    if getattr(config, "use_dora", False):
        for key, value in DORA_SETTINGS.items():
            if training.get(key, value) != value:
                raise ValueError(f"Incompatible DoRA setting: {key}")
        precision.update(DORA_SETTINGS)
    if training.get("condition") == "L4":
        from qlora_model import load_qlora_eval_base, qlora_precision

        digest = sha256_file(adapter / "adapter_model.safetensors")
        if training["revision"] != revision or training["adapter_sha256"] != digest:
            raise ValueError("L4 checkpoint does not match its training report")
        model, tokenizer = load_qlora_eval_base(revision)
        precision = qlora_precision(model)
        for key in ("base_precision", "quantization_config", "base_dtype"):
            if precision[key] != training[key]:
                raise ValueError(f"L4 evaluation differs from training in {key}")
    else:
        model, tokenizer = load_model(revision)

    with dora_layers(config):
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
    return model, tokenizer, precision


def main() -> None:
    wall_start = time.perf_counter()
    args = parse_args()
    manifest_path = Path("splits/gsm8k-v1.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_path = Path("data/processed/train.jsonl")
    dev_path = Path("data/processed/dev.jsonl")
    for split, path in (("train", train_path), ("dev", dev_path)):
        if sha256_file(path) != manifest[f"{split}_sha256"]:
            raise ValueError(f"{split} dataset hash mismatch")

    records = load_jsonl(dev_path)
    train_by_id = {row["id"]: row for row in load_jsonl(train_path)}
    demo_ids = DEMO_IDS[:args.num_shots]
    demonstrations = [train_by_id[record_id] for record_id in demo_ids]
    if args.limit is not None:
        if not 1 <= args.limit <= len(records):
            raise ValueError("Invalid evaluation limit")
        records = records[:args.limit]

    run_name = evaluation_name(args)

    if args.adapter is None:
        output_dir = Path("outputs") / f"base_{run_name}"
    else:
        output_dir = args.adapter.parent / run_name

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    report_path = (
        Path(f"results/base_{run_name}.json")
        if args.limit is None and args.adapter is None and args.batch_size == 12
        else output_dir / "metrics.json"
    )

    print(
        f"Evaluating {MODEL_NAME}@{args.revision} on {len(records)} dev examples")
    model, tokenizer, precision = load_evaluation_model(
        args.revision, args.adapter)
    stop_string = StopStringCriteria(tokenizer, [STOP_STRING])
    results = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()

    with predictions_path.open("w", encoding="utf-8", newline="\n") as file:
        for start in range(0, len(records), args.batch_size):
            batch = records[start: start + args.batch_size]
            prompts = [build_prompt(row["question"], demonstrations)
                       for row in batch]
            generations = generate_batch(
                model, tokenizer, prompts, stop_string, max_new_tokens=args.max_new_tokens)
            for record, generation in zip(batch, generations, strict=True):
                score = score_response(
                    generation["response"], record["answer"])
                result = {
                    "id": record["id"],
                    "question": record["question"],
                    **generation,
                    **score,
                }
                results.append(result)
                file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()

            if start == 0:
                print(f"\n--- First prompt ---\n{prompts[0]}")
                print(
                    f"\n--- First response ---\n{generations[0]['response']}")
            completed = len(results)
            if completed // 10 > start // 10 or completed == len(records) or args.limit is not None:
                current = summarize(results)
                print(
                    f"[{completed}/{len(records)}] "
                    f"acc={current['accuracy']:.2%} "
                    f"parse={current['parse_rate']:.2%} "
                    f"trunc={current['truncation_rate']:.2%}"
                )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    report = {
        "model": MODEL_NAME,
        "revision": args.revision,
        "split": "dev",
        "split_version": manifest["split_version"],
        "train_sha256": manifest["train_sha256"],
        "dev_sha256": manifest["dev_sha256"],
        "prompt_version": PROMPT_VERSION if demo_ids else "gsm8k-0shot-v1",
        "demo_ids": list(demo_ids),
        "num_shots": args.num_shots,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "stop_string": STOP_STRING,
        "eos_token_id": model.config.eos_token_id,
        "dtype": precision.get("quantization_config", {}).get(
            "bnb_4bit_compute_dtype", str(DTYPE).removeprefix("torch.")
        ),
        **precision,
        "batch_size": args.batch_size,
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "eval_seconds": elapsed,
        "eval_gpu_hours": elapsed / 3600,
        "generated_tokens": sum(row["output_tokens"] for row in results),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        **summarize(results),
        **behavior_metrics(results),
    }
    if args.adapter is not None:
        report["adapter"] = str(args.adapter)
        report["adapter_sha256"] = sha256_file(
            args.adapter / "adapter_model.safetensors")
    report["generated_tokens_per_second"] = report["generated_tokens"] / elapsed
    report.update(wall_metrics(wall_start, args.hourly_rate))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = json.dumps(report, indent=2, ensure_ascii=False)
    report_path.write_text(report_text + "\n", encoding="utf-8", newline="\n")
    print(report_text)
    print(f"Predictions: {predictions_path}\nMetrics: {report_path}")


if __name__ == "__main__":
    main()
