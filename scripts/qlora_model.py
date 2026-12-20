from importlib.metadata import version

import torch
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from eval_base import MODEL_NAME
from lora_conditions import build_standard_lora_config
from train_ift import MODEL_REVISION


def build_nf4_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_qlora_base():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("L4 requires a BF16-capable CUDA GPU")
    quantization = build_nf4_config()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, padding_side="left"
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
        use_safetensors=True,
        quantization_config=quantization,
        device_map={"": torch.cuda.current_device()},
    )
    if not getattr(base, "is_loaded_in_4bit", False):
        raise RuntimeError("L4 base did not load in 4-bit precision")
    return base, tokenizer


def build_qlora_model(*, gradient_checkpointing: bool = True):
    base, tokenizer = load_qlora_base()
    tokenizer.padding_side = "right"
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    config = build_standard_lora_config("L1")
    model = get_peft_model(base, config, revision=MODEL_REVISION)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    return model, tokenizer, trainable


def qlora_precision(model):
    return {
        "base_precision": "nf4",
        "quantization_config": model.config.quantization_config.to_dict(),
        "base_dtype": str(model.get_input_embeddings().weight.dtype),
        "bitsandbytes_version": version("bitsandbytes"),
    }


def load_qlora_eval_base(revision):
    if revision != MODEL_REVISION:
        raise ValueError("L4 evaluation requires the pinned base revision")
    base, tokenizer = load_qlora_base()
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=False)
    return base.eval(), tokenizer
