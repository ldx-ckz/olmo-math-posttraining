from peft import get_peft_model

from dora_norm import dora_layers
from eval_base import load_model
from lora_conditions import build_standard_lora_config, build_pissa_config
from train_ift import MODEL_REVISION


def build_standard_lora_model(condition: str, *, gradient_checkpointing: bool = True):
    config = build_standard_lora_config(condition)
    return build_lora_training_model(config, gradient_checkpointing=gradient_checkpointing)


def build_dora_model(*, gradient_checkpointing: bool = True):
    config = build_standard_lora_config("L1", use_dora=True)
    return build_lora_training_model(config, gradient_checkpointing=gradient_checkpointing)


def build_lora_training_model(config, *, gradient_checkpointing: bool):
    base, tokenizer = load_model(MODEL_REVISION)
    tokenizer.padding_side = "right"

    if gradient_checkpointing:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    with dora_layers(config):
        model = get_peft_model(base, config, revision=MODEL_REVISION)
    model.train()
    trainable = [param for param in model.parameters() if param.requires_grad]
    return model, tokenizer, trainable


def build_pissa_model(*, gradient_checkpointing: bool = True):
    return build_lora_training_model(build_pissa_config(),
                                     gradient_checkpointing=gradient_checkpointing)
