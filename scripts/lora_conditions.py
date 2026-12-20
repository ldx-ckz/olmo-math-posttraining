from peft import LoraConfig, TaskType

from train_ift import TARGET_MODULES

STANDARD_LORA = {
    "L1": (8, TARGET_MODULES),
    "L2": (32, TARGET_MODULES),
    "L3": (46, ("q_proj", "v_proj")),
}


def build_standard_lora_config(condition: str, *, use_dora: bool = False) -> LoraConfig:
    rank, targets = STANDARD_LORA[condition]
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=2*rank,
        lora_dropout=0.0,
        init_lora_weights=True,
        target_modules=list(targets),
        bias="none",
        use_dora=use_dora
    )


def build_pissa_config() -> LoraConfig:
    config = build_standard_lora_config("L1")
    config.init_lora_weights = "pissa"
    return config
