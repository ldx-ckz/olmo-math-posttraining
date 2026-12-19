from copy import deepcopy

import torch
from peft import (
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

from grpo import token_logps
from peft.tuners.tuners_utils import cast_adapter_dtype


def freeze_reference(model):
    state = get_peft_model_state_dict(
        model,
        adapter_name="default",
        save_embedding_layers=False,
    )

    model.add_adapter(
        "reference",
        deepcopy(model.peft_config["default"]),
    )

    cast_adapter_dtype(
        model,
        "reference",
    )

    set_peft_model_state_dict(
        model,
        state,
        adapter_name="reference",
    )

    model.set_adapter("default")

    model.set_requires_grad(
        "reference",
        False,
    )


@torch.no_grad()
def reference_logps(model, ids, attention, temperature):
    was_training = model.training

    try:
        model.eval()

        model.set_adapter("reference")

        model.set_requires_grad("reference", False)

        logits = model(
            input_ids=ids,
            attention_mask=attention,
            use_cache=False,
        ).logits

        return token_logps(
            logits,
            ids,
            temperature,
        )

    finally:
        model.set_adapter("default")

        model.train(was_training)
