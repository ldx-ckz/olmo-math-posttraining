from contextlib import nullcontext
from unittest.mock import patch

import torch
from peft.tuners.lora import variants
from peft.tuners.lora.dora import DoraLinearLayer


NORM_SCALE = 2.0 ** 48
DORA_SETTINGS = {"dora_norm_method": "scaled_l2", "dora_norm_scale": NORM_SCALE}


class ScaledDoraLinearLayer(DoraLinearLayer):
    def get_weight_norm(self, weight, lora_weight, scaling):
        if self.fan_in_fan_out or weight.ndim != 2:
            raise ValueError("Expected OLMo linear projections")
        value = weight + scaling * lora_weight
        norm = torch.linalg.vector_norm(value.float() * NORM_SCALE, dim=1)
        return (norm / NORM_SCALE).to(value.dtype)


def dora_layers(config):
    if not getattr(config, "use_dora", False):
        return nullcontext()
    return patch.object(variants, "DoraLinearLayer", ScaledDoraLinearLayer)
