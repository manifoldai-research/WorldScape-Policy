"""Optional PEFT support for the native Qwen planning encoder."""

from __future__ import annotations

import json
from typing import Any

from torch import nn


def attach_lora(
    model: nn.Module, *, path: str | None = None, config: dict[str, Any] | None = None
) -> tuple[nn.Module, dict[str, Any]]:
    from peft import LoraConfig, PeftModel, get_peft_model

    if path is not None:
        adapter = LoraConfig.from_pretrained(path)
    elif config is not None:
        adapter = LoraConfig(**config)
    else:
        raise ValueError("An adapter path or saved LoRA configuration is required")
    if (
        adapter.peft_type != "LORA"
        or adapter.bias != "none"
        or adapter.modules_to_save
        or adapter.trainable_token_indices
    ):
        raise ValueError(
            "WAM requires a LoRA-only adapter without additional trainable base weights"
        )
    if path is None:
        wrapped = get_peft_model(model, adapter)
    else:
        wrapped = PeftModel.from_pretrained(model, path, config=adapter, is_trainable=False)
    # PEFT uses sets for some target selectors. Store plain JSON in native bundles.
    saved = json.loads(json.dumps(adapter.to_dict(), default=sorted))
    # Native model_config owns the base model location. PEFT may rewrite this
    # path during reconstruction, which would also change exact-resume metadata.
    saved.pop("base_model_name_or_path", None)
    saved.pop("revision", None)
    return wrapped.requires_grad_(False).eval(), saved
