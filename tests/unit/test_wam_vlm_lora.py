import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from tests.helpers.fixture_model_config import fixture_native_model_config
from worldscape_policy.checkpoint.loader import VLM_PARAMETERS_KEY, checkpoint_vlm_parameters
from worldscape_policy.cli.train import _apply_freezing, _checkpoint_config_metadata
from worldscape_policy.conditioning.vlm import qwen3vl
from worldscape_policy.native_builder import (
    _attach_vlm_lora,
    _instantiate,
    build_wan22_policy_from_checkpoint,
)
from worldscape_policy.training.objective import CompositeObjective
from worldscape_policy.training.trainer import NativeTrainer


def test_default_lora_options_preserve_old_resume_identity():
    old = OmegaConf.create({"model": {}, "training": {"max_steps": 2}, "objective": {}})
    current = OmegaConf.merge(
        old,
        {
            "model": {"vlm_lora_path": None},
        },
    )
    assert _checkpoint_config_metadata(old) == _checkpoint_config_metadata(current)


def test_weights_only_safetensors_has_no_training_recipe(tmp_path):
    from safetensors.torch import save_file
    from worldscape_policy.checkpoint import load_checkpoint_state_dict

    path = tmp_path / "model.safetensors"
    weight = torch.tensor([1.0])
    save_file({"weight": weight}, path)
    assert checkpoint_vlm_parameters(path) is None
    torch.testing.assert_close(load_checkpoint_state_dict(path)["weight"], weight)


@pytest.mark.parametrize("single_file", [False, True])
def test_resume_rebuilds_adapter_without_external_files(
    tmp_path, monkeypatch, single_file
):
    from worldscape_policy.cli import train

    recipe = OmegaConf.create(
        {
            "model": {"vlm_lora_path": "/missing/sft", "model_config": {"model": {"mode": "auto"}}},
        }
    )
    parameters = {
        "vlm_input_mode": "joint_window",
        "vlm_max_history_frames": 12,
        "planning_num_tokens": 4,
        "lora_config": {"r": 4, "target_modules": ["q_proj"]},
    }
    saved_recipe = OmegaConf.create(recipe)
    OmegaConf.update(saved_recipe.model.model_config, VLM_PARAMETERS_KEY, parameters)

    def trainer(policy, config):
        return NativeTrainer(
            policy=policy,
            optimizer=torch.optim.AdamW(policy.parameters()),
            objective=CompositeObjective(),
            noise_kernel=None,
            config_metadata=_checkpoint_config_metadata(config),
        )

    weights = nn.Linear(2, parameters["lora_config"]["r"])
    checkpoint = tmp_path / ("step-1.pt" if single_file else "checkpoint-1")
    trainer(weights, saved_recipe).save_checkpoint(checkpoint)

    def build(options, **kwargs):
        assert kwargs["vlm_lora_path"] is None
        restored = OmegaConf.select(options.model_config, VLM_PARAMETERS_KEY)
        assert restored == parameters
        return nn.Linear(2, restored.lora_config.r)

    monkeypatch.setattr(train, "instantiate", build)
    restored = train._build_training_model(recipe, checkpoint)
    trainer(restored, recipe).load_checkpoint(checkpoint)
    torch.testing.assert_close(restored.weight, weights.weight, rtol=0, atol=0)
    assert "vlm_lora_path" not in _checkpoint_config_metadata(recipe)["model"]


@pytest.fixture
def generation_config():
    config = Path(__file__).resolve().parents[2] / "configs/wam/wan22_5b.yaml"
    return OmegaConf.load(config).model.generation_config


@pytest.mark.parametrize("embedded_in_recipe", [False, True])
def test_embedded_and_external_lora_conflict_before_loading_weights(
    tmp_path, generation_config, embedded_in_recipe
):
    model = OmegaConf.create(fixture_native_model_config(auto=True))
    OmegaConf.update(model, VLM_PARAMETERS_KEY, {"lora_config": {"r": 4}})
    checkpoint = None
    if not embedded_in_recipe:
        checkpoint = tmp_path
        (checkpoint / "config.json").write_text(
            json.dumps({"worldscape_policy_model_config": OmegaConf.to_container(model)})
        )
        model = fixture_native_model_config(auto=True)
    with pytest.raises(ValueError, match="Unset VLM_LORA_PATH"):
        build_wan22_policy_from_checkpoint(
            checkpoint, visual_input_range="uint8", model_config=model,
            generation_config=generation_config, vlm_lora_path="/external",
        )


def test_interactive_weight_overlay_skips_vlm_metadata(tmp_path, monkeypatch, generation_config):
    from worldscape_policy import native_builder
    from worldscape_policy.cli.train import _build_training_model

    weights = nn.Linear(2, 1).state_dict()
    torch.save(weights, tmp_path / "policy.pt")
    (tmp_path / "config.json").write_text("unrelated sidecar")
    monkeypatch.setattr(native_builder, "_instantiate", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(native_builder, "build_wan22_policy", lambda **kwargs: nn.Linear(2, 1))
    recipe = OmegaConf.create({
        "model": {
            "_target_": "worldscape_policy.native_builder.build_wan22_policy_from_checkpoint",
            "model_config": fixture_native_model_config(),
            "generation_config": generation_config,
            "visual_input_range": "uint8",
            "checkpoint_dir": str(tmp_path),
            "initialization": "checkpoint_overlay",
        },
    })
    restored = _build_training_model(recipe, None)
    torch.testing.assert_close(restored.state_dict(), weights, rtol=0, atol=0)
    recipe.model.checkpoint_dir = None
    recipe.model.initialization = "components"
    _build_training_model(recipe, tmp_path)


def test_qwen_lora_stays_frozen_and_round_trips_with_wam_weights(tmp_path, monkeypatch):
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    class TinyQwenInterface(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            config = Qwen3VLConfig(
                text_config=dict(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    vocab_size=64,
                    rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
                ),
                vision_config=dict(
                    depth=1,
                    hidden_size=32,
                    intermediate_size=64,
                    num_heads=4,
                    out_hidden_size=32,
                    deepstack_visual_indexes=[],
                ),
            )
            self.model = Qwen3VLForConditionalGeneration(config)

    monkeypatch.setattr(qwen3vl, "Qwen3VLInterface", TinyQwenInterface)
    policy = nn.Module()
    policy.condition_router = nn.Module()
    policy.condition_router.auto = nn.Module()
    policy.wam = nn.Linear(64, 1)
    encoder = qwen3vl.QwenPlanningEncoder()
    policy.condition_router.auto.vlm = encoder
    recipe = OmegaConf.create(
        {
            "freeze": {
                "strict": False,
                "config": {
                    "_target_": "worldscape_policy.training.freezing.NativeFreezeConfig",
                    "vlm": True,
                },
            }
        }
    )
    old_keys = tuple(encoder.state_dict())
    _apply_freezing(recipe, policy, False)
    assert not any(p.requires_grad for p in encoder.parameters())
    assert tuple(encoder.state_dict()) == old_keys

    base_state = {n: p.clone() for n, p in encoder.state_dict().items()}
    # Simulate a standalone SFT export with nonzero adapter weights.
    external = get_peft_model(
        encoder.vlm.model, LoraConfig(task_type="CAUSAL_LM", r=4, target_modules=["q_proj"])
    )
    with torch.no_grad():
        for name, parameter in external.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.05)
        tokens = torch.tensor([[1, 2, 3]])
        expected = external.eval()(input_ids=tokens).logits
    adapter_dir = tmp_path / "adapter"
    external.save_pretrained(adapter_dir)

    frozen = qwen3vl.QwenPlanningEncoder()
    frozen.load_state_dict(base_state, strict=True)
    prefix = "condition_router.auto.vlm.vlm.model."
    loaded = {prefix + name for name in frozen.vlm.model.state_dict()}
    raw = set()
    _attach_vlm_lora(frozen, str(adapter_dir), raw, loaded)
    assert raw and all("lora_" in name for name in raw)
    assert loaded | raw == {prefix + name for name in frozen.vlm.model.state_dict()}
    policy.condition_router.auto.vlm = frozen
    _apply_freezing(recipe, policy, False)
    policy.train()
    assert not frozen.vlm.model.training
    assert not any(p.requires_grad for p in frozen.parameters())
    logits = frozen.vlm.model(input_ids=tokens).logits
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    assert not logits.requires_grad
    policy.wam(logits).sum().backward()
    assert policy.wam.weight.grad is not None
    assert all(p.grad is None for p in frozen.parameters())

    # Native inference reconstructs from the serialized structure and full WAM state.
    restored = _instantiate(
        {
            "_target_": "worldscape_policy.conditioning.vlm.qwen3vl.QwenPlanningEncoder",
            "lora_config": frozen.lora_config,
        }
    )
    assert restored.lora_config == frozen.lora_config
    restored.load_state_dict(frozen.state_dict(), strict=True)
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored.vlm.model(input_ids=tokens).logits, expected, rtol=0, atol=0)
