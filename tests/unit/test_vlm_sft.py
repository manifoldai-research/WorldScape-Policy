"""Regression coverage for selecting the optional VLM-only training backend."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from worldscape_policy.cli.config_composition import load_composed_config
from worldscape_policy.cli.train import run_config
from worldscape_policy.vlm_sft import train


ROOT = Path(__file__).resolve().parents[2]


def test_vlm_only_skips_native_initialization(monkeypatch):
    config = OmegaConf.create(
        {
            "training": {"train_vlm_only": True},
            "model": {"unused": "${oc.env:UNSET_NATIVE_WAM_MODEL_PATH}"},
        }
    )
    backend = Mock()
    monkeypatch.setattr(train, "run_vlm_sft", backend)
    assert run_config(config) is None
    backend.assert_called_once_with(config)


@pytest.mark.parametrize("training", [{}, {"train_vlm_only": False}])
def test_default_route_still_validates_native_config(training):
    with pytest.raises(ValueError, match="native training config is missing 'model'"):
        run_config(OmegaConf.create({"training": training}))


def test_default_sft_recipe(monkeypatch):
    monkeypatch.setenv("VLM_MODEL", "/models/qwen")
    monkeypatch.setenv("VLM_DATASET", "/datasets/photos.jsonl")
    monkeypatch.setenv("VLM_OUTPUT_DIR", "/checkpoints/lora")
    config = load_composed_config(ROOT / "configs/vlm" / "sft.yaml")
    options = train.swift_options(config)
    assert options["model"] == "/models/qwen"
    assert options["tuner_type"] == "lora"
    assert "external_plugins" not in options
    assert options["dataset"] == ["/datasets/photos.jsonl"]


def test_custom_dataset_plugin_with_multiple_sources():
    plugin = ROOT / "examples/vlm/robot_planning_adapter.py"
    config = OmegaConf.create(
        {
            "vlm": {
                "model": "Qwen",
                "dataset": ["robot_planning", "other"],
                "output_dir": "run",
                "adapter": str(plugin),
                "args": {"max_steps": 2},
            }
        }
    )
    options = train.swift_options(config)
    assert options["dataset"] == ["robot_planning", "other"]
    assert options["external_plugins"] == [str(plugin)]
    assert options["max_steps"] == 2
