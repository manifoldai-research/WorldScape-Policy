from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from worldscape_policy.conditioning.auto_conditioner import AutoConditioner
from worldscape_policy.conditioning.vlm import joint_window
from worldscape_policy.data.vlm_window import with_window
from worldscape_policy.memory.event.memory import EventMemoryFusion
from worldscape_policy.types import ObservationBatch, PromptBatch


def test_instruction_positions_use_the_tokenizer_normalizer():
    from tokenizers import Tokenizer, decoders, models, normalizers
    from transformers import PreTrainedTokenizerFast

    raw = "cafe\u0301 ならへ\u3099る ﬁ"
    normalized = "café ならべる fi"
    vision_end = "<|vision_end|>"
    suffix = "\nOverall goal: " + normalized + "\nNext task"
    vocab = {char: i for i, char in enumerate(dict.fromkeys(suffix))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.normalizer = normalizers.NFKC()
    backend.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, additional_special_tokens=[vision_end]
    )
    ids = tokenizer(vision_end + suffix, add_special_tokens=False).input_ids

    positions = joint_window.instruction_positions(tokenizer, ids, raw)
    assert positions == joint_window.instruction_positions(tokenizer, ids, normalized)
    assert tokenizer.decode([ids[i] for i in positions]) == normalized


@pytest.mark.parametrize("mask_key", [None, "is_exec", "meta.is_exec"])
def test_raw_window_uses_original_frame_clock_and_includes_anchor_once(mask_key):
    from worldscape_policy.data.schema import EventSample

    frames = np.arange(251, dtype=np.uint8)[:, None, None, None].repeat(3, axis=-1)
    arrays = {"video": frames}
    execution = np.arange(251) >= 50
    execution[74:77] = False
    if mask_key is not None:
        arrays[mask_key] = execution[:, None]
    sample = EventSample(
        episode_id="e",
        event_id="1",
        observations={"video": frames[:1]},
        actions=np.zeros((1, 1)),
        robot_state=np.zeros((1, 1)),
        high_level_instruction="sort",
        event_instruction="pick",
        goal_image=None,
        demo_video=None,
        history_head_frames=None,
        embodiment="arm",
        task_id="sort",
        session_id="e",
        source_indices={"anchors": [int(execution.sum()) - 1 if mask_key else 250]},
    )
    result = with_window(sample, arrays, 8)
    pixels = result.observations["vlm_window"][:, 0, 0, 0]
    if mask_key:
        assert pixels.tolist() == [50, *range(100, 251, 25)]
    else:
        assert pixels.tolist() == list(range(50, 251, 25))
    first = with_window(
        replace(sample, source_indices=None, provenance={"source_start": 0}), arrays, 8
    )
    assert first.observations["vlm_window"][:, 0, 0, 0].tolist() == ([50] if mask_key else [0])


@pytest.mark.parametrize("gap", [0, 4])
def test_auto_window_respects_history_limit_and_padding(monkeypatch, gap):
    lengths = []

    def encode(template, model, images, instruction):
        lengths.append(("auto", len(images), images[-1].getpixel((0, 0))[0]))
        return torch.zeros(201 + 16 * (len(images) - 1), 4), None

    monkeypatch.setattr(joint_window, "encode_window", encode)
    encoder = SimpleNamespace(
        vlm=SimpleNamespace(model=None), window_template=object(), vlm_max_history_frames=8
    )
    frames = torch.arange(21, dtype=torch.uint8).view(1, 21, 1, 1, 1).expand(2, 21, 3, 2, 2)
    mask = torch.ones((2, 21), dtype=torch.bool)
    mask[0, 15:15 + gap] = False
    mask[1, 1:] = False
    result = joint_window.encode_batch(encoder, frames, mask, ["first", "second"])
    assert lengths == [("auto", 9 - gap, 20), ("auto", 1, 0)]
    assert result.history_mask.sum(1).tolist() == [8 - gap, 0]


def test_online_window_bypasses_empty_history_and_backpropagates_to_fusion():
    frames = torch.zeros(2, 2, 3, 4, 4, dtype=torch.uint8)
    frame_mask = torch.tensor([[True, False], [True, True]])
    features = torch.randn(2, 217, 8).bfloat16()
    feature_mask = torch.arange(217) < torch.tensor([201, 217])[:, None]

    class Encoder(nn.Module):
        vlm_input_mode = "joint_window"

        def encode_planning(self, *, vlm_window, vlm_window_mask, **kwargs):
            assert vlm_window is frames
            assert vlm_window_mask is frame_mask
            return joint_window.unpack_features(features, feature_mask)

    conditioner = AutoConditioner(
        vlm=Encoder(),
        token_pooler=nn.Identity(),
        projector=nn.Linear(8, 8),
        event_memory=EventMemoryFusion(8),
        output_norm=nn.LayerNorm(8),
    )
    obs = ObservationBatch(
        torch.zeros(2, 1, 1, 3, 4, 4),
        torch.zeros(2, 1, 3, 4, 4),
        torch.zeros(2, 1, 4),
        torch.zeros(2, dtype=torch.long),
        vlm_window=frames,
        vlm_window_mask=frame_mask,
    )

    out = conditioner(
        observation=obs,
        prompts=PromptBatch(vlm_planning_text=["a", "b"]),
        event_memory=None,
        training=True,
    ).cross_attention_tokens
    assert out.shape == (2, 512, 8)
    assert torch.equal(
        out[0, :200], conditioner.output_norm(conditioner._project(features[:, :200]))[0]
    )
    assert out[:, 200:].count_nonzero() == 0
    out[:, 0, 0].sum().backward()
    assert conditioner.event_memory.query_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("resume", [True, False])
@pytest.mark.parametrize(
    "saved_parameters",
    [{"vlm_input_mode": "joint_window", "vlm_max_history_frames": 20}, {"planning_num_tokens": 8}],
)
def test_window_mode_from_resume_or_new_recipe(tmp_path, monkeypatch, saved_parameters, resume):
    import json
    from omegaconf import OmegaConf
    from worldscape_policy.cli import train

    key = "model.condition_router.auto.vlm.parameters"
    saved = OmegaConf.create({})
    OmegaConf.update(saved, key, saved_parameters)
    (tmp_path / "config.json").write_text(
        json.dumps({"worldscape_policy_model_config": OmegaConf.to_container(saved)})
    )
    recipe = OmegaConf.create({
        "model": {"checkpoint_dir": str(tmp_path), "model_config": {"model": {"mode": "auto"}}}
    })
    new_parameters = {"vlm_input_mode": "joint_window", "vlm_max_history_frames": 8}
    OmegaConf.update(recipe.model.model_config, key, new_parameters)
    monkeypatch.setattr(train, "instantiate", lambda *_args, **_kwargs: nn.Module())
    train._build_training_model(recipe, tmp_path if resume else None)
    assert OmegaConf.select(recipe.model.model_config, key) == (saved_parameters if resume else new_parameters)


def test_window_templates_keep_native_qwen_patch_projection(monkeypatch):
    pytest.importorskip("swift")
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed

    patch = Qwen3VLVisionPatchEmbed(
        SimpleNamespace(patch_size=2, temporal_patch_size=2, in_channels=3, hidden_size=8)
    )
    visual = SimpleNamespace(forward=None, patch_embed=patch)
    model = SimpleNamespace(model=SimpleNamespace(visual=visual), _expand_inputs_for_generation=None)

    def get_processor(model_id, *, model_type, use_hf):
        assert model_id == "org/qwen" and use_hf is True
        return object()

    monkeypatch.setattr("swift.model.get_processor", get_processor)
    monkeypatch.setattr(
        "swift.template.get_template", lambda *args, **kwargs: SimpleNamespace(set_mode=lambda mode: None)
    )
    native_forward = patch.forward
    for _ in range(2):
        joint_window.make_window_template("org/qwen", model)
        assert patch.forward == native_forward


@pytest.mark.parametrize("size", [(448, 448), (448, 512)])
def test_history_compression_preserves_current_grid_and_deepstack(size):
    import torch
    from torch.nn.functional import adaptive_avg_pool2d

    pytest.importorskip("swift")
    from worldscape_policy.vlm_sft.head_window import install_history_pooling

    rows, cols = size[1] // 32, size[0] // 32
    values = torch.arange(2 * rows * cols, dtype=torch.float32).view(2, rows, cols)

    def visual_forward(pixels, *, grid_thw):
        assert grid_thw.tolist() == [[1, rows * 2, cols * 2]] * 2
        return SimpleNamespace(pooler_output=pixels, deepstack_features=[2 * pixels])

    visual = SimpleNamespace(forward=visual_forward)
    model = SimpleNamespace(
        model=SimpleNamespace(visual=visual), _expand_inputs_for_generation=None
    )
    install_history_pooling(model, size)
    lang_grid = torch.tensor([[1, 8, 8], [1, rows * 2, cols * 2]])
    output = visual.forward(values.view(-1, 1), grid_thw=lang_grid)
    expected = torch.cat([adaptive_avg_pool2d(values[:1], (4, 4)).flatten(), values[1].flatten()])
    torch.testing.assert_close(output.pooler_output.flatten(), expected)
    torch.testing.assert_close(output.deepstack_features[0].flatten(), 2 * expected)


def test_joint_loader_configures_online_windows():
    from omegaconf import OmegaConf
    from worldscape_policy.cli.train import _build_data_loader

    config = OmegaConf.create(
        {
            "data_loader": {"_target_": "builtins.dict", "dataset_kwargs": {"seed": 42}},
            "training": {"vlm_head_camera_key": "observation.images.front"},
        }
    )
    encoder = SimpleNamespace(vlm_input_mode="joint_window", vlm_max_history_frames=8)
    loader = _build_data_loader(config, encoder)
    assert loader["dataset_kwargs"] == {
        "seed": 42,
        "vlm_window_history": 8,
        "history_num_frames": 0,
        "vlm_head_camera_key": "observation.images.front",
    }
