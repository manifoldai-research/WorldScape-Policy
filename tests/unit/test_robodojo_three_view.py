import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from worldscape_policy.cli.config_composition import load_composed_config
from worldscape_policy.cli.config_profiles import resolve_config_profiles
from worldscape_policy.data import NativeEventTransform, NativeTrainingCollator
from worldscape_policy.data.adapters.robodojo_lerobot import CAMERA_KEYS, RoboDojoLeRobotDataset
from worldscape_policy.data.robodojo_tshape_vlm import RoboDojoTShapeVLMDataset
from worldscape_policy.conditioning.vlm.qwen_tshape import CONTRACT, history_ids
from worldscape_policy.model_config import ModelConfig
from worldscape_policy.training.robodojo_tail_padding import RoboDojoTailPaddingBatchAdapter
from tools.precompute import robodojo_qwen as cache


@pytest.fixture(scope="module")
def repository(tmp_path_factory):
    av = pytest.importorskip("av")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root = tmp_path_factory.mktemp("robodojo_lerobot")
    length = 130
    (root / "meta").mkdir()
    info = {
        "fps": 25, "total_episodes": 1, "total_frames": length, "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"shape": [14]}, "action": {"shape": [14]},
            **{key: {"dtype": "video", "shape": [3, 8, 12]} for key in CAMERA_KEYS},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/episodes.jsonl").write_text(json.dumps({
        "episode_index": 0, "length": length, "tasks": ["Pick up the object."]
    }) + "\n")
    (root / "meta/tasks.jsonl").write_text(json.dumps({
        "task_index": 0, "task": "Pick up the object."
    }) + "\n")
    state = np.arange(length * 14, dtype=np.float32).reshape(length, 14) / 100
    action = np.concatenate((state[1:], state[-1:]))
    parquet = root / "data/chunk-000/episode_000000.parquet"
    parquet.parent.mkdir(parents=True)
    pq.write_table(pa.table({
        "observation.state": state.tolist(), "action": action.tolist(),
        "task_index": [0] * length,
    }), parquet)
    episode_stats = {key: {
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(), "count": [length],
    } for key, values in (("observation.state", state), ("action", action))}
    (root / "meta/episodes_stats.jsonl").write_text(json.dumps({
        "episode_index": 0, "stats": episode_stats,
    }) + "\n")
    for camera, key in enumerate(CAMERA_KEYS):
        path = root / f"videos/chunk-000/{key}/episode_000000.mp4"
        path.parent.mkdir(parents=True)
        with av.open(str(path), "w") as container:
            stream = container.add_stream("mpeg4", rate=25)
            stream.width, stream.height, stream.pix_fmt = 12, 8, "yuv420p"
            for index in range(length):
                pixels = np.full((8, 12, 3), index + 40 * camera, np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    return root



def recipe(monkeypatch, root):
    for name in ("QWEN_FEATURE_CACHE", "ZSCORE_STATS_PATH", "TOKENIZER_DIR", "DATA_ROOT"):
        monkeypatch.setenv(name, str(root))
    monkeypatch.setenv("QWEN_FEATURE_ID", "fixture")
    path = Path(__file__).resolve().parents[2] / "configs/posttrain/robodojo_joint_t5_vlm.yaml"
    return OmegaConf.to_container(resolve_config_profiles(load_composed_config(path)), resolve=True)


def test_three_view_training_batch(repository, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    from worldscape_policy.visual_mosaic import prepare_diffusion_mosaic_T

    config = recipe(monkeypatch, repository)
    model = ModelConfig.from_dict(config["model"]["model_config"]).model
    assert model.history_memory.enabled and not model.history_memory.include_current
    assert model.condition_router.auto.feature_mode == "joint_t5_vlm"
    assert not config["prompt_schedule"]["enabled"]
    dataset = RoboDojoLeRobotDataset(repository, pad_tail=True)
    class FixtureTeacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.ones(1))
            self.inputs = SimpleNamespace(batch=self.batch)

        def batch(self, text, current, histories):
            assert all(isinstance(i, Image.Image) and i.size == (448, 512) for i in current)
            return {"values": torch.tensor([len(h) for h in histories])}

        def _features(self, inputs):
            x = inputs["values"].float()[:, None, None].expand(-1, 2, CONTRACT["width"])
            return SimpleNamespace(perception_features=x, direct_condition_mask=torch.ones(x.shape[:2], dtype=torch.bool))

    cache.generate_episode(dataset, 0, tmp_path, FixtureTeacher(), "fixture", batch_size=16)
    cache.finalize(dataset, tmp_path, "fixture")
    cached = RoboDojoTShapeVLMDataset(repository, pad_tail=True, vlm_feature_cache=tmp_path,
        vlm_feature_identity="fixture", history_memory=config["data_loader"]["dataset_kwargs"]["history_memory"])
    transform = NativeEventTransform(fixed_mode="auto", wo_norm=True)
    batch = NativeTrainingCollator()([transform(cached[i]) for i in (1, len(cached)-1)])
    adapter = RoboDojoTailPaddingBatchAdapter(video_latent_encoder=lambda x: x.new_zeros((len(x),48,3,2,2)),
        diffusion_video_preprocessor=lambda x: prepare_diffusion_mosaic_T(x, input_range="uint8"),
        **{k:v for k,v in config["batch_adapter"].items() if k!="_target_"})
    ready = adapter(batch)
    assert ready.observation.visual_history.batch_size == 2
    assert ready.video_mask.tolist() == [[True,True,True],[True,False,False]]
    assert ready.observation.vlm_prefix_features[:,0,0].tolist() == [0,len(history_ids(len(cached)-1))]
    assert ready.prompts.language_instruction == ready.prompts.vlm_planning_text


def test_unified_export(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from transformers import AutoProcessor
    from tools.checkpoint import export_robodojo_joint_t5_vlm as exporter
    from worldscape_policy.checkpoint import load_checkpoint_state_dict, validate_native_checkpoint_artifacts
    from worldscape_policy.training.native_export import export_training_checkpoint
    from tests.unit.test_native_export import _bundle, _generation_config

    cfg = recipe(monkeypatch, tmp_path)
    tokenizer = tmp_path / "tokenizer_assets"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("{}")
    source = tmp_path / "source"
    state = {"condition_router.auto.projector.weight": torch.tensor([0.25]),
             "condition_router.interactive.t5.weight": torch.ones(1)}
    raw = tmp_path / "train.pt"
    torch.save({"model": state}, raw)
    export_training_checkpoint(raw, source, model_variant="test", model_config=cfg["model"]["model_config"],
        generation_config=_generation_config(), normalization=cfg["native_export"]["normalization"],
        transform_bundle=_bundle(), tokenizer_source=tokenizer, provenance={})

    def save_processor(directory):
        (directory / "tokenizer.json").write_text("{}")

    qwen = torch.nn.Linear(2, 2)
    qwen.config = SimpleNamespace(save_pretrained=lambda directory: (directory / "config.json").write_text("{}"))
    monkeypatch.setattr(exporter, "model_identity", lambda *_: "fixture")
    monkeypatch.setattr(exporter, "load_teacher", lambda *_: SimpleNamespace(merge_and_unload=lambda: qwen))
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **kw: SimpleNamespace(save_pretrained=save_processor))
    exported = tmp_path / "export"
    exporter.export(source, exported, tmp_path, tmp_path)
    manifest = validate_native_checkpoint_artifacts(exported)
    weights = load_checkpoint_state_dict(exported)
    assert "qwen_processor/config.json" in manifest["artifacts"]
    for name, tensor in state.items():
        torch.testing.assert_close(weights[name], tensor)
    torch.testing.assert_close(weights["condition_router.auto.vlm.encoder.vl_model.weight"], qwen.weight)
    with pytest.raises(FileExistsError):
        exporter.export(source, exported, tmp_path, tmp_path)


def test_joint_context_preserves_t5_and_trains_projector():
    from worldscape_policy.conditioning.joint_t5_vlm import append_to_t5_padding
    from worldscape_policy.conditioning.vlm.qwen_tshape import TShapeVLMFeatureEncoder

    encoder = TShapeVLMFeatureEncoder(checkpoint_dir=".", cache_only=True)
    frozen = torch.randn(2, 3, 7680, requires_grad=True)
    valid = torch.tensor([[True, True, False], [True, True, True]])
    outputs = encoder.encode_cached(frozen, valid)
    projector = torch.nn.Linear(7680, 8, bias=False)
    torch.nn.init.zeros_(projector.weight)
    t5 = torch.randn(2, 512, 8)
    fused = append_to_t5_padding(t5, projector(outputs.perception_features), valid, [2, 5])
    torch.testing.assert_close(fused, t5)
    fused.sum().backward()
    assert frozen.grad is None and projector.weight.grad.abs().sum() > 0
    with torch.no_grad():
        projector.weight.fill_(0.01)
    updated = append_to_t5_padding(t5, projector(outputs.perception_features), valid, [2, 5])
    for row, (start, count) in enumerate(((2, 2), (5, 3))):
        torch.testing.assert_close(updated[row, :start], t5[row, :start])
        torch.testing.assert_close(updated[row, start+count:], t5[row, start+count:])
        assert not torch.equal(updated[row, start:start+count], t5[row, start:start+count])
