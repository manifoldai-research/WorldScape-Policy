from __future__ import annotations

import h5py
import numpy as np
import pytest

from evals.common.backends import (
    HDF5EvaluationAdapter,
    HDF5EvaluationEnvironment,
    backend_components,
)
from evals.common.suite import EvaluationTask


def _write_episode(path) -> None:
    frames = np.zeros((3, 12, 16, 3), dtype=np.uint8)
    frames[1:] = 127
    with h5py.File(path, "w") as stream:
        stream.create_dataset("observation.camera.head", data=frames)
        stream.create_dataset("observation.camera.left", data=frames + 1)
        stream.create_dataset("observation.camera.right", data=frames + 2)
        stream.create_dataset(
            "observation.eef6d",
            data=np.arange(60, dtype=np.float32).reshape(3, 20),
        )
        stream.create_dataset("is_exec", data=np.ones(3, dtype=np.bool_))


def test_hdf5_action_numpy_dtypes():
    import torch

    from worldscape_policy.types import WorldActionOutput

    adapter = HDF5EvaluationAdapter(embodiment_id=0)
    for dtype, expected_dtype in [(torch.bfloat16, np.float32), (torch.float16, np.float16)]:
        converted = adapter.action(WorldActionOutput(action=torch.ones(1, 1, 2, dtype=dtype)))
        assert converted.dtype == expected_dtype
        assert (converted == 1).all()


def test_generated_hdf5_episode_replays_through_common_backend(tmp_path):
    episode = tmp_path / "episode.hdf5"
    _write_episode(episode)
    environment = HDF5EvaluationEnvironment(
        episode,
        use_history=True,
        num_history_frames=2,
    )
    adapter = HDF5EvaluationAdapter(embodiment_id=4)

    native = environment.reset(EvaluationTask("replay", "replay episode"), seed=7)
    observation = adapter.observation(native)
    next_step = environment.step(np.zeros((2, 10), dtype=np.float32))
    environment.close()

    assert observation.images.shape[:3] == (1, 2, 3)
    assert observation.proprioception.shape == (1, 1, 20)
    assert observation.embodiment_id.item() == 4
    assert next_step[0][4] == 1


@pytest.mark.parametrize("key", ["observation.camera.extra", "observation.video"])
def test_hdf5_replay_uses_saved_training_camera_independently_of_wam(tmp_path, monkeypatch, key):
    from types import SimpleNamespace

    import torch
    from omegaconf import OmegaConf

    from evals.common.vlm_window import JointWindowInputs
    from worldscape_policy.cli import train
    from worldscape_policy.data.adapters.hdf5 import NativeHDF5Dataset

    path = tmp_path / "camera.hdf5"
    _write_episode(path)
    with h5py.File(path, "a") as stream:
        frames = np.full((3, 12, 16, 3), 77, dtype=np.uint8)
        stream.create_dataset(
            key, data=np.stack((frames, frames + 1), axis=1) if key == "observation.video" else frames,
        )
        stream.create_dataset("action", data=stream["observation.eef6d"][()])
        stream.create_dataset("language", data=np.bytes_("stack blocks"))

    recipe = OmegaConf.create({"model": {"model_config": {}}, "training": {"vlm_head_camera_key": key}})
    field = "model.condition_router.auto.vlm.parameters"
    OmegaConf.update(recipe.model.model_config, field, {"vlm_input_mode": "joint_window", "vlm_max_history_frames": 0})
    monkeypatch.setattr(train, "instantiate", lambda *a, **kw: torch.nn.Module())
    train._build_training_model(recipe, None)
    saved = train._checkpoint_config_metadata(recipe)["model"]["model_config"]
    parameters = saved["model"]["condition_router"]["auto"]["vlm"]["parameters"]
    assert parameters["vlm_head_camera_key"] == key
    auto = SimpleNamespace(vlm=SimpleNamespace(**parameters), visual_input_range="uint8")
    joint = JointWindowInputs.from_policy(SimpleNamespace(condition_router=SimpleNamespace(auto=auto)), "auto")
    sample = NativeHDF5Dataset(
        tmp_path, visual_prompt="none", vlm_window_history=0, vlm_head_camera_key=key, history_num_frames=0,
    )[0]
    for override, expected in [(None, sample.observations["vlm_window"][0]), ("observation.camera.left", 1)]:
        env, adapter = backend_components(
            "hdf5", {"backend_config": {"path": path, "use_history": False, "vlm_head_camera_key": override}},
            joint_window=joint,
        )
        observation = adapter.observation(env.reset(EvaluationTask("camera", "pick")))
        np.testing.assert_array_equal(observation.vlm_window[0, 0].permute(1, 2, 0).numpy(), expected)
        assert observation.images[0, 0, :, 0, 0, 0].tolist() == [0, 1, 2]
        env.close()


@pytest.mark.parametrize("vlm_column", [
    "observation.camera.head", "observation.video", "observation.images.front",
    "observation.image.cam_high", "observations.image.cam_high",
])
def test_replay_infers_the_training_camera_when_wam_starts_with_a_wrist(tmp_path, vlm_column):
    from evals.agilex.replay import NativeHDF5Robot
    from worldscape_policy.data import NativeHDF5Dataset

    path = tmp_path / "episode.hdf5"
    head = np.full((3, 12, 16, 3), 77, dtype=np.uint8)
    packed = vlm_column == "observation.video"
    if vlm_column == "observation.camera.head":
        columns = ("observation.camera.left", vlm_column, "observation.camera.right")
    elif vlm_column.endswith(".cam_high"):
        prefix = vlm_column.rsplit(".", 1)[0]
        columns = (f"{prefix}.cam_left_wrist", vlm_column, f"{prefix}.cam_right_wrist")
    else:
        columns = ("wam_left", "wam_head" if packed else vlm_column, "wam_right")
    with h5py.File(path, "w") as stream:
        for column, frames in zip(columns, (head + 1, head, head + 2), strict=True):
            stream.create_dataset(column, data=frames)
        if packed:
            stream.create_dataset(vlm_column, data=np.stack((head, head + 1, head + 2), axis=1))
        state = np.zeros((3, 20), dtype=np.float32)
        stream.create_dataset("observation.eef6d", data=state)
        stream.create_dataset("action", data=state)
        stream.create_dataset("language", data=np.bytes_("pick up block"))

    sample = NativeHDF5Dataset(tmp_path, visual_prompt="none", history_num_frames=0, vlm_window_history=0)[0]
    robot = NativeHDF5Robot(path, video_columns=",".join(columns))
    legacy = robot.read_observation()
    assert isinstance(legacy, tuple) and legacy[0][0, 0, 0, 0] == 78
    robot.reset_episode()
    window = robot.read_observation(vlm_window_history=0).vlm_window
    np.testing.assert_array_equal(window, sample.observations["vlm_window"])
    if vlm_column.endswith(".cam_high"):
        default_robot = NativeHDF5Robot(path, vlm_window_history=0)
        np.testing.assert_array_equal(default_robot.read_observation().vlm_window, window)


def test_auto_hdf5_evaluators_use_the_raw_execution_window(tmp_path):
    from types import SimpleNamespace

    import torch

    from evals.agilex.evaluate import RealRobotRunner, RealRobotRunnerConfig
    from evals.agilex.observation_adapter import AgileXObservationAdapter
    from evals.agilex.robot import HDF5ReplayRobot
    from evals.common.hdf5_replay import HDF5ReplayConfig, run_hdf5_replay
    from evals.common.vlm_window import JointWindowInputs
    from worldscape_policy.rollout.session import PolicyRuntime
    from worldscape_policy.types import WorldActionOutput

    frames = np.broadcast_to(np.arange(52, dtype=np.uint8)[:, None, None, None], (52, 12, 16, 3))
    path = tmp_path / "joint.hdf5"
    execution = np.ones(52, dtype=bool)
    execution[[0, 26]] = False
    with h5py.File(path, "w") as stream:
        for key in ("head", "left", "right"):
            stream.create_dataset("observation.camera." + key, data=frames)
        stream.create_dataset(
            "observation.eef6d", data=np.tile(np.arange(20, dtype=np.float32), (52, 1))
        )
        stream.create_dataset("meta.is_exec", data=execution)
        stream.create_dataset("is_exec", data=np.ones(52, dtype=bool))

    class WindowPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            encoder = SimpleNamespace(vlm_input_mode="joint_window", vlm_max_history_frames=2)
            self.condition_router = SimpleNamespace(
                auto=SimpleNamespace(vlm=encoder, visual_input_range="uint8")
            )
            self.wam = SimpleNamespace(core=SimpleNamespace(max_state_dim=64))
            self.windows = []

        def reset_episode(self):
            self.windows.clear()

        def sample(self, *, observation, **kwargs):
            observation.validate()
            assert observation.images.dtype == observation.head_view.dtype == torch.uint8
            assert observation.proprioception.shape == (1, 1, 64)
            assert observation.proprioception.flatten().tolist() == list(range(20)) + [0] * 44
            assert observation.vlm_window.shape[2:] == (3, 12, 16)
            assert observation.images.shape[-2:] == (160, 320)
            assert observation.vlm_window_mask.all()
            self.windows.append(observation.vlm_window[0, :, 0, 0, 0].tolist())
            return WorldActionOutput(action=torch.zeros(1, 1, 2))

    policy = WindowPolicy()
    run_hdf5_replay(
        PolicyRuntime(policy),
        HDF5ReplayConfig(path, "auto", "pick", 0, max_steps=50, use_history=False),
        generator=torch.Generator(),
    )
    assert policy.windows[0] == [1]
    assert policy.windows[-2:] == [[25, 50], [1, 51]]

    from evals.agilex.robot import AgileXReadRequest

    dynamic = HDF5ReplayRobot(path)
    for expected in policy.windows:
        value = dynamic.observe(AgileXReadRequest(vlm_window_history=2))
        assert value.vlm_window[:, 0, 0, 0].tolist() == expected
        assert value.high[-1, 0, 0, 0] == expected[-1]
    dynamic.reset_episode()
    assert dynamic.observe(AgileXReadRequest()).high[-1, 0, 0, 0] == 0
    with pytest.raises(ValueError, match="Reset the episode"):
        dynamic.observe(AgileXReadRequest(vlm_window_history=2))

    env, adapter = backend_components(
        "hdf5", {"backend_config": {"path": path, "use_history": False}},
        joint_window=JointWindowInputs.from_policy(policy, "auto"),
    )
    native = env.reset(EvaluationTask("replay", "pick"))
    for expected in policy.windows:
        batch = adapter.observation(native)
        assert batch.images.dtype == batch.head_view.dtype == torch.uint8
        assert batch.proprioception.shape == (1, 1, 64)
        assert batch.vlm_window[0, :, 0, 0, 0].tolist() == expected
        native = env.step(None)[0]
    native = env.reset(EvaluationTask("again", "pick"))
    assert adapter.observation(native).vlm_window.shape[1] == 1
    env.close()

    # AgileX predicts once per action chunk. Its next window must use every
    # execution observation acquired between predictions.
    actions = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.02]] * 8
    runner = RealRobotRunner(
        PolicyRuntime(policy),
        HDF5ReplayRobot(path, vlm_window_history=2),
        AgileXObservationAdapter(
            SimpleNamespace(transform=None, embodiment_id=0, max_state_dim=64),
            mode="auto", instruction="pick", visual_input_range="uint8", device="cpu",
        ),
        lambda output: (actions, actions),
    )
    runner.run(
        RealRobotRunnerConfig("auto", max_steps=5, rollout_steps=8, dry_run=True),
        generator=torch.Generator(),
    )
    assert policy.windows == [[1], [9], [17], [25], [9, 34]]

    legacy = HDF5EvaluationEnvironment(path, use_history=False)
    adapter = HDF5EvaluationAdapter(embodiment_id=0)
    batch = adapter.observation(legacy.reset(EvaluationTask("legacy", "pick")))
    assert batch.vlm_window is None
    assert batch.images.dtype == batch.head_view.dtype == torch.float32
    assert batch.proprioception.shape == (1, 1, 20)
    assert not batch.head_view.any()
    legacy.close()
