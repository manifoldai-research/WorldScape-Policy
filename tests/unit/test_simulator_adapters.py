import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from evals.libero.adapter import LiberoAdapter
from evals.libero.task_suite import (
    LiberoTaskSuiteEnvironment,
    make_libero_environment,
)
from evals.robotwin2.adapter import RoboTwin2Adapter
from evals.common.simulator import (
    OptionalSimulatorDependencyError,
    SimulatorAdapterProtocol,
    SimulatorEnvironment,
)
from evals.common.suite import EvaluationTask
from evals.common.vlm_window import JointWindowInputs
from worldscape_policy.types import InteractionMode, WorldActionOutput


class FakeEnvironment:
    def __init__(self, observation):
        self._observation = observation
        self.actions = []

    def reset(self, **kwargs):
        return self._observation, {"seed": kwargs.get("seed")}

    def step(self, action):
        self.actions.append(action)
        return self._observation, 1.0, False, False, {}


def test_libero_adapter_maps_fake_environment_through_public_schemas():
    fake = FakeEnvironment(
        {
            "agentview_image": np.full((8, 6, 3), 255, dtype=np.uint8),
            "robot0_eye_in_hand_image": np.zeros((3, 8, 6), dtype=np.uint8),
            "robot0_joint_pos": np.arange(7, dtype=np.float32),
            "robot0_gripper_qpos": np.array([0.25, 0.75], dtype=np.float32),
        }
    )
    adapter = LiberoAdapter(embodiment_id=9)

    observation = adapter.observation(fake.reset(seed=3))
    prompt = adapter.prompt("open the drawer", mode="interactive")
    action = adapter.action(
        WorldActionOutput(action=torch.arange(14).reshape(1, 2, 7).float())
    )

    assert isinstance(fake, SimulatorEnvironment)
    assert isinstance(adapter, SimulatorAdapterProtocol)
    assert observation.images.shape == (1, 1, 2, 3, 8, 6)
    assert observation.head_view.shape == (1, 1, 3, 8, 6)
    assert observation.proprioception.shape == (1, 1, 9)
    assert observation.embodiment_id.item() == 9
    assert prompt.language_instruction == ["open the drawer"]
    assert prompt.negative_language_instruction == [""]
    assert action.shape == (2, 7)


@pytest.mark.parametrize("saved, override, expected", [
    ("observation.images.robot0_eye_in_hand_image", None, 8),
    ("observation.images.wrist_image", None, 8),
    ("observation.images.eye_in_hand_rgb", None, 8),
    ("observations.video", None, 3),
    ("observation.images.wrist_image", "agentview_image", 3),
    ("observation.images.unknown", None, None),
])
def test_libero_joint_window_uses_checkpoint_camera_and_respects_override(saved, override, expected):
    wrist = "robot0_eye_in_hand_image"
    adapter = LiberoAdapter(
        joint_window=JointWindowInputs(1, 64, "zero_one", saved),
        head_camera_key=override,
    )
    inputs = {
        "agentview_image": np.full((4, 5, 3), 3, np.uint8),
        wrist: np.full((4, 5, 3), 8, np.uint8),
        "robot0_joint_pos": np.zeros(7),
        "robot0_gripper_qpos": np.zeros(2),
    }
    if expected is None:
        with pytest.raises(KeyError, match="unknown.*backend_config.adapter.head_camera_key"):
            adapter.observation(inputs)
        return
    observation = adapter.observation(inputs)
    assert observation.vlm_window[0, :, 0, 0, 0].tolist() == [expected]
    assert observation.images[0, 0, :, 0, 0, 0].tolist() == pytest.approx([3 / 255, 8 / 255])
    assert observation.head_view[0, 0, 0, 0, 0].item() == pytest.approx(3 / 255)


@pytest.mark.parametrize("saved, override, expected", [
    ("observation.images.cam_left_wrist", None, 8),
    ("observation.camera.left", None, 8),
    ("observation.camera.right", None, 13),
    ("observation.images.cam_left_wrist", "right_camera", 13),
    (None, None, 3),
    ("video", None, 3),
    ("observation.images.unknown", None, None),
])
@pytest.mark.parametrize("history", [0, 1])
def test_robotwin2_joint_window_tracks_configured_camera_between_replans(
    tmp_path, monkeypatch, saved, override, expected, history,
):
    from experiments.robotwin.wsp2_policy import deploy_policy
    from worldscape_policy.wam.flow_matching import Wan22KernelConfig

    (tmp_path / "model_config.yaml").write_text(
        "model: {shape: {action_horizon: 24}, visual_memory: {diffusion_view_layout: mosaic_T}}"
    )
    model = Mock()
    model.wam._numerical_kernel.config = Wan22KernelConfig(1000, 4, 2, 24)
    model.condition_router.auto.vlm = SimpleNamespace(
        vlm_input_mode="joint_window", vlm_max_history_frames=history,
        vlm_head_camera_key=saved,
    )
    model.sample.return_value = WorldActionOutput(action=torch.zeros(1, 24, 14))
    monkeypatch.setattr(deploy_policy, "checkpoint_mode", lambda *a, **kw: InteractionMode.AUTO)
    monkeypatch.setattr(deploy_policy, "load_robotwin2_checkpoint_transform", lambda path: None)
    build = Mock(return_value=model)
    monkeypatch.setattr(deploy_policy, "build_wan22_policy_from_checkpoint", build)
    bridge = deploy_policy.WSP2RoboTwinPolicy({
        "ckpt_setting": tmp_path, "mixed_precision": "no", "device": "cpu",
        "vlm_head_camera_key": override,
        "vlm_pretrained_path": "local-qwen",
    })
    assert build.call_args.kwargs["vlm_pretrained_path"] == "local-qwen"
    env = SimpleNamespace(take_action=Mock(), get_instruction=lambda: "pick")
    env.get_obs = Mock(side_effect=lambda: {
        "observation": {
            name: {"rgb": np.full((4, 5, 3), pixel + env.take_action.call_count, np.uint8)}
            for name, pixel in (("head_camera", 3), ("left_camera", 8), ("right_camera", 13))
        },
        "joint_action": {"vector": np.zeros(14, dtype=np.float32)},
    })
    if expected is None:
        with pytest.raises(KeyError, match="unknown.*vlm_head_camera_key"):
            bridge.step(env, None)
        return
    for _ in range(3):
        bridge.step(env, None)

    inputs = [call.kwargs["observation"] for call in model.sample.call_args_list]
    assert inputs[0].images[0, 0, :, 0, 0, 0].tolist() == pytest.approx(np.array([3, 8, 13]) / 255)
    assert [obs.vlm_window[0, :, 0, 0, 0].tolist() for obs in inputs] == [
        [expected], [expected + 24],
        [expected + 23, expected + 48] if history else [expected + 48],
    ]
    # One initial observation, then one per action for VLM history, or just
    # the eight WAM observations per chunk when only the current frame is used.
    assert env.get_obs.call_count == 1 + 3 * (24 if history else 8)


def test_robotwin2_adapter_supports_nested_fake_observations_and_history():
    video = np.zeros((9, 4, 5, 3), dtype=np.uint8)
    fake = FakeEnvironment(
        {
            "observation": {
                "head_camera": {"rgb": video},
                "left_camera": {"rgb": video + 1},
                "right_camera": {"rgb": video + 2},
            },
            "joint_action": {
                "vector": np.concatenate((np.zeros(7), np.ones(7)))
            },
        }
    )
    adapter = RoboTwin2Adapter()

    observation = adapter.observation(fake.reset())
    prompt = adapter.prompt("stack the blocks", mode="auto")

    assert observation.images.shape == (1, 9, 3, 3, 160, 320)
    assert observation.proprioception.shape == (1, 1, 14)
    assert observation.vlm_history_images.shape == (1, 8, 3, 160, 320)
    assert prompt.vlm_planning_text == ["stack the blocks"]
    assert prompt.negative_vlm_text is None


def test_robotwin2_adapter_resizes_images_with_training_area_interpolation():
    import cv2

    image = np.random.default_rng(0).integers(
        0, 256, size=(240, 320, 3), dtype=np.uint8
    )
    value = {
        "observation": {
            "head_camera": {"rgb": image},
            "left_camera": {"rgb": image},
            "right_camera": {"rgb": image},
        },
        "joint_action": {"vector": np.zeros(14, dtype=np.float32)},
    }

    observation = RoboTwin2Adapter().observation(value)
    expected = torch.from_numpy(
        cv2.resize(image, (320, 160), interpolation=cv2.INTER_AREA)
    ).permute(2, 0, 1).float().div(255.0)

    torch.testing.assert_close(observation.images[0, 0, 0], expected)


def test_robotwin2_adapter_pads_normalized_state_to_checkpoint_width():
    class FakeCheckpointTransform:
        embodiment = SimpleNamespace(max_state_dim=64)

        @staticmethod
        def apply_state(data):
            return torch.as_tensor(data["state.vector"]).float().add(1.0)

    image = np.zeros((4, 5, 3), dtype=np.uint8)
    value = {
        "observation": {
            "head_camera": {"rgb": image},
            "left_camera": {"rgb": image},
            "right_camera": {"rgb": image},
        },
        "joint_action": {"vector": np.arange(14, dtype=np.float32)},
    }

    observation = RoboTwin2Adapter(
        checkpoint_transform=FakeCheckpointTransform()
    ).observation(value)

    assert observation.proprioception.shape == (1, 1, 64)
    torch.testing.assert_close(
        observation.proprioception[..., :14],
        torch.arange(1, 15, dtype=torch.float32).view(1, 1, 14),
    )
    torch.testing.assert_close(
        observation.proprioception[..., 14:],
        torch.zeros(1, 1, 50),
    )


def test_robotwin2_vlm_history_uses_one_anchor_per_completed_chunk():
    adapter = RoboTwin2Adapter()

    def value(head):
        return {
            "observation": {
                "head_camera": {"rgb": head},
                "left_camera": {"rgb": head},
                "right_camera": {"rgb": head},
            },
            "joint_action": {"vector": np.zeros(14, dtype=np.float32)},
        }

    initial = adapter.observation(
        value(np.full((4, 5, 3), 10, dtype=np.uint8))
    )
    first_chunk = adapter.observation(
        value(
            np.stack(
                [np.full((4, 5, 3), item, dtype=np.uint8) for item in range(20, 29)]
            )
        )
    )
    second_chunk = adapter.observation(
        value(
            np.stack(
                [np.full((4, 5, 3), item, dtype=np.uint8) for item in range(30, 39)]
            )
        )
    )

    torch.testing.assert_close(
        initial.vlm_history_images,
        torch.full_like(initial.vlm_history_images, 10 / 255),
    )
    first_values = first_chunk.vlm_history_images.mean(dim=(0, 2, 3, 4))
    torch.testing.assert_close(
        first_values,
        torch.tensor([10 / 255] * 7 + [28 / 255]),
    )
    torch.testing.assert_close(first_chunk.head_view.mean(), torch.tensor(20 / 255))
    history_values = second_chunk.vlm_history_images.mean(dim=(0, 2, 3, 4))
    torch.testing.assert_close(
        history_values,
        torch.tensor([10 / 255] * 6 + [28 / 255, 38 / 255]),
    )


def test_robotwin2_vlm_history_length_is_configurable():
    adapter = RoboTwin2Adapter(vlm_history_num_frames=4)
    image = np.full((4, 5, 3), 10, dtype=np.uint8)
    value = {
        "observation": {
            "head_camera": {"rgb": image},
            "left_camera": {"rgb": image},
            "right_camera": {"rgb": image},
        },
        "joint_action": {"vector": np.zeros(14, dtype=np.float32)},
    }

    observation = adapter.observation(value)

    assert observation.vlm_history_images.shape[1] == 4
    assert observation.vlm_history_mask.shape[1] == 4


def test_robotwin2_single_frame_replan_preserves_vlm_history_until_reset():
    adapter = RoboTwin2Adapter(vlm_history_num_frames=4)

    def value(pixel):
        image = np.full((4, 5, 3), pixel, dtype=np.uint8)
        return {
            "observation": {
                "head_camera": {"rgb": image},
                "left_camera": {"rgb": image},
                "right_camera": {"rgb": image},
            },
            "joint_action": {"vector": np.zeros(14, dtype=np.float32)},
        }

    adapter.observation(value(10))
    preserved = adapter.observation(value(20))
    preserved_values = preserved.vlm_history_images.mean(dim=(0, 2, 3, 4))
    torch.testing.assert_close(
        preserved_values,
        torch.tensor([10 / 255] * 2 + [10 / 255, 20 / 255]),
    )

    adapter.reset()
    cleared = adapter.observation(value(30))
    torch.testing.assert_close(
        cleared.vlm_history_images,
        torch.full_like(cleared.vlm_history_images, 30 / 255),
    )


def test_robotwin2_action_is_not_modified_after_denormalization():
    class FakeCheckpointTransform:
        embodiment = SimpleNamespace(max_state_dim=64)

        @staticmethod
        def apply_state(data):
            return torch.as_tensor(data["state.vector"]).float()

        @staticmethod
        def unapply(data):
            return {"action.vector": torch.as_tensor(data["action"])[..., :14]}

    image = np.zeros((4, 5, 3), dtype=np.uint8)
    value = {
        "observation": {
            "head_camera": {"rgb": image},
            "left_camera": {"rgb": image},
            "right_camera": {"rgb": image},
        },
        "joint_action": {"vector": np.arange(14, dtype=np.float32)},
    }
    adapter = RoboTwin2Adapter(checkpoint_transform=FakeCheckpointTransform())
    adapter.observation(value)

    predicted = torch.arange(24 * 32, dtype=torch.float32).reshape(1, 24, 32)
    action = adapter.action(WorldActionOutput(action=predicted))

    np.testing.assert_allclose(action, predicted[0, :, :14].numpy())


def test_optional_simulator_factory_is_loaded_only_when_requested(monkeypatch):
    fake_module = ModuleType("_fake_libero_for_worldscape_test")
    calls = []

    def make_env(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeEnvironment({})

    fake_module.build = make_env
    monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)

    environment = make_libero_environment(
        "task",
        module_name=fake_module.__name__,
        factory_name="build",
        camera_height=128,
    )

    assert isinstance(environment, FakeEnvironment)
    assert calls == [(("task",), {"camera_height": 128})]


def test_missing_optional_dependency_has_actionable_error():
    with pytest.raises(OptionalSimulatorDependencyError, match="LIBERO.*optional module"):
        make_libero_environment(module_name="_worldscape_missing_libero_dependency")


def test_libero_suite_wrapper_constructs_each_trial_from_task_metadata(monkeypatch):
    fake_module = ModuleType("_fake_libero_suite")
    calls = []

    def make_env(**kwargs):
        calls.append(kwargs)
        return FakeEnvironment(
            {
                "agentview_image": np.zeros((4, 5, 3), dtype=np.uint8),
                "robot0_eye_in_hand_image": np.zeros((4, 5, 3), dtype=np.uint8),
                "robot0_joint_pos": np.zeros(7, dtype=np.float32),
                "robot0_gripper_qpos": np.zeros(2, dtype=np.float32),
            }
        )

    fake_module.make_env = make_env
    monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)
    environment = LiberoTaskSuiteEnvironment(
        module_name=fake_module.__name__,
        factory_name="make_env",
        environment_kwargs={"headless": True},
    )
    task = EvaluationTask(
        "suite-3",
        "open the drawer",
        metadata={"bddl_file_name": "task.bddl"},
    )

    environment.reset(task, seed=17)
    environment.close()

    assert calls == [{"headless": True, "bddl_file_name": "task.bddl"}]
