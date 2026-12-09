from collections.abc import Callable

import numpy as np

from evals.common.simulator import ObservationMapping, SimulatorAdapter
from evals.common.vlm_window import JointWindowInputs


class LiberoAdapter(SimulatorAdapter):
    """Map LIBERO observations and actions to the WorldScape API."""

    _window_camera_aliases = {
        "image": "agentview_image",
        "agentview_rgb": "agentview_image",
        "wrist_image": "robot0_eye_in_hand_image",
        "eye_in_hand_rgb": "robot0_eye_in_hand_image",
    }

    def __init__(
        self,
        *,
        camera_keys: tuple[str, ...] = (
            "agentview_image",
            "robot0_eye_in_hand_image",
        ),
        state_keys: tuple[str, ...] = (
            "robot0_joint_pos",
            "robot0_gripper_qpos",
        ),
        head_camera_key: str | None = None,
        embodiment_id: int = 0,
        joint_window: JointWindowInputs | None = None,
        action_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        super().__init__(
            ObservationMapping(
                camera_keys=camera_keys,
                state_keys=state_keys,
                head_camera_key=head_camera_key,
                embodiment_id=embodiment_id,
            ),
            action_transform=action_transform,
            joint_window=joint_window,
        )


__all__ = ["LiberoAdapter"]
