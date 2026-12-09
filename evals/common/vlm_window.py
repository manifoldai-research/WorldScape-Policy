"""Raw, episode-local head-camera inputs for joint-window Auto checkpoints."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from worldscape_policy.checkpoint.transforms import convert_uint8_image
from worldscape_policy.data.vlm_window import (
    CAMERA_PREFIXES,
    PACKED_VIDEO_KEYS,
    SINGULAR_IMAGE_PREFIXES,
    WINDOW_STRIDE,
    window_indices,
)
from worldscape_policy.memory.visual.normalization import VisualInputRange
from worldscape_policy.types import InteractionMode, ObservationBatch


def checkpoint_window_history(policy: Any, mode: InteractionMode | str) -> int | None:
    if InteractionMode.parse(mode) is InteractionMode.AUTO:
        auto = getattr(getattr(policy, "condition_router", None), "auto", None)
        encoder = getattr(auto, "vlm", None)
        if getattr(encoder, "vlm_input_mode", None) == "joint_window":
            return encoder.vlm_max_history_frames
    return None


@dataclass(frozen=True)
class JointWindowInputs:
    """Input requirements of a joint-window Auto checkpoint."""

    history: int
    max_state_dim: int | None
    visual_input_range: VisualInputRange
    head_camera_key: str | None = None

    @classmethod
    def from_policy(cls, policy: Any, mode: InteractionMode | str) -> JointWindowInputs | None:
        history = checkpoint_window_history(policy, mode)
        if history is None:
            return None
        core = getattr(getattr(policy, "wam", None), "core", None)
        return cls(
            history=history,
            max_state_dim=getattr(core, "max_state_dim", None),
            visual_input_range=getattr(policy.condition_router.auto, "visual_input_range", "zero_one"),
            head_camera_key=getattr(policy.condition_router.auto.vlm, "vlm_head_camera_key", None),
        )

    def hdf5_options(self, camera_override: str | None = None) -> dict[str, Any]:
        return {
            "vlm_window_history": self.history,
            "vlm_head_camera_key": camera_override or self.head_camera_key,
        }

    def simulator_camera_key(self, default: str, override: str | None = None) -> str:
        """Translate a training camera column into a live camera name."""
        key = override or self.head_camera_key
        if key is None or key in PACKED_VIDEO_KEYS:
            return default
        for prefix in CAMERA_PREFIXES + SINGULAR_IMAGE_PREFIXES:
            if key.startswith(prefix):
                return key[len(prefix):]
        return key


def prepare_wam_inputs(
    images: torch.Tensor,
    head: torch.Tensor,
    state: torch.Tensor,
    joint_window: JointWindowInputs | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if joint_window is None:
        return images.float().div(255.0), head.float().div(255.0), state
    width = joint_window.max_state_dim
    if width is not None and state.size(-1) != width:
        if state.size(-1) > width:
            raise ValueError(
                f"State width {state.size(-1)} exceeds checkpoint maximum {width}"
            )
        state = torch.nn.functional.pad(state, (0, width - state.size(-1)))
    return (
        convert_uint8_image(images, joint_window.visual_input_range),
        convert_uint8_image(head, joint_window.visual_input_range),
        state,
    )


class HeadFrameHistory:
    """Keep the raw RGB frames needed to sample a window at any current frame."""

    def __init__(self, history: int) -> None:
        self.history = history
        self.last_step = -1
        self.frames: deque[np.ndarray] = deque(maxlen=1 + WINDOW_STRIDE * history)

    def reset(self) -> None:
        self.frames.clear()
        self.last_step = -1

    def append(self, frame: np.ndarray, *, step: int | None = None) -> None:
        step = self.last_step + 1 if step is None else step
        if step == self.last_step and self.frames:
            self.frames[-1] = np.asarray(frame).copy()
        elif step == self.last_step + 1:
            self.frames.append(np.asarray(frame).copy())
        else:
            raise ValueError("VLM camera history requires consecutive episode frames")
        self.last_step = step

    def window(self) -> np.ndarray:
        indices = window_indices(len(self.frames) - 1, self.history)
        return np.stack([self.frames[index] for index in indices])


def attach_window(batch: ObservationBatch, video: np.ndarray) -> None:
    if batch.vlm_window is not None:
        return
    frames = torch.from_numpy(video).permute(0, 3, 1, 2).unsqueeze(0)
    batch.vlm_window = frames.to(batch.images.device)
    batch.vlm_window_mask = torch.ones(
        frames.shape[:2], dtype=torch.bool, device=batch.images.device
    )
