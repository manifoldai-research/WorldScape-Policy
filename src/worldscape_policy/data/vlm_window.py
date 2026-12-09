"""Causal head-camera windows on the original episode frame clock."""

from collections.abc import Collection, Mapping
from dataclasses import replace

import numpy as np
from PIL import Image

from worldscape_policy.data.schema import EventSample

WINDOW_STRIDE = 25
FRAME_SIZE = 448
CAMERA_PREFIXES = (
    "observation.images.", "observations.images.", "observation.camera.", "observations.camera.",
)
SINGULAR_IMAGE_PREFIXES = ("observation.image.", "observations.image.")
PACKED_VIDEO_KEYS = ("observations.video", "observation.video", "video")


def resize_head_image(
    image: Image.Image, size: tuple[int, int] = (FRAME_SIZE, FRAME_SIZE)
) -> Image.Image:
    return image if image.size == size else image.resize(size, Image.Resampling.BILINEAR)


def resize_head_window(frames: np.ndarray) -> np.ndarray:
    """Apply the head template's resize before batching variable-resolution windows."""
    if frames.ndim != 4 or frames.dtype != np.uint8:
        raise ValueError("vlm_window must contain a sequence of uint8 RGB images")
    channels_last = frames.shape[-1] == 3
    pixels = frames if channels_last else np.moveaxis(frames, 1, -1)
    if pixels.shape[-1] != 3:
        raise ValueError("vlm_window must contain RGB images")
    if pixels.shape[1:3] == (FRAME_SIZE, FRAME_SIZE):
        return frames
    resized = np.empty((len(frames), FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
    for index, frame in enumerate(pixels):
        resized[index] = resize_head_image(Image.fromarray(frame))
    return resized if channels_last else np.moveaxis(resized, -1, 1)


def window_indices(anchor: int, history: int, stride: int = WINDOW_STRIDE) -> range:
    if anchor < 0 or history < 0 or stride < 1:
        raise ValueError("Invalid VLM history window")
    return range(anchor - min(history, anchor // stride) * stride, anchor + 1, stride)


def head_key(arrays: Collection[str], camera_key: str | None = None) -> str:
    prefixes = CAMERA_PREFIXES + SINGULAR_IMAGE_PREFIXES
    cameras = sorted(key for key in arrays if key.startswith(prefixes) or key in PACKED_VIDEO_KEYS)
    if camera_key is not None:
        if camera_key in cameras:
            return camera_key
        raise ValueError(
            f"vlm_head_camera_key={camera_key!r} is unavailable. Camera keys: {cameras}"
        )
    for suffix in ("cam_high", "cam_head", "head_camera", "head", "top"):
        for prefix in prefixes:
            key = prefix + suffix
            if key in arrays:
                return key
    for key in PACKED_VIDEO_KEYS:
        if key in arrays:
            return key
    if len(cameras) == 1:
        return cameras[0]
    raise ValueError(
        f"joint_window needs a head camera. Set vlm_head_camera_key. Camera keys: {cameras}"
    )


def with_window(
    sample: EventSample, arrays: Mapping[str, np.ndarray], history: int, camera_key: str | None = None,
) -> EventSample:
    """Add the current head frame and its causal execution history at raw frame offsets."""
    from .adapters.common import _image_sequence

    anchor = int(
        sample.source_indices["anchors"][0]
        if sample.source_indices is not None
        else sample.provenance["source_start"]
    )
    execution = arrays.get("meta.is_exec", arrays.get("is_exec"))
    if execution is not None:
        execution = np.asarray(execution, dtype=bool).reshape(-1)
        anchor = int(np.flatnonzero(execution)[anchor])
    indices = np.asarray(window_indices(anchor, history))
    if execution is not None:
        indices = indices[execution[indices]]

    raw = arrays.get("vlm_raw_head")
    if raw is None:
        raw = arrays[head_key(arrays, camera_key)]
    if raw.ndim == 5:
        raw = raw[:, 0]
    frames = _image_sequence(raw[indices])
    masks = sample.observation_valid_masks
    if masks is not None:
        masks = {**masks, "vlm_window": np.ones(len(frames), dtype=bool)}
    return replace(
        sample,
        observations={**sample.observations, "vlm_window": frames},
        observation_valid_masks=masks,
    )
