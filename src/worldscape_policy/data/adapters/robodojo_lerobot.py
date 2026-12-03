"""Opt-in RoboDojo reader with exact seeking and bounded native RGB caching.

Temporal packing, labels, states, actions, and masks use the existing LeRobot
implementation. A tiny video timeline lets that implementation choose source
indices before any full-resolution RGB frames are allocated. Those placeholders
are replaced before the sample leaves this reader. Packet timestamps locate
the preceding keyframe without decoding a full episode. Unsupported timestamp
layouts fall back to the original sequential decoder.
"""

from __future__ import annotations

import logging
import os
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from worldscape_policy.memory.visual.history import CausalVisualHistory, prepare_history_frames
from worldscape_policy.memory.visual.history_prefix import HistoryMemoryConfig, sample_history_ids

from worldscape_policy.data.adapters.common import (
    _build_sample,
    _first,
    _numeric_sequence,
    _optional_dependency,
)
from worldscape_policy.data.adapters.lerobot import NativeLeRobotDataset
from worldscape_policy.data.schema import EventSample

CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
LOGGER = logging.getLogger(__name__)


def read_selected_video_frames(path: Path, indices: np.ndarray) -> np.ndarray:
    """Decode exact frame indices, preserving request order and duplicates."""
    requested = np.asarray(indices, dtype=np.int64).reshape(-1)
    if not len(requested) or np.any(requested < 0):
        raise ValueError("video frame indices must be non-empty and non-negative")
    if not path.is_file():
        raise FileNotFoundError(f"RoboDojo video does not exist: {path}")
    wanted = set(requested.tolist())
    last_requested = int(requested.max())
    frames: dict[int, np.ndarray] = {}
    av = _optional_dependency("av", "core")
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in wanted:
                frames[index] = frame.to_ndarray(format="rgb24")
            if index >= last_requested:
                break
    missing = wanted - frames.keys()
    if missing:
        raise ValueError(f"RoboDojo video {path} is missing frames {sorted(missing)}")
    return np.stack([frames[int(index)] for index in requested])


@dataclass(frozen=True)
class _VideoTimestampIndex:
    pts: tuple[int, ...]
    frame_by_pts: dict[int, int]
    keyframe_ordinals: tuple[int, ...]


class _SelectedVideoReader:
    """Worker-local, byte-bounded cache; returned arrays never alias the cache."""

    def __init__(
        self, *, seek: bool = True, cache_bytes: int = 256 * 1024**2,
        decode_threads: int = 4, index_cache_size: int = 6,
        max_decode_gap: int | None = None,
    ) -> None:
        if cache_bytes < 0 or decode_threads < 0 or index_cache_size <= 0:
            raise ValueError("invalid RoboDojo video cache or decoder thread limit")
        if max_decode_gap is not None and (
            type(max_decode_gap) is not int or max_decode_gap < 0
        ):
            raise ValueError("max_decode_gap must be a non-negative integer or None")
        self.seek = bool(seek)
        self.cache_bytes = int(cache_bytes)
        self.decode_threads = int(decode_threads)
        self.index_cache_size = int(index_cache_size)
        self.max_decode_gap = max_decode_gap
        self._reset()

    def _reset(self) -> None:
        self._pid = os.getpid()
        self.frames: OrderedDict[tuple[Path, int], np.ndarray] = OrderedDict()
        self.indices: OrderedDict[tuple[Path, int], _VideoTimestampIndex | None] = OrderedDict()
        self.cached_bytes = 0

    def __getstate__(self):
        # Spawned workers start empty; no decoder handles or RGB buffers cross
        # processes. The PID check below also handles forked workers.
        return {key: value for key, value in self.__dict__.items()
                if key not in {"_pid", "frames", "indices", "cached_bytes"}}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._reset()

    def _timestamp_index(
        self, path: Path, expected_frames: int,
    ) -> _VideoTimestampIndex | None:
        key = (path, expected_frames)
        if key in self.indices:
            self.indices.move_to_end(key)
            return self.indices[key]
        av = _optional_dependency("av", "core")
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            # Only enable ordinal lookup when packets contain exactly one
            # uniquely timestamped picture per declared source frame.
            timestamps = []
            keyframe_pts = set()
            valid = stream.frames in (0, expected_frames)
            for packet in container.demux(stream):
                if not packet.size:
                    continue
                if packet.pts is None:
                    valid = False
                    continue
                timestamps.append(packet.pts)
                if packet.is_keyframe:
                    keyframe_pts.add(packet.pts)
        timestamps.sort()
        valid &= (
            bool(keyframe_pts) and len(timestamps) == expected_frames
            and len(set(timestamps)) == expected_frames
        )
        index = (
            _VideoTimestampIndex(
                tuple(timestamps), {pts: i for i, pts in enumerate(timestamps)},
                tuple(i for i, pts in enumerate(timestamps) if pts in keyframe_pts),
            )
            if valid else None
        )
        self.indices[key] = index
        while len(self.indices) > self.index_cache_size:
            self.indices.popitem(last=False)
        return index

    def _decode_ranges(
        self, requested: list[int], index: _VideoTimestampIndex,
    ) -> list[list[int]]:
        """Skip unused gaps only when a later keyframe makes seeking useful."""
        ranges: list[list[int]] = []
        for ordinal in sorted(requested):
            keyframe_pos = bisect_right(index.keyframe_ordinals, ordinal) - 1
            keyframe = index.keyframe_ordinals[keyframe_pos] if keyframe_pos >= 0 else 0
            if not ranges or (
                self.max_decode_gap is not None
                and keyframe - ranges[-1][-1] - 1 > self.max_decode_gap
            ):
                ranges.append([])
            ranges[-1].append(ordinal)
        return ranges

    def _read_missing(
        self, path: Path, requested: list[int], expected_frames: int,
    ) -> dict[int, np.ndarray]:
        if self.seek:
            try:
                index = self._timestamp_index(path, expected_frames)
                if index is not None:
                    av = _optional_dependency("av", "core")
                    wanted = set(requested)
                    frames = {}
                    with av.open(str(path)) as container:
                        stream = container.streams.video[0]
                        stream.codec_context.thread_count = self.decode_threads
                        for group in self._decode_ranges(requested, index):
                            container.seek(
                                index.pts[group[0]], stream=stream,
                                backward=True, any_frame=False,
                            )
                            group_wanted = set(group)
                            for frame in container.decode(video=0):
                                ordinal = index.frame_by_pts.get(frame.pts)
                                if ordinal is None:
                                    raise ValueError("decoded frame has no indexed timestamp")
                                if ordinal in group_wanted:
                                    frames[ordinal] = frame.to_ndarray(format="rgb24")
                                if ordinal >= group[-1]:
                                    break
                    if frames.keys() != wanted:
                        raise ValueError("seek did not return every requested frame")
                    return frames
            except Exception as exc:
                # Disable seeking for this file after one failure. Sequential
                # decoding below retains its original missing-frame errors.
                self.indices[(path, expected_frames)] = None
                while len(self.indices) > self.index_cache_size:
                    self.indices.popitem(last=False)
                LOGGER.warning(
                    "Falling back to sequential RoboDojo video decoding for %s: %s",
                    path, exc,
                )
        decoded = read_selected_video_frames(path, np.asarray(requested))
        # Each cached frame owns its allocation; otherwise one surviving slice
        # would retain an entire decoded stack after the other slices evict.
        return {ordinal: pixels.copy()
                for ordinal, pixels in zip(requested, decoded, strict=True)}

    def read(
        self, path: Path, indices: np.ndarray, *, expected_frames: int,
    ) -> np.ndarray:
        if self._pid != os.getpid():
            self._reset()
        requested = np.asarray(indices, dtype=np.int64).reshape(-1)
        if not len(requested) or np.any(requested < 0):
            raise ValueError("video frame indices must be non-empty and non-negative")
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"RoboDojo video does not exist: {path}")
        frames = {}
        missing = []
        for ordinal in sorted(set(requested.tolist())):
            key = (path, ordinal)
            if key in self.frames:
                self.frames.move_to_end(key)
                frames[ordinal] = self.frames[key]
            else:
                missing.append(ordinal)
        if missing:
            decoded = self._read_missing(path, missing, expected_frames)
            # Some PyAV arrays view a decoder-owned or padded allocation. Own
            # each RGB buffer so retained bytes match the cache accounting.
            decoded = {ordinal: pixels if pixels.flags.owndata else pixels.copy()
                       for ordinal, pixels in decoded.items()}
            frames.update(decoded)
            for ordinal, pixels in decoded.items():
                if pixels.nbytes > self.cache_bytes:
                    continue
                while self.cached_bytes + pixels.nbytes > self.cache_bytes:
                    _, evicted = self.frames.popitem(last=False)
                    self.cached_bytes -= evicted.nbytes
                pixels.setflags(write=False)
                self.frames[(path, ordinal)] = pixels
                self.cached_bytes += pixels.nbytes
        return np.stack([frames[int(ordinal)] for ordinal in requested])


class RoboDojoLeRobotDataset(NativeLeRobotDataset):
    """Text-only, absolute-joint RoboDojo data; no RoboTwin reader changes."""

    def __init__(
        self, data_root: str | Path, *, selective_video_decode=True,
        video_seek=True, video_frame_cache_mb=256, video_decode_threads=4,
        history_memory=None, task_sampling_weights=None, pad_tail=False, **kwargs,
    ):
        kwargs.setdefault("visual_prompt", "none")
        kwargs.setdefault("context_sampling_mode", "none")
        kwargs.setdefault("embodiment", "robodojo")
        kwargs.setdefault("temporal_packing", True)
        kwargs.setdefault("action_horizon", 24)
        kwargs.setdefault("max_chunk_size", 1)
        kwargs.setdefault("history_num_frames", 0)
        if kwargs["history_num_frames"] != 0:
            raise ValueError("Three-view RoboDojo requires history_num_frames=0")
        kwargs.setdefault("single_high_level_instruction_per_episode", True)
        if kwargs["visual_prompt"] != "none" or kwargs["context_sampling_mode"] != "none":
            raise ValueError("RoboDojo LeRobot training requires text-only conditioning")
        if not kwargs["temporal_packing"] or kwargs["action_horizon"] != 24:
            raise ValueError("RoboDojo LeRobot training requires packed 24-action chunks")
        if any(kwargs.get(key) is not None for key in (
            "cache_video_resize_width", "cache_video_resize_height"
        )):
            raise ValueError("RoboDojo videos must retain native resolution before augmentation")
        if type(pad_tail) is not bool:
            raise ValueError("pad_tail must be bool")
        if pad_tail and (not selective_video_decode or kwargs["max_chunk_size"] != 1
                         or not kwargs["single_high_level_instruction_per_episode"]):
            raise ValueError("tail padding requires selected decoding and single-chunk, single-instruction episodes")
        self.pad_tail = pad_tail
        self.history_memory = HistoryMemoryConfig.from_dict(history_memory)
        self.selective_video_decode = bool(selective_video_decode)
        if self.history_memory.enabled:
            if not self.selective_video_decode or kwargs["max_chunk_size"] != 1:
                raise ValueError("visual history requires selective_video_decode=true and max_chunk_size=1")
        super().__init__(data_root, **kwargs)
        if task_sampling_weights is not None:
            if self.temporal_max_chunk_size != 1 or not self.single_high_level_instruction_per_episode:
                raise ValueError("Task weighting requires single-chunk, single-instruction episodes")
            from worldscape_policy.data.robodojo_task_sampling import configure_task_sampling
            configure_task_sampling(self, task_sampling_weights)
            LOGGER.info("RoboDojo task sampling: %s", self.task_sampling_report)
        self._video_reader = _SelectedVideoReader(
            seek=video_seek, cache_bytes=video_frame_cache_mb * 1024**2,
            decode_threads=video_decode_threads,
            index_cache_size=3 * max(1, self.episode_cache_size),
            # visual history includes frame zero plus sparse recent history. Decoding the
            # entire intervening episode makes long samples stall other ranks.
            max_decode_gap=16 if self.history_memory.enabled else None,
        )
        for info in {id(info): info for info in self.infos}.values():
            for key in ("observation.state", "action"):
                if info["features"][key]["shape"] != [14]:
                    raise ValueError(f"RoboDojo {key} must have width 14")
            for key in CAMERA_KEYS:
                if info["features"].get(key, {}).get("dtype") != "video":
                    raise ValueError(f"RoboDojo requires video feature {key}")

    def _build_index(self):
        if self.pad_tail:
            return [(episode, anchor) for episode, record in enumerate(self.episodes)
                    for anchor in range(int(record["length"]))]
        return super()._build_index()

    def _load_episode_arrays(self, episode_index: int) -> dict[str, np.ndarray]:
        if not self.selective_video_decode:
            return super()._load_episode_arrays(episode_index)
        arrays = self._read_tabular_arrays(episode_index)
        length = len(_numeric_sequence(arrays["action"]))
        # Only metadata and a 1x1 RGB timeline enter the episode LRU cache.
        arrays["video"] = np.zeros((length, 3, 1, 1, 3), dtype=np.uint8)
        return arrays

    def length_signature(self, index: int) -> tuple[int, ...]:
        if self.pad_tail:
            return (24, 1, 9)
        if not self.single_high_level_instruction_per_episode:
            return super().length_signature(index)
        # The base reader explicitly replaces per-frame labels/segments with
        # one episode instruction in this mode. Count the compatible anchors
        # directly, rather than running the temporal packer for every one of
        # the ~1.8 million sample indices during first-batch scheduling.
        episode_index, anchor = self.index[index]
        length = int(self.episodes[episode_index]["length"])
        available = (length - 1 - anchor % self.action_horizon) // self.action_horizon
        chunks = min(self.temporal_max_chunk_size, available)
        if chunks <= 0:
            raise ValueError("RoboDojo episode has no complete action chunk")
        return (chunks * self.action_horizon, chunks, chunks * 8 + 1)

    def __getitem__(self, index: int) -> EventSample:
        if not self.selective_video_decode:
            return super().__getitem__(index)
        episode_index, anchor = self.index[index]
        arrays = self._episode_arrays(episode_index)
        episode = self.episodes[episode_index]
        root = self.episode_roots[episode_index]
        local_id = str(episode["episode_index"])
        episode_id = local_id if len(self.roots) == 1 else f"{root.name}:{local_id}"
        sample = _build_sample(
            arrays,
            episode_id=episode_id,
            session_id=str(episode.get("session_id", episode_id)),
            visual_prompt=self.visual_prompt,
            embodiment=self.embodiment,
            action_horizon=self.action_horizon,
            max_event_chunks=self.max_event_chunks,
            history_sampler=self.history_sampler,
            history_window=self.history_window,
            seed=self.seed + index,
            visual_prompt_override=self.visual_prompt_override,
            temporal_packing=True,
            temporal_anchor_index=anchor,
            max_chunk_size=self.temporal_max_chunk_size,
            respect_trajectory_segments=self.respect_trajectory_segments,
            context_sampling_mode=self.context_sampling_mode,
            context_video_len=self.context_video_len,
            ctx_head_only=self.ctx_head_only,
            wo_norm=self.wo_norm,
            use_native_history_sampler=True,
            temporal_pad_tail=self.pad_tail,
        )
        assert sample.source_indices is not None
        frame_ids = np.arange(len(arrays["video"]), dtype=np.int64)
        mask = _first(arrays, ("meta.is_exec", "is_exec"))
        if mask is not None:
            frame_ids = frame_ids[np.asarray(mask, dtype=bool).reshape(-1)]
        video_ids = frame_ids[sample.source_indices["video"]]
        memory_ids = np.empty(0, dtype=np.int64)
        clip_ids = None
        if self.history_memory.enabled:
            # Packed anchors are indexed after is_exec filtering; visual history
            # is sampled on the ORIGINAL episode clock, including demonstrations.
            memory_anchor = int(frame_ids[int(sample.source_indices["anchors"][0])])
            clip_ids = sample_history_ids(
                memory_anchor, self.history_memory, training=True,
                rng=np.random.default_rng(self.seed + index),
            )
            memory_ids = np.asarray(sorted(set(clip_ids)), dtype=np.int64)
        cameras = []
        memory_cameras = []
        info = self.infos[episode_index]
        pattern = info["video_path"]
        source_episode = int(episode["episode_index"])
        requested = np.concatenate((video_ids, memory_ids))
        for key in CAMERA_KEYS:
            relative = pattern.format(
                episode_chunk=source_episode // int(info.get("chunks_size", 1000)),
                episode_index=source_episode,
                video_key=key,
            )
            decoded = self._video_reader.read(
                root / relative, requested, expected_frames=len(arrays["video"]),
            )
            cameras.append(decoded[:len(video_ids)])
            if len(memory_ids):
                memory_cameras.append(decoded[-len(memory_ids):])
        if len({frames.shape for frames in cameras}) != 1:
            raise ValueError("RoboDojo cameras must have matching frame shapes")
        visual_history = None
        if clip_ids is not None:
            visual_history = CausalVisualHistory(
                frames=prepare_history_frames(torch.from_numpy(np.stack(memory_cameras, axis=1)), layout="mosaic_T")[None],
                step_ids=torch.tensor(memory_ids[None], dtype=torch.long),
                mask=torch.ones(1, len(memory_ids), dtype=torch.bool),
                anchor_ids=torch.tensor([memory_anchor], dtype=torch.long),
                episode_ids=(episode_id,),
                clip_step_ids=torch.tensor([clip_ids], dtype=torch.long),
                include_current=self.history_memory.include_current,
            )
        result = replace(
            sample,
            observations={"video": np.stack(cameras, axis=1)},
            history_head_frames=None,
            visual_history=visual_history,
            provenance={
                **sample.provenance,
                "dataset_index": int(index),
                "dataset_episode_index": int(episode_index),
                "temporal_anchor_index": int(anchor),
                "video_decode": "selected_rgb_frames",
            },
        )
        result.validate()
        return result
