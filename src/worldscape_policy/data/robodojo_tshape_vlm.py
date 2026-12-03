"""Opt-in three-view VLM observations on the original 25 Hz episode clock."""
from dataclasses import replace

import numpy as np

from .adapters.robodojo_lerobot import CAMERA_KEYS, RoboDojoLeRobotDataset
from .robodojo_feature_cache import EpisodeFeatureCache, identity
from .robodojo_feature_cache import original_anchor, eligible_anchors
from .registry import DATASETS
from worldscape_policy.conditioning.vlm.qwen_tshape import compose_tshape, history_ids

FEATURE_KEY = 'tshape_vlm_features'


def episode_source(dataset, episode):
    info = dataset.infos[episode]
    if info.get("fps") != 25:
        raise ValueError("Three-view Qwen requires 25 Hz episodes")
    root = dataset.episode_roots[episode]
    episode_id = int(dataset.episodes[episode]["episode_index"])
    chunk = episode_id // int(info.get("chunks_size", 1000))
    videos = [
        root / info["video_path"].format(
            episode_chunk=chunk, episode_index=episode_id, video_key=key
        )
        for key in CAMERA_KEYS
    ]
    files = {}
    for path in (dataset.paths[episode], root / "meta/info.json", root / "meta/tasks.jsonl", *videos):
        stat = path.stat()
        files[str(path.resolve())] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return {"root": str(root.resolve()), "episode": episode_id, "files": files}, videos


def read_mosaics(dataset, episode, ids):
    source, paths = episode_source(dataset, episode)
    expected = len(dataset._episode_arrays(episode)['video'])
    checked = getattr(dataset, '_tshape_checked_sources', None)
    if checked is None:
        checked = dataset._tshape_checked_sources = set()
    key = identity(source)
    if key not in checked:
        import av
        clocks = []
        for path in paths:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                if stream.average_rate != 25 or stream.frames != expected:
                    raise ValueError(f'Camera FPS/frame count differs from the episode: {path}')
                time_base = stream.time_base
            index = dataset._video_reader._timestamp_index(path,expected)
            if index is None:
                raise ValueError(f'Cannot verify camera frame timestamps: {path}')
            clocks.append(tuple(pts*time_base for pts in index.pts))
        if clocks[0] != clocks[1] or clocks[0] != clocks[2]:
            raise ValueError('Three-view VLM camera timestamps disagree')
        checked.add(key)
    frames = [dataset._video_reader.read(path, np.asarray(ids, dtype=np.int64),
        expected_frames=expected) for path in paths]
    # All cameras use the exact same original frame IDs; no action-clock indexing.
    return np.stack([np.asarray(compose_tshape(*views)) for views in zip(*frames, strict=True)])


class RoboDojoTShapeVLMDataset(RoboDojoLeRobotDataset):
    def __init__(self, *args, vlm_feature_cache=None, vlm_feature_identity=None, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.selective_video_decode:
            raise ValueError('T-shape VLM requires selected decoding')
        if any(float(info.get('fps',0)) != 25 for info in self.infos):
            raise ValueError('T-shape VLM requires original 25 Hz data')
        self.feature_cache = EpisodeFeatureCache(vlm_feature_cache,
            assets_identity=vlm_feature_identity)
        self._verified_episodes = set()

    def _check_coverage(self, episode, source):
        if episode in self._verified_episodes:
            return
        record = self.feature_cache.manifest['episodes'].get(identity(source))
        if (record is None or record['source'] != source
                or record['assets_identity'] != self.feature_cache.manifest['assets_identity']
                or not np.isin(eligible_anchors(self, episode), record['anchors']).all()):
            raise ValueError(f'Three-view feature coverage mismatch for episode {episode}')
        self._verified_episodes.add(episode)

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        ep = sample.provenance['dataset_episode_index']
        anchor = original_anchor(self, ep, int(sample.source_indices['anchors'][0]))
        ids = history_ids(anchor)
        observations, masks = dict(sample.observations), sample.observation_valid_masks
        source, _ = episode_source(self, ep)
        self._check_coverage(ep, source)
        value = self.feature_cache.read(source, anchor,
            sample.high_level_instruction or sample.event_instruction or '')
        observations[FEATURE_KEY] = value
        if masks is not None:
            masks = dict(masks, **{FEATURE_KEY: np.ones(len(value),dtype=bool)})
        return replace(sample, observations=observations, observation_valid_masks=masks,
            history_head_frames=None,
            provenance=dict(sample.provenance, vlm_anchor=anchor, vlm_history_ids=ids,
                            vlm_input_layout='mosaic_T'))


if 'robodojo_tshape_vlm' not in DATASETS.names():
    DATASETS.register('robodojo_tshape_vlm', RoboDojoTShapeVLMDataset)
