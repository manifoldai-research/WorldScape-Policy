"""Read frozen three-view Qwen features on the original episode clock."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from .adapters.common import _first
from worldscape_policy.conditioning.vlm.qwen_tshape import CONTRACT, history_ids

def original_anchor(dataset, episode, temporal_anchor):
    arrays = dataset._episode_arrays(episode)
    indices = np.arange(len(arrays['video']), dtype=np.int64)
    mask = _first(arrays, ('meta.is_exec', 'is_exec'))
    if mask is not None:
        indices = indices[np.asarray(mask, dtype=bool).reshape(-1)]
    return int(indices[temporal_anchor])


def eligible_anchors(dataset, episode):
    grouped = getattr(dataset, '_feature_anchor_groups', None)
    if grouped is None:
        grouped = [[] for _ in dataset.episodes]
        for ep, anchor in dataset.index:
            grouped[ep].append(anchor)
        dataset._feature_anchor_groups = grouped
    arrays = dataset._episode_arrays(episode)
    indices = np.arange(len(arrays['video']), dtype=np.int64)
    mask = _first(arrays, ('meta.is_exec', 'is_exec'))
    if mask is not None:
        indices = indices[np.asarray(mask, dtype=bool).reshape(-1)]
    return np.unique(indices[np.asarray(grouped[episode], dtype=np.int64)])


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class EpisodeFeatureCache:
    def __init__(self, root, *, assets_identity):
        self.root = Path(root)
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        if (self.manifest.get('complete') is not True or self.manifest.get('contract') != CONTRACT
                or self.manifest.get('assets_identity') != assets_identity):
            raise ValueError('Qwen cache is incomplete or differs from the configured teacher')

    def read(self, source, anchor, instruction):
        key = identity(source)
        record = self.manifest['episodes'].get(key)
        if record is None or record['source'] != source:
            raise ValueError('Qwen source absent/changed; rebuild the feature cache')
        path = self.root / f'{key}.h5'
        with h5py.File(path, 'r') as h:
            if (h.attrs['assets_identity'] != self.manifest['assets_identity']
                    or h.attrs['source_identity'] != key or h.attrs['instruction'] != instruction):
                raise ValueError('Qwen cache instruction/source/teacher mismatch')
            anchors = h['anchors'][:]
            pos = int(np.searchsorted(anchors, anchor))
            if pos >= len(anchors) or anchors[pos] != anchor or not h['valid'][pos]:
                raise KeyError(f'Uncached Qwen anchor {key}:{anchor}')
            if h['history_count'][pos] != len(history_ids(anchor)):
                raise ValueError('Qwen history index mismatch')
            values = h['features'][pos]
        if values.ndim != 2 or values.shape[1] != 7680 or not np.isfinite(values).all():
            raise ValueError('Invalid Qwen features')
        return values
