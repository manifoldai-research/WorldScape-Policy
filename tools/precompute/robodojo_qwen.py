"""Generate or finalize a three-view feature cache. Each process owns a disjoint episode shard."""
import argparse
import fcntl
import json
import os
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from worldscape_policy.conditioning.vlm.qwen_tshape import (
    CONTRACT, TShapePromptCodec, TShapeVLMFeatureEncoder, history_ids, model_identity, load_teacher,
)
from worldscape_policy.data.robodojo_feature_cache import eligible_anchors, identity
from worldscape_policy.data.robodojo_tshape_vlm import episode_source, read_mosaics
from worldscape_policy.data.adapters.robodojo_lerobot import RoboDojoLeRobotDataset


def atomic_json(path, data):
    # PIDs repeat across hosts/containers. O_EXCL creates a unique temporary
    # file on the destination filesystem, even without a shared flock service.
    path = Path(path)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(payload)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def generate_episode(dataset, episode, out, teacher, aid, *, batch_size=1):
    source, _ = episode_source(dataset, episode)
    key = identity(source)
    # Sampling weights do not change the set of eligible anchors.
    anchors = eligible_anchors(dataset, episode)
    arrays = dataset._episode_arrays(episode)
    instruction = str(arrays['high_level_instruction'][0])
    if not len(anchors): raise ValueError('No eligible anchors')
    complete = out/f'{key}.h5'
    marker = out/f'{key}.complete.json'
    record = dict(source=source, assets_identity=aid, anchors=anchors.tolist(), instruction=instruction)
    with (out/f'{key}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if marker.exists():
            if json.loads(marker.read_text()) != record or not complete.is_file():
                raise ValueError('Existing completed cache has a different contract')
            return key, record
        partial = out/f'{key}.partial.h5'
        if not partial.exists():
            with h5py.File(partial,'w') as h:
                h.attrs['assets_identity']=aid; h.attrs['source_identity']=key; h.attrs['instruction']=instruction
                h.create_dataset('anchors',data=anchors)
                h.create_dataset('valid',data=np.zeros(len(anchors),dtype=bool))
                h.create_dataset('history_count',data=[len(history_ids(int(a))) for a in anchors])
        with h5py.File(partial,'r+') as h:
            if (h.attrs['assets_identity'] != aid or h.attrs['source_identity'] != key
                    or h.attrs['instruction'] != instruction or not np.array_equal(h['anchors'][:],anchors)):
                raise ValueError('Partial cache contract mismatch; use a separate output directory')
            pending=np.flatnonzero(~h['valid'][:])
            for start in range(0,len(pending),batch_size):
                positions=pending[start:start+batch_size]
                step_start=time.perf_counter()
                sequences = [history_ids(int(anchor)) + [int(anchor)] for anchor in anchors[positions]]
                ids = sorted({step for sequence in sequences for step in sequence})
                images = dict(zip(ids, map(Image.fromarray, read_mosaics(dataset, episode, ids)), strict=True))
                batch = teacher.inputs.batch([instruction] * len(positions),
                    [images[seq[-1]] for seq in sequences], [[images[i] for i in seq[:-1]] for seq in sequences])
                device = next(teacher.parameters()).device
                with torch.no_grad():
                    features = teacher._features({k: v.to(device) for k, v in batch.items()})
                for b,pos in enumerate(positions):
                    values=features.perception_features[b][features.direct_condition_mask[b]].float().cpu().numpy()
                    if not np.isfinite(values).all(): raise ValueError('Nonfinite teacher output')
                    if 'features' not in h:
                        h.create_dataset('features',shape=(len(anchors),*values.shape),dtype='f4',
                            chunks=(1,*values.shape),compression='gzip',compression_opts=1)
                    if h['features'].shape[1:] != values.shape: raise ValueError('Instruction token count changed within episode')
                    h['features'][pos]=values
                # Publish valid flags only after all batch feature writes flush.
                h.flush()
                h['valid'][positions]=True
                h.flush()
                if start == 0 or start // 100 != (start+len(positions)) // 100 or start+len(positions)==len(pending):
                    print(json.dumps(dict(event='cache_progress',episode=episode,
                        completed_anchors=int(h['valid'][:].sum()),total_anchors=len(anchors),
                        batch_seconds=round(time.perf_counter()-step_start,4))),flush=True)
            if not h['valid'][:].all(): raise ValueError('Incomplete episode')
        if episode_source(dataset,episode)[0] != source: raise ValueError('Source changed during encoding')
        os.replace(partial,complete); atomic_json(marker,record)
    return key,record


def finalize(dataset, out, aid):
    records={}
    for ep in range(len(dataset.episodes)):
        source,_=episode_source(dataset,ep);key=identity(source)
        marker=out/f'{key}.complete.json'
        record=json.loads(marker.read_text())
        expected=eligible_anchors(dataset,ep).tolist()
        if record['source'] != source or record['assets_identity'] != aid or record['anchors'] != expected:
            raise ValueError('Cache coverage/source mismatch')
        with h5py.File(out/f'{key}.h5','r') as h:
            if not h['valid'][:].all() or not np.array_equal(h['anchors'][:],expected):
                raise ValueError('Cache contains incomplete anchors')
        records[key]=record
    atomic_json(out/'manifest.json',dict(complete=True,contract=CONTRACT,assets_identity=aid,episodes=records))
    return len(records)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "base", "adapter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.rank < args.world_size or args.batch_size < 1:
        parser.error("Expected a valid shard rank and positive batch size")
    dataset = RoboDojoLeRobotDataset(args.data_root, pad_tail=True)
    aid = model_identity(args.base, args.adapter)
    args.output.mkdir(exist_ok=True, parents=True)
    if args.finalize:
        finalize(dataset, args.output, aid)
        return
    teacher = TShapeVLMFeatureEncoder(checkpoint_dir=args.base, cache_only=True)
    teacher.inputs = TShapePromptCodec(AutoProcessor.from_pretrained(args.base, local_files_only=True))
    teacher.encoder = torch.nn.Module()
    teacher.encoder.vl_model = load_teacher(args.base, args.adapter).get_base_model()
    teacher.eval().to(args.device)
    for ep in range(args.rank, len(dataset.episodes), args.world_size):
        generate_episode(dataset, ep, args.output, teacher, aid, batch_size=args.batch_size)
    if args.world_size == 1:
        finalize(dataset, args.output, aid)


if __name__ == "__main__":
    main()
