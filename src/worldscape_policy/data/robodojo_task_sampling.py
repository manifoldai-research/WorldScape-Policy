"""Opt-in task-balanced window sampling for RoboDojo LeRobot repositories.

Source manifests distinguish random variants with identical instructions. Legacy
exports without a manifest use exact known instruction identities. Unknown full
instructions remain separate weight-one groups; no substring guessing is used.
"""
from collections import Counter
from functools import partial
import hashlib
import json
import math

import numpy as np
import torch
from torch.utils.data import DistributedSampler


INSTRUCTION_TASKS = {
    "Arrange the numbers from left to right to form the largest possible number, and place them on the pad.": "arrange_largest_number",
    "Build a tower using the wooden blocks and wooden boards.": "build_tower",
    "Sort the objects by category into the three baskets.": "classify_objects",
    "Cover the blocks from left to right, remember their colors, then uncover them in the order: red, green, and blue.": "cover_blocks",
    "Pick up the coin from the holder and insert it precisely into the coin bank.": "deposit_coin",
    "Insert and tighten each screw into the nut of the same color.": "fasten_screws",
    "Place the four eggs from the basket into the egg holder, then close the lid.": "fill_egg_holder",
    "Hold the pen holder with one hand, place all pens into it with the other hand, then put it back down.": "fill_pen_holder",
    "Fold the clothes neatly.": "fold_clothes",
    "Hang all the mugs on the mug rack.": "hang_mugs",
    "Observe the object placement order, remember it, then place the corresponding objects into the basket in the same order.": "imitate_sorting_sequence",
    "Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it.": "insert_key",
    "Insert the three tubes into the rack one by one.": "insert_tubes",
    "Wait for the opponent to discard a tile, then declare a kong with the matching tiles.": "make_kong",
    "Pick up two slices of bread, place them into the toaster, and press the lever down.": "make_toast",
    "Remember the first object on the conveyor, then pick the matching object when it appears again.": "match_and_pick_from_conveyor",
    "Place the alarm clock on the drawer, put the figurine on the stand, place the mouse on the mouse pad, and push the keyboard into the frame.": "organize_table",
    "Place all the objects into the box with their front sides facing left.": "pack_objects_into_box",
    "Pick up the mallet and strike all xylophone keys from left to right.": "play_Xylophone",
    "Place all stacking toy pieces onto the correct pegs.": "play_stacking_toy",
    "Play tic-tac-toe as the first player and fill the board with the opponent.": "play_tic_tac_toe",
    "Plug the charger into the power strip.": "plug_in_charger",
    "Pour all the balls from the cup into the vase.": "pour_balls_into_vase",
    "Pour the liquid from the bottle into the cup.": "pour_liquid_into_cup",
    "Press the two red buttons the required number of times according to the number cards, then press the blue button to confirm.": "press_by_number",
    "Push the T-shaped block to align it precisely with the gray T-shaped pad.": "push_T",
    "Pick up the bottles and throw them into the dustbin, using handover when needed.": "put_bottles_into_dustbin",
    "Arrange the five nesting dolls in a row from left to right, from smallest to largest.": "sort_nesting_dolls_by_size",
    "Stack the three blocks with different textures.": "stack_blocks",
    "Stack the three bowls together.": "stack_bowls",
    "Hang the headphones on the headphone stand, close the laptop, then place it into the vertical laptop stand.": "store_laptop_and_headphones",
    "Pick up the two T-shaped blocks, swap their positions, and place them back with the correct orientations.": "swap_T",
    "Swap the two blocks using the empty mat, pressing the button after each move.": "swap_blocks",
    "Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the blocks.": "sweep_blocks"
}


def episode_task_names(dataset):
    manifests = {}
    for root in set(dataset.episode_roots):
        path = root / "meta/source_manifest.jsonl"
        if not path.exists():
            continue
        rows = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            index, task = row["episode_index"], row["task"]
            if type(index) is not int or index in rows or not isinstance(task, str) or not task.strip():
                raise ValueError(f"Invalid/duplicate task manifest row: {path}")
            rows[index] = task.strip()
        manifests[root] = rows
    result = []
    for root, episode in zip(dataset.episode_roots, dataset.episodes, strict=True):
        if root in manifests:
            index = episode["episode_index"]
            if index not in manifests[root]:
                raise ValueError(f"Missing episode {index} in {root}/meta/source_manifest.jsonl")
            name = manifests[root][index]
        elif isinstance(episode.get("task_name"), str) and episode["task_name"].strip():
            name = episode["task_name"].strip()
        else:
            texts = episode.get("tasks", [])
            if not isinstance(texts, list) or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
                raise ValueError("Task weighting requires explicit task names or full instructions")
            texts = {t.strip() for t in texts}
            if len(texts) != 1:
                raise ValueError("Task weighting requires one instruction per episode")
            text = next(iter(texts))
            name = INSTRUCTION_TASKS.get(text, "instruction:" + text)
        result.append(name)
    return result


class TaskWeightedDistributedSampler(DistributedSampler):
    """One reproducible global replacement draw, sharded across ranks.

    Each task has total mass equal to its configured weight, independently of
    its number of windows. Within a task, every eligible window is equiprobable.
    Epoch length and per-rank sample counts match DistributedSampler.
    """
    def __init__(self, dataset, *, weights, fingerprint, **kwargs):
        super().__init__(dataset, **kwargs)
        if not self.shuffle:
            raise ValueError("Task weighting is for shuffled training loaders only")
        self.weights = weights
        self.sampling_fingerprint = fingerprint

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        draws = torch.multinomial(self.weights, self.total_size, replacement=True, generator=generator)
        return iter(draws[self.rank:self.total_size:self.num_replicas].tolist())


def configure_task_sampling(dataset, overrides):
    if not overrides:
        raise ValueError("task_sampling_weights must be a nonempty task-to-weight mapping")
    overrides = dict(overrides)
    for name, weight in overrides.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("Invalid task sampling name")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Invalid task sampling weight for {name}: {weight}")
    tasks = episode_task_names(dataset)
    names = sorted(set(tasks))
    task_ids = {name: i for i, name in enumerate(names)}
    episode_ids = np.asarray([task_ids[t] for t in tasks], dtype=np.int64)
    sample_ids = np.fromiter((episode_ids[e] for e, _ in dataset.index), dtype=np.int64, count=len(dataset))
    counts = np.bincount(sample_ids, minlength=len(names))
    missing = set(overrides) - {name for name, count in zip(names, counts) if count}
    if missing:
        raise ValueError(f"Weighted tasks have no eligible windows: {sorted(missing)}")
    masses = np.asarray([float(overrides.get(name, 1.0)) if count else 0.0 for name, count in zip(names, counts)])
    total_mass = masses.sum()
    if total_mass <= 0:
        raise ValueError("No eligible task sampling windows")
    per_window = masses / np.maximum(counts, 1)
    weights = torch.from_numpy(per_window[sample_ids].copy())
    episodes = Counter(tasks)
    report = {
        "mode": "task_balanced", "default_task_weight": 1.0,
        "eligible_windows": len(dataset), "active_tasks": int((counts > 0).sum()),
        "weighted_tasks": len(overrides),
        "tasks": {name: {"weight": float(masses[i]), "episodes": episodes[name],
                         "eligible_windows": int(counts[i]), "probability": float(masses[i] / total_mass)}
                  for i, name in enumerate(names)},
    }
    # Guard sampler resumes against changing the source selection/order or weights.
    digest = hashlib.sha256(json.dumps(report, sort_keys=True).encode())
    for root, episode, name in zip(dataset.episode_roots, dataset.episodes, tasks, strict=True):
        digest.update(json.dumps([str(root), episode["episode_index"], episode["length"], name]).encode())
    report["fingerprint"] = digest.hexdigest()
    dataset.task_sampling_report = report
    dataset.build_distributed_sampler = partial(TaskWeightedDistributedSampler, weights=weights, fingerprint=report["fingerprint"])
