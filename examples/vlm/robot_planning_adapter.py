"""Example MS-Swift plugin for robot planning from ordered head-camera frames."""

import os
from pathlib import Path

from swift.dataset import DatasetMeta, RowPreprocessor, register_dataset


class RobotPlanning(RowPreprocessor):
    def __init__(self, media_root: Path):
        super().__init__()
        self.media_root = media_root

    def preprocess(self, row):
        frames = row["head_frames"]
        if not isinstance(frames, list) or not frames:
            raise ValueError("head_frames must be an ordered list ending with the current frame")
        paths = []
        for frame in frames:
            path = (self.media_root / frame).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.append(str(path))
        goal = row["goal"].strip()
        subtask = row["next_subtask"].strip()
        if not goal or not subtask:
            raise ValueError(f"Empty goal or next subtask for {paths[-1]}")
        return {
            "images": paths,
            "messages": [
                {"role": "user", "content": goal},
                {"role": "assistant", "content": subtask},
            ],
        }


manifest = Path(os.environ["ROBOT_PLANNING_MANIFEST"]).expanduser().resolve(strict=True)
register_dataset(
    DatasetMeta(
        dataset_name="robot_planning",
        dataset_path=str(manifest),
        preprocess_func=RobotPlanning(manifest.parent),
    )
)
