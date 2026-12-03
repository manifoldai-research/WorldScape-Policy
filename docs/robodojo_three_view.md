# RoboDojo three-view posttraining

This recipe starts from a native Wan2.2 TI2V-5B Stage-1 checkpoint and trains
Wan, the joint action adapters and a bias-free 7680-to-4096 condition projector.
T5 and Qwen3-VL-4B are frozen. The projector starts at zero.

| Input | Construction |
| --- | --- |
| Wan video | Head above left/right wrists on a 384-high by 320-wide `mosaic_T` canvas. The visual prefix uses the episode first frame plus eight past observations ending at t−24. The current observation is a separate anchor. |
| Action labels | 24 absolute 14-dimensional joint commands. A single video block contains the anchor and eight future frames spaced three steps apart. Padded action steps and fully padded video latents are excluded from supervision. |
| Qwen video | RGB, head/left wrist/right wrist, 448-wide by 512-high canvas. Sample at most 20 past frames every 25 original control steps (1 Hz), then add the current frame. History is pooled to 16 visual tokens per frame, and the current frame uses 224. |
| Qwen features | Instruction hidden states from layers 9/18/27, and a summary from the last prompt position at layers 18/27/36. |


```text
Recent views (1 fps, oldest first): <history images>
Current view: <current image>
Overall goal: <instruction>
Based on the robot's progress, give one specific command for the current step.
```

## Training data

Set `DATA_ROOT` to the root of the official RoboDojo LeRobot joint dataset.
The loader resolves Parquet and video paths using `meta/info.json`.

```text
dataset/
  meta/info.json
  meta/episodes.jsonl
  meta/tasks.jsonl
  data/chunk-000/episode_000000.parquet
  videos/chunk-000/observation.images.cam_high/episode_000000.mp4
  videos/chunk-000/observation.images.cam_left_wrist/episode_000000.mp4
  videos/chunk-000/observation.images.cam_right_wrist/episode_000000.mp4
```

- Declare `fps` as 25 and all three camera features as `video` in `info.json`.
  Use the same image size and frame timestamps across cameras. Each video
  must have one frame per Parquet row.
- Store `observation.state` and `action` as 14-D vectors in each Parquet row,
  with absolute joint commands. Record each episode's `episode_index`, `length`
  and task instruction in `episodes.jsonl`, and the task index/text mapping in
  `tasks.jsonl`. Use one task instruction per episode for this recipe.
- Set `ZSCORE_STATS_PATH` to a JSON file with `state.default` and
  `action.default`. Each group contains a 14-element `global_mean` and
  a 14-element `global_std` with positive values.
- Generate the Qwen cache from the same `DATA_ROOT` used for training. For each
  sampled window, the loader reads its video, state and actions from the dataset
  and looks up Qwen features by source episode and original control-step index.
  T5 encodes the episode instruction during training.

## Cache and training

Run from the checkout root. Install the training environment with
`pip install -e '.[train,robodojo]'`. Set these paths to local artifacts.

```bash
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PRETRAINED_MODEL_PATH=/path/to/native-stage1
export OUTPUT_DIR=/path/to/training-output
export DATA_ROOT=/path/to/RoboDojo_lerobot_v21_video
export ZSCORE_STATS_PATH=/path/to/joint14-global-zscore.json
export QWEN_FEATURE_CACHE=/path/to/three-view-feature-cache
export QWEN_BASE=/path/to/Qwen3-VL-4B-Instruct
export QWEN_ADAPTER=/path/to/three-view/checkpoint-9000
```

With a completed compatible cache, start training immediately. The loader checks
the 25 Hz source clock, episode/anchor coverage, teacher identity and stored
instruction. Generate the cache first.

```bash
python tools/precompute/robodojo_qwen.py --data-root "$DATA_ROOT" \
    --base "$QWEN_BASE" --adapter "$QWEN_ADAPTER" --output "$QWEN_FEATURE_CACHE"
```

To partition extraction, pass `--rank N --world-size W` with a distinct rank for
each process. After every shard finishes, run the same command with `--finalize`.
The original cache identity includes base shard paths and file metadata. Keep the
source data and teacher at their original locations when reusing that cache.

```bash
NUM_GPUS=8 bash recipes/posttrain/posttrain_robodojo_joint_t5_vlm.sh
```

The launcher inherits the repository's distributed settings. The recipe defaults
to batch 8 per GPU, ZeRO-2, 60,000 steps, and learning rate 6e-5. Set `OUTPUT_DIR`
for a new run. Use the same tokenizer as the Stage-1 weights. It defaults to
`$PRETRAINED_MODEL_PATH/tokenizer`. Qwen is read from cached features during
training. T5 encodes the raw instruction with dropout disabled.

## Export and XPolicyLab deployment

Export from a native training checkpoint into a fresh directory. Export checks
that the supplied Qwen base and adapter produced the feature cache, merges the
LoRA for deployment, and places Qwen, the projector, T5 and Wan in the same
native weight set. The tokenizer, Qwen processor, normalization and generation
configuration are bundled alongside it. LoRA merging at model precision can
introduce small rounding differences relative to unmerged feature extraction.

```bash
python tools/checkpoint/export_robodojo_joint_t5_vlm.py \
    --source "$OUTPUT_DIR/checkpoint-60000" --output /path/to/robodojo_joint_t5_vlm \
    --base "$QWEN_BASE" --adapter "$QWEN_ADAPTER"
```

Use the existing XPolicyLab policy `WorldScape_Policy_2.5-Preview` and its
`deploy.yml`. From this checkout, set the runtime and exported checkpoint
on the server before running the usual Preview launcher.

```bash
export WORLDSCAPE_POLICY_ROOT="$PWD"
export WORLDSCAPE_CHECKPOINT=/path/to/robodojo_joint_t5_vlm
```
