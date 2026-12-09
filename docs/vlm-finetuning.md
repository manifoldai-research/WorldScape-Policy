# Fine-tuning the vision-language model

Train a Qwen3-VL LoRA adapter to predict the robot's next subtask from its overall goal and head-camera observations. The standalone SFT recipe loads only the VLM. Multi-frame Auto WAM training can then use the frozen adapter for conditioning.

## Optional dependencies

Start with a working WorldScape Policy environment. Install the `vlm` extra from the repository root. It includes the official [MS-Swift 4.6.2 release](https://pypi.org/project/ms-swift/4.6.2/).

```bash
python -m pip install -e '.[vlm]'
```

Install this extra for the default multi-frame Auto post-training path, even with a frozen Qwen base model. Interactive training and adapter-free per-frame Auto use the original WAM environment. Loading a LoRA adapter in per-frame mode requires PEFT.

## Train on your data

Write one decision point per JSONL line. Put the overall task in the user message and the next subtask in the assistant message. List up to 20 historical head-camera frames sampled at 1 fps, oldest first, followed by the current frame. A decision point without history contains just the current frame.

```json
{"images":["/data/episode_01/head_previous.jpg","/data/episode_01/head_current.jpg"],"messages":[{"role":"user","content":"Fold the shirt."},{"role":"assistant","content":"Grasp the left sleeve."}]}
```

Set `VLM_MODEL` and download the base model as shown in the [README](../README.md#vlm-fine-tuning). Then start training with the head-camera planning template.

```bash
export VLM_DATASET=/path/to/train.jsonl
export VLM_OUTPUT_DIR=/path/to/output
wsp-train --config configs/vlm/sft.yaml vlm.args.model_type=wsp_qwen3_vl_head
```

The template inserts the image placeholders, pools each historical frame to 16 visual tokens and retains all 196 tokens of the current frame. Training updates language-side LoRA weights and freezes the vision encoder. To resume a planning run, append `vlm.args.resume_from_checkpoint=/path/to/checkpoint-N` to the same command.

If your JSONL uses `head_frames`, `goal` and `next_subtask` fields directly, the [planning dataset adapter](../examples/vlm/robot_planning_adapter.py) resolves the ordered frame paths relative to the manifest. Use it with the same model and output directory.

```bash
export ROBOT_PLANNING_MANIFEST=/path/to/planning.jsonl
wsp-train --config configs/vlm/sft.yaml vlm.args.model_type=wsp_qwen3_vl_head \
  vlm.adapter="$PWD/examples/vlm/robot_planning_adapter.py" vlm.dataset=robot_planning
```

## Use a VLM adapter in Auto WAM training

Set `VLM_LORA_PATH` to the Swift checkpoint directory containing `adapter_config.json` when starting Auto WAM training with a plain Qwen model. The WAM optimizer updates the policy while Qwen and its adapter stay frozen.

Native WAM checkpoints save the adapter structure and weights. Leave `VLM_LORA_PATH` unset when evaluating, resuming, or initializing from a WAM checkpoint that already contains the adapter.

To reuse weights from a run that updated both models, set `PRETRAINED_MODEL_PATH` to its native WAM checkpoint and choose a fresh `OUTPUT_DIR`. This starts a frozen-VLM run with a new WAM optimizer.

## Multi-frame Auto conditioning

New tasks based on the shared post-training configuration use `joint_window` when they select Auto. Qwen reads the historical head-camera frames and current frame in one prompt, using its last hidden layer and four generated planning tokens. Qwen computes the features online from these images using the same visual patch projection as standalone head SFT.

During inference, Qwen reads the latest head-camera window for every action chunk. WAM uses the first chunk's positive and negative conditions throughout its causal window and takes the freshly computed conditions when the next window starts. With `max_chunk_size=1`, WAM therefore updates its conditions every chunk.

Set `VLM_INPUT_MODE=per_frame` for the original frame-by-frame path or for QFormer. RoboTwin2 H24/H48 post-training and stage-two pretraining keep their per-frame defaults. Older checkpoints without an input-mode field load directly in per-frame mode. To explicitly use joint windows with the RoboTwin2 H48 recipe, set `VLM_INPUT_MODE=joint_window` and override `model.model_config.model.condition_router.auto.vlm.parameters.planning_num_tokens=4`.

- WAM planning takes the current image plus up to eight historical images by default. Set `VLM_MAX_HISTORY_FRAMES` to a value from 0 to 20.
- The native HDF5 and LeRobot adapters sample every 25 source frames from the current frame back to the start of the episode. When `meta.is_exec` or `is_exec` is present, only execution frames at those offsets enter the prompt. A custom dataset can provide ordered uint8 RGB images in `EventSample.observations["vlm_window"]` with shape `[T,H,W,3]`. Use its observation validity mask for gaps within the sampled window. Registered datasets receive `vlm_window_history` and `history_num_frames=0` in this mode.
- For online windows, the native adapters prefer a known head camera or the head view in a packed video. A dataset with a single camera can use its own camera name. If multiple cameras have unfamiliar names, set `VLM_HEAD_CAMERA_KEY` (for example, `observation.images.front`) to select the VLM view. Evaluation uses the camera configured in the checkpoint when available. To override it, set `backend_config.vlm_head_camera_key` for HDF5 or live AgileX, `EVALUATION.vlm_head_camera_key` for the RoboTwin2 manager, or `backend_config.adapter.head_camera_key` for LIBERO. Standalone HDF5 replay accepts `--vlm-head-camera-key`. Live AgileX accepts the stream names `img_front`, `img_left` and `img_right`. The WAM camera order is independent.
- The training collator resizes VLM window frames to the head template's 448×448 input size before padding them into a batch. Windows from different source resolutions can share a batch. WAM images use their configured preprocessing.
- At inference supply `ObservationBatch.vlm_window` as uint8 `[B,T,3,H,W]` and `vlm_window_mask` as boolean `[B,T]`. The WebSocket observation accepts the same fields and can infer an all-valid mask for equal-length windows.
- For classifier-free guidance during inference, set `negative_vlm_text` per sample. Each nonempty negative prompt uses that sample's window and the same planning template. An empty or omitted prompt keeps the default negative condition.
