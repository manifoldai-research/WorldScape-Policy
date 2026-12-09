# Post-training

Public posttrain and pretrain recipes share the torchrun/DeepSpeed bootstrap in
`recipes/common/launcher_common.sh`.

## Generalist vs expert

| Launcher | Config | Role |
| --- | --- | --- |
| `recipes/posttrain/posttrain_robotwin2_h48.sh` | `configs/posttrain/robotwin2_h48_auto.yaml` | RoboTwin2 H48 Auto generalist |
| `posttrain_agilex.sh` + task wrappers | `configs/posttrain/agilex.yaml`    | Single-task AgileX expert      |

AgileX task recipes only select `mode`, visual prompt, and dataset profile.
They do not introduce task-specific YAML files.

Example AgileX expert launch:

```bash
PRETRAINED_MODEL_PATH=/models/wsp DATA_ROOT=/data/agilex \
./recipes/posttrain/posttrain_agilex_fold_shirt_text.sh training.max_steps=1000
```

Posttrain YAMLs use a strict top-level `includes` list. Paths are relative to
the YAML that declares them; included files merge in order, followed by the
declaring file. Selector profiles are resolved after composition, and command
line dot-list overrides are applied last. The public platform paths and recipe
commands remain unchanged.

Shared Wan2.2 defaults live in `configs/posttrain/common_wan22.yaml`, which
recursively composes model, conditioning, memory, and WAM-owned fragments.
Platform YAMLs contain only selector defaults, dataset constraints, loader
differences, evaluation linkage, and platform prompt/geometry details.
For a new task, include `common_wan22.yaml` in your post-training config and
select `selectors.mode=auto` to use the shared multi-frame defaults.

## RoboTwin

- `configs/posttrain/robotwin2.yaml`: default H24, configurable action horizon,
  and the shared mosaic_T preprocessing.
- `configs/posttrain/robotwin2_h48_auto.yaml`: an overlay on `robotwin2.yaml` for
  Auto, H48, and VLM context.

RoboTwin trains 14-D absolute joint actions with global z-score normalization.
The H48 launcher accepts either the clean or full dataset. Set `DATA_ROOT` and
`ZSCORE_STATS_PATH` to the matching dataset and normalization statistics.

```bash
PRETRAINED_MODEL_PATH=/models/wsp_2_pretrain \
DATA_ROOT=/data/robotwin2-clean \
ZSCORE_STATS_PATH=/data/robotwin2-clean/dataset_stats.json \
RUN_NAME=robotwin2_h48_auto \
NUM_GPUS=8 MAX_STEPS=20000 SAVE_STEPS=2500 \
bash recipes/posttrain/posttrain_robotwin2_h48.sh
```

## Text-instruction prompts

The shared Auto post-training configuration uses a frozen Qwen model and the
multi-frame head-camera prompt by default. It places the historical views
first, then the current view, overall task and request for the current step.
Install the `vlm` extra for online multi-frame encoding. See the
[VLM setup and window format](vlm-finetuning.md).

In per-frame mode, including the RoboTwin2 recipes, the VLM receives the high-level task instruction through
`PLANNING_INSTRUCTION_TEMPLATE`. The template must contain either `{task}` or
`{instruction}`; both placeholders are replaced with the sample's high-level
instruction. The default format is:

```text
You are a robot planner. Instructions: {task}. Given the current high-level task instruction and current head-view observation, predict the next atomic action subtask for the next second.
```

For HDF5 text datasets, the high-level instruction is read from
`high_level_instruction` or `language`. Combined strings of the form
`task: <high-level task>, sub_task: <atomic subtask>, embodiment_tag: ...` are
split automatically: Auto mode uses the high-level task for the VLM planning
prompt, while Interactive mode uses the event/subtask instruction directly.

Auto training with semantic forcing still requires both values. The task is
rendered into the VLM planning prompt, while the subtask/event text provides the
teacher semantic target and is not leaked into the Auto prompt.

## Auto VLM token flow

The default Auto path uses Qwen's final hidden layer for perception and appends
the final-layer hidden states of autoregressively generated planning tokens.
Both are in the Qwen token width (`VLM_TOKEN_DIM`) and share one projector into
the WAM condition width (`VLM_CONTEXT_DIM`). QFormer remains optional:

```bash
VLM_INPUT_MODE=per_frame VLM_TOKEN_MODE=qformer FREEZE_QFORMER=false \
./recipes/posttrain/posttrain_agilex_fold_shirt_text.sh
```

In that mode QFormer compresses only the multimodal perception prefill. Planning
tokens remain Qwen autoregressive states, so QFormer output is deliberately kept
at `VLM_TOKEN_DIM` before the shared WAM projector.

## Freeze-policy ownership

WAM training requires `freeze.config.vlm=true` for Qwen and keeps any loaded
LoRA adapter frozen. To fine-tune Qwen, use the [standalone SFT recipe](vlm-finetuning.md#train-on-your-data).
Use `freeze.config` to select which policy modules to train. A QFormer
created with `VLM_TOKEN_MODE=qformer` inherits the parent `vlm: true` rule by
default. Set `FREEZE_QFORMER=false` to add the more-specific trainable override.
In `last` mode QFormer is absent and no QFormer freeze rule is generated.

Each platform posttrain config also owns its evaluation transform metadata.
Successful saves make every `checkpoint-N/` directly evaluable and resumable.
Eval recipes select the highest complete checkpoint by default, while an
explicit task-specific eval model path still takes precedence. No duplicate
`final/` weights are written. Resume uses either fast mode (default, worker
prefetch retained) or exact mode (`RESUME_MODE=exact`, workers forced to zero).
