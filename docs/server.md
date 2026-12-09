# Native websocket policy server

The WorldScape-owned server runs a checkpoint through
`build_wan22_policy_from_checkpoint` and `PolicyRuntime`. It is single-rank:
do not launch it with `torchrun`.

From the repository root, install the transport with `pip install -e ".[server]"`.
For a `joint_window` Auto checkpoint, use `pip install -e ".[server,vlm]"`.
Launch the server with your checkpoint.

```bash
wsp-serve \
  --checkpoint-dir /path/to/checkpoint \
  --visual-input-range zero_one \
  --device cuda \
  --port 8000
```

`wsp-serve` is the only published server command. It accepts native checkpoint
artifacts only and fails closed when required artifacts are missing or invalid.

`--visual-input-range` is required and must be `uint8`, `zero_one`, or
`minus_one_one`. The declaration applies to `images`, `head_view`,
`goal_images`, and `demo_videos`; requests outside that numeric range fail
before inference.

## Protocol

The server first sends a msgpack metadata frame. After that, it accepts either
JSON text frames or msgpack binary frames and responds using the request's
encoding. Msgpack is recommended for ndarray payloads.

Every request is an object with an `operation` field:

```json
{"operation":"reset","mode":"interactive","seed":0}
```

```json
{
  "operation": "predict",
  "observation": {
    "images": "ndarray [B,T,V,C,H,W]",
    "head_view": "ndarray [B,1,C,H,W]",
    "proprioception": "ndarray, batch first",
    "embodiment_id": "int64 ndarray [B]",
    "vlm_window": null,
    "vlm_window_mask": null
  },
  "prompts": {
    "language_instruction": ["instruction for Interactive mode"],
    "vlm_planning_text": null,
    "negative_language_instruction": null,
    "negative_vlm_text": null,
    "goal_images": null,
    "demo_videos": null
  }
}
```

For a `joint_window` Auto checkpoint, reset with `"mode":"auto"` and send
`prompts.vlm_planning_text` with the overall task. On **every** `predict`, send
`observation.vlm_window` as raw uint8 RGB `[B,T,3,H,W]`, regardless of
`--visual-input-range`. Start with the current head-camera frame after reset.
On later calls, send the sampled history oldest first, followed by the current
frame. For padded windows, send a boolean `observation.vlm_window_mask` of
shape `[B,T]` with `true` for valid frames. Omit the mask when all frames are
valid. See the [window sampling guide](vlm-finetuning.md#multi-frame-auto-conditioning).

A successful prediction returns `result.prediction_id`, `result.action`, and
scalar/tensor metrics. Video is omitted unless the server starts with
`--include-video`. The client must resolve each prediction before requesting
another:

```json
{"operation":"commit","prediction_id":"id returned by predict"}
```

Use `commit` only after the action was accepted/executed; this advances policy
memory. If execution was rejected, use `discard`, which leaves committed
memory unchanged:

```json
{"operation":"discard","prediction_id":"id returned by predict"}
```

For real-robot visual conditioning, upload a goal image or demonstration video
on the first `predict` after `reset`. Text-only uses an empty visual prompt.

```json
{"prompts":{"vlm_planning_text":["Fold the shirt."],"goal_images":null,"demo_videos":null}}
```

Goal conditioning uses one head frame (`[B,1,C,H,W]`):

```json
{"prompts":{"vlm_planning_text":["Build the blocks."],"goal_images":"ndarray [1,1,3,H,W]","demo_videos":null}}
```

Demo50 conditioning is exactly 50 uniformly sampled frames and either one head
view or three views in high/left/right order:

```json
{"prompts":{"vlm_planning_text":["Complete the demonstration."],"goal_images":null,"demo_videos":"ndarray [1,50,1|3,3,H,W]"}}
```

Later predictions in the same session must set `goal_images` and `demo_videos`
to null. Reset the session before uploading a replacement prompt to clear
visual, WAM, and event state.

Responses always contain `ok`, `operation`, and a `record` with status and
end-to-end handler latency in milliseconds. Failures additionally contain a
stable `error.type` and `error.message`; protocol errors do not expose a
traceback or terminate the websocket.
