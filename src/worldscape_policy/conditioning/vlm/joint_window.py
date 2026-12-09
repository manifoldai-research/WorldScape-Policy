"""Head-camera joint-window conditioning using the standalone Swift template."""

import torch
from PIL import Image

from worldscape_policy.conditioning.vlm.protocol import AutoPlanningFeatures


def make_window_template(model_id, model):
    from swift.model import get_processor
    from swift.template import get_template
    from swift.utils import disable_safe_ddp_context_use_barrier

    from worldscape_policy.vlm_sft.head_window import MODEL_TYPE, install_history_pooling

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if not getattr(base, "_wsp_window_pooling", False):
        install_history_pooling(base)
        base._wsp_window_pooling = True
    with disable_safe_ddp_context_use_barrier():
        processor = get_processor(model_id, model_type=MODEL_TYPE, use_hf=True)
        template = get_template(processor, max_length=1024)
    template.set_mode("transformers")
    template.model = model
    return template


def instruction_positions(tokenizer, ids, instruction):
    # Include BPE pieces that straddle the instruction/newline boundary.
    vision_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    start = len(ids) - ids[::-1].index(vision_end)
    suffix = ids[start:]
    text = tokenizer.decode(suffix, clean_up_tokenization_spaces=False)
    tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if tokens["input_ids"] != suffix:
        raise ValueError("Cannot align the encoded head-camera prompt to its task instruction")
    instruction = instruction.replace("<image>", "").strip()
    normalizer = tokenizer.backend_tokenizer.normalizer
    if normalizer is not None:
        instruction = normalizer.normalize_str(instruction)
    marker = "Overall goal: "
    left = text.index(marker + instruction + "\n") + len(marker)
    right = left + len(instruction)
    return [
        index
        for index, (begin, end) in enumerate(tokens["offset_mapping"], start)
        if begin < right and end > left
    ]


@torch.no_grad()
def encode_window(template, model, images, instruction):
    row = template.encode(
        {"messages": [{"role": "user", "content": instruction}], "images": images}
    )
    ids = torch.tensor(row["input_ids"], device=model.device).unsqueeze(0)
    visual = ids == template.image_token_id
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    # Read the post-normalization states, including on Transformers versions
    # whose generate(output_hidden_states=True) records the last decoder block.
    out = base.model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        image_grid_thw=row["image_grid_thw"].to(model.device),
        pixel_values=row["pixel_values"].to(device=model.device, dtype=model.dtype),
        **({"mm_token_type_ids": visual.long()} if "mm_token_type_ids" in row else {}),
        use_cache=True,
    )
    states = out.last_hidden_state[visual]
    delta = out.rope_deltas
    state = out.last_hidden_state[:, -1:]
    eos = base.generation_config.eos_token_id
    generated, plan = [], []
    for step in range(4):
        logits = base.get_output_embeddings()(state[:, -1])
        logits[:, eos] = -torch.inf
        token = logits.argmax(-1, keepdim=True)
        pos = (ids.size(1) + step + delta).reshape(1, 1, 1).expand(3, 1, 1)
        out = base.model.language_model(
            input_ids=token,
            position_ids=pos,
            past_key_values=out.past_key_values,
            use_cache=True,
        )
        state = out.last_hidden_state
        generated.append(token[0])
        plan.append(state[0])
    planning = torch.cat(plan)
    positions = instruction_positions(template.tokenizer, row["input_ids"], instruction)
    task = model.get_input_embeddings()(ids[0, positions]).float().mean(0).to(states.dtype)
    packed = torch.cat([states[-196:], planning, task[None], states[:-196]])
    if len(packed) != 201 + 16 * (len(images) - 1):
        raise ValueError("Unexpected head-camera joint-window token layout")
    return packed, torch.cat(generated)


def unpack_features(packed, mask):
    batch, length, width = packed.shape
    if length < 201 or (length - 201) % 16 or not mask[:, :201].all():
        raise ValueError("Incomplete joint-window features")
    history = packed[:, 201:].reshape(batch, -1, 16, width)
    valid = mask[:, 201:].reshape(batch, -1, 16)
    if (valid != valid[:, :, :1]).any() or (valid[:, 1:, 0] & ~valid[:, :-1, 0]).any():
        raise ValueError("Incomplete historical image in joint-window features")
    if history.size(1) == 0:
        history = packed.new_zeros(batch, 1, 16, width)
        valid = mask.new_zeros(batch, 1, 16)
    return AutoPlanningFeatures(
        perception_features=packed[:, :196],
        planning_features=packed[:, 196:200],
        task_embedding=packed[:, 200],
        history_perception_features=history,
        history_mask=valid[:, :, 0],
    )


def image_windows(frames, mask, history):
    """Decode valid frames within the configured horizon, excluding batch padding."""
    if frames is None or mask is None:
        raise ValueError("joint_window requires raw vlm_window frames and their validity mask")
    if frames.dtype != torch.uint8 or frames.ndim != 5 or frames.size(2) != 3:
        raise ValueError("vlm_window must contain uint8 RGB images [B,T,3,H,W]")
    if mask.shape != frames.shape[:2] or mask.dtype != torch.bool or not mask.any(1).all():
        raise ValueError("Every joint window must include a current frame")
    for sample, valid in zip(frames, mask, strict=True):
        positions = valid.nonzero(as_tuple=True)[0]
        positions = positions[positions >= positions[-1] - history]
        pixels = sample[positions].permute(0, 2, 3, 1).cpu().numpy()
        yield [Image.fromarray(frame) for frame in pixels]


def encode_batch(encoder, frames, mask, instructions, *, negative_text=None):
    negatives = negative_text if negative_text is not None else [""] * len(instructions)
    model = encoder.vlm.model
    if encoder.window_template is None:
        encoder.window_template = make_window_template(encoder.vlm.model_id, model)
    template = encoder.window_template
    rows, negative_rows = [], []
    encode_negatives = any(text.strip() for text in negatives)
    windows = image_windows(frames, mask, encoder.vlm_max_history_frames)
    for window, instruction, prompt in zip(windows, instructions, negatives, strict=True):
        packed, _ = encode_window(template, model, window, instruction)
        rows.append(packed)
        if encode_negatives:
            # CFG consumes only the current image and planning states. Empty
            # prompts in a mixed batch retain the original current condition.
            negative = packed
            if prompt.strip():
                negative, _ = encode_window(template, model, window, prompt)
            negative_rows.append(negative[:200])
    packed = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    lengths = torch.tensor([len(row) for row in rows], device=packed.device)
    result = unpack_features(
        packed, torch.arange(packed.size(1), device=packed.device) < lengths[:, None]
    )
    if negative_rows:
        negative = torch.stack(negative_rows)
        result.negative_perception_features = negative[:, :196]
        result.negative_planning_features = negative[:, 196:]
    return result
