# Adapted from ms-swift examples/models/qwen3_vl (Apache License 2.0).
"""Single-turn Qwen3-VL planning template for ordered head-camera frames."""

import torch
import torch.nn.functional as F
from swift.model import ModelMeta, register_model
from swift.model.models.qwen import Qwen3VLLoader
from swift.template import Template, register_template
from swift.template.templates.qwen import Qwen3VLTemplate, QwenTemplateMeta

from worldscape_policy.data.vlm_window import FRAME_SIZE, resize_head_image

MODEL_TYPE = "wsp_qwen3_vl_head"
PATCH_SIZE = 16
MERGE_SIZE = 2
VISION_GRID = FRAME_SIZE // PATCH_SIZE
FRAME_GRID = VISION_GRID // MERGE_SIZE
HISTORY_GRID = 4


class HeadWindowTemplate(Qwen3VLTemplate):
    model_type = MODEL_TYPE
    frame_size = (FRAME_SIZE, FRAME_SIZE)
    task_prompt = "Based on the robot's progress, give one specific command for the current step."

    def _preprocess_inputs(self, inputs):
        if self.mode not in {"train", "transformers"}:
            raise ValueError("History pooling requires the Transformers backend.")
        if self.model_meta.model_type != self.model_type:
            raise ValueError(f"Use --model_type {self.model_type} with the head-window template.")
        if inputs.videos or inputs.audios or not 1 <= len(inputs.images) <= 21:
            raise ValueError("Supply up to 20 historical images followed by one current image.")
        roles = [m["role"] for m in inputs.messages]
        if roles not in (["user"], ["user", "assistant"]) or inputs.system:
            raise ValueError("Expected one task instruction and an optional subtask answer.")
        instruction = inputs.messages[0]["content"].replace("<image>", "").strip()
        if not instruction:
            raise ValueError("Missing task instruction.")
        history = len(inputs.images) - 1
        earlier = ""
        if history:
            earlier = "Recent views (1 fps, oldest first): " + "<image>" * history + "\n"
        inputs.messages[0]["content"] = (
            f"{earlier}Current view: <image>\nOverall goal: {instruction}\n{self.task_prompt}"
        )
        super()._preprocess_inputs(inputs)

    def replace_tag(self, media_type, index, inputs):
        # Pool only after vision encoding.
        inputs.images[index] = resize_head_image(inputs.images[index], self.frame_size)
        return ["<|vision_start|><|image_pad|><|vision_end|>"]

    def _encode(self, inputs):
        encoded = Template._encode(self, inputs)
        media = self.processor.image_processor(
            images=inputs.images, return_tensors="pt", do_resize=False
        )
        grid = media["image_grid_thw"]
        width, height = self.frame_size
        if not (grid == grid.new_tensor([1, height // PATCH_SIZE, width // PATCH_SIZE])).all():
            raise ValueError(
                f"Expected Qwen3-VL {width}x{height} images with {PATCH_SIZE}px patches."
            )
        grid[:-1, 1:] = HISTORY_GRID * MERGE_SIZE
        ids = encoded["input_ids"]
        slots = [i for i, token in enumerate(ids) if token == self.image_token_id]
        if len(slots) != len(grid):
            raise ValueError("The number of image placeholders must match the number of frames.")
        sizes = (grid.prod(-1) // MERGE_SIZE**2).tolist()
        ids, labels, scale, mask = self._extend_tokens(
            ids,
            encoded["labels"],
            encoded.get("loss_scale"),
            slots,
            lambda i: [self.image_token_id] * sizes[i],
            mm_mask=[False] * len(ids),
        )
        encoded.update(media, input_ids=ids, labels=labels, loss_scale=scale)
        if self.requires_mm_token_type_ids:
            encoded["mm_token_type_ids"] = self.create_mm_token_type_ids(ids, mask)
        return encoded


def pool_frames(features, is_history, frame_grid=(FRAME_GRID, FRAME_GRID)):
    """Pool selected spatial feature maps and retain the original batch/image order."""
    rows, cols = frame_grid
    frames = features.reshape(len(is_history), rows * cols, -1)
    history = frames[is_history].transpose(1, 2).reshape(-1, features.shape[-1], rows, cols)
    pooled = F.adaptive_avg_pool2d(history.float(), HISTORY_GRID).to(features.dtype)
    pooled_frames = iter(pooled.flatten(2).transpose(1, 2).unbind())
    return torch.cat(
        [next(pooled_frames) if hist else frame for hist, frame in zip(is_history.tolist(), frames)]
    )


def install_history_pooling(model, frame_size=(FRAME_SIZE, FRAME_SIZE)):
    width, height = frame_size
    vision_grid = (height // PATCH_SIZE, width // PATCH_SIZE)
    frame_grid = tuple(n // MERGE_SIZE for n in vision_grid)
    visual = model.model.visual
    original_forward = visual.forward

    def forward(hidden_states, grid_thw, **kwargs):
        # The language grid encodes each frame's role even after collating multiple episodes.
        is_history = (
            grid_thw
            == grid_thw.new_tensor([1, HISTORY_GRID * MERGE_SIZE, HISTORY_GRID * MERGE_SIZE])
        ).all(-1)
        if not is_history.any():
            return original_forward(hidden_states, grid_thw=grid_thw, **kwargs)
        full_grid = grid_thw.clone()
        full_grid[is_history, 1:] = grid_thw.new_tensor(vision_grid)
        result = original_forward(hidden_states, grid_thw=full_grid, **kwargs)
        if hasattr(result, "pooler_output"):
            result.pooler_output = pool_frames(result.pooler_output, is_history, frame_grid)
            if getattr(result, "deepstack_features", None) is not None:
                result.deepstack_features = [
                    pool_frames(features, is_history, frame_grid)
                    for features in result.deepstack_features
                ]
            return result
        features, deepstack = result
        return pool_frames(features, is_history, frame_grid), [
            pool_frames(layer, is_history, frame_grid) for layer in deepstack
        ]

    visual.forward = forward
    original_expand = model._expand_inputs_for_generation

    def expand(expand_size=1, is_encoder_decoder=False, input_ids=None, **kwargs):
        # HF normally splits pixel rows by the language grid. Use the full visual grid for pixel rows.
        pixels = kwargs.get("pixel_values")
        if expand_size > 1 and pixels is not None:
            counts, _ = model._get_image_nums_and_video_nums(
                input_ids, inputs_embeds=kwargs.get("inputs_embeds")
            )
            chunks = kwargs.pop("pixel_values").split(
                (counts * vision_grid[0] * vision_grid[1]).tolist()
            )
            input_ids, kwargs = original_expand(
                expand_size, is_encoder_decoder, input_ids, **kwargs
            )
            kwargs["pixel_values"] = torch.cat([chunk.repeat(expand_size, 1) for chunk in chunks])
            return input_ids, kwargs
        return original_expand(expand_size, is_encoder_decoder, input_ids, **kwargs)

    model._expand_inputs_for_generation = expand


class HeadWindowLoader(Qwen3VLLoader):
    frame_size = (FRAME_SIZE, FRAME_SIZE)

    def get_model(self, model_dir, config, processor, model_kwargs):
        model = super().get_model(model_dir, config, processor, model_kwargs)
        install_history_pooling(model, self.frame_size)
        return model


def register_planner(template_cls, loader):
    name = template_cls.model_type
    register_template(
        QwenTemplateMeta(
            name, template_cls=template_cls, default_system=None, suffix=["<|im_end|>"]
        )
    )
    register_model(
        ModelMeta(
            name,
            [],
            loader,
            template=name,
            is_multimodal=True,
            model_arch="qwen3_vl",
            requires=["transformers>=4.57", "qwen_vl_utils>=0.0.14"],
        )
    )


register_planner(HeadWindowTemplate, HeadWindowLoader)
