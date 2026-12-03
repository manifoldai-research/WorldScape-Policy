"""Frozen Qwen3-VL features for synchronized three-camera observations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from torch import nn

import inspect
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from .protocol import AutoPlanningFeatures

TARGET = 'worldscape_policy.conditioning.vlm.qwen_tshape.TShapeVLMFeatureEncoder'
IMAGE_SIZE = (448, 512)
QUESTION = "Based on the robot's progress, give one specific command for the current step."
CONTRACT = dict(format='wsp-qwen3-tshape-v1', width=7680, layout='three_view_rgb',
    image_size=list(IMAGE_SIZE), history_offsets=list(range(500, 0, -25)),
    history_pool=[4, 4], qwen_layers=[9, 18, 27], summary_layers=[18, 27, 36],
    prompt='Recent views (1 fps, oldest first): {history}\nCurrent view: {current}\nOverall goal: {instruction}\n'+QUESTION,
    source_color='rgb', teacher_color='rgb', storage='float32')


def history_ids(anchor):
    if not isinstance(anchor, (int, np.integer)) or anchor < 0:
        raise ValueError('VLM anchor must be a nonnegative original frame index')
    return [int(anchor)-offset for offset in CONTRACT['history_offsets'] if anchor >= offset]


def compose_tshape(head, left_wrist, right_wrist):
    """PIL bilinear RGB mosaic; native camera order is head, left, right."""
    canvas = Image.new('RGB', IMAGE_SIZE)
    for view, size, xy in ((head, (448, 336), (0, 4)),
                           (left_wrist, (224, 168), (0, 340)),
                           (right_wrist, (224, 168), (224, 340))):
        if not isinstance(view, Image.Image):
            view = np.asarray(view)
            if view.dtype != np.uint8 or view.ndim != 3 or view.shape[-1] != 3:
                raise ValueError('Three-camera VLM requires native uint8 RGB images')
            view = Image.fromarray(view)
        canvas.paste(view.convert('RGB').resize(size, Image.Resampling.BILINEAR), xy)
    return canvas


class TShapePromptCodec:
    """Exact single-turn training prompt, with distinct vision/language grids."""
    def __init__(self, processor):
        self.proc, self.tok = processor, processor.tokenizer
        self.image_size = self.history_image_size = IMAGE_SIZE
        self.history_pool, self.max_history = (4, 4), 20
        self.merge_size, self.patch_size = 2, 16
        self.pad_id = self.tok.pad_token_id
        self.eos_id = self.tok.eos_token_id
        self.image_token_id = self.tok.convert_tokens_to_ids('<|image_pad|>')
        self.history_llm_grid = torch.tensor([[1, 8, 8]])
        self.history_vit_grid = [1, 32, 28]
        self.history_images_kwargs = {'do_resize': False}
        self.tokens_per_image, self.tokens_per_history_frame = 224, 16
        self.vit_tokens_per_history_frame = 224
        self.merge, self.image_id = self.merge_size, self.image_token_id
        ip = processor.image_processor
        if (int(ip.patch_size), int(ip.merge_size)) != (16, 2):
            raise ValueError('T-shape requires Qwen3-VL patch16/merge2')

    @lru_cache(maxsize=256)
    def prompt(self, instruction, n_hist=0):
        instruction = instruction.strip()
        if not instruction or not 0 <= n_hist <= self.max_history:
            raise ValueError('Expected nonempty instruction and 0–20 history frames')
        image = '<|vision_start|><|image_pad|><|vision_end|>'
        earlier = ('Recent views (1 fps, oldest first): '+image*n_hist+'\n') if n_hist else ''
        content = f'{earlier}Current view: {image}\nOverall goal: {instruction}\n{QUESTION}'
        text = self.proc.apply_chat_template([{'role': 'user', 'content': content}],
            tokenize=False, add_generation_prompt=True)
        # Qwen's vision placeholders are expanded only after tokenization.
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        lo = text.index('Overall goal: ') + len('Overall goal: ')
        hi = lo + len(instruction)
        ids, positions, image_index = [], [], 0
        for token, (start, end) in zip(enc['input_ids'], enc['offset_mapping'], strict=True):
            if token == self.image_token_id:
                count = 16 if image_index < n_hist else 224
                ids.extend([token]*count)
                image_index += 1
            else:
                if start < hi and end > lo:
                    positions.append(len(ids))
                ids.append(token)
        if image_index != n_hist+1 or not positions:
            raise ValueError('Instruction contains reserved image tokens or prompt span is invalid')
        if len(ids) > 1024:
            raise ValueError('Three-view VLM prompt exceeds training max_length=1024; refusing truncation')
        return torch.tensor(ids), torch.tensor(positions)

    def images(self, pil_image, history=()):
        frames = list(history)+[pil_image]
        if any(im.size != IMAGE_SIZE or im.mode != 'RGB' for im in frames):
            raise ValueError('VLM frames must be precomposed 448x512 RGB mosaics')
        media = self.proc.image_processor(images=frames, return_tensors='pt', do_resize=False)
        grid = media['image_grid_thw']
        if grid.tolist() != [self.history_vit_grid]*len(frames):
            raise ValueError('Unexpected T-shape vision grid')
        language_grid = grid.clone()
        language_grid[:-1] = self.history_llm_grid
        return dict(pixel_values=media['pixel_values'], vision_grid=grid, language_grid=language_grid,
                    history_mask=torch.tensor([True]*len(history)+[False]))


    def batch(self, instructions, currents, histories):
        if not instructions or not (len(instructions) == len(currents) == len(histories)):
            raise ValueError('Qwen requires matching nonempty instruction/image/history batches')
        prompts, spans, image_rows = [], [], []
        for instruction, current, history in zip(instructions, currents, histories, strict=True):
            ids, span = self.prompt(instruction.strip(), len(history))
            images = self.images(current, history)
            image_tokens = int(images['language_grid'].prod(-1).sum()) // self.merge**2
            if int((ids == self.image_id).sum()) != image_tokens:
                raise ValueError('Qwen image placeholders and visual tokens disagree')
            prompts.append(ids); spans.append(span); image_rows.append(images)
        ids = pad_sequence(prompts, batch_first=True, padding_value=self.pad_id)
        lengths = torch.tensor([len(row) for row in prompts])
        return {
            'input_ids': ids,
            'attention_mask': (torch.arange(ids.shape[1])[None] < lengths[:, None]).long(),
            'instruction_positions': pad_sequence(spans, batch_first=True, padding_value=-1),
            'summary_positions': lengths - 1,
            'modality_ids': (ids == self.image_id).long(),
            **{key: torch.cat([row[key] for row in image_rows]) for key in image_rows[0]},
        }


def model_identity(base_model_dir, adapter_dir):
    """Bind caches to adapter bytes, base artifacts and the input contract."""
    digest = hashlib.sha256(json.dumps(CONTRACT, sort_keys=True).encode())
    base, adapter = Path(base_model_dir), Path(adapter_dir)
    for name in ('config.json', 'tokenizer.json', 'preprocessor_config.json'):
        digest.update((base/name).read_bytes())
    for name in ('tokenizer_config.json', 'chat_template.json', 'chat_template.jinja', 'merges.txt', 'vocab.json'):
        if (base/name).is_file():
            digest.update(name.encode())
            digest.update((base/name).read_bytes())
    # Base shard metadata catches replacement without hashing 8 GB on every rank.
    for path in sorted(base.glob('*.safetensors')):
        stat = path.stat()
        digest.update(f'{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        with (adapter/name).open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b''):
                digest.update(block)
    return digest.hexdigest()


def prepare_images(images, input_range, color_order):
    if images.ndim != 5 or images.shape[2] != 3:
        raise ValueError('Expected images with shape [B,T,3,H,W]')
    if images.shape[-2:] != (512, 448):
        raise ValueError('Expected 448x512 precomposed RGB mosaics')
    pixels = images.detach().cpu()
    if input_range == 'uint8':
        if pixels.dtype != torch.uint8:
            raise TypeError('uint8 image inputs require uint8 tensors')
    else:
        minimum = {'zero_one': 0, 'minus_one_one': -1}.get(input_range)
        if (minimum is None or not pixels.is_floating_point() or not torch.isfinite(pixels).all()
                or (pixels < minimum).any() or (pixels > 1).any()):
            raise ValueError('Invalid normalized image input')
        pixels = pixels.float()
        if minimum == -1:
            pixels = (pixels + 1) / 2
        pixels = (pixels * 255).round().to(torch.uint8)
    if color_order != 'rgb':
        raise ValueError('input_color_order must be rgb or bgr')
    pixels = pixels.permute(0, 1, 3, 4, 2).numpy()
    return [[Image.fromarray(np.ascontiguousarray(frame))
             for frame in row] for row in pixels]


class QwenBackbone(nn.Module):
    """Standard Qwen parameters restored from the unified policy shards."""
    def __init__(self, config_dir):
        super().__init__()
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
        from transformers.modeling_utils import no_init_weights
        config = Qwen3VLConfig.from_pretrained(config_dir, local_files_only=True)
        if (config.text_config.hidden_size, config.text_config.num_hidden_layers) != (2560, 36):
            raise ValueError('This policy requires the Qwen3-VL-4B architecture')
        with no_init_weights():
            self.vl_model = Qwen3VLForConditionalGeneration._from_config(
                config, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
        self.vl_model.config.use_cache = False


class TShapeVLMFeatureEncoder(nn.Module):
    output_dim = 7680

    def __init__(self, *, checkpoint_dir, cache_only=False, input_color_order="rgb", feature_identity=None):
        super().__init__()
        if input_color_order != "rgb":
            raise ValueError("Three-view Qwen requires RGB")
        self.input_color_order = input_color_order
        self.instruction_layers = CONTRACT["qwen_layers"]
        self.summary_layers = CONTRACT["summary_layers"]
        if not cache_only:
            from transformers import AutoProcessor
            directory = Path(checkpoint_dir) / "qwen_processor"
            self.inputs = TShapePromptCodec(AutoProcessor.from_pretrained(directory, local_files_only=True))
            self.encoder = QwenBackbone(directory)
            self.requires_grad_(False)
        self.eval()

    def encode_cached(self, features, mask):
        if (features.ndim != 3 or features.shape[-1] != 7680 or mask is None
                or mask.dtype != torch.bool or mask.shape != features.shape[:2]
                or not torch.isfinite(features).all()):
            raise ValueError('Expected finite [B,L,7680] cached features and bool mask')
        return AutoPlanningFeatures(features.detach(), direct_condition_mask=mask, semantic_supervision=False)

    def train(self, mode=True):
        return super().train(False)

    def _compress_history(self, tokens, batch):
        merge = self.inputs.merge
        sizes = (batch['vision_grid'].prod(-1) // merge**2).tolist()
        images = list(tokens.split(sizes))
        indices = batch['history_mask'].nonzero(as_tuple=True)[0].tolist()
        if not indices:
            return tokens
        grids = batch['vision_grid'][indices]
        if not torch.equal(grids, grids[:1].expand_as(grids)):
            raise ValueError('History image grids must have equal resolution')
        time, height, width = grids[0].tolist()
        _, target_h, target_w = batch['language_grid'][indices[0]].tolist()
        history = torch.stack([images[i] for i in indices])
        channels = history.shape[-1]
        history = history.reshape(-1, height // merge, width // merge, channels).permute(0, 3, 1, 2)
        history = F.adaptive_avg_pool2d(history.float(), (target_h // merge, target_w // merge)).to(tokens.dtype)
        history = history.permute(0, 2, 3, 1).reshape(len(indices), time * target_h * target_w // merge**2, channels)
        for row, index in enumerate(indices):
            images[index] = history[row]
        return torch.cat(images)

    def _hidden_states(self, batch):
        qwen = self.encoder.vl_model.model
        ids = batch['input_ids']
        embeddings = qwen.get_input_embeddings()(ids)
        vision = qwen.get_image_features(batch['pixel_values'].to(qwen.dtype), batch['vision_grid'])
        if hasattr(vision, 'pooler_output'):
            image_tokens, deepstack = vision.pooler_output, vision.deepstack_features
        else:
            image_tokens, deepstack = vision
        def pooled(value):
            return self._compress_history(torch.cat(list(value)) if isinstance(value, (list, tuple)) else value, batch)
        image_tokens = pooled(image_tokens).to(embeddings)
        if deepstack is not None:
            deepstack = [pooled(value) for value in deepstack]
        mask, _ = qwen.get_placeholder_mask(ids, inputs_embeds=embeddings, image_features=image_tokens)
        embeddings = embeddings.masked_scatter(mask, image_tokens)
        rope = {'image_grid_thw': batch['language_grid'], 'video_grid_thw': None,
                'attention_mask': batch['attention_mask']}
        if 'mm_token_type_ids' in inspect.signature(qwen.get_rope_index).parameters:
            rope['mm_token_type_ids'] = batch['modality_ids']
        positions, _ = qwen.get_rope_index(ids, **rope)
        return qwen.language_model(
            input_ids=None, inputs_embeds=embeddings, attention_mask=batch['attention_mask'],
            position_ids=positions, use_cache=False, past_key_values=None,
            cache_position=torch.arange(ids.shape[1], device=ids.device),
            visual_pos_masks=mask[..., 0], deepstack_visual_embeds=deepstack,
            output_hidden_states=True).hidden_states

    def _features(self, batch):
        hidden = self._hidden_states(batch)
        positions = batch['instruction_positions']
        valid = positions >= 0
        layers = torch.cat([hidden[i] for i in self.instruction_layers], dim=-1)
        instruction = layers.gather(1, positions.clamp_min(0)[..., None].expand(-1, -1, self.output_dim))
        rows = torch.arange(len(positions), device=positions.device)
        summary = torch.cat([hidden[i][rows, batch['summary_positions']] for i in self.summary_layers], dim=-1)
        compact = [torch.cat((text[keep], gist[None])) for text, keep, gist in zip(instruction, valid, summary, strict=True)]
        tokens = nn.utils.rnn.pad_sequence(compact, batch_first=True)
        lengths = torch.tensor([len(row) for row in compact], device=tokens.device)
        mask = torch.arange(tokens.shape[1], device=tokens.device)[None] < lengths[:, None]
        return AutoPlanningFeatures(perception_features=tokens, direct_condition_mask=mask, semantic_supervision=False)

    @torch.no_grad()
    def encode_planning(self, *, images, planning_text, negative_text=None, training=False,
                        visual_input_range='zero_one', history_images=None, history_mask=None,
                        planning_supervision=False, planning_labels_text=None):
        if training or planning_supervision:
            raise ValueError('The Preview Qwen feature encoder supports inference only')
        if images.ndim != 5 or images.shape[1] != 1 or len(planning_text) != images.shape[0]:
            raise ValueError('Expected one current image and instruction per environment')
        if not all(isinstance(text, str) and text.strip() for text in planning_text):
            raise ValueError('Instructions must be nonempty strings')
        current = prepare_images(images, visual_input_range, self.input_color_order)
        if history_images is None:
            if history_mask is not None:
                raise ValueError('History mask requires history images')
            histories = [[] for _ in current]
        else:
            if (history_images.ndim != 5 or len(history_images) != len(current) or history_mask is None
                    or history_mask.dtype != torch.bool or history_mask.shape != history_images.shape[:2]
                    or (history_mask.sum(-1) > 20).any()):
                raise ValueError('Expected a boolean history mask and at most 20 past images')
            histories = [prepare_images(row[keep.to(row.device)][None], visual_input_range, self.input_color_order)[0]
                         for row, keep in zip(history_images, history_mask, strict=True)]
        batch = self.inputs.batch(planning_text, [row[0] for row in current], histories)
        device = next(self.parameters()).device
        batch = {key: value.to(device) for key, value in batch.items()}
        return self._features(batch)

def load_teacher(base, adapter):
    """Load the frozen teacher, checking every adapter tensor before use."""
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import Qwen3VLForConditionalGeneration

    cfg = json.loads((Path(adapter) / "adapter_config.json").read_text())
    if (cfg["peft_type"] != "LORA" or cfg["bias"] != "none" or cfg.get("modules_to_save")
            or any(cfg.get(key) for key in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern"))):
        raise ValueError("Expected a standard language LoRA adapter")
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(
        base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    if (qwen.config.text_config.hidden_size, qwen.config.text_config.num_hidden_layers) != (2560, 36):
        raise ValueError("Expected Qwen3-VL-4B")
    model = get_peft_model(qwen, LoraConfig(r=cfg["r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=cfg["target_modules"], bias="none"))
    weights = load_file(str(Path(adapter) / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, weights)
    missing = [key for key in result.missing_keys if "lora_" in key]
    if missing or result.unexpected_keys:
        raise ValueError(f"Incompatible Qwen adapter tensors: {missing}, {result.unexpected_keys}")
    return model.eval().requires_grad_(False)
