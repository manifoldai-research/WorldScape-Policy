from types import SimpleNamespace

import pytest
import torch

from worldscape_policy.conditioning.prompt_format import render_instruction_template
from worldscape_policy.conditioning.vlm.qwen3vl import (
    QwenPlanningEncoder,
)


def test_cot_prompt_does_not_duplicate_terminal_punctuation():
    template = "Instructions: {task}. Predict the next subtask."

    assert render_instruction_template(template, "Fold the shirt.") == (
        "Instructions: Fold the shirt. Predict the next subtask."
    )
    assert render_instruction_template(template, "Fold the shirt") == (
        "Instructions: Fold the shirt. Predict the next subtask."
    )


def test_joint_window_cfg_encodes_only_explicit_negative_prompts(monkeypatch):
    from worldscape_policy.conditioning.auto_conditioner import AutoConditioner
    from worldscape_policy.conditioning.vlm import joint_window
    from worldscape_policy.memory.event.memory import EventMemoryFusion
    from worldscape_policy.types import ObservationBatch, PromptBatch

    calls = []

    def encode(template, model, images, text):
        calls.append((text, [im.getpixel((0, 0))[0] for im in images]))
        return torch.full((201 + 16 * (len(images) - 1), 4), float(len(text))), None

    monkeypatch.setattr(joint_window, "encode_window", encode)
    encoder = object.__new__(QwenPlanningEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.vlm_input_mode = "joint_window"
    encoder.vlm_max_history_frames = 8
    encoder.window_template = object()
    encoder.vlm = SimpleNamespace(model=None)
    conditioner = AutoConditioner(
        vlm=encoder, token_pooler=torch.nn.Identity(), projector=torch.nn.Identity(),
        event_memory=EventMemoryFusion(4),
    )
    frames = torch.arange(4, dtype=torch.uint8).view(2, 2, 1, 1, 1).expand(-1, -1, 3, 2, 2)
    mask = torch.tensor([[False, True], [True, True]])
    obs = ObservationBatch(
        images=frames[:, :, None], head_view=frames,
        proprioception=torch.zeros(2, 1, 2), embodiment_id=torch.zeros(2, dtype=torch.long),
        vlm_window=frames, vlm_window_mask=mask,
    )

    def condition(negatives):
        return conditioner(
            observation=obs, event_memory=None, training=False,
            prompts=PromptBatch(vlm_planning_text=["pick", "place"], negative_vlm_text=negatives),
        )

    default = condition(None)
    blank = condition(["", " "])
    assert calls == [("pick", [1]), ("place", [2, 3])] * 2
    assert torch.equal(default.negative_cross_attention_tokens, blank.negative_cross_attention_tokens)
    explicit = condition(["", "avoid the cup"])
    assert calls[4:] == [("pick", [1]), ("place", [2, 3]), ("avoid the cup", [2, 3])]
    assert torch.equal(explicit.cross_attention_tokens, default.cross_attention_tokens)
    assert torch.equal(explicit.negative_cross_attention_tokens[0], default.negative_cross_attention_tokens[0])
    assert torch.all(explicit.negative_cross_attention_tokens[1, :200] == len("avoid the cup"))


class _FakeTokenizer:
    def __init__(self):
        self.encoded = []
        self.pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        self.encoded.append(text)
        return [7, 8]


class _FakeVLM(torch.nn.Module):
    def __init__(self, hidden_states, scores):
        super().__init__()
        self.hidden_states = hidden_states
        self.scores = scores
        self.processor = SimpleNamespace(tokenizer=_FakeTokenizer())
        self.generate_kwargs = None

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return SimpleNamespace(
            sequences=torch.tensor([[10, 11, 12, 13]]),
            hidden_states=self.hidden_states,
            scores=self.scores if kwargs["output_scores"] else None,
        )


def test_shared_prefill_collects_exact_generated_token_states_without_replay():
    batch_size = 1
    hidden_dim = 3
    num_planning_tokens = 2

    prefill_last = torch.full((batch_size, 4, hidden_dim), 10.0)
    y1_hidden = torch.full((batch_size, 1, hidden_dim), 21.0)
    y2_hidden = torch.full((batch_size, 1, hidden_dim), 22.0)
    hidden_states = (
        (torch.zeros_like(prefill_last), prefill_last),
        (torch.zeros_like(y1_hidden), y1_hidden),
        (torch.zeros_like(y2_hidden), y2_hidden),
    )
    backbone = object.__new__(QwenPlanningEncoder)
    torch.nn.Module.__init__(backbone)
    backbone.planning_num_tokens = num_planning_tokens
    backbone.vlm_token_mode = "last"
    backbone.vlm = _FakeVLM(hidden_states=hidden_states, scores=None)

    perception, planning, scores = backbone._generate_planning_features(
        vlm_inputs={"input_ids": torch.tensor([[1, 2]])},
        device=torch.device("cpu"),
    )

    torch.testing.assert_close(perception, prefill_last)
    torch.testing.assert_close(planning, torch.cat((y1_hidden, y2_hidden), dim=1))
    assert scores is None
    assert backbone.vlm.generate_kwargs["output_scores"] is False

    assert backbone.vlm.generate_kwargs["max_new_tokens"] == num_planning_tokens + 1
    assert backbone.vlm.generate_kwargs["min_new_tokens"] == num_planning_tokens + 1
    assert backbone.vlm.generate_kwargs["use_cache"] is True
    assert backbone.vlm.generate_kwargs["output_hidden_states"] is True


def test_backbone_forward_preserves_optional_scores_and_labels(monkeypatch):
    batch_size = 2
    hidden_dim = 3
    hidden_states = (
        (torch.zeros(batch_size, 2, hidden_dim),),
        (torch.zeros(batch_size, 1, hidden_dim),),
        (torch.zeros(batch_size, 1, hidden_dim),),
    )
    scores = tuple(torch.full((batch_size, 5), i) for i in range(3))
    vlm = _FakeVLM(hidden_states=hidden_states, scores=scores)
    monkeypatch.setattr(
        "worldscape_policy.conditioning.vlm.qwen3vl.Qwen3VLInterface",
        lambda **kwargs: vlm,
    )
    backbone = QwenPlanningEncoder(planning_num_tokens=2)
    monkeypatch.setattr(backbone, "_extract_text_embedding", lambda *args, **kwargs: None)
    inputs = torch.tensor([[1, 2], [3, 4]])
    output = backbone({
        "state": inputs,
        "vlm_inputs": {"input_ids": inputs},
        "vlm_planning_label_text": [None, "plan"],
    })

    assert output["planning_labels"].tolist() == [[-100, -100], [7, 8]]
    torch.testing.assert_close(output["vlm_planning_logits"], torch.stack(scores[:2], dim=1).float())
    assert backbone.vlm.processor.tokenizer.encoded == ["plan"]


def test_explicit_image_ranges_convert_to_expected_uint8_values():
    backbone = object.__new__(QwenPlanningEncoder)
    torch.nn.Module.__init__(backbone)

    zero_one = torch.tensor(
        [[[[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]]]]]
    )
    minus_one_one = torch.tensor(
        [[[[[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]]]]
    )

    zero_one_image = backbone._to_pil_images(
        zero_one, input_range="zero_one"
    )[0][0]
    minus_one_one_image = backbone._to_pil_images(
        minus_one_one, input_range="minus_one_one"
    )[0][0]
    assert zero_one_image.size == (224, 224)
    assert minus_one_one_image.size == (224, 224)
    assert zero_one_image.tobytes() == minus_one_one_image.tobytes()
    # The 1x3 source is aspect-preserving letterboxed to 75x224.
    assert zero_one_image.getpixel((112, 0)) == (0, 0, 0)
    center = zero_one_image.getpixel((112, 111))
    assert all(abs(channel - 128) <= 1 for channel in center)

    with pytest.raises(ValueError, match=r"Images must be in \[0.0, 1\]"):
        backbone._to_pil_images(minus_one_one, input_range="zero_one")
    with pytest.raises(TypeError, match="requires torch.uint8"):
        backbone._to_pil_images(zero_one, input_range="uint8")


def test_task_embedding_uses_raw_high_level_without_cot_prompt(monkeypatch):
    calls: list[tuple[list[str], bool]] = []

    class _PromptTrackingVLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                CoT_prompt="PLAN:{task}",
            )
            self.processor = SimpleNamespace(tokenizer=_FakeTokenizer())
            self.model = SimpleNamespace(
                device=torch.device("cpu"),
                get_input_embeddings=lambda: torch.nn.Embedding(16, 4),
            )

        def build_qwenvl_inputs(self, images, instructions, apply_cot_prompt=True, **kwargs):
            del images, kwargs
            calls.append((list(instructions), apply_cot_prompt))
            return {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.ones(1, 3, dtype=torch.long),
            }

        def generate(self, **kwargs):
            del kwargs
            hidden = torch.zeros(1, 4, 3)
            return SimpleNamespace(
                hidden_states=(
                    (hidden,),
                    (torch.ones(1, 1, 3),),
                ),
                scores=(torch.zeros(1, 5),),
            )

        def forward(self, **kwargs):
            del kwargs
            hidden = torch.zeros(1, 4, 3)
            return SimpleNamespace(hidden_states=(hidden,))

    backbone = object.__new__(QwenPlanningEncoder)
    torch.nn.Module.__init__(backbone)
    backbone.planning_num_tokens = 1
    backbone.vlm_token_mode = "last"
    backbone.enable_planning_branch = True
    backbone.vlm = _PromptTrackingVLM()
    backbone._encode_vlm_last = lambda inputs: torch.zeros(1, 4, 3)
    backbone._pool_vlm_hidden_states = lambda hidden_states: hidden_states[-1]

    images = torch.zeros(1, 1, 3, 224, 224)
    backbone.encode_planning(
        images=images,
        planning_text=["fold shirt"],
        negative_text=None,
        training=False,
    )

    assert (["fold shirt"], True) in calls
    assert (["fold shirt"], False) in calls
