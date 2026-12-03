"""Single-chunk history training agrees with the full teacher-forcing graph."""


import pytest


import torch


from torch.nn import functional as F


from worldscape_policy.wam.wan22.model import CausalWanModel


@pytest.fixture(autouse=True)
def cpu_attention(monkeypatch):
    monkeypatch.setenv("ATTENTION_BACKEND", "torch")
    monkeypatch.delenv("ENABLE_TENSORRT", raising=False)
    import worldscape_policy.wam.wan22.blocks as blocks

    def attention(q, k, v, **kwargs):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        ).transpose(1, 2)

    monkeypatch.setattr(blocks, "flash_attention", attention)


def core(**overrides):
    options = dict(
        model_type="ti2v", patch_size=(1, 2, 2), frame_seqlen=4,
        in_dim=48, out_dim=48, dim=24, ffn_dim=48, freq_dim=16, text_dim=8,
        num_heads=2, num_layers=2, max_chunk_size=1, num_frame_per_block=2,
        action_dim=3, max_state_dim=4, max_num_embodiments=1, hidden_size=8,
        num_action_per_block=24, num_state_per_block=1,
        concat_first_frame_latent=False, gradient_checkpointing=False,
        visual_memory=True,
    )
    options.update(overrides)
    model = CausalWanModel(**options).double()
    # The pretrained model's output head is nonzero. Avoid a vacuous equality
    # caused by the zero-initialized head of a fresh tiny model.
    torch.nn.init.normal_(model.head.head.weight, std=.02)
    for block in model.blocks:
        for module, causal in ((block.self_attn.attn, False), (block.self_attn.causal_attn, True)):
            def attention(q, k, v, *args, _causal=causal, **kwargs):
                return F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                    is_causal=_causal,
                ).transpose(1, 2)
            module.attn_func = attention
    return model


def inputs():
    clean = torch.randn(1, 48, 3, 4, 4, dtype=torch.float64)
    noisy = torch.randn_like(clean)
    noisy[:, :, :1] = clean[:, :, :1]
    return dict(
        x=noisy, clean_x=clean,
        clean_ctx=torch.randn(1, 48, 3, 4, 4, dtype=torch.float64),
        timestep=torch.tensor([[0., 300., 300.]], dtype=torch.float64),
        timestep_action=torch.full((1, 24), 200., dtype=torch.float64),
        context=torch.randn(1, 3, 8, dtype=torch.float64), seq_len=12,
        action=torch.randn(1, 24, 3, dtype=torch.float64),
        state=torch.randn(1, 1, 4, dtype=torch.float64),
        embodiment_id=torch.zeros(1, dtype=torch.long),
    )


@pytest.mark.parametrize("checkpointed", [False, True])
def test_compact_single_chunk_preserves_training_gradients(checkpointed):
    torch.manual_seed(11)
    full = core(gradient_checkpointing=checkpointed)
    compact = core(prune_single_chunk_clean_future=True, gradient_checkpointing=checkpointed)
    compact.load_state_dict(full.state_dict(), strict=True)
    batch = inputs()
    expected = full(**batch)
    actual = compact(**batch)
    for reference, value in zip(expected, actual, strict=True):
        torch.testing.assert_close(value, reference, atol=1e-9, rtol=1e-8)
    sum(value.square().mean() for value in expected).backward()
    sum(value.square().mean() for value in actual).backward()
    for reference, value in zip(full.parameters(), compact.parameters(), strict=True):
        torch.testing.assert_close(value.grad, reference.grad, atol=1e-9, rtol=1e-8)
