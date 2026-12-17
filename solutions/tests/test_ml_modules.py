# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from solutions.cod.cod_001_gqa_attention import GQAAttention
from solutions.cod.cod_002_dpo_loss import dpo_loss_with_ties
from solutions.cod.cod_003_numpy_mha import NumpyMultiHeadAttention, stable_softmax
from solutions.cod.cod_010_flash_attention import tiled_flash_attention
from solutions.cod.cod_012_moe_routing import SparseMoELayer


def test_gqa_attention_kv_cache_matches_full_prefill():
    torch.manual_seed(42)
    attn = GQAAttention(d_model=16, n_heads=4, n_kv_heads=2)
    attn.eval()

    x = torch.randn(2, 6, 16)
    with torch.no_grad():
        full_out, full_kv = attn(x)
        # Verify KV cache stores n_kv_heads (2), not n_heads (4)
        assert full_kv[0].shape == (2, 2, 6, 4)

        # Incremental prefill (4 tokens) + step-by-step decode (2 tokens)
        out_p, kv = attn(x[:, :4, :])
        out_d1, kv = attn(x[:, 4:5, :], past_kv=kv)
        out_d2, kv = attn(x[:, 5:6, :], past_kv=kv)
        inc_out = torch.cat([out_p, out_d1, out_d2], dim=1)

    assert torch.allclose(full_out, inc_out, atol=1e-5)


def test_dpo_loss_with_ties_behavior():
    ref_c = torch.tensor([0.0, 0.0])
    ref_r = torch.tensor([0.0, 0.0])
    is_tie = torch.tensor([False, True])

    # When chosen >> rejected, strict pair loss is near 0; tie pair prefers delta == 0
    pol_c = torch.tensor([10.0, 0.0])
    pol_r = torch.tensor([0.0, 0.0])
    loss_optimal_tie = dpo_loss_with_ties(pol_c, pol_r, ref_c, ref_r, is_tie, beta=1.0)

    pol_c_skewed = torch.tensor([10.0, 5.0])
    loss_skewed_tie = dpo_loss_with_ties(pol_c_skewed, pol_r, ref_c, ref_r, is_tie, beta=1.0)

    assert torch.isfinite(loss_optimal_tie)
    assert loss_optimal_tie < loss_skewed_tie


def test_numpy_mha_stability_and_causality():
    np.random.seed(0)
    probs = stable_softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert np.isfinite(probs).all()
    assert np.isclose(probs.sum(), 1.0)

    mha = NumpyMultiHeadAttention(d_model=8, n_heads=2)
    x1 = np.random.randn(1, 5, 8)
    x2 = x1.copy()
    x2[:, 4, :] += 10.0  # perturb future token

    y1 = mha.forward(x1, causal=True)
    y2 = mha.forward(x2, causal=True)
    # Earlier positions must be strictly unaffected by future token under causal mask
    assert np.allclose(y1[:, :4, :], y2[:, :4, :], atol=1e-12)


@pytest.mark.parametrize("causal", [True, False])
def test_tiled_flash_attention_matches_standard_attention(causal):
    torch.manual_seed(7)
    N, d = 37, 16  # non-divisible by block size 16
    q = torch.randn(N, d)
    k = torch.randn(N, d)
    v = torch.randn(N, d)

    out_flash = tiled_flash_attention(q, k, v, block_size_q=16, block_size_kv=12, causal=causal)
    out_ref = F.scaled_dot_product_attention(
        q.unsqueeze(0).unsqueeze(0),
        k.unsqueeze(0).unsqueeze(0),
        v.unsqueeze(0).unsqueeze(0),
        is_causal=causal,
    ).squeeze(0).squeeze(0)

    assert torch.allclose(out_flash, out_ref, atol=1e-5)


def test_sparse_moe_routing_and_aux_loss_gradient():
    torch.manual_seed(3)
    moe = SparseMoELayer(d_model=8, d_ff=16, num_experts=4, top_k=2)
    x = torch.randn(2, 5, 8, requires_grad=True)

    out, aux_loss = moe(x)
    assert out.shape == x.shape
    # E * sum(f_i * P_i) >= 1.0 when router_probs sum to 1 and top_k >= 1
    assert aux_loss.item() >= 0.99

    total_loss = out.pow(2).mean() + 0.01 * aux_loss
    total_loss.backward()
    assert x.grad is not None
    assert moe.gate.weight.grad is not None
