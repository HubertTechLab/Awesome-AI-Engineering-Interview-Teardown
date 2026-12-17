# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
COD-001: Grouped-Query Attention (GQA) with Causal Mask and KV Cache

Source teardown: ../../questions/COD/COD-001_支持 GQA、Causal Mask 与 KV Cache.md
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GQAAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, past_kv=None):
        # x: [B, L, D]
        B, L, _ = x.shape
        q = self.wq(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 增量更新 KV Cache (在扩展 head 之前缓存，节省显存！)
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        present_kv = (k, v)

        # GQA: 将 KV 头沿 head 维度重复 n_rep 次以对齐 Q
        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        # Scaled Dot-Product Attention
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 仅在 Prefill 阶段 (L > 1) 需要施加 Causal Mask
        if L > 1:
            total_len = k_exp.size(2)
            # 兼容带有历史 cache 的多轮 Prefill
            mask = torch.triu(
                torch.ones(L, total_len, device=x.device, dtype=torch.bool),
                diagonal=total_len - L + 1
            )
            scores = scores.masked_fill(mask, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_exp)

        # transpose 后必须 contiguous() 再 view
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.wo(out), present_kv
