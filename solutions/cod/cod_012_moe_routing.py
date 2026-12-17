# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
COD-012: Sparse MoE Layer with Load Balancing Auxiliary Loss

Source teardown: ../../questions/COD/COD-012_纯 PyTorch 实现 MoE Routing 与负载均衡辅助损失.md
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class ExpertMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))

class SparseMoELayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertMLP(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        x_flat = x.view(-1, D)  # [N, D], N = B * L
        N = x_flat.shape[0]

        # 1. 计算路由 logits 与概率分布
        router_logits = self.gate(x_flat)                    # [N, E]
        router_probs = F.softmax(router_logits, dim=-1)      # [N, E]

        # 2. 选择 Top-K 专家并重新归一化门控权重
        topk_weights, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)  # [N, K]
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # 3. 计算负载均衡辅助损失: alpha * E * sum(f_i * P_i)
        # one_hot 统计每个专家被选中的频次比例 f_i (无梯度)
        expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).float()  # [N, K, E]
        tokens_per_expert = expert_mask.sum(dim=(0, 1)) / (N * self.top_k)           # [E]
        router_prob_per_expert = router_probs.mean(dim=0)                            # [E]
        aux_loss = self.num_experts * torch.sum(tokens_per_expert * router_prob_per_expert)

        # 4. 分发 Token 至对应专家并累加结果
        out_flat = torch.zeros_like(x_flat)
        for expert_idx in range(self.num_experts):
            # 找出选中了当前 expert_idx 的 (token_idx, k_pos)
            token_idx, k_pos = torch.where(topk_indices == expert_idx)
            if token_idx.numel() == 0:
                continue
            expert_in = x_flat[token_idx]
            expert_out = self.experts[expert_idx](expert_in)
            weights = topk_weights[token_idx, k_pos].unsqueeze(-1)
            out_flat.index_add_(0, token_idx, expert_out * weights)

        return out_flat.view(B, L, D), aux_loss
