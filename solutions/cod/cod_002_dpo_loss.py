# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
COD-002: DPO Loss with Preference Ties Support

Source teardown: ../../questions/COD/COD-002_手写 DPO Loss 并扩展支持 Preference Ties.md
"""

import torch
import torch.nn.functional as F

def dpo_loss_with_ties(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    is_tie: torch.Tensor,  # bool tensor: True 表示平局样本
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """
    所有 logps 形状均为 [B]，表示整条回复的 token log-prob 之和（或均值）。
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (pi_logratios - ref_logratios)

    # 胜出样本目标为 1 - eps，平局样本目标为 0.5
    targets = torch.where(
        is_tie,
        torch.full_like(logits, 0.5),
        torch.full_like(logits, 1.0 - label_smoothing),
    )

    # 使用 logsigmoid 保证数值稳定性，避免 exp 溢出
    loss = -(
        targets * F.logsigmoid(logits)
        + (1.0 - targets) * F.logsigmoid(-logits)
    )
    return loss.mean()
