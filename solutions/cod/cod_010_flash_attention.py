# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
COD-010: Online Softmax & Tiled FlashAttention Forward

Source teardown: ../../questions/COD/COD-010_Online Softmax 与分块 FlashAttention 核心前向循环.md
"""

import math
import torch

def tiled_flash_attention(
    Q: torch.Tensor,  # [N, d]
    K: torch.Tensor,  # [N, d]
    V: torch.Tensor,  # [N, d]
    block_size_q: int = 32,
    block_size_kv: int = 32,
    causal: bool = True,
) -> torch.Tensor:
    """
    纯分块 FlashAttention 前向演示：内存峰值仅 O(block_size_q * block_size_kv)，
    永不构造 [N, N] 完整注意力矩阵。
    """
    N, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    O = torch.zeros_like(Q)

    # 外层循环遍历 Q 块（对应 SRAM 中的片上输出缓冲区）
    for q_start in range(0, N, block_size_q):
        q_end = min(q_start + block_size_q, N)
        Q_blk = Q[q_start:q_end]  # [Bq, d]
        Bq = q_end - q_start

        # 初始化片上统计量（使用 float32 保证累加精度）
        m_i = torch.full((Bq, 1), float("-inf"), device=Q.device, dtype=torch.float32)
        l_i = torch.zeros((Bq, 1), device=Q.device, dtype=torch.float32)
        O_i = torch.zeros((Bq, d), device=Q.device, dtype=torch.float32)

        # 内层循环流式加载 K, V 块
        kv_limit = q_end if causal else N
        for kv_start in range(0, kv_limit, block_size_kv):
            kv_end = min(kv_start + block_size_kv, N)
            K_blk = K[kv_start:kv_end]  # [Bkv, d]
            V_blk = V[kv_start:kv_end]  # [Bkv, d]

            # 1. 计算局部小块注意力分数: [Bq, Bkv]
            S_blk = (Q_blk @ K_blk.T).to(torch.float32) * scale

            # 2. 施加局部 Causal Mask
            if causal:
                q_idx = torch.arange(q_start, q_end, device=Q.device)[:, None]
                kv_idx = torch.arange(kv_start, kv_end, device=Q.device)[None, :]
                S_blk = S_blk.masked_fill(kv_idx > q_idx, float("-inf"))

            # 3. Online Softmax 增量更新
            m_blk = torch.max(S_blk, dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_blk)

            # 防止全 -inf 行产生 NaN（如被完全掩码的边界块）
            alpha = torch.where(
                torch.isinf(m_new),
                torch.zeros_like(m_new),
                torch.exp(m_i - m_new),
            )
            P_blk = torch.where(
                torch.isinf(S_blk),
                torch.zeros_like(S_blk),
                torch.exp(S_blk - m_new),
            )

            l_i = alpha * l_i + torch.sum(P_blk, dim=-1, keepdim=True)
            O_i = alpha * O_i + P_blk @ V_blk.to(torch.float32)
            m_i = m_new

        # 4. 写回当前 Q 块的最终归一化输出
        O[q_start:q_end] = (O_i / l_i).to(Q.dtype)

    return O
