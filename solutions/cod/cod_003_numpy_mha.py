# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
COD-003: Pure NumPy Multi-Head Self-Attention

Source teardown: ../../questions/COD/COD-003_纯 NumPy 实现 Multi-Head Self-Attention.md
"""

import numpy as np

def stable_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

class NumpyMultiHeadAttention:
    def __init__(self, d_model: int, n_heads: int):
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Xavier 初始化投影权重
        scale = np.sqrt(1.0 / d_model)
        self.W_q = np.random.randn(d_model, d_model) * scale
        self.W_k = np.random.randn(d_model, d_model) * scale
        self.W_v = np.random.randn(d_model, d_model) * scale
        self.W_o = np.random.randn(d_model, d_model) * scale

    def forward(self, x: np.ndarray, causal: bool = True) -> np.ndarray:
        B, L, D = x.shape

        # 1. 线性投影: (B, L, D)
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        # 2. 拆分多头: (B, L, D) -> (B, n_heads, L, head_dim)
        Q = Q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        K = K.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        V = V.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        # 3. 缩放点积注意力: (B, n_heads, L, L)
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)

        # 4. 施加因果掩码（屏蔽未来 Token）
        if causal:
            mask = np.triu(np.ones((L, L), dtype=bool), k=1)
            scores = np.where(mask, -1e9, scores)

        # 5. 数值稳定 Softmax 与加权求和
        attn_weights = stable_softmax(scores, axis=-1)
        out = np.matmul(attn_weights, V)  # (B, n_heads, L, head_dim)

        # 6. 合并多头并输出投影: (B, L, D)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        return out @ self.W_o
