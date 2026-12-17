# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

# -*- coding: utf-8 -*-
"""SYS-004 · 多租户 LLM 请求的赤字轮询（DRR）公平调度器。

成本单位：一个请求的权重 = 预估 token 成本（estimated_tokens）。
规则：
  - 租户到达活跃队首且本轮未充值 -> deficit += base_quantum * weight；
  - 队头请求成本 <= deficit 才放行并扣减，租户留在队首继续用本轮预算；
  - 否则结束本轮、轮转到下一个活跃租户，剩余 deficit 保留（经典 DRR）；
  - 队列清空 -> deficit 清零（防止空闲租户攒积分后突发霸占）；
  - 整圈无人可服务时做"整轮快进"，保证大请求不会空转/饿死。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Set

_EPS = 1e-9


@dataclass
class LLMRequest:
    req_id: str
    tenant_id: str
    estimated_tokens: int

    def __post_init__(self) -> None:
        if self.estimated_tokens <= 0:
            raise ValueError("estimated_tokens must be positive")
        if not self.req_id:
            raise ValueError("req_id must be non-empty")


class DRRFairScheduler:
    """按 token 成本加权的公平调度器（非线程安全，调用方加锁）。"""

    def __init__(self, base_quantum: int = 1000) -> None:
        if base_quantum <= 0:
            raise ValueError("base_quantum must be positive")
        self.base_quantum = base_quantum
        self._weights: Dict[str, float] = {}
        self._queues: Dict[str, Deque[LLMRequest]] = {}
        self._deficits: Dict[str, float] = {}
        self._active: Deque[str] = deque()
        self._in_active: Set[str] = set()
        self._credited: Set[str] = set()  # 本轮是否已充值

    # ---------- 配置与观测 ----------
    def set_tenant_weight(self, tenant_id: str, weight: float) -> None:
        if weight <= 0:
            raise ValueError("weight must be positive")
        self._weights[tenant_id] = float(weight)

    def weight_of(self, tenant_id: str) -> float:
        return self._weights.get(tenant_id, 1.0)

    def deficit_of(self, tenant_id: str) -> float:
        return self._deficits.get(tenant_id, 0.0)

    # ---------- 入队 ----------
    def enqueue(self, req: LLMRequest) -> None:
        tid = req.tenant_id
        if tid not in self._queues:
            self._queues[tid] = deque()
            self._deficits[tid] = 0.0
        self._queues[tid].append(req)
        if tid not in self._in_active:
            self._active.append(tid)
            self._in_active.add(tid)

    # ---------- 内部辅助 ----------
    def _retire_if_empty(self, tid: str) -> None:
        if self._queues[tid]:
            return
        if tid in self._in_active:
            self._in_active.discard(tid)
            if self._active and self._active[0] == tid:
                self._active.popleft()
            else:  # 防御性路径：理论不会走到
                self._active = deque(t for t in self._active if t != tid)
        self._deficits[tid] = 0.0  # 清空队列必须清零赤字
        self._credited.discard(tid)

    # ---------- 出队 ----------
    def dequeue(self) -> Optional[LLMRequest]:
        """返回一个公平选中的请求；没有任何请求时返回 None。"""
        if not self._active:
            return None
        idle_rotations = 0
        while self._active:
            tid = self._active[0]
            queue = self._queues[tid]
            if not queue:  # 防御：空队列不应留在 active
                self._retire_if_empty(tid)
                idle_rotations = 0
                continue

            # 1) 本轮首次到达队首：充值
            if tid not in self._credited:
                self._deficits[tid] += self.base_quantum * self.weight_of(tid)
                self._credited.add(tid)

            head = queue[0]
            cost = head.estimated_tokens

            # 2) 付得起：放行
            if cost <= self._deficits[tid] + _EPS:
                queue.popleft()
                self._deficits[tid] = max(0.0, self._deficits[tid] - cost)
                self._retire_if_empty(tid)
                return head

            # 3) 付不起：结束本轮，轮转
            self._active.rotate(-1)
            self._credited.discard(tid)
            idle_rotations += 1

            # 4) 整圈没人能走：整轮快进到"最早有人可被服务"的那一轮
            if idle_rotations >= len(self._active):
                extra_rounds = None
                for t in self._active:
                    c = self._queues[t][0].estimated_tokens
                    quantum_t = self.base_quantum * self.weight_of(t)
                    need = c - self._deficits[t]
                    rounds = max(1, math.ceil(need / quantum_t - _EPS))
                    extra_rounds = rounds if extra_rounds is None else min(extra_rounds, rounds)
                assert extra_rounds is not None
                for t in self._active:
                    self._deficits[t] += extra_rounds * self.base_quantum * self.weight_of(t)
                # 视为这些租户本轮已充值，避免下一圈重复充值
                self._credited.update(self._active)
                idle_rotations = 0
        return None


if __name__ == "__main__":
    sched = DRRFairScheduler(base_quantum=1000)
    sched.set_tenant_weight("A", 1)
    sched.set_tenant_weight("B", 2)
    sched.enqueue(LLMRequest("a1", "A", 32_000))
    sched.enqueue(LLMRequest("b1", "B", 100))
    print("first served:", sched.dequeue())
    print("a1 later:", sched.dequeue())