# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
CONC-001: Async DAG Tool Executor with Semaphore & Circuit Breaker

Source teardown: ../../questions/CONC/CONC-001_支持并发限流、熔断与 DAG 依赖编排的异步 Tool Executor.md
"""

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Awaitable, Dict, List, Any

@dataclass
class TaskNode:
    task_id: str
    tool_name: str
    func: Callable[[Dict[str, Any]], Awaitable[Any]]
    deps: List[str] = field(default_factory=list)

class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, cooldown: float = 10.0):
        self.threshold = failure_threshold
        self.cooldown = cooldown
        self.failures: Dict[str, int] = defaultdict(int)
        self.open_until: Dict[str, float] = {}

    def allow(self, tool_name: str) -> bool:
        until = self.open_until.get(tool_name, 0.0)
        if time.monotonic() < until:
            return False
        return True

    def record_success(self, tool_name: str):
        self.failures[tool_name] = 0
        self.open_until.pop(tool_name, None)

    def record_failure(self, tool_name: str):
        self.failures[tool_name] += 1
        if self.failures[tool_name] >= self.threshold:
            self.open_until[tool_name] = time.monotonic() + self.cooldown

async def execute_dag(nodes: List[TaskNode], max_concurrency: int = 4) -> Dict[str, Any]:
    node_map = {n.task_id: n for n in nodes}
    in_degree = {n.task_id: len(n.deps) for n in nodes}
    dependents = defaultdict(list)
    for n in nodes:
        for d in n.deps:
            dependents[d].append(n.task_id)

    sem = asyncio.Semaphore(max_concurrency)
    cb = CircuitBreaker(failure_threshold=2, cooldown=5.0)
    results: Dict[str, Any] = {}
    failed_or_skipped = set()

    def cascade_skip(start_id: str):
        queue = list(dependents[start_id])
        while queue:
            curr = queue.pop(0)
            if curr not in failed_or_skipped:
                failed_or_skipped.add(curr)
                results[curr] = {"status": "SKIPPED", "reason": f"upstream {start_id} failed"}
                queue.extend(dependents[curr])

    async def run_one(task_id: str):
        node = node_map[task_id]
        if not cb.allow(node.tool_name):
            failed_or_skipped.add(task_id)
            results[task_id] = {"status": "CIRCUIT_OPEN"}
            cascade_skip(task_id)
            return

        async with sem:
            try:
                dep_outputs = {d: results[d]["data"] for d in node.deps}
                res = await node.func(dep_outputs)
                cb.record_success(node.tool_name)
                results[task_id] = {"status": "OK", "data": res}
            except Exception as e:
                cb.record_failure(node.tool_name)
                failed_or_skipped.add(task_id)
                results[task_id] = {"status": "ERROR", "error": str(e)}
                cascade_skip(task_id)

    # 动态事件驱动调度（比按层 gather 并发度更高）
    ready = [tid for tid, deg in in_degree.items() if deg == 0]
    running = set()

    while ready or running:
        while ready:
            tid = ready.pop(0)
            if tid in failed_or_skipped:
                continue
            t = asyncio.create_task(run_one(tid), name=tid)
            running.add(t)

        if not running:
            break

        done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
        for finished in done:
            tid = finished.get_name()
            if tid not in failed_or_skipped:
                for nxt in dependents[tid]:
                    in_degree[nxt] -= 1
                    if in_degree[nxt] == 0:
                        ready.append(nxt)

    return results
