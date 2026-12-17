# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
CONC-009: Async Singleflight LRU + TTL Cache

Source teardown: ../../questions/CONC/CONC-009_分布式推理缓存 LRU + TTL + 异步 Singleflight 防击穿引.md
"""

import asyncio
import time
from collections import OrderedDict
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

class AsyncSingleflightLRUCache:
    def __init__(self, capacity: int = 1024, ttl_seconds: float = 60.0):
        assert capacity > 0
        self.capacity = capacity
        self.ttl = ttl_seconds
        # key -> (value, expire_at)
        self._cache: OrderedDict[str, Tuple[Any, float]] = OrderedDict()
        # key -> 正在执行回源的后台 Task
        self._inflight: Dict[str, asyncio.Task] = {}

    def _get_valid(self, key: str) -> Tuple[bool, Any]:
        if key not in self._cache:
            return False, None
        val, expire_at = self._cache[key]
        if time.monotonic() >= expire_at:
            del self._cache[key]
            return False, None
        # 命中有效缓存，刷新 LRU 活跃顺序
        self._cache.move_to_end(key)
        return True, val

    def _put(self, key: str, value: Any) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        elif len(self._cache) >= self.capacity:
            # 淘汰最久未使用的队首元素
            self._cache.popitem(last=False)
        self._cache[key] = (value, time.monotonic() + self.ttl)

    async def get_or_load(
        self, key: str, loader_fn: Callable[[str], Awaitable[Any]]
    ) -> Any:
        # 1. 快路径：命中未过期缓存直接返回
        hit, val = self._get_valid(key)
        if hit:
            return val

        # 2. Singleflight 合并：检查是否已有同 key 的回源任务在途
        task = self._inflight.get(key)
        if task is None:
            async def _fetch_and_store() -> Any:
                try:
                    data = await loader_fn(key)
                    self._put(key, data)
                    return data
                finally:
                    # 无论成功、业务异常或取消，必须清理 inflight 注册表防死锁
                    self._inflight.pop(key, None)

            task = asyncio.create_task(_fetch_and_store())
            self._inflight[key] = task

        # 3. 使用 asyncio.shield 防止单个调用方超时取消时连带杀死共享回源任务
        return await asyncio.shield(task)
