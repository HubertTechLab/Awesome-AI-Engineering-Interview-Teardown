# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

# -*- coding: utf-8 -*-
"""STO-001 · 支持嵌套事务回滚 + Key 级 TTL 的内存 KV 引擎。

设计要点：
  - 主存储 ``_store``: key -> (value, expire_at or None)
  - 事务栈 ``_tx_stack``: 列表，每个元素是一层 delta dict，只记录本层写入/删除的 key
  - 墓碑哨兵 ``_DELETED``: 在事务内删除 key 时写入，屏蔽外层/主表中的旧值
  - 读路径: 栈顶 -> 栈底 -> 主表，逐层穿透；遇到墓碑返回 None；命中后检查 expire_at
  - begin/rollback: O(1)；commit: 只与本次事务修改的 key 数 K 有关，O(K)，与总 key 数 N 无关
  - 时钟可注入（默认 time.monotonic），避免系统时钟回拨并方便确定性测试
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

_DELETED = object()  # 唯一墓碑哨兵

Entry = Tuple[Any, Optional[float]]


class TransactionalTTLCache:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._store: Dict[str, Entry] = {}
        self._tx_stack: List[Dict[str, Any]] = []

    # ---------- 内部辅助 ----------
    def _current_layer(self) -> Dict[str, Any]:
        return self._tx_stack[-1] if self._tx_stack else self._store

    @property
    def depth(self) -> int:
        """当前嵌套事务深度（0 表示不在事务中）。"""
        return len(self._tx_stack)

    # ---------- 基础 KV ----------
    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        if ttl is not None and ttl <= 0:
            # 写入即过期：等价于删除当前可见值
            self.delete(key)
            return
        expire_at = (self._clock() + ttl) if ttl is not None else None
        self._current_layer()[key] = (value, expire_at)

    def delete(self, key: str) -> None:
        if self._tx_stack:
            # 事务内必须写墓碑，否则回滚/穿透会读到外层旧值
            self._tx_stack[-1][key] = _DELETED
        else:
            self._store.pop(key, None)

    def get(self, key: str) -> Optional[Any]:
        now = self._clock()
        # 1) 从最内层事务向外穿透
        for layer in reversed(self._tx_stack):
            if key in layer:
                entry = layer[key]
                if entry is _DELETED:
                    return None
                value, expire_at = entry
                if expire_at is not None and now >= expire_at:
                    return None
                return value
        # 2) 查底层主表（过期键惰性清理）
        if key in self._store:
            value, expire_at = self._store[key]
            if expire_at is not None and now >= expire_at:
                del self._store[key]
                return None
            return value
        return None

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    # ---------- 事务 ----------
    def begin(self) -> None:
        """开启一层事务，O(1) 空间与时间。"""
        self._tx_stack.append({})

    def rollback(self) -> None:
        """丢弃当前层全部增量，O(1)。"""
        if not self._tx_stack:
            raise RuntimeError("No active transaction to rollback")
        self._tx_stack.pop()

    def commit(self) -> None:
        """把当前层合并到外层事务或主表，O(K)，K 为本层修改的 key 数。"""
        if not self._tx_stack:
            raise RuntimeError("No active transaction to commit")
        top = self._tx_stack.pop()
        target = self._tx_stack[-1] if self._tx_stack else self._store
        for key, entry in top.items():
            if entry is _DELETED:
                if self._tx_stack:
                    # 合并到外层事务仍需保留墓碑语义
                    target[key] = _DELETED
                else:
                    # 合并到主表：直接物理删除
                    target.pop(key, None)
            else:
                target[key] = entry

    # ---------- 调试/测试辅助 ----------
    def pending_keys(self) -> List[str]:
        """当前层事务里已修改的 key 列表（无事务时返回空列表）。"""
        return list(self._tx_stack[-1].keys()) if self._tx_stack else []

    def snapshot(self) -> Dict[str, Any]:
        """返回当前事务可见的有效键值快照（内部用，O(N) 仅用于测试/导出）。"""
        now = self._clock()
        merged: Dict[str, Any] = {}
        merged.update(self._store)
        for layer in self._tx_stack:
            merged.update(layer)
        result: Dict[str, Any] = {}
        for key, entry in merged.items():
            if entry is _DELETED:
                continue
            value, expire_at = entry
            if expire_at is not None and now >= expire_at:
                continue
            result[key] = value
        return result