# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

# -*- coding: utf-8 -*-
"""STO-003 · 支持任意深度嵌套回滚与并发隔离的内存版本树存储（Git-like KV）。

核心：持久化不可变节点（Persistent Linked Delta Nodes）+ 结构共享（Structural Sharing）
  - 每次 set/delete 生成一个不可变 _CommitNode(parent=head, key, value)，并把当前分支指针前移一位
  - 分支只是指向某个 _CommitNode 的轻量级指针：create_branch / checkout 都是 O(1)，严禁整表拷贝
  - 读：沿 parent 链向上找第一个匹配 key 的节点（墓碑返回 None）
  - merge：从 source 沿 parent 链回溯到与 target 的最近公共祖先，把这段增量按时间顺序重放到 target
  - compact：把某分支压实为单节点（每个 key 只保留最终值），控制链深度
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

_DELETED = object()


@dataclass(frozen=True)
class _CommitNode:
    parent: Optional["_CommitNode"]
    key: str
    value: Any  # 具体值或 _DELETED 墓碑


class BranchingKVStore:
    def __init__(self) -> None:
        # 分支名 -> 当前最新 CommitNode 指针（None 表示空库）
        self._branches: Dict[str, Optional[_CommitNode]] = {"main": None}
        self._current_branch: str = "main"

    # ---------- 分支管理（均 O(1)） ----------
    def create_branch(self, new_branch: str, from_branch: Optional[str] = None) -> None:
        """O(1) 时间与空间创建隔离分支（结构共享）。"""
        if new_branch in self._branches:
            raise ValueError(f"Branch '{new_branch}' already exists")
        src = from_branch if from_branch is not None else self._current_branch
        if src not in self._branches:
            raise KeyError(f"Source branch '{src}' not found")
        self._branches[new_branch] = self._branches[src]

    def checkout(self, branch_name: str) -> None:
        """O(1) 切换活跃分支。"""
        if branch_name not in self._branches:
            raise KeyError(f"Branch '{branch_name}' not found")
        self._current_branch = branch_name

    @property
    def current_branch(self) -> str:
        return self._current_branch

    def branches(self) -> List[str]:
        return list(self._branches.keys())

    # ---------- 写路径 ----------
    def set(self, key: str, value: Any) -> None:
        head = self._branches[self._current_branch]
        self._branches[self._current_branch] = _CommitNode(parent=head, key=key, value=value)

    def delete(self, key: str) -> None:
        head = self._branches[self._current_branch]
        self._branches[self._current_branch] = _CommitNode(parent=head, key=key, value=_DELETED)

    # ---------- 读路径 ----------
    def get(self, key: str, branch: Optional[str] = None) -> Optional[Any]:
        target = branch if branch is not None else self._current_branch
        if target not in self._branches:
            raise KeyError(f"Branch '{target}' not found")
        curr = self._branches[target]
        while curr is not None:
            if curr.key == key:
                return None if curr.value is _DELETED else curr.value
            curr = curr.parent
        return None

    def head(self, branch: Optional[str] = None) -> Optional[_CommitNode]:
        target = branch if branch is not None else self._current_branch
        if target not in self._branches:
            raise KeyError(f"Branch '{target}' not found")
        return self._branches[target]

    def depth(self, branch: Optional[str] = None) -> int:
        """分支链表长度，用于观察是否需要 compact。"""
        curr = self.head(branch)
        d = 0
        while curr is not None:
            d += 1
            curr = curr.parent
        return d

    def materialize(self, branch: Optional[str] = None) -> Dict[str, Any]:
        """导出某分支当前完整视图（新 dict，与内部结构隔离）；也可用于压实。"""
        target = branch if branch is not None else self._current_branch
        if target not in self._branches:
            raise KeyError(f"Branch '{target}' not found")
        seen = set()
        snapshot: Dict[str, Any] = {}
        curr = self._branches[target]
        while curr is not None:
            if curr.key not in seen:
                seen.add(curr.key)
                if curr.value is not _DELETED:
                    snapshot[curr.key] = curr.value
            curr = curr.parent
        return snapshot

    # 别名：只读快照语义
    snapshot = materialize

    # ---------- 合并 ----------
    def _ancestors(self, head: Optional[_CommitNode]) -> set:
        result = set()
        curr = head
        while curr is not None:
            result.add(id(curr))
            curr = curr.parent
        return result

    def merge(self, source: str, target: Optional[str] = None) -> int:
        """把 source 自与 target 分叉以来的增量按时间顺序重放到 target。

        返回应用的节点数。不修改 source；target 为空时默认合并到当前分支。
        冲突策略：source 增量后写覆盖 target 同名 key（last-writer-wins）。
        """
        if source not in self._branches:
            raise KeyError(f"Source branch '{source}' not found")
        dst = target if target is not None else self._current_branch
        if dst not in self._branches:
            raise KeyError(f"Target branch '{dst}' not found")
        if source == dst:
            return 0

        target_head = self._branches[dst]
        target_anc = self._ancestors(target_head)

        # 从 source head 回溯到最近公共祖先，收集分叉后的增量节点
        delta: List[_CommitNode] = []
        curr = self._branches[source]
        while curr is not None and id(curr) not in target_anc:
            delta.append(curr)
            curr = curr.parent

        # 按时间顺序（旧 -> 新）重放到 target 上
        head = target_head
        for node in reversed(delta):
            head = _CommitNode(parent=head, key=node.key, value=node.value)
        self._branches[dst] = head
        return len(delta)

    # ---------- 压实 ----------
    def compact(self, branch: Optional[str] = None) -> int:
        """把分支历史压实：保留当前可见的每个 key 一个节点，返回压缩后链长。

        注意：压实会丢失历史回溯能力，仅对该分支生效；其他共享旧节点的分支不受影响。
        """
        target = branch if branch is not None else self._current_branch
        if target not in self._branches:
            raise KeyError(f"Branch '{target}' not found")
        snap = self.materialize(target)
        head: Optional[_CommitNode] = None
        for key in sorted(snap.keys()):
            head = _CommitNode(parent=head, key=key, value=snap[key])
        self._branches[target] = head
        return len(snap)

    # ---------- 历史调试 ----------
    def history(self, branch: Optional[str] = None) -> List[Tuple[str, Any]]:
        """从旧到新返回该分支的 (key, value) 变更序列。"""
        target = branch if branch is not None else self._current_branch
        if target not in self._branches:
            raise KeyError(f"Branch '{target}' not found")
        out: List[Tuple[str, Any]] = []
        curr = self._branches[target]
        while curr is not None:
            out.append((curr.key, curr.value))
            curr = curr.parent
        out.reverse()
        return out