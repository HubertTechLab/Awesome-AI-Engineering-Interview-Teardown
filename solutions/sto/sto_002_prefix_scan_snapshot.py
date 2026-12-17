# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

# -*- coding: utf-8 -*-
"""STO-002 · 支持高效 Prefix Scan 与快照持久化的内存 KV 存储。

设计：
  - 点查：dict O(1)
  - 有序键索引：维护按字典序排列的 keys 列表，scan_prefix 用 bisect_left O(log N) 定位起点，
    再顺序收集 K 个匹配项，总体 O(log N + K)；不依赖 '\uffff' 哨兵，避免 Unicode 大码点键的边界错误
  - 快照：Write-Temp -> fsync(file) -> os.replace 原子替换 -> fsync(dir)，
    内容带 version / count / sha256，load 时校验完整性
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple


class IndexedKVStore:
    def __init__(self) -> None:
        self._data: Dict[str, Any] = {}
        self._sorted_keys: List[str] = []

    # ---------- 基础 KV ----------
    def set(self, key: str, value: Any) -> None:
        if key not in self._data:
            # 维护有序键列表；纯 list.insert 为 O(N)，海量写入时替换为跳表 / B-Tree / 分块列表
            bisect.insort(self._sorted_keys, key)
        self._data[key] = value

    def get(self, key: str) -> Optional[Any]:
        return self._data.get(key)

    def delete(self, key: str) -> bool:
        if key not in self._data:
            return False
        del self._data[key]
        idx = bisect.bisect_left(self._sorted_keys, key)
        if idx < len(self._sorted_keys) and self._sorted_keys[idx] == key:
            self._sorted_keys.pop(idx)
        return True

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    # ---------- Prefix Scan ----------
    def scan_prefix(self, prefix: str) -> List[Tuple[str, Any]]:
        """按字典序返回所有以 prefix 开头的 (key, value)，O(log N + K)。"""
        keys = self._sorted_keys
        start = bisect.bisect_left(keys, prefix)
        result: List[Tuple[str, Any]] = []
        i = start
        n = len(keys)
        while i < n and keys[i].startswith(prefix):
            k = keys[i]
            result.append((k, self._data[k]))
            i += 1
        return result

    def keys(self) -> List[str]:
        return list(self._sorted_keys)

    # ---------- 崩溃原子快照 ----------
    @staticmethod
    def _digest(data: Dict[str, Any]) -> str:
        canonical = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _fsync_dir(dir_path: str) -> None:
        """POSIX 下 fsync 目录，确保 rename 元数据落盘；Windows 无此语义则跳过。"""
        if not hasattr(os, "O_DIRECTORY"):
            return
        try:
            dfd = os.open(dir_path, os.O_RDONLY | os.O_DIRECTORY)
        except OSError:
            return
        try:
            os.fsync(dfd)
        except OSError:
            pass
        finally:
            os.close(dfd)

    def save_snapshot(self, filepath: str) -> None:
        """Write-Temp + fsync + os.replace，保证断电后快照要么旧版要么新版，不出现半截文件。"""
        abs_path = os.path.abspath(filepath)
        dir_name = os.path.dirname(abs_path) or "."
        os.makedirs(dir_name, exist_ok=True)
        payload = {
            "version": 1,
            "count": len(self._data),
            "sha256": self._digest(self._data),
            "data": self._data,
        }
        fd, tmp_path = tempfile.mkstemp(dir=dir_name, prefix=".kv_snap_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, abs_path)
            self._fsync_dir(dir_name)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            finally:
                raise

    def load_snapshot(self, filepath: str) -> None:
        """校验完整性后原子替换内存状态（失败时不破坏当前内存数据）。"""
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError("Unsupported snapshot format")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ValueError("Corrupted snapshot: data must be a dict")
        if payload.get("count") != len(data):
            raise ValueError("Corrupted snapshot: count mismatch")
        if payload.get("sha256") != self._digest(data):
            raise ValueError("Corrupted snapshot: checksum mismatch")
        new_data = dict(data)
        new_keys = sorted(new_data.keys())
        self._data = new_data
        self._sorted_keys = new_keys