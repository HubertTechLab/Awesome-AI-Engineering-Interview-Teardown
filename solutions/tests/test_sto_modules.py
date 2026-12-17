# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

# -*- coding: utf-8 -*-
import pytest

from solutions.sto.sto_001_tx_ttl_kv import _DELETED, TransactionalTTLCache


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def make(clock=None):
    clock = clock or FakeClock()
    return TransactionalTTLCache(clock=clock), clock


def test_basic_crud():
    cache, _ = make()
    assert cache.get("missing") is None
    cache.set("a", 1)
    assert cache.get("a") == 1
    cache.set("a", 2)
    assert cache.get("a") == 2
    cache.delete("a")
    assert cache.get("a") is None
    cache.delete("a")  # 删除不存在的 key 不报错


def test_commit_and_rollback_top_level():
    cache, _ = make()
    cache.set("a", 1)
    cache.begin()
    cache.set("a", 2)
    cache.set("b", 3)
    cache.rollback()
    assert cache.get("a") == 1
    assert cache.get("b") is None

    cache.begin()
    cache.set("a", 10)
    cache.set("c", 30)
    cache.commit()
    assert cache.get("a") == 10
    assert cache.get("c") == 30
    assert cache.depth == 0


def test_nested_rollback_keeps_outer_and_commit_merges():
    cache, _ = make()
    cache.set("k", "base")
    cache.begin()
    cache.set("k", "outer")
    cache.begin()
    cache.set("k", "inner")
    cache.set("only_inner", 1)
    cache.rollback()  # 丢弃内层
    assert cache.get("k") == "outer"
    assert cache.get("only_inner") is None
    cache.commit()  # 外层提交
    assert cache.depth == 0
    assert cache.get("k") == "outer"


def test_nested_commit_inner_then_outer_rollback():
    cache, _ = make()
    cache.set("a", 1)
    cache.begin()
    cache.begin()
    cache.set("a", 9)
    cache.commit()  # 内层合到外层
    assert cache.get("a") == 9
    assert cache.depth == 1
    cache.rollback()  # 外层整体回滚
    assert cache.get("a") == 1


def test_tombstone_blocks_outer_value_and_rollback_restores():
    cache, _ = make()
    cache.set("a", 1)
    cache.begin()
    cache.delete("a")
    assert cache.get("a") is None  # 墓碑屏蔽底层
    cache.rollback()
    assert cache.get("a") == 1


def test_tombstone_commit_to_main_deletes_physically():
    cache, _ = make()
    cache.set("a", 1)
    cache.begin()
    cache.delete("a")
    cache.commit()
    assert cache.get("a") is None
    assert "a" not in cache._store  # 顶层提交为物理删除


def test_nested_tombstone_merge_into_outer_transaction():
    cache, _ = make()
    cache.set("a", 1)
    cache.begin()  # 外层
    cache.begin()  # 内层
    cache.delete("a")
    cache.commit()  # 内层墓碑合入外层，仍为墓碑
    assert cache.get("a") is None
    assert cache._tx_stack[-1]["a"] is _DELETED  # 合并到外层后仍是墓碑
    cache.rollback()  # 外层回滚，恢复
    assert cache.get("a") == 1


def test_delete_then_set_in_same_tx_resurrects():
    cache, _ = make()
    cache.set("a", 1)
    cache.begin()
    cache.delete("a")
    assert cache.get("a") is None
    cache.set("a", 2)
    assert cache.get("a") == 2
    cache.commit()
    assert cache.get("a") == 2


def test_ttl_expiry_in_main_store():
    cache, clock = make()
    cache.set("a", 1, ttl=5)
    clock.advance(4.9)
    assert cache.get("a") == 1
    clock.advance(0.1)  # 恰好到期 now >= expire_at
    assert cache.get("a") is None
    assert "a" not in cache._store  # 惰性清理


def test_ttl_without_ttl_never_expires():
    cache, clock = make()
    cache.set("a", 1)
    clock.advance(10**9)
    assert cache.get("a") == 1


def test_ttl_inside_transaction_and_rollback_restores_outer():
    cache, clock = make()
    cache.set("a", "old", ttl=100)
    cache.begin()
    cache.set("a", "new", ttl=5)
    clock.advance(6)
    assert cache.get("a") is None  # 内层已过期，且仍屏蔽外层
    cache.rollback()
    assert cache.get("a") == "old"  # 外层 TTL=100，仍有效
    clock.advance(95)
    assert cache.get("a") is None


def test_ttl_expired_in_outer_revealed_after_inner_tombstone_rollback():
    cache, clock = make()
    cache.set("a", 1, ttl=5)
    cache.begin()
    cache.set("a", 2, ttl=50)
    clock.advance(10)
    cache.rollback()
    assert cache.get("a") is None  # 外层本身也过期了


def test_ttl_zero_or_negative_deletes():
    cache, _ = make()
    cache.set("a", 1)
    cache.set("a", 2, ttl=0)
    assert cache.get("a") is None
    cache.set("b", 1)
    cache.set("b", 2, ttl=-1)
    assert cache.get("b") is None


def test_tx_errors_without_active_transaction():
    cache, _ = make()
    with pytest.raises(RuntimeError):
        cache.rollback()
    with pytest.raises(RuntimeError):
        cache.commit()


def test_transaction_overhead_is_delta_only():
    cache, _ = make()
    for i in range(100_000):
        cache.set(f"k{i}", i)
    cache.begin()
    cache.set("k0", "changed")
    cache.delete("k1")
    # 事务层只记录本层修改的 2 个 key，而非整张表
    assert len(cache._tx_stack[-1]) == 2
    assert set(cache.pending_keys()) == {"k0", "k1"}
    cache.rollback()
    assert cache.get("k0") == 0
    assert cache.get("k1") == 1
    assert cache.depth == 0


def test_snapshot_merges_layers_and_hides_tombstones():
    cache, clock = make()
    cache.set("a", 1)
    cache.set("b", 2, ttl=5)
    cache.begin()
    cache.set("c", 3)
    cache.delete("a")
    assert cache.snapshot() == {"b": 2, "c": 3}
    clock.advance(5)
    assert cache.snapshot() == {"c": 3}
    cache.commit()
    assert cache.snapshot() == {"c": 3}  # b 的 TTL=5 已过, a 已被墓碑物理删除
    assert cache.get("b") is None
    assert cache.get("a") is None


# ============================ STO-002 ============================
import json as _json

from solutions.sto.sto_002_prefix_scan_snapshot import IndexedKVStore


def test_indexed_basic_crud_and_order():
    kv = IndexedKVStore()
    assert len(kv) == 0
    kv.set("banana", 1)
    kv.set("apple", 2)
    kv.set("app", 3)
    assert kv.get("app") == 3
    assert kv.keys() == ["app", "apple", "banana"]
    kv.set("apple", 20)  # 更新已有 key 不应重复入索引
    assert kv.keys() == ["app", "apple", "banana"]
    assert kv.get("apple") == 20
    assert kv.delete("apple") is True
    assert kv.delete("apple") is False
    assert kv.get("apple") is None
    assert "banana" in kv


def test_scan_prefix_sorted_and_boundaries():
    kv = IndexedKVStore()
    for k in ["app", "apple", "application", "apricot", "banana", "a", "app2"]:
        kv.set(k, k.upper())
    assert kv.scan_prefix("app") == [
        ("app", "APP"),
        ("app2", "APP2"),
        ("apple", "APPLE"),
        ("application", "APPLICATION"),
    ]
    assert kv.scan_prefix("ap") == [
        ("app", "APP"), ("app2", "APP2"), ("apple", "APPLE"),
        ("application", "APPLICATION"), ("apricot", "APRICOT"),
    ]
    assert kv.scan_prefix("zzz") == []
    # 空前缀返回全部，且按字典序
    assert [k for k, _ in kv.scan_prefix("")] == sorted(kv.keys())
    # 精确等于前缀的 key 也匹配
    assert kv.scan_prefix("apple") == [("apple", "APPLE")]


def test_scan_prefix_unicode_above_bmp():
    kv = IndexedKVStore()
    keys = ["a", "a\U0010ffff", "a\U0010ffffx", "a\U0001f600", "ab", "b"]
    for k in keys:
        kv.set(k, 1)
    got = [k for k, _ in kv.scan_prefix("a")]
    assert got == sorted(keys[:-1])
    # 单字符高码点键与含高码点的键不丢失
    assert [k for k, _ in kv.scan_prefix("a\U0010ffff")] == ["a\U0010ffff", "a\U0010ffffx"]


def test_snapshot_roundtrip(tmp_path):
    kv = IndexedKVStore()
    for i in range(50):
        kv.set(f"k{i:02d}", {"v": i, "text": "中文"})
    kv.set("emoji\U0001f600", [1, 2, 3])
    path = str(tmp_path / "snap.json")
    kv.save_snapshot(path)

    kv2 = IndexedKVStore()
    kv2.set("stale", "should_be_replaced")
    kv2.load_snapshot(path)
    assert len(kv2) == 51
    assert kv2.get("stale") is None
    assert kv2.get("k07") == {"v": 7, "text": "中文"}
    assert kv2.get("emoji\U0001f600") == [1, 2, 3]
    assert kv2.keys() == sorted(kv2.keys())
    assert kv2.scan_prefix("k1") == kv.scan_prefix("k1")


def test_snapshot_overwrite_and_no_temp_left(tmp_path):
    kv = IndexedKVStore()
    kv.set("a", 1)
    path = str(tmp_path / "snap.json")
    kv.save_snapshot(path)
    kv.set("b", 2)
    kv.save_snapshot(path)
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(".kv_snap_")]
    assert leftovers == []
    kv2 = IndexedKVStore()
    kv2.load_snapshot(path)
    assert {k: kv2.get(k) for k in kv2.keys()} == {"a": 1, "b": 2}


def test_snapshot_corruption_detected_and_memory_intact(tmp_path):
    kv = IndexedKVStore()
    kv.set("a", 1)
    kv.set("b", 2)
    path = tmp_path / "snap.json"
    kv.save_snapshot(str(path))

    payload = _json.loads(path.read_text(encoding="utf-8"))
    payload["data"]["a"] = 999  # 篡改数据但不改 checksum
    path.write_text(_json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    target = IndexedKVStore()
    target.set("keep", "me")
    with pytest.raises(ValueError):
        target.load_snapshot(str(path))
    assert target.get("keep") == "me"  # 加载失败不破坏当前内存
    assert target.get("a") is None


def test_snapshot_unsupported_version(tmp_path):
    path = tmp_path / "snap.json"
    path.write_text(_json.dumps({"version": 2, "data": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        IndexedKVStore().load_snapshot(str(path))


# ============================ STO-003 ============================
from solutions.sto.sto_003_branching_version_tree import BranchingKVStore


def test_branching_o1_branch_sharing_and_isolation():
    store = BranchingKVStore()
    store.set("a", 1)
    main_head = store.head("main")
    assert store.create_branch("exp") is None
    # 新建分支与源分支指向同一个不可变节点：结构共享，O(1)
    assert store.head("exp") is main_head

    store.checkout("exp")
    store.set("a", 2)
    store.set("b", 3)
    assert store.get("a") == 2 and store.get("b") == 3
    # main 不受影响
    assert store.get("a", branch="main") == 1
    assert store.get("b", branch="main") is None
    # 切回 main 是 O(1) 指针切换，且不丢 exp 的数据
    store.checkout("main")
    assert store.current_branch == "main"
    assert store.get("a") == 1
    assert store.get("b", branch="exp") == 3


def test_branching_tombstone_and_materialize():
    store = BranchingKVStore()
    store.set("x", 1)
    store.set("y", 2)
    store.create_branch("dev", "main")
    store.checkout("dev")
    store.delete("x")
    assert store.get("x") is None
    assert store.materialize() == {"y": 2}
    assert store.materialize("main") == {"x": 1, "y": 2}
    snap = store.snapshot("main")
    snap["x"] = 999  # 外部修改快照不影响内部
    assert store.get("x", branch="main") == 1


def test_branching_repeated_overwrite_reads_latest():
    store = BranchingKVStore()
    for i in range(100):
        store.set("k", i)
    assert store.get("k") == 99
    assert store.depth() == 100
    assert store.compact() == 1
    assert store.depth() == 1
    assert store.get("k") == 99


def test_branching_merge_replays_source_delta_only():
    store = BranchingKVStore()
    store.set("base", 0)
    store.set("a", 1)
    store.create_branch("feat", "main")
    store.checkout("feat")
    store.set("a", 10)
    store.set("b", 20)
    store.delete("base")
    # main 在此期间独立前进
    store.checkout("main")
    store.set("c", 30)
    store.set("a", 5)

    applied = store.merge("feat", "main")
    assert applied == 3  # feat 自共同祖先后的 3 次变更
    assert store.get("a") == 10  # 源增量 last-writer-wins
    assert store.get("b") == 20
    assert store.get("c") == 30  # main 自己的变更保留
    assert store.get("base") is None  # feat 的墓碑被重放
    assert store.materialize("feat") == {"a": 10, "b": 20}
    # 合并不改变当前分支指针
    assert store.current_branch == "main"


def test_branching_merge_into_current_and_self_noop():
    store = BranchingKVStore()
    store.set("a", 1)
    store.create_branch("b1")
    store.checkout("b1")
    store.set("a", 2)
    assert store.merge("b1", "b1") == 0
    store.checkout("main")
    assert store.merge("b1") == 1  # 默认合入当前分支 main
    assert store.get("a") == 2


def test_branching_errors():
    store = BranchingKVStore()
    with pytest.raises(ValueError):
        store.create_branch("main")
    with pytest.raises(KeyError):
        store.create_branch("x", "no_such")
    with pytest.raises(KeyError):
        store.checkout("no_such")
    with pytest.raises(KeyError):
        store.get("k", branch="no_such")
    with pytest.raises(KeyError):
        store.merge("no_such", "main")
    with pytest.raises(KeyError):
        store.merge("main", "no_such")


def test_branching_history_and_compaction_preserves_view():
    store = BranchingKVStore()
    store.set("a", 1)
    store.set("b", 2)
    store.set("a", 3)
    assert store.history() == [("a", 1), ("b", 2), ("a", 3)]
    view = store.materialize()
    store.compact()
    assert store.materialize() == view == {"a": 3, "b": 2}
    assert store.depth() == 2
    # 历史已被压实，只剩每个 key 的最新值
    assert sorted(k for k, _ in store.history()) == ["a", "b"]