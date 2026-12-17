# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

# -*- coding: utf-8 -*-
import pytest

from solutions.sys.sys_004_drr_scheduler import DRRFairScheduler, LLMRequest


def test_empty_and_invalid_inputs():
    s = DRRFairScheduler()
    assert s.dequeue() is None
    with pytest.raises(ValueError):
        LLMRequest("x", "A", 0)
    with pytest.raises(ValueError):
        LLMRequest("", "A", 10)
    with pytest.raises(ValueError):
        DRRFairScheduler(base_quantum=0)
    with pytest.raises(ValueError):
        s.set_tenant_weight("A", -1)


def test_small_request_not_starved_by_large_request():
    s = DRRFairScheduler(base_quantum=1000)
    s.enqueue(LLMRequest("a1", "A", 32_000))
    s.enqueue(LLMRequest("b1", "B", 100))
    first = s.dequeue()
    assert first is not None and first.req_id == "b1"
    second = s.dequeue()
    assert second is not None and second.req_id == "a1"


def test_weighted_fairness_ratio():
    s = DRRFairScheduler(base_quantum=1000)
    s.set_tenant_weight("A", 1)
    s.set_tenant_weight("B", 2)
    s.set_tenant_weight("C", 4)
    for i in range(400):
        s.enqueue(LLMRequest(f"a{i}", "A", 100))
        s.enqueue(LLMRequest(f"b{i}", "B", 100))
        s.enqueue(LLMRequest(f"c{i}", "C", 100))
    counts = {"A": 0, "B": 0, "C": 0}
    # 取前 700 个（此时三租户都还有余量）：权重 1:2:4 -> 应为 100 : 200 : 400
    for _ in range(700):
        req = s.dequeue()
        assert req is not None
        counts[req.tenant_id] += 1
    assert counts == {"A": 100, "B": 200, "C": 400}
    served = 700
    while True:
        req = s.dequeue()
        if req is None:
            break
        counts[req.tenant_id] += 1
        served += 1
    assert served == 1200
    assert counts["A"] == counts["B"] == counts["C"] == 400


def test_deficit_reset_when_queue_empties():
    s = DRRFairScheduler(base_quantum=1000)
    s.enqueue(LLMRequest("a1", "A", 100))
    s.enqueue(LLMRequest("a2", "A", 100))
    assert s.dequeue().req_id == "a1"
    assert s.deficit_of("A") == 900
    assert s.dequeue().req_id == "a2"
    assert s.deficit_of("A") == 0  # 清空即清零
    # 空闲很久后再来一个大请求，不能靠攒下的积分直接插队/霸占
    s.enqueue(LLMRequest("a3", "A", 5000))
    s.enqueue(LLMRequest("b1", "B", 500))
    assert s.dequeue().req_id == "b1"
    assert s.dequeue().req_id == "a3"


def test_single_huge_request_fast_forward():
    s = DRRFairScheduler(base_quantum=1000)
    s.enqueue(LLMRequest("a1", "A", 32_000))
    req = s.dequeue()
    assert req is not None and req.req_id == "a1"
    assert s.deficit_of("A") == 0
    assert s.dequeue() is None


def test_dynamic_weight_change():
    s = DRRFairScheduler(base_quantum=1000)
    s.set_tenant_weight("A", 1)
    s.set_tenant_weight("B", 1)
    s.enqueue(LLMRequest("a1", "A", 100))
    s.enqueue(LLMRequest("b1", "B", 100))
    assert s.dequeue().req_id == "a1"
    s.set_tenant_weight("A", 3)  # 下一轮生效
    s.enqueue(LLMRequest("a2", "A", 100))
    s.enqueue(LLMRequest("b2", "B", 100))
    got = [s.dequeue(), s.dequeue(), s.dequeue()]
    assert all(r is not None for r in got)
    assert {r.req_id for r in got} == {"a2", "b2", "b1"}


def test_mixed_request_sizes_share_tokens_fairly():
    s = DRRFairScheduler(base_quantum=1000)
    # A 每条 1000 token，B 每条 100 token：按 token 公平，B 应获得约 10 倍请求数
    for i in range(10):
        s.enqueue(LLMRequest(f"a{i}", "A", 1000))
    for i in range(100):
        s.enqueue(LLMRequest(f"b{i}", "B", 100))
    counts = {"A": 0, "B": 0}
    while True:
        r = s.dequeue()
        if r is None:
            break
        counts[r.tenant_id] += 1
    assert counts == {"A": 10, "B": 100}
    # 前 20 个被服务的请求中，A 不应连续霸占全部（小请求穿插）
    s2 = DRRFairScheduler(base_quantum=1000)
    for i in range(10):
        s2.enqueue(LLMRequest(f"a{i}", "A", 1000))
    for i in range(100):
        s2.enqueue(LLMRequest(f"b{i}", "B", 100))
    first20 = [s2.dequeue().tenant_id for _ in range(20)]
    assert first20.count("A") <= 3
    assert first20.count("B") >= 17