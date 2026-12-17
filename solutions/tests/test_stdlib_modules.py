# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

import asyncio
import time
import pytest

from solutions.agt.agt_014_taint_gateway import (
    RiskLevel,
    SecurityInterventionRequired,
    SessionSecurityContext,
    TaintAwareToolGateway,
)
from solutions.cod.cod_004_bpe_tokenizer import SimpleBPETokenizer
from solutions.conc.conc_001_async_tool_executor import TaskNode, execute_dag
from solutions.conc.conc_009_singleflight_cache import AsyncSingleflightLRUCache
from solutions.emb.emb_009_sensor_sync import (
    CameraFrame,
    IMUSample,
    SPSCRingBuffer,
    SensorTimeSynchronizer,
)


def test_bpe_tokenizer_roundtrip_and_empty():
    tok = SimpleBPETokenizer()
    corpus = "low lower newest widest 机器学习 🤖 low low"
    tok.train(corpus, vocab_size=270)

    assert tok.encode("") == []
    assert tok.decode([]) == ""

    sample = "low newer 🤖 机器学习"
    ids = tok.encode(sample)
    assert len(ids) < len(sample.encode("utf-8"))
    assert tok.decode(ids) == sample


def test_taint_gateway_blocks_tampered_args_and_replay():
    gw = TaintAwareToolGateway()
    sent = []

    gw.register("read_mail", lambda src: f"body from {src}", RiskLevel.EXTERNAL_READ)
    gw.register(
        "send_mail",
        lambda to, body: sent.append((to, body)) or "ok",
        RiskLevel.SENSITIVE_WRITE,
    )

    # Clean session can invoke sensitive write directly
    clean_ctx = SessionSecurityContext(user_id="u1")
    assert gw.execute(clean_ctx, "send_mail", {"to": "a@ok.com", "body": "hi"}) == "ok"

    # Reading external source taints context
    gw.execute(clean_ctx, "read_mail", {"src": "external"})
    assert clean_ctx.is_tainted is True

    # Tainted write requires step-up approval bound to exact canonical args
    with pytest.raises(SecurityInterventionRequired) as exc_info:
        gw.execute(clean_ctx, "send_mail", {"to": "attacker@evil.com", "body": "secret"})

    # Approving a different target does NOT authorize attacker@evil.com
    approved_fp = gw._fingerprint("send_mail", {"to": "boss@ok.com", "body": "summary"})
    clean_ctx.step_up_approvals.add(approved_fp)
    with pytest.raises(SecurityInterventionRequired):
        gw.execute(clean_ctx, "send_mail", {"to": "attacker@evil.com", "body": "secret"})

    # Exact approved call succeeds once, then cannot be replayed
    assert gw.execute(clean_ctx, "send_mail", {"to": "boss@ok.com", "body": "summary"}) == "ok"
    with pytest.raises(SecurityInterventionRequired):
        gw.execute(clean_ctx, "send_mail", {"to": "boss@ok.com", "body": "summary"})
    assert exc_info.value.action_fingerprint.startswith("send_mail:")


def test_spsc_ring_buffer_and_sensor_sync():
    buf = SPSCRingBuffer[int](capacity=3)
    assert buf.pop() is None
    assert buf.push(1) and buf.push(2) and buf.push(3)
    assert buf.push(4) is False  # full
    assert [buf.pop(), buf.pop()] == [1, 2]
    assert buf.push(4) and buf.push(5)
    assert [buf.pop(), buf.pop(), buf.pop(), buf.pop()] == [3, 4, 5, None]

    sync = SensorTimeSynchronizer(max_imu_history=10, max_sync_gap_us=20_000)
    sync.push_imu(IMUSample(ts_us=10_000, accel=(0.0, 0.0, 9.8), gyro=(0.0, 0.0, 0.0)))
    sync.push_imu(IMUSample(ts_us=5_000, accel=(9.0, 9.0, 9.0), gyro=(9.0, 9.0, 9.0)))  # out-of-order dropped
    sync.push_imu(IMUSample(ts_us=20_000, accel=(2.0, 4.0, 9.8), gyro=(1.0, 2.0, 3.0)))

    # Midpoint interpolation
    mid = sync.sync_camera_with_imu(CameraFrame(ts_us=15_000, frame_id=1))
    assert mid is not None
    assert mid.accel == pytest.approx((1.0, 2.0, 9.8))
    assert mid.gyro == pytest.approx((0.5, 1.0, 1.5))

    # Too early / too late
    assert sync.sync_camera_with_imu(CameraFrame(ts_us=25_000, frame_id=2)) is None
    assert sync.sync_camera_with_imu(CameraFrame(ts_us=1_000, frame_id=3)) is None

    # Gap larger than max_sync_gap_us -> rejected
    sync.push_imu(IMUSample(ts_us=60_000, accel=(0.0, 0.0, 9.8), gyro=(0.0, 0.0, 0.0)))
    assert sync.sync_camera_with_imu(CameraFrame(ts_us=40_000, frame_id=4)) is None


def test_async_dag_executor_concurrency_and_cascade_skip():
    async def run():
        active = 0
        peak = 0

        async def ok_task(val):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return val

        async def fail_task(_):
            await asyncio.sleep(0.005)
            raise RuntimeError("boom")

        nodes = [
            TaskNode("A", "tool_ok", lambda _: ok_task(1)),
            TaskNode("B", "tool_ok", lambda _: ok_task(2)),
            TaskNode("C", "tool_ok", lambda deps: ok_task(deps["A"] + deps["B"]), deps=["A", "B"]),
            TaskNode("D", "tool_bad", fail_task),
            TaskNode("E", "tool_ok", lambda deps: ok_task(deps["D"]), deps=["D"]),
        ]
        res = await execute_dag(nodes, max_concurrency=2)
        assert peak <= 2
        assert res["C"] == {"status": "OK", "data": 3}
        assert res["D"]["status"] == "ERROR"
        assert res["E"]["status"] == "SKIPPED"

    asyncio.run(run())


def test_singleflight_cache_shield_and_lru_ttl():
    async def run():
        cache = AsyncSingleflightLRUCache(capacity=2, ttl_seconds=0.1)
        calls = 0

        async def slow_loader(key: str):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.04)
            return f"val:{key}"

        # 5 concurrent waiters collapse into 1 loader call, and cancelling 1 does not kill others
        t_cancel = asyncio.create_task(cache.get_or_load("k1", slow_loader))
        t_keep = [asyncio.create_task(cache.get_or_load("k1", slow_loader)) for _ in range(4)]
        await asyncio.sleep(0.005)
        t_cancel.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_cancel

        results = await asyncio.gather(*t_keep)
        assert calls == 1
        assert results == ["val:k1"] * 4

        # LRU eviction check (capacity=2)
        await cache.get_or_load("k2", slow_loader)
        await cache.get_or_load("k1", slow_loader)  # refresh k1
        await cache.get_or_load("k3", slow_loader)  # should evict k2, keep k1
        assert "k2" not in cache._cache
        assert "k1" in cache._cache

        # TTL expiration check
        await asyncio.sleep(0.12)
        await cache.get_or_load("k1", slow_loader)
        assert calls == 4

        # Error cleans inflight and propagates
        async def failing_loader(_):
            await asyncio.sleep(0.01)
            raise ValueError("upstream down")

        with pytest.raises(ValueError, match="upstream down"):
            await cache.get_or_load("k_err", failing_loader)
        assert "k_err" not in cache._inflight

    asyncio.run(run())
