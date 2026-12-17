# Copyright (C) 2026 HubertTechLab
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
EMB-009: Lock-Free SPSC Ring Buffer & Sensor Timestamp Synchronizer

Source teardown: ../../questions/EMB/EMB-009_机器人多传感器硬件时间戳对齐与无锁环形队列.md
"""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from typing import Deque, Generic, List, Optional, Tuple, TypeVar

T = TypeVar("T")

class SPSCRingBuffer(Generic[T]):
    """
    固定容量单生产者单消费者无锁环形缓冲区（零动态内存分配，适合实时机器人节点）
    """
    def __init__(self, capacity: int):
        assert capacity >= 2
        self._cap = capacity + 1  # 多留 1 槽区分空与满
        self._buf: List[Optional[T]] = [None] * self._cap
        self._head = 0  # 仅生产者修改
        self._tail = 0  # 仅消费者修改

    def push(self, item: T) -> bool:
        next_head = (self._head + 1) % self._cap
        if next_head == self._tail:
            return False  # 缓冲区已满（背压丢弃或告警）
        self._buf[self._head] = item
        self._head = next_head
        return True

    def pop(self) -> Optional[T]:
        if self._tail == self._head:
            return None  # 缓冲区为空
        item = self._buf[self._tail]
        self._buf[self._tail] = None  # 释放对象引用防泄漏
        self._tail = (self._tail + 1) % self._cap
        return item

@dataclass
class IMUSample:
    ts_us: int          # 硬件微秒时间戳
    accel: Tuple[float, float, float]
    gyro: Tuple[float, float, float]

@dataclass
class CameraFrame:
    ts_us: int          # 相机曝光中点硬件时间戳
    frame_id: int

class SensorTimeSynchronizer:
    def __init__(self, max_imu_history: int = 200, max_sync_gap_us: int = 20_000):
        self._imu_buf: Deque[IMUSample] = deque(maxlen=max_imu_history)
        self._max_sync_gap_us = max_sync_gap_us  # 最大允许插值跨度（20ms，防 IMU 丢包盲插）

    def push_imu(self, sample: IMUSample):
        # 严格保序：丢弃硬件时钟乱序的异常旧包
        if self._imu_buf and sample.ts_us <= self._imu_buf[-1].ts_us:
            return
        self._imu_buf.append(sample)

    def sync_camera_with_imu(self, cam: CameraFrame) -> Optional[IMUSample]:
        """
        为给定相机帧找到两侧紧邻的 IMU 采样点 [t0, t1] 并做精确线性插值；
        若最新 IMU 尚未覆盖 cam.ts_us（相机早到），返回 None 等待下一波 IMU。
        """
        if len(self._imu_buf) < 2:
            return None

        # 如果相机时间戳比最新 IMU 还新，说明 IMU 数据还在路上，需等待
        if cam.ts_us > self._imu_buf[-1].ts_us:
            return None

        # 如果相机帧严重滞后（早于最老缓存 IMU），直接丢弃过期帧
        if cam.ts_us < self._imu_buf[0].ts_us:
            return None

        timestamps = [s.ts_us for s in self._imu_buf]
        idx = bisect_left(timestamps, cam.ts_us)

        if idx < len(self._imu_buf) and self._imu_buf[idx].ts_us == cam.ts_us:
            return self._imu_buf[idx]

        s0 = self._imu_buf[idx - 1]
        s1 = self._imu_buf[idx]

        # 丢包安全门禁：如果中间发生 IMU 严重丢包（间隔超 20ms），拒绝插值防发散
        if (s1.ts_us - s0.ts_us) > self._max_sync_gap_us:
            return None

        alpha = (cam.ts_us - s0.ts_us) / (s1.ts_us - s0.ts_us)
        interp_accel = tuple(
            s0.accel[i] + alpha * (s1.accel[i] - s0.accel[i]) for i in range(3)
        )
        interp_gyro = tuple(
            s0.gyro[i] + alpha * (s1.gyro[i] - s0.gyro[i]) for i in range(3)
        )
        return IMUSample(ts_us=cam.ts_us, accel=interp_accel, gyro=interp_gyro)
