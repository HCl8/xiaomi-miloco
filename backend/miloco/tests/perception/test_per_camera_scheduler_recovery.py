# Copyright (C) 2025 Xiaomi Corporation
# This software may be used and distributed according to the terms of the Xiaomi Miloco License Agreement.

"""按相机调度的自愈回归。

2026-12-07 mac 事故:窗口超时只 settle 等待方,推理任务不取消;任务永不返回时
``_running`` 里的槽位永久占用,相机重连后也不恢复。本文件锁定三条:
- 超时会取消任务并让出槽位;
- 重连换 generation 时重置窗口水位(流时间戳回退也能继续消费);
- 软停排空有界,不会让 deactivate/delete 的请求永久挂住。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from miloco.perception.inference_admission import (
    InferenceAdmission,
    InferenceDrainDeferred,
)
from miloco.perception.per_camera_scheduler import PerCameraScheduler
from miloco.perception.processor import PipelineProcessor
from miloco.perception.runner import PerceptionRunner
from miloco.perception.schema import CameraConnection, DeviceData
from miloco.perception.service import PerceptionService
from miloco.perception.types import PerceptionDevice

_DID = "cam-1"


def _window(end_ms: int) -> DeviceData:
    return DeviceData(
        meta=PerceptionDevice(did=_DID, name="相机", device_type="camera"),
        window_end_ms=end_ms,
    )


def _adapter(connection: CameraConnection, windows: list[DeviceData]) -> MagicMock:
    adapter = MagicMock()
    adapter.ready_connections.return_value = [connection]
    adapter.take_ready_window.side_effect = windows
    adapter.is_current_connection.return_value = True
    return adapter


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0)


async def test_timeout_cancels_hung_inference_and_releases_slot():
    connection = CameraConnection(_DID, 1)
    adapter = _adapter(connection, [_window(1_000), _window(2_000)])
    admission = InferenceAdmission()
    wake = asyncio.Event()
    admitted: list[int] = []
    cancelled = asyncio.Event()

    async def infer(window, can_publish, rules, wait_for_peers):
        admitted.append(window.window_end_ms)
        if len(admitted) == 1:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    scheduler = PerCameraScheduler(
        adapter, admission, infer, wake.set, capacity=1, timeout_s=0.05,
    )

    scheduler.schedule_ready(([], []))
    await _wait_until(lambda: cancelled.is_set())
    await _wait_until(lambda: admission.idle and not scheduler._running)

    # 槽位收回后,同一相机的新窗必须能再次被调度。
    scheduler.schedule_ready(([], []))
    await _wait_until(lambda: len(admitted) == 2)

    assert admitted == [1_000, 2_000]


async def test_reconnect_resets_window_high_watermark():
    # 重连后新流的 window_end_ms 可能小于重连前的水位;换 generation 必须放行。
    adapter = _adapter(CameraConnection(_DID, 1), [_window(2_000), _window(1_000)])
    admitted: list[int] = []

    async def infer(window, can_publish, rules, wait_for_peers):
        admitted.append(window.window_end_ms)

    scheduler = PerCameraScheduler(
        adapter, InferenceAdmission(), infer, lambda: None, capacity=1, timeout_s=10,
    )

    scheduler.schedule_ready(([], []))
    await _wait_until(lambda: not scheduler._running)

    adapter.ready_connections.return_value = [CameraConnection(_DID, 2)]
    scheduler.schedule_ready(([], []))
    await _wait_until(lambda: not scheduler._running)

    assert admitted == [2_000, 1_000]


async def test_soft_stop_drain_is_bounded(monkeypatch):
    processor = PipelineProcessor.__new__(PipelineProcessor)
    processor._inference_admission = InferenceAdmission()
    processor.stop_to_unconfigured = AsyncMock()
    service = PerceptionService(
        MagicMock(), processor, PerceptionRunner.__new__(PerceptionRunner),
        MagicMock(), MagicMock(),
    )
    monkeypatch.setattr(
        "miloco.perception.service._SOFT_STOP_DRAIN_TIMEOUT_S", 0.05,
    )

    release = asyncio.Event()
    owner = processor._inference_admission.start(release.wait)
    try:
        with pytest.raises(InferenceDrainDeferred):
            async with asyncio.timeout(1):
                await service.stop_to_unconfigured()
        # 排空没成功就不能关引擎。
        processor.stop_to_unconfigured.assert_not_awaited()
    finally:
        release.set()
        await owner
