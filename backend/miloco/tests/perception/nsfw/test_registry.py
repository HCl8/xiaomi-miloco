"""进程内 NSFW 最新分数 registry。"""

from __future__ import annotations

import time

import pytest
from miloco.perception.nsfw import registry
from miloco.perception.nsfw.analyzer import PersonScore, WindowNsfwResult


def _result(did: str, score: float = 0.1, *, age_ms: float = 0.0) -> WindowNsfwResult:
    now = time.time() * 1000.0
    return WindowNsfwResult(
        device_id=did,
        window_ts_ms=now - age_ms,
        scored_at_ms=now - age_ms,
        full_score=score,
        persons=(PersonScore(track_id=1, crop_xyxy=(0, 0, 10, 10), score=score + 0.1),),
        elapsed_ms=5.0,
        frame_index=3,
    )


def setup_function():
    registry.clear()


def test_publish_and_get():
    registry.publish(_result("cam-a", 0.2))
    got = registry.get_latest("cam-a")
    assert got is not None
    assert got.full_score == 0.2
    assert got.person_max_score == pytest.approx(0.3)


def test_overwrite_keeps_latest():
    registry.publish(_result("cam-a", 0.1))
    registry.publish(_result("cam-a", 0.9))
    assert registry.get_latest("cam-a").full_score == 0.9


def test_list_sorted_and_clear():
    registry.publish(_result("cam-b", 0.1))
    registry.publish(_result("cam-a", 0.2))
    assert [r.device_id for r in registry.list_latest()] == ["cam-a", "cam-b"]
    registry.clear("cam-a")
    assert registry.get_latest("cam-a") is None
    registry.clear()
    assert registry.list_latest() == []


def test_old_entries_pruned():
    registry.publish(_result("cam-old", 0.5, age_ms=7 * 3600 * 1000))
    assert registry.get_latest("cam-old") is None
    assert registry.list_latest() == []
