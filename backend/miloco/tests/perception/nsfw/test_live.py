"""直播页 3fps 采样的单帧打分逻辑（线程生命周期不测，避免时序 flaky）。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from miloco.perception.nsfw.config import NsfwConfig
from miloco.perception.nsfw.live import sample_once


class FakeScorer:
    def __init__(self, value: float = 0.2):
        self.value = value
        self.inputs: list[np.ndarray] = []

    def score(self, img: np.ndarray) -> float:
        self.inputs.append(img.copy())
        return self.value


class FakeDetector:
    def __init__(self, dets: list[SimpleNamespace]):
        self.dets = dets

    def detect_humans(self, _img):
        return self.dets


def _det(x1, y1, x2, y2) -> SimpleNamespace:
    return SimpleNamespace(
        x=x1, y=y1, w=x2 - x1, h=y2 - y1, xyxy=(x1, y1, x2, y2)
    )


def _cfg(**kw) -> NsfwConfig:
    base = dict(
        enabled=True,
        expand_ratio=0.0,
        min_crop_px=1,
        live_max_persons=3,
    )
    base.update(kw)
    return NsfwConfig(**base)


def test_no_frame_returns_none():
    assert sample_once("cam", None, _cfg(), FakeScorer(), None) is None
    assert sample_once("cam", np.zeros((0, 0, 3), np.uint8), _cfg(), FakeScorer(), None) is None


def test_full_frame_only_without_detector():
    frame = np.full((100, 100, 3), 7, dtype=np.uint8)
    out = sample_once("cam", frame, _cfg(), FakeScorer(0.4), None)
    assert out is not None
    assert out.source == "live"
    assert out.frame_index == -1
    assert out.full_score == 0.4
    assert out.persons == ()


def test_person_crops_capped_by_area():
    frame = np.full((200, 200, 3), 1, dtype=np.uint8)
    dets = [_det(0, 0, 20, 20), _det(50, 50, 150, 150), _det(10, 10, 50, 50)]
    scorer = FakeScorer(0.9)
    out = sample_once("cam", frame, _cfg(live_max_persons=1), scorer, FakeDetector(dets))
    assert out is not None
    assert len(out.persons) == 1
    # 面积最大的 100x100 框
    assert out.persons[0].crop_xyxy == (50, 50, 150, 150)
    assert out.persons[0].track_id == 0
    assert out.person_max_score == 0.9
    # 全幅 1 次 + 人像 1 次
    assert len(scorer.inputs) == 2


def test_detector_failure_keeps_full_score():
    frame = np.full((100, 100, 3), 1, dtype=np.uint8)

    class Boom:
        def detect_humans(self, _img):
            raise RuntimeError("boom")

    out = sample_once("cam", frame, _cfg(), FakeScorer(0.3), Boom())
    assert out is not None
    assert out.full_score == 0.3
    assert out.persons == ()


def test_small_crop_skipped():
    frame = np.full((100, 100, 3), 1, dtype=np.uint8)
    out = sample_once(
        "cam",
        frame,
        _cfg(min_crop_px=64),
        FakeScorer(0.1),
        FakeDetector([_det(0, 0, 10, 10)]),
    )
    assert out is not None
    assert out.persons == ()
