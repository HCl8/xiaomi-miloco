"""NSFW 窗口分析：末帧选择、人像裁剪几何、人数上限、对齐守卫。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from miloco.perception.nsfw.analyzer import expand_square_crop, score_window
from miloco.perception.nsfw.config import NsfwConfig


class RecordingScorer:
    def __init__(self, value: float = 0.2):
        self.value = value
        self.inputs: list[np.ndarray] = []

    def score(self, img: np.ndarray) -> float:
        self.inputs.append(img.copy())
        return self.value


def _frame(h: int, w: int, sentinel: int) -> np.ndarray:
    return np.full((h, w, 3), sentinel, dtype=np.uint8)


def _cfg(**kw) -> NsfwConfig:
    base = dict(enabled=True, threshold=0.8, expand_ratio=0.25, max_persons=5, min_crop_px=1)
    base.update(kw)
    return NsfwConfig(**base)


def _packet(frames, boxes, ts: float = 1234.0) -> SimpleNamespace:
    return SimpleNamespace(
        all_frames=frames, per_frame_track_boxes=boxes, timestamp=ts
    )


def test_full_frame_uses_last_frame():
    frames = [_frame(40, 60, 10), _frame(40, 60, 20)]
    scorer = RecordingScorer(0.3)
    out = score_window(_packet(frames, [{}, {}]), "cam", _cfg(), scorer)
    assert out is not None
    assert int(scorer.inputs[0][0, 0, 0]) == 20
    assert out.full_score == 0.3
    assert out.frame_index == 1


def test_person_crop_is_expanded_square_and_scored():
    frame = _frame(100, 200, 7)
    # 40x60 的框：边长 = 60*(1+2*0.25)=90，中心 (100,50)
    out = score_window(
        _packet([frame], [{3: (80, 20, 120, 80)}]), "cam", _cfg(), RecordingScorer(0.9)
    )
    assert out is not None
    assert len(out.persons) == 1
    p = out.persons[0]
    assert p.track_id == 3
    assert p.crop_xyxy == (55, 5, 145, 95)
    assert p.score == 0.9
    assert out.person_max_score == 0.9


def test_crop_is_shifted_into_frame():
    # 贴左上角的小框：先平移再截断
    assert expand_square_crop((0, 0, 10, 10), 100, 100, 0.5) == (0, 0, 20, 20)


def test_invalid_box_returns_none():
    assert expand_square_crop((10, 10, 10, 20), 100, 100, 0.25) is None
    # 与画面完全不相交的框不裁（避免拿纯背景打分）
    assert expand_square_crop((100, 100, 120, 120), 100, 100, 0.25) is None


def test_person_count_capped_and_largest_first():
    frame = _frame(100, 100, 1)
    boxes = {1: (0, 0, 10, 10), 2: (0, 0, 40, 40), 3: (0, 0, 20, 20)}
    scorer = RecordingScorer(0.1)
    out = score_window(
        _packet([frame], [boxes]), "cam", _cfg(max_persons=1), scorer
    )
    assert out is not None
    assert [p.track_id for p in out.persons] == [2]
    # 全幅 1 次 + 人像 1 次
    assert len(scorer.inputs) == 2


def test_small_crop_skipped():
    frame = _frame(100, 100, 1)
    out = score_window(
        _packet([frame], [{1: (0, 0, 5, 5)}]),
        "cam",
        _cfg(expand_ratio=0.0, min_crop_px=64),
        RecordingScorer(0.1),
    )
    assert out is not None
    assert out.persons == ()
    assert out.person_max_score is None


def test_no_boxes_in_last_frame_means_no_person_score():
    frame = _frame(100, 100, 1)
    out = score_window(
        _packet([frame, frame], [{1: (0, 0, 50, 50)}, {}]),
        "cam",
        _cfg(),
        RecordingScorer(0.4),
    )
    assert out is not None
    assert out.persons == ()
    assert out.person_max_score is None


def test_box_length_mismatch_skips_person_path():
    frame = _frame(100, 100, 1)
    out = score_window(
        _packet([frame, frame], [{1: (0, 0, 50, 50)}]),
        "cam",
        _cfg(),
        RecordingScorer(0.4),
    )
    assert out is not None
    assert out.persons == ()


def test_empty_frames_returns_none():
    assert score_window(_packet([], []), "cam", _cfg(), RecordingScorer()) is None
