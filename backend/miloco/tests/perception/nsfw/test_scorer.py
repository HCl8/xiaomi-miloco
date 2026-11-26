"""NSFW scorer 预处理 / softmax / 输出语义。"""

from __future__ import annotations

import numpy as np
import pytest
from miloco.perception.nsfw.scorer import (
    INPUT_SIDE,
    NsfwScorer,
    _preprocess,
    _softmax,
)


class FakeSession:
    def __init__(self, logits):
        self.logits = logits
        self.feeds: list[np.ndarray] = []

    def run(self, output_names, feed):
        self.feeds.append(feed["pixel_values"])
        return [np.asarray(self.logits, dtype=np.float32)]


def test_preprocess_shape_and_scale():
    white = _preprocess(np.full((48, 64, 3), 255, dtype=np.uint8))
    assert white.shape == (1, 3, INPUT_SIDE, INPUT_SIDE)
    assert white.dtype == np.float32
    assert np.allclose(white, 1.0)

    black = _preprocess(np.zeros((10, 10, 3), dtype=np.uint8))
    assert np.allclose(black, -1.0)


def test_preprocess_converts_bgr_to_rgb():
    # BGR (0,0,255) 是红色；转 RGB 后第 0 通道应为 1，其余为 -1。
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    img[..., 2] = 255
    x = _preprocess(img)
    assert np.allclose(x[0, 0], 1.0)
    assert np.allclose(x[0, 1], -1.0)
    assert np.allclose(x[0, 2], -1.0)


def test_softmax_is_probability():
    probs = _softmax(np.array([0.0, 0.0], dtype=np.float32))
    assert np.allclose(probs, [0.5, 0.5])


def test_score_uses_index_zero_as_nsfw():
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    nsfw = NsfwScorer(session=FakeSession([100.0, 0.0]))
    sfw = NsfwScorer(session=FakeSession([0.0, 100.0]))
    assert nsfw.score(img) > 0.99
    assert sfw.score(img) < 0.01
    # FakeSession 返回的就是 1-D [2]，覆盖 shape 兼容分支
    assert isinstance(nsfw.score(img), float)


def test_non_finite_logits_raise():
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    scorer = NsfwScorer(session=FakeSession([np.nan, 0.0]))
    with pytest.raises(ValueError):
        scorer.score(img)


def test_missing_model_disables_scorer():
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    scorer = NsfwScorer(model_path="/nonexistent/nsfw.onnx")
    with pytest.raises(RuntimeError):
        scorer.score(img)
