"""直播页 did → registry key 候选归一。"""

from __future__ import annotations

from miloco.perception.nsfw.dids import nsfw_key_candidates


def test_synthetic_did_is_exact():
    assert nsfw_key_candidates("cam:ch1", None, 0) == ["cam:ch1"]
    # 同时传 camera_id 时补一个后缀候选，去重后仍以合成 did 优先
    assert nsfw_key_candidates("cam:ch1", "cam", 1) == ["cam:ch1", "cam"]


def test_physical_did_gets_channel_suffix_first():
    assert nsfw_key_candidates(None, "cam", 1) == ["cam:ch1", "cam"]


def test_single_lens_falls_back_to_bare_did():
    assert nsfw_key_candidates("cam", "cam", 0) == ["cam:ch0", "cam"]


def test_empty_returns_empty():
    assert nsfw_key_candidates(None, None, 0) == []
    assert nsfw_key_candidates("", "", 2) == []
