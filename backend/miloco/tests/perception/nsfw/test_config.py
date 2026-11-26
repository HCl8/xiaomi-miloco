"""NSFW 配置热读的类型校验与 clamp。"""

from __future__ import annotations

from types import SimpleNamespace

import miloco.config
from miloco.perception.nsfw.config import NsfwConfig, nsfw_config_from_settings


def _patch(monkeypatch, engine):
    monkeypatch.setattr(
        miloco.config,
        "get_settings",
        lambda: SimpleNamespace(perception=SimpleNamespace(engine=engine)),
    )


def test_defaults_fail_closed(monkeypatch):
    _patch(monkeypatch, {})
    assert nsfw_config_from_settings() == NsfwConfig()
    assert nsfw_config_from_settings().enabled is False


def test_reads_valid_block(monkeypatch):
    _patch(
        monkeypatch,
        {
            "nsfw": {
                "enabled": True,
                "threshold": 0.9,
                "expand_ratio": 0.5,
                "max_persons": 3,
                "min_crop_px": 32,
                "num_threads": 4,
                "stale_after_ms": 5000,
                "live_enabled": False,
                "live_fps": 5,
                "live_ttl_sec": 10,
                "live_max_persons": 2,
            }
        },
    )
    cfg = nsfw_config_from_settings()
    assert cfg.enabled is True
    assert cfg.threshold == 0.9
    assert cfg.expand_ratio == 0.5
    assert cfg.max_persons == 3
    assert cfg.min_crop_px == 32
    assert cfg.num_threads == 4
    assert cfg.stale_after_ms == 5000
    assert cfg.live_enabled is False
    assert cfg.live_fps == 5
    assert cfg.live_ttl_sec == 10
    assert cfg.live_max_persons == 2


def test_bad_mapping_falls_back(monkeypatch):
    _patch(monkeypatch, {"nsfw": "false"})
    assert nsfw_config_from_settings() == NsfwConfig()


def test_string_bool_is_not_truthy(monkeypatch):
    _patch(monkeypatch, {"nsfw": {"enabled": "false"}})
    assert nsfw_config_from_settings().enabled is False


def test_values_clamped_and_wrong_types_ignored(monkeypatch):
    _patch(
        monkeypatch,
        {
            "nsfw": {
                "threshold": 5,
                "expand_ratio": -1,
                "max_persons": -3,
                "min_crop_px": "64",
                "num_threads": 0,
                "stale_after_ms": 0,
            }
        },
    )
    cfg = nsfw_config_from_settings()
    assert cfg.threshold == 1.0
    assert cfg.expand_ratio == 0.0
    assert cfg.max_persons == 0
    assert cfg.min_crop_px == 64  # 字符串不认，退默认
    assert cfg.num_threads == 1
    assert cfg.stale_after_ms == 1000
