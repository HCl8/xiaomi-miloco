"""NSFW 打分配置：热读 ``settings.perception.engine.nsfw``。

与 ``perception/engine/omni/crop_enhance.py`` 同款热读模式：每窗从 settings 字典取值，
改 config.json 后下一次感知窗口生效（``get_settings`` 自身有进程级缓存，改文件仍以
admin/CLI 的 reset 为准）。坏配置一律退默认，绝不让打分配置拖垮感知主链。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NsfwConfig:
    """NSFW 打分运行时配置。

    代码默认 ``enabled=False`` 是 fail-safe：只有随包 ``settings.yaml`` 或 config.json
    显式打开才跑。正常安装会继承 settings.yaml 的 ``true``，因此开箱即启用。
    """

    enabled: bool = False
    # 只用于「是否 NSFW」标记与角标配色，不触发任何动作（本期只展示分数）。
    threshold: float = 0.80
    # 人像正方形裁剪的每边扩边比例：边长 = max(w,h) * (1 + 2*expand_ratio)。
    expand_ratio: float = 0.25
    max_persons: int = 5
    min_crop_px: int = 64
    # ViT-tiny 单张推理的 intra-op 线程数；多机位并发时别让每路都吃满核。
    num_threads: int = 2
    # 超过此年龄的分数在 UI 上标记 stale（Gate 不通过时分数会一直留着）。
    stale_after_ms: int = 15000
    # ── 直播页 3fps 实时采样（仅在有前端轮询时运行）──
    live_enabled: bool = True
    live_fps: int = 3
    # 最后一次前端请求后继续采样的时间；关页/断网后自动停。
    live_ttl_sec: int = 30
    # 实时路径每帧最多裁剪几个人；多人时按面积取前 N 个控 CPU。
    live_max_persons: int = 3


def _bool_or(raw: object, default: bool) -> bool:
    # bool 是 int 子类；只认真 bool，免得 yaml 里 "false" 字符串被当 truthy。
    return raw if isinstance(raw, bool) else default


def _float_or(raw: object, default: float, lo: float, hi: float) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    return min(hi, max(lo, float(raw)))


def _int_or(raw: object, default: int, lo: int, hi: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return default
    return min(hi, max(lo, raw))


def nsfw_config_from_settings() -> NsfwConfig:
    """热读 ``perception.engine.nsfw``，逐字段校验并 clamp。"""
    try:
        from miloco.config import get_settings

        raw = get_settings().perception.engine.get("nsfw", {}) or {}
    except Exception:  # noqa: BLE001 — settings 不可用时退默认（关闭）
        return NsfwConfig()
    if not isinstance(raw, dict):
        logger.warning(
            "event=nsfw_config_bad reason=not_mapping raw=%r 退默认(关闭)", raw
        )
        return NsfwConfig()
    return NsfwConfig(
        enabled=_bool_or(raw.get("enabled"), False),
        threshold=_float_or(raw.get("threshold"), 0.80, 0.0, 1.0),
        expand_ratio=_float_or(raw.get("expand_ratio"), 0.25, 0.0, 2.0),
        max_persons=_int_or(raw.get("max_persons"), 5, 0, 20),
        min_crop_px=_int_or(raw.get("min_crop_px"), 64, 1, 4096),
        num_threads=_int_or(raw.get("num_threads"), 2, 1, 16),
        stale_after_ms=_int_or(raw.get("stale_after_ms"), 15000, 1000, 3_600_000),
        live_enabled=_bool_or(raw.get("live_enabled"), True),
        live_fps=_int_or(raw.get("live_fps"), 3, 1, 10),
        live_ttl_sec=_int_or(raw.get("live_ttl_sec"), 30, 5, 600),
        live_max_persons=_int_or(raw.get("live_max_persons"), 3, 0, 10),
    )
