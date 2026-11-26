"""感知窗口的 NSFW 打分编排（配置 → scorer → 线程内推理 → registry）。"""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

__all__ = ["maybe_score_window"]


async def maybe_score_window(packet: object, device_id: str):
    """对单个感知窗口打分；关闭/模型缺失/异常时返回 ``None``，永不抛给主链。

    推理放 ``asyncio.to_thread``：PipelineProcessor 的 window 循环跑在
    ``perception-infer`` 线程的 event loop 上，不能让 ~30ms/张的 CPU 推理
    阻塞其余机位（多机位 gather 并发）。
    """
    from miloco.perception.nsfw.config import nsfw_config_from_settings

    cfg = nsfw_config_from_settings()
    if not cfg.enabled:
        return None

    # 直播页 3fps 采样在跑时，由它独占该机位的分数；窗口路径让位，避免两边互相覆盖。
    from miloco.perception.nsfw.live import is_live_active

    if is_live_active(device_id):
        return None

    from miloco.perception.nsfw.scorer import get_scorer, model_present

    if not model_present():
        return None
    scorer = get_scorer(num_threads=cfg.num_threads)

    from miloco.perception.nsfw.analyzer import score_window

    try:
        result = await asyncio.to_thread(
            score_window, packet, device_id, cfg, scorer
        )
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — 打分是旁路能力，失败只告警
        logger.warning(
            "event=nsfw_score_failed device_id=%s", device_id, exc_info=True
        )
        return None
    if result is not None:
        from miloco.perception.nsfw import registry

        registry.publish(result)
    return result
