"""直播页 3fps NSFW 实时采样。

触发模型与感知窗口解耦：``/api/perception/nsfw/latest?live=1`` 每次请求 touch
一次，后台线程按 ``live_fps`` 取该机位**最近一帧解码图**（与感知流水线共享解码），
跑全幅 + 人像两条路径；最后一个请求后 ``live_ttl_sec`` 秒没有新请求，线程自行退出。

这样页面上能看到 3fps 左右的分数变化，而没人看直播时零额外 CPU。
采样线程只写 registry，不改动感知主链；Gate/感知窗口的打分在 live 活跃时自动跳过，
避免两边同时写同一机位。
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from miloco.perception.nsfw.analyzer import (
    PersonScore,
    WindowNsfwResult,
    expand_square_crop,
)
from miloco.perception.nsfw.config import NsfwConfig
from miloco.perception.nsfw.registry import publish
from miloco.perception.nsfw.scorer import NsfwScorer, get_scorer

logger = logging.getLogger(__name__)

_MAX_SAMPLERS = 8

_samplers: dict[str, "LiveNsfwSampler"] = {}
_samplers_lock = threading.Lock()

_detector = None
_detector_failed = False
_detector_lock = threading.Lock()


def _resolve_detector_path() -> Path | None:
    candidates: list[Path] = []
    try:
        from miloco.config import get_settings

        candidates.append(get_settings().directories.models_dir / "det_4C.onnx")
    except Exception:  # noqa: BLE001
        pass
    # nsfw/live.py → parent.parent 是 perception/
    candidates.append(Path(__file__).resolve().parent.parent / "models" / "det_4C.onnx")
    for path in candidates:
        if path.is_file():
            return path
    return None


def get_person_detector():
    """直播采样专用的人体检测器（进程内单例，与感知 tracker 的实例互不影响）。

    只做无状态 detect_humans；ORT session 的 run 本身线程安全。
    """
    global _detector, _detector_failed
    if _detector is not None:
        return _detector
    with _detector_lock:
        if _detector is not None:
            return _detector
        if _detector_failed:
            return None
        path = _resolve_detector_path()
        if path is None:
            _detector_failed = True
            logger.warning(
                "event=nsfw_live_detector_missing file=det_4C.onnx 人像路径停用"
            )
            return None
        try:
            from miloco.perception.engine.identity.tracker.detector import Detector

            _detector = Detector(
                model_path=str(path), conf_threshold=0.4, use_gpu=False
            )
        except Exception:  # noqa: BLE001
            _detector_failed = True
            logger.warning(
                "event=nsfw_live_detector_failed path=%s 人像路径停用",
                path,
                exc_info=True,
            )
            return None
        logger.info("event=nsfw_live_detector_ready path=%s", path)
        return _detector


def sample_once(
    device_id: str,
    frame: npt.NDArray[np.uint8] | None,
    cfg: NsfwConfig,
    scorer: NsfwScorer,
    detector: Any | None,
) -> WindowNsfwResult | None:
    """对一帧做全幅 + 人像打分（纯函数，便于单测）。"""
    if frame is None or frame.size == 0:
        return None
    started = time.monotonic()
    full_score = scorer.score(frame)

    persons: list[PersonScore] = []
    if detector is not None and cfg.live_max_persons > 0:
        h, w = frame.shape[:2]
        try:
            detections = list(detector.detect_humans(frame))
        except Exception:  # noqa: BLE001 — 检测失败只丢人像路径
            detections = []
            logger.warning(
                "event=nsfw_live_detect_failed device_id=%s", device_id, exc_info=True
            )
        detections.sort(key=lambda d: max(0, d.w) * max(0, d.h), reverse=True)
        for idx, det in enumerate(detections[: cfg.live_max_persons]):
            crop = expand_square_crop(tuple(det.xyxy), w, h, cfg.expand_ratio)
            if crop is None:
                continue
            x1, y1, x2, y2 = crop
            if min(x2 - x1, y2 - y1) < cfg.min_crop_px:
                continue
            try:
                score = scorer.score(frame[y1:y2, x1:x2])
            except Exception:  # noqa: BLE001
                logger.warning(
                    "event=nsfw_live_crop_failed device_id=%s idx=%s",
                    device_id,
                    idx,
                    exc_info=True,
                )
                continue
            persons.append(
                PersonScore(track_id=idx, crop_xyxy=crop, score=float(score))
            )

    now_ms = time.time() * 1000.0
    return WindowNsfwResult(
        device_id=device_id,
        window_ts_ms=now_ms,
        scored_at_ms=now_ms,
        full_score=float(full_score),
        persons=tuple(persons),
        elapsed_ms=(time.monotonic() - started) * 1000.0,
        frame_index=-1,
        source="live",
    )


class LiveNsfwSampler(threading.Thread):
    """单机位采样线程；TTL 内没有 touch 就自行退出。"""

    def __init__(self, device_id: str, cfg: NsfwConfig, frame_provider):
        super().__init__(daemon=True, name=f"nsfw-live-{device_id}")
        self.device_id = device_id
        self._cfg = cfg
        self._frame_provider = frame_provider
        self._last_touch = time.monotonic()
        self._stop = threading.Event()

    def touch(self) -> None:
        self._last_touch = time.monotonic()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        interval = 1.0 / max(1, self._cfg.live_fps)
        scorer = get_scorer(num_threads=self._cfg.num_threads)
        detector = get_person_detector()
        while not self._stop.is_set():
            if time.monotonic() - self._last_touch > self._cfg.live_ttl_sec:
                break
            started = time.monotonic()
            try:
                frame = self._frame_provider(self.device_id)
                result = sample_once(
                    self.device_id, frame, self._cfg, scorer, detector
                )
                if result is not None:
                    publish(result)
            except Exception:  # noqa: BLE001 — 采样旁路，失败不退出
                logger.warning(
                    "event=nsfw_live_sample_failed device_id=%s",
                    self.device_id,
                    exc_info=True,
                )
            remaining = interval - (time.monotonic() - started)
            if remaining > 0:
                self._stop.wait(remaining)
        _discard_sampler(self)


def ensure_live_sampler(
    device_id: str, cfg: NsfwConfig, frame_provider
) -> bool:
    """确保该机位有采样线程在跑；返回是否可用。每次前端轮询都应调用（会 touch）。"""
    with _samplers_lock:
        existing = _samplers.get(device_id)
        if existing is not None and existing.is_alive():
            existing.touch()
            return True
        # 清掉已退出的槽位
        dead = [did for did, s in _samplers.items() if not s.is_alive()]
        for did in dead:
            _samplers.pop(did, None)
        if len(_samplers) >= _MAX_SAMPLERS:
            logger.warning(
                "event=nsfw_live_sampler_cap reached=%d device_id=%s 拒绝新采样",
                _MAX_SAMPLERS,
                device_id,
            )
            return False
        sampler = LiveNsfwSampler(device_id, cfg, frame_provider)
        _samplers[device_id] = sampler
        sampler.start()
        return True


def is_live_active(device_id: str) -> bool:
    with _samplers_lock:
        sampler = _samplers.get(device_id)
        return sampler is not None and sampler.is_alive()


def _discard_sampler(sampler: LiveNsfwSampler) -> None:
    with _samplers_lock:
        if _samplers.get(sampler.device_id) is sampler:
            _samplers.pop(sampler.device_id, None)


def stop_all() -> None:
    """测试/关闭用：停掉全部采样线程。"""
    with _samplers_lock:
        samplers = list(_samplers.values())
        _samplers.clear()
    for sampler in samplers:
        sampler.stop()
