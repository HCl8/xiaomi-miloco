"""窗口级 NSFW 打分：全幅 + 人像裁剪两条路径。

输入是 ``IdentityPacket``（感知窗口 identity 阶段的产物）：

- ``all_frames``：本窗下采样后的 BGR 帧；
- ``per_frame_track_boxes``：与 ``all_frames`` **同序同长**的逐帧人体框
  ``{track_id: (x1,y1,x2,y2)}``，只含本帧真实检测到的 track（coasting 已被
  ``tracking_service._track_boxes`` 过滤）。

两条路径都用窗口**最后一帧**：全幅直接打分；人像按框扩成正方形再打分，
避免竖长人像被拉伸变形。只产出数字，不保存任何画面。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from miloco.perception.nsfw.config import NsfwConfig
from miloco.perception.nsfw.scorer import NsfwScorer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PersonScore:
    track_id: int
    # 实际送入模型的裁剪区域（原图像素 xyxy）。
    crop_xyxy: tuple[int, int, int, int]
    score: float


@dataclass(frozen=True)
class WindowNsfwResult:
    device_id: str
    # 窗口结束时刻（snapshot.end_timestamp，毫秒）。
    window_ts_ms: float
    # 本次打分完成时的墙钟（毫秒）。
    scored_at_ms: float
    full_score: float
    persons: tuple[PersonScore, ...]
    elapsed_ms: float
    frame_index: int
    # "window" = 感知窗口顺带打分；"live" = 直播页打开时的 3fps 采样。
    source: str = "window"

    @property
    def person_max_score(self) -> float | None:
        if not self.persons:
            return None
        return max(p.score for p in self.persons)


def expand_square_crop(
    box_xyxy: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    expand_ratio: float,
) -> tuple[int, int, int, int] | None:
    """把人体框扩成以其为中心的正方形，并平移到画面内。

    边长 = ``max(w,h) * (1 + 2*expand_ratio)``（``expand_ratio`` 是每边扩边比例），
    上限受画面短边约束。框非法或裁出空区域时返回 ``None``。
    """
    x1, y1, x2, y2 = (int(v) for v in box_xyxy)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0 or frame_w <= 0 or frame_h <= 0:
        return None
    # 与画面完全不相交的框（理论上不会出现）不裁：否则会裁出一块纯背景去打分。
    if x2 <= 0 or y2 <= 0 or x1 >= frame_w or y1 >= frame_h:
        return None
    side = max(bw, bh) * (1.0 + 2.0 * max(0.0, expand_ratio))
    side = min(side, float(frame_w), float(frame_h))
    side_i = max(1, int(round(side)))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    nx1 = int(round(cx - side_i / 2.0))
    ny1 = int(round(cy - side_i / 2.0))
    # 先平移进画面，再截断；先截断会让框在贴边时不对称、偏出人脸。
    nx1 = min(max(0, nx1), max(0, frame_w - side_i))
    ny1 = min(max(0, ny1), max(0, frame_h - side_i))
    nx2 = min(frame_w, nx1 + side_i)
    ny2 = min(frame_h, ny1 + side_i)
    if nx2 - nx1 <= 0 or ny2 - ny1 <= 0:
        return None
    return nx1, ny1, nx2, ny2


def score_window(
    packet: object,
    device_id: str,
    cfg: NsfwConfig,
    scorer: NsfwScorer,
) -> WindowNsfwResult | None:
    """对一个感知窗口打分；无帧（纯音频窗口）返回 ``None``。

    ``packet`` 用 duck typing 取 ``all_frames`` / ``per_frame_track_boxes`` /
    ``timestamp``，避免本模块 import 引擎类型造成循环依赖。
    """
    started = time.monotonic()
    frames: list[npt.NDArray[np.uint8]] = list(
        getattr(packet, "all_frames", None) or []
    )
    if not frames:
        return None
    idx = len(frames) - 1
    frame = frames[idx]
    if frame is None or getattr(frame, "size", 0) == 0:
        return None

    full_score = scorer.score(frame)

    persons: list[PersonScore] = []
    per_frame_boxes = getattr(packet, "per_frame_track_boxes", None) or []
    if len(per_frame_boxes) != len(frames):
        # 长度不符时宁缺勿错：不拿错位的框去裁当前帧（同 _downsample_for_omni 的守卫）。
        if per_frame_boxes:
            logger.warning(
                "event=nsfw_boxes_len_mismatch n_frames=%d n_boxes=%d 跳过人像打分",
                len(frames),
                len(per_frame_boxes),
            )
    else:
        boxes = per_frame_boxes[idx] or {}
        if boxes:
            h, w = frame.shape[:2]
            ranked = sorted(
                boxes.items(),
                key=lambda kv: max(0, kv[1][2] - kv[1][0])
                * max(0, kv[1][3] - kv[1][1]),
                reverse=True,
            )
            for track_id, box in ranked[: max(0, cfg.max_persons)]:
                crop = expand_square_crop(tuple(box), w, h, cfg.expand_ratio)
                if crop is None:
                    continue
                cx1, cy1, cx2, cy2 = crop
                if min(cx2 - cx1, cy2 - cy1) < cfg.min_crop_px:
                    continue
                sub = frame[cy1:cy2, cx1:cx2]
                if sub.size == 0:
                    continue
                try:
                    score = scorer.score(sub)
                except Exception:  # noqa: BLE001 — 单个 crop 失败不拖垮整窗
                    logger.warning(
                        "event=nsfw_person_crop_failed device_id=%s track_id=%s",
                        device_id,
                        track_id,
                        exc_info=True,
                    )
                    continue
                persons.append(
                    PersonScore(track_id=int(track_id), crop_xyxy=crop, score=score)
                )

    return WindowNsfwResult(
        device_id=device_id,
        window_ts_ms=float(getattr(packet, "timestamp", 0.0) or 0.0),
        scored_at_ms=time.time() * 1000.0,
        full_score=float(full_score),
        persons=tuple(persons),
        elapsed_ms=(time.monotonic() - started) * 1000.0,
        frame_index=idx,
    )
