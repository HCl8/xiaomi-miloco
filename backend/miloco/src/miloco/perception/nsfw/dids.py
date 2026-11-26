"""直播页 did → registry 合成 did 的候选归一（纯函数，便于单测）。"""

from __future__ import annotations


def nsfw_key_candidates(
    device_id: str | None, camera_id: str | None, channel: int
) -> list[str]:
    """按优先级返回 registry key 候选。

    registry 的 key 是 ``snapshot.device.did``：单摄裸 did、多摄 ``{did}:ch{n}``。
    直播页有两种来源：选择器模式给合成 did（精确命中）；embedded 模式给 URL 里的
    物理 did + channel（需要补 ``:chN``）。裸 did 先试带通道后缀，再回退裸 did
    （兼容单摄 + 误带 channel 的情况）。
    """
    out: list[str] = []
    for raw in (device_id, camera_id):
        if not raw:
            continue
        if ":ch" in raw:
            out.append(raw)
        else:
            out.append(f"{raw}:ch{int(channel)}")
            out.append(raw)
    deduped: list[str] = []
    for key in out:
        if key not in deduped:
            deduped.append(key)
    return deduped
