"""进程内「每机位最新一次 NSFW 分数」。

只存数字和 bbox，不存画面。API 进程与推理线程在同一进程（``main.py`` 拒绝多
worker，推理跑在 ``InferenceWorker`` 线程），因此路由可直接读。
先例：``perception/omni_probe_registry.py``。
"""

from __future__ import annotations

import threading
import time

from miloco.perception.nsfw.analyzer import WindowNsfwResult

_latest: dict[str, WindowNsfwResult] = {}
_lock = threading.Lock()

# 机位被移除/换名后条目不会有人来覆盖，按年龄清掉，避免字典无界增长。
_TTL_MS = 6 * 3600 * 1000


def _prune_locked(now_ms: float) -> None:
    stale = [did for did, r in _latest.items() if now_ms - r.scored_at_ms > _TTL_MS]
    for did in stale:
        _latest.pop(did, None)


def publish(result: WindowNsfwResult) -> None:
    now_ms = time.time() * 1000.0
    with _lock:
        _latest[result.device_id] = result
        _prune_locked(now_ms)


def get_latest(device_id: str) -> WindowNsfwResult | None:
    with _lock:
        _prune_locked(time.time() * 1000.0)
        return _latest.get(device_id)


def list_latest() -> list[WindowNsfwResult]:
    with _lock:
        _prune_locked(time.time() * 1000.0)
        return sorted(_latest.values(), key=lambda r: r.device_id)


def clear(device_id: str | None = None) -> None:
    with _lock:
        if device_id is None:
            _latest.clear()
        else:
            _latest.pop(device_id, None)
