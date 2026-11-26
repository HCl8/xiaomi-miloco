"""全局测试兜底：关闭感知窗口的 NSFW 打分。

``settings.yaml`` 默认 ``perception.engine.nsfw.enabled: true``，且仓库内自带模型，
不拦的话任何走 ``run_batch_pipeline`` 的单测都会跑真实 ONNX 推理（慢且依赖模型）。
需要测打分的用例直接调 analyzer/scorer，或自行覆盖本 fixture。
"""

import pytest


@pytest.fixture(autouse=True)
def _disable_nsfw_scoring(monkeypatch):
    try:
        from miloco.perception.nsfw import service
    except Exception:  # noqa: BLE001 — import 失败时无需拦截
        return

    async def _noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(service, "maybe_score_window", _noop)
