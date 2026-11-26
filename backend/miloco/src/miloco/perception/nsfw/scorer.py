"""NSFW 分类器（ONNX Runtime, 本地 CPU EP）。

模型：``nsfw_vit_tiny_384_int8.onnx``（6.7MB, ViT-tiny, Apache-2.0）。
输入 ``pixel_values [1,3,384,384]`` float32 RGB NCHW, ``(x/255-0.5)/0.5``；
输出 ``logits [1,2]``，label 顺序 ``[NSFW, SFW]``，softmax 后 index 0 为 P(NSFW)。

设计：
- session 懒建、进程内单例；多个机位并发调用时用锁保护初始化，推理本身由
  ONNX Runtime 保证线程安全。
- 模型缺失只告警一次并让能力停用，绝不抛到感知主链。
- ``session`` 可注入，单测不需要真实模型。
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

MODEL_FILENAME = "nsfw_vit_tiny_384_int8.onnx"
INPUT_SIDE = 384
_INPUT_NAME = "pixel_values"
# logits 顺序 [NSFW, SFW]（见上游模型卡）。
_NSFW_INDEX = 0
_DEFAULT_NUM_THREADS = 2

_scorer: "NsfwScorer | None" = None
_scorer_lock = threading.Lock()


def _package_models_dir() -> Path:
    # __file__ = .../miloco/perception/nsfw/scorer.py → parent.parent 是 perception/
    return Path(__file__).resolve().parent.parent / "models"


def resolve_model_path() -> Path | None:
    """优先 ``$MILOCO_HOME/models``，缺失时回退包内 ``perception/models/``。"""
    candidates: list[Path] = []
    try:
        from miloco.config import get_settings

        candidates.append(get_settings().directories.models_dir / MODEL_FILENAME)
    except Exception:  # noqa: BLE001 — settings 不可用时只走包内兜底
        pass
    candidates.append(_package_models_dir() / MODEL_FILENAME)
    for path in candidates:
        if path.is_file():
            return path
    return None


def model_present() -> bool:
    """模型文件是否就位（不创建 session，供 API 快速报告能力状态）。"""
    return resolve_model_path() is not None


def _softmax(logits: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    z = np.asarray(logits, dtype=np.float32)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _preprocess(bgr: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
    """BGR uint8 HWC → RGB float32 NCHW [1,3,384,384]。

    全幅采用直接缩放到正方形（与模型卡/导出脚本一致）：16:9 监控画面整幅参与，
    不因中心裁剪切掉边缘的人。人像路径由 analyzer 先裁成正方形，避免拉伸。
    """
    import cv2

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (INPUT_SIDE, INPUT_SIDE), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


def _create_cpu_session(path: Path, num_threads: int | None) -> object:
    """固定 CPU EP 建 session（不走 make_session/CoreML）。

    int8 量化的 ViT 在 CoreML 上支持差、易逐算子回落，还带首次编译/cache 开销；
    CPU EP 实测 384×384 单张 ~32ms（2 线程），对本用途足够。仍补
    ``apply_kleidiai_opt_out``：模型含 Conv，Apple Silicon CPU EP 上会命中
    ArmKleidiAI 的 workspace 泄漏路径（与 silero VAD 同一防御）。
    """
    import onnxruntime as ort

    from miloco.perception.inference.ort_utils import apply_kleidiai_opt_out

    opts = ort.SessionOptions()
    threads = _DEFAULT_NUM_THREADS if num_threads is None else max(1, num_threads)
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    apply_kleidiai_opt_out(opts)
    return ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


class NsfwScorer:
    """懒加载的 NSFW 单图打分器。"""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        session: object | None = None,
        num_threads: int | None = None,
    ) -> None:
        self._model_path = Path(model_path) if model_path is not None else None
        # 注入的 fake session 与 ort.InferenceSession 都只要求 .run()。
        self._session: Any = session
        self._num_threads = num_threads
        self._init_failed = False
        self._lock = threading.Lock()

    @property
    def model_path(self) -> Path | None:
        if self._model_path is None:
            self._model_path = resolve_model_path()
        return self._model_path

    @property
    def session_ready(self) -> bool:
        return self._session is not None

    def _ensure_session(self) -> bool:
        if self._session is not None:
            return True
        with self._lock:
            if self._session is not None:
                return True
            if self._init_failed:
                return False
            path = self.model_path
            if path is None or not path.is_file():
                self._init_failed = True
                logger.warning(
                    "event=nsfw_model_missing file=%s NSFW 打分停用(不影响感知主链)",
                    MODEL_FILENAME,
                )
                return False
            try:
                self._session = _create_cpu_session(path, self._num_threads)
            except Exception:  # noqa: BLE001
                self._init_failed = True
                logger.warning(
                    "event=nsfw_session_failed path=%s NSFW 打分停用(不影响感知主链)",
                    path,
                    exc_info=True,
                )
                return False
            logger.info("event=nsfw_session_ready path=%s", path)
            return True

    def score(self, bgr: npt.NDArray[np.uint8]) -> float:
        """单张 BGR 图 → P(NSFW) ∈ [0,1]。"""
        if bgr is None or bgr.size == 0:
            raise ValueError("empty image")
        if not self._ensure_session():
            raise RuntimeError("nsfw scorer unavailable")
        session = self._session
        if session is None:
            raise RuntimeError("nsfw scorer unavailable")
        tensor = _preprocess(bgr)
        raw = session.run(None, {_INPUT_NAME: tensor})[0]
        # 兼容 [1,2] 与 [2]；取前两维做 softmax，避免脏输出把 NaN 传给 UI。
        logits = np.asarray(raw, dtype=np.float32).reshape(-1)
        if logits.size < 2:
            raise ValueError(f"unexpected nsfw logits shape: {np.asarray(raw).shape}")
        probs = _softmax(logits[:2])
        score = float(probs[_NSFW_INDEX])
        if not np.isfinite(score):
            raise ValueError("non-finite nsfw score")
        return score


def get_scorer(*, num_threads: int | None = None) -> NsfwScorer:
    """进程内单例（懒建；模型缺失时每次调用只做一次文件检查）。

    ``num_threads`` 只影响首次创建；后续调用沿用已有 session（改配置需重启）。
    """
    global _scorer
    with _scorer_lock:
        if _scorer is None:
            _scorer = NsfwScorer(num_threads=num_threads)
        return _scorer


def reset_scorer() -> None:
    """测试用：丢弃单例（重新解析模型路径/重建 session）。"""
    global _scorer
    with _scorer_lock:
        _scorer = None
