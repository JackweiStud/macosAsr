"""Neural (Silero ONNX) and RMS voice activity detection with graceful fallback.

设计目标与架构边界（1B / P0-2 局部优化）：
1. 在 Apple Silicon 上使用纯 CPU NumPy（``asr.silero_numpy.SileroNumpySession``）直接解析
   并执行轻量 Silero VAD v5/v6 ONNX（约 2.2 MB、每 32 ms 帧 ~0.06 ms），彻底避开 MLX Metal GPU
   推理队列，绝不与 Qwen3-ASR / Qwen3-1.7B 争抢显存或算力，且无需安装 81 MB 的 ``onnxruntime``。
2. 对外仅暴露极窄的 ``SpeechActivityDetector`` 接口（``process_block`` / ``has_speech`` /
   ``reset``），直接服务于 ``PartialEngine`` 的语音起止判定，不改动流式解码器、语义双速
   断句、口语顺稿、翻译、文本注入与 IPC 协议。
3. 桥接 20 ms（320 采样点 @ 16 kHz）音频块与 Silero 512 采样点（32 ms）推理窗口，并
   使用双阈值迟滞（Schmitt trigger：高阈值进入语音、低阈值退出语音），防止轻声字尾
   或弱辅音处发生抖动误切。
4. 若模型不可用、自定义非 Silero 图不受支持、采样率不受支持或显式配置了 ``vad_backend="rms"`` /
   ``vad_rms_threshold > 0``，自动无缝回退到原有的 ``RmsSpeechDetector``，保证零启动崩溃、
   零测试回归。
"""

from __future__ import annotations

import dataclasses
import logging
import math
from pathlib import Path
import time
from typing import Any, Callable, Protocol

import numpy as np

from asr.config import AsrConfig

logger = logging.getLogger(__name__)

# Silero VAD v5/v6 协议常量：16 kHz 使用 512 帧 + 64 采样点前文上下文；8 kHz 减半。
_SILERO_WINDOW_SAMPLES = {16_000: 512, 8_000: 256}
_SILERO_CONTEXT_SAMPLES = {16_000: 64, 8_000: 32}
_SILERO_STATE_SHAPE = (2, 1, 128)


@dataclasses.dataclass(frozen=True)
class SpeechDecision:
    """单个音频块的语音活动检测结果。"""

    is_speech: bool
    probability: float | None
    backend: str
    # Only audio covered by a new, non-speech inference, excluding any pending tail.
    ambient_rms: float | None = None


class SpeechActivityDetector(Protocol):
    """PartialEngine 消费的窄接口：隔离具体 VAD 实现（Silero ONNX vs RMS）。"""

    @property
    def backend_name(self) -> str: ...

    def process_block(
        self,
        samples: np.ndarray,
        *,
        block_rms: float,
        rms_threshold: float,
    ) -> SpeechDecision: ...

    def has_speech(
        self,
        samples: np.ndarray,
        *,
        rms_threshold: float,
    ) -> bool: ...

    def reset(self) -> None: ...


class RmsSpeechDetector:
    """经典能量门限 VAD（与原 PartialEngine 行为完全一致，用于兜底与单测）。"""

    @property
    def backend_name(self) -> str:
        return "rms"

    def process_block(
        self,
        samples: np.ndarray,
        *,
        block_rms: float,
        rms_threshold: float,
    ) -> SpeechDecision:
        del samples
        return SpeechDecision(
            is_speech=bool(block_rms >= rms_threshold),
            probability=None,
            backend="rms",
        )

    def has_speech(
        self,
        samples: np.ndarray,
        *,
        rms_threshold: float,
    ) -> bool:
        if samples.size == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        return rms >= rms_threshold

    def reset(self) -> None:
        # RMS 检测器完全无状态。
        return


def resolve_silero_onnx_path(
    repo_id: str,
    filename: str,
    *,
    local_path: str = "",
    download_fn: Callable[..., str] | None = None,
    hf_endpoint_mode: str | None = None,
) -> Path:
    """按「显式本地路径 → 内置资源 → 本地 HF 缓存 → 联网下载(含镜像回退)」顺序解析 Silero ONNX 权重。"""
    explicit = local_path.strip()
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"configured Silero VAD model not found: {candidate}")

    if (
        download_fn is None
        and repo_id == "onnx-community/silero-vad"
        and filename == "onnx/model.onnx"
    ):
        bundled = Path(__file__).resolve().parent / "assets" / "silero_vad.onnx"
        if bundled.is_file():
            return bundled

    custom_fn = download_fn is not None
    if download_fn is None:
        from huggingface_hub import hf_hub_download as download_fn

    # 优先零网络命中本地缓存，避免断网或启动时增加额外 HTTP 校验开销。
    try:
        cached = download_fn(repo_id=repo_id, filename=filename, local_files_only=True)
        if cached and Path(cached).is_file():
            return Path(cached)
    except Exception:
        pass

    if custom_fn:
        downloaded = download_fn(repo_id=repo_id, filename=filename)
    else:
        from asr.model_download import download_hf_file_with_mirror

        downloaded = download_hf_file_with_mirror(repo_id, filename, hf_endpoint_mode=hf_endpoint_mode)
    path = Path(downloaded)
    if not path.is_file():
        raise FileNotFoundError(f"downloaded Silero VAD model missing: {path}")
    return path


def _create_silero_session(model_path: Path) -> Any:
    """创建纯 CPU Silero VAD 推理会话（已验证图走纯 NumPy，未知自定义图优先 CPU ORT）。"""
    from asr.silero_numpy import SileroNumpySession

    try:
        return SileroNumpySession(model_path)
    except ValueError as numpy_exc:
        # 未知或自定义 .onnx 图不进入固定 NumPy 路径；仅当环境中已安装 onnxruntime 时走 CPU 会话。
        try:
            import onnxruntime as ort
        except ImportError:
            raise numpy_exc from None
        logger.info(
            "Silero NumPy runtime skipped unverified/custom model %s (%s); trying CPU onnxruntime",
            model_path.name,
            numpy_exc,
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        return ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )


# 保留旧内部函数名兼容既有调用与单测引用。
_create_onnx_session = _create_silero_session


class SileroVadDetector:
    """Silero VAD v5/v6 流式检测器（512 采样点分帧 + 64 采样点上下文 + 双阈值迟滞）。

    注意：本类维护流式缓冲区与 LSTM 隐状态，应只在 ``PartialEngine`` 的单 worker 线程上
    调用；在会话启停、用户打断丢弃、整句释放时调用 ``reset()`` 清除跨句残余状态。
    """

    def __init__(
        self,
        session: Any,
        *,
        sample_rate: int = 16_000,
        speech_threshold: float = 0.50,
        release_threshold: float = 0.35,
    ) -> None:
        if sample_rate not in _SILERO_WINDOW_SAMPLES:
            raise ValueError(f"Silero VAD only supports 8000/16000 Hz, got {sample_rate}")
        self._session = session
        self._sample_rate = int(sample_rate)
        self._window_samples = _SILERO_WINDOW_SAMPLES[self._sample_rate]
        self._context_samples = _SILERO_CONTEXT_SAMPLES[self._sample_rate]
        self._sr_array = np.array(self._sample_rate, dtype=np.int64)

        # 双阈值迟滞（Schmitt trigger）：退出阈值不得高于触发阈值。
        self._speech_threshold = max(0.05, min(0.95, float(speech_threshold)))
        self._release_threshold = max(0.01, min(self._speech_threshold, float(release_threshold)))

        self._state = np.zeros(_SILERO_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, self._context_samples), dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)
        self._in_speech = False
        self._last_probability = 0.0
        self._evaluated_frames = 0
        self._fallback_rms: RmsSpeechDetector | None = None

    @property
    def backend_name(self) -> str:
        return "rms" if self._fallback_rms is not None else "silero"

    @property
    def evaluated_frames(self) -> int:
        return self._evaluated_frames

    @property
    def speech_threshold(self) -> float:
        return self._speech_threshold

    @property
    def release_threshold(self) -> float:
        return self._release_threshold

    def reset(self) -> None:
        """清空 LSTM 隐状态、64 采样点上下文、未满帧缓冲与迟滞状态。"""
        self._state = np.zeros(_SILERO_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, self._context_samples), dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)
        self._in_speech = False
        self._last_probability = 0.0
        self._evaluated_frames = 0

    def verify_ready(self) -> None:
        """就绪前跑一帧零输入探针，校验概率输出与隐状态合法，并在返回前恢复干净初始状态。"""
        probe_chunk = np.zeros(self._window_samples, dtype=np.float32)
        probe_state = np.zeros(_SILERO_STATE_SHAPE, dtype=np.float32)
        probe_context = np.zeros((1, self._context_samples), dtype=np.float32)
        try:
            self._run_frame(probe_chunk, probe_state, probe_context)
        finally:
            self.reset()

    def _switch_to_rms(self, entry: str, exc: Exception) -> RmsSpeechDetector:
        """运行中后端推理失败时一次性永久切换到 RMS，避免工作线程中止或重复刷屏。"""
        logger.warning(
            "Silero VAD runtime error in %s (%s: %s); switching permanently to rms VAD",
            entry,
            type(exc).__name__,
            exc,
        )
        self.reset()
        self._fallback_rms = RmsSpeechDetector()
        self._session = None
        return self._fallback_rms

    def _run_frame(
        self,
        chunk: np.ndarray,
        state: np.ndarray,
        context: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """对单个 512/256 采样点窗口执行一次 Silero v5/v6 前向推理。"""
        if self._session is None:
            raise RuntimeError("Silero VAD session is no longer active")
        frame_2d = np.asarray(chunk, dtype=np.float32).reshape(1, self._window_samples)
        model_input = np.concatenate((context, frame_2d), axis=1)
        out, next_state = self._session.run(
            None,
            {
                "input": model_input,
                "state": state,
                "sr": self._sr_array,
            },
        )
        out_arr = np.asarray(out, dtype=np.float32)
        if out_arr.size != 1:
            raise ValueError(f"Silero VAD expected scalar probability output, got shape {out_arr.shape}")
        prob = float(out_arr.reshape(-1)[0])
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise ValueError(f"Silero VAD probability out of range: {prob!r}")
        state_arr = np.asarray(next_state, dtype=np.float32)
        if state_arr.shape != _SILERO_STATE_SHAPE or not bool(np.all(np.isfinite(state_arr))):
            raise ValueError(
                f"Silero VAD invalid state output: shape={state_arr.shape} expected={_SILERO_STATE_SHAPE}"
            )
        next_context = frame_2d[:, -self._context_samples :].copy()
        return prob, state_arr, next_context

    def _update_hysteresis(self, prob: float) -> bool:
        if self._in_speech:
            if prob < self._release_threshold:
                self._in_speech = False
        elif prob >= self._speech_threshold:
            self._in_speech = True
        return self._in_speech

    def process_block(
        self,
        samples: np.ndarray,
        *,
        block_rms: float,
        rms_threshold: float,
    ) -> SpeechDecision:
        """消费任意长度的音频块（默认 20 ms / 320 采样点）并返回人声判定。

        由于 20 ms 块（320 采样点）小于 Silero 的 32 ms 窗口（512 采样点）：
        - 缓冲区满 512 采样点时立即前向推理并更新迟滞状态；
        - 未满 512 采样点的过渡块沿用最近一帧的迟滞状态，保证帧间零抖动、延迟增量 ≤ 12 ms；
        - 运行中若后端推理抛错，一次性永久切换至 RMS，并对当前块即时给出 RMS 判定。
        """
        if self._fallback_rms is not None:
            return self._fallback_rms.process_block(
                samples,
                block_rms=block_rms,
                rms_threshold=rms_threshold,
            )

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return SpeechDecision(
                is_speech=self._in_speech,
                probability=self._last_probability,
                backend="silero",
            )

        if self._pending.size > 0:
            buf = np.concatenate((self._pending, arr))
        else:
            buf = arr

        offset = 0
        ran_any = False
        saw_speech = False
        max_prob = 0.0
        win = self._window_samples
        try:
            while buf.size - offset >= win:
                chunk = buf[offset : offset + win]
                offset += win
                prob, self._state, self._context = self._run_frame(chunk, self._state, self._context)
                self._evaluated_frames += 1
                ran_any = True
                if prob > max_prob:
                    max_prob = prob
                if self._update_hysteresis(prob):
                    saw_speech = True
        except Exception as exc:
            rms = self._switch_to_rms("process_block", exc)
            return rms.process_block(
                samples,
                block_rms=block_rms,
                rms_threshold=rms_threshold,
            )

        self._pending = buf[offset:].copy() if offset < buf.size else np.empty(0, dtype=np.float32)

        if ran_any:
            self._last_probability = max_prob
            is_speech = saw_speech or self._in_speech
            ambient_rms = None
            if not is_speech:
                # A 32 ms frame can straddle two 20 ms input blocks. The tail
                # may already contain speech and belongs to the next inference.
                evaluated = buf[:offset]
                ambient_rms = math.sqrt(float(np.dot(evaluated, evaluated)) / offset)
            return SpeechDecision(
                is_speech=is_speech,
                probability=max_prob,
                backend="silero",
                ambient_rms=ambient_rms,
            )

        # 尚未凑满下一个 512 采样点帧：沿用上一帧的稳定状态。
        return SpeechDecision(
            is_speech=self._in_speech,
            probability=self._last_probability,
            backend="silero",
        )

    def has_speech(
        self,
        samples: np.ndarray,
        *,
        rms_threshold: float,
    ) -> bool:
        """无状态批量检查音频片段是否包含人声（不污染主流程的流式 LSTM 状态）。"""
        if self._fallback_rms is not None:
            return self._fallback_rms.has_speech(samples, rms_threshold=rms_threshold)

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return False

        win = self._window_samples
        state = np.zeros(_SILERO_STATE_SHAPE, dtype=np.float32)
        context = np.zeros((1, self._context_samples), dtype=np.float32)

        try:
            if arr.size < win:
                padded = np.zeros(win, dtype=np.float32)
                padded[: arr.size] = arr
                prob, _, _ = self._run_frame(padded, state, context)
                return prob >= self._speech_threshold

            offset = 0
            while arr.size - offset >= win:
                chunk = arr[offset : offset + win]
                offset += win
                prob, state, context = self._run_frame(chunk, state, context)
                if prob >= self._speech_threshold:
                    return True
            return False
        except Exception as exc:
            rms = self._switch_to_rms("has_speech", exc)
            return rms.has_speech(samples, rms_threshold=rms_threshold)


def create_speech_detector(
    config: AsrConfig,
    *,
    session_factory: Callable[[Path], Any] | None = None,
    download_fn: Callable[..., str] | None = None,
) -> SpeechActivityDetector:
    """按配置构建 VAD 实例；不可用时自动优雅降级至 RMS，绝不抛出致命异常。

    回退规则（确保零破坏）：
    1. ``config.vad_rms_threshold > 0``：用户或测试显式锁死了固定 RMS 阈值 → 尊重并走 RMS。
    2. ``config.vad_backend == "rms"``：显式关闭神经网络 VAD → 走 RMS。
    3. 模型文件缺失、解析失败或采样率非 8k/16k → 记录告警并自动回退 RMS。
    """
    backend = (config.vad_backend or "silero").strip().lower()
    if config.vad_rms_threshold > 0:
        logger.info("VAD backend=rms (explicit vad_rms_threshold=%.4f)", config.vad_rms_threshold)
        return RmsSpeechDetector()
    if backend == "rms":
        logger.info("VAD backend=rms (configured)")
        return RmsSpeechDetector()
    if backend not in {"silero", "auto"}:
        logger.warning("unknown vad_backend=%r; falling back to rms", config.vad_backend)
        return RmsSpeechDetector()

    t0 = time.perf_counter()
    try:
        model_path = resolve_silero_onnx_path(
            config.vad_silero_repo,
            config.vad_silero_filename,
            local_path=config.vad_silero_model_path,
            download_fn=download_fn,
            hf_endpoint_mode=config.hf_endpoint_mode,
        )
        factory = session_factory or _create_silero_session
        session = factory(model_path)
        detector = SileroVadDetector(
            session,
            sample_rate=config.sample_rate,
            speech_threshold=config.vad_speech_threshold,
            release_threshold=config.vad_release_threshold,
        )
        detector.verify_ready()
        load_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "VAD backend=silero ready load_ms=%.1f start=%.2f release=%.2f model=%s",
            load_ms,
            detector.speech_threshold,
            detector.release_threshold,
            model_path.name,
        )
        return detector
    except Exception as exc:
        logger.warning("Silero VAD unavailable (%s); falling back to rms VAD", exc)
        return RmsSpeechDetector()
