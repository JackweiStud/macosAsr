"""Partial-first VAD engine — derived from ASR-QWEN test_qwen3_asr_partial_first.py."""

from __future__ import annotations

import dataclasses
import logging
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Deque, Optional, Protocol

import numpy as np

from asr.asr_core import (
    AudioBlock,
    audio_rms,
    compact_text,
    generate_utterance_text,
    get_process_memory_mb,
    is_prompt_echo_hallucination,
    load_model,
    merge_context_system_prompt,
    require_runtime_dependencies,
    should_drop_final_text,
    stream_utterance_text,
    warm_up_asr_model,
)
from asr.config import AsrConfig
from asr.mic_status import default_input_muted
from asr.endpointing import EndpointDecision, compute_end_silence_threshold
from asr.oral_polisher import (
    OralPolisher, PolishResult, clean_oral_rules, detect_translation_domain, needs_polish_model,
)
from asr.streaming_decoder import (
    Qwen3StreamingSession,
    StreamingStepResult,
    has_cached_prompt_kv,
    supports_native_streaming,
    warm_up_session_for_streaming,
)
from asr.transcript import RollingTranscript
from asr.unit_normalizer import normalize_units
from asr.vad import RmsSpeechDetector, SpeechActivityDetector, create_speech_detector

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover
    sd = None

logger = logging.getLogger(__name__)


def _prepare_final(text: str, cfg: AsrConfig) -> str:
    if cfg.unit_normalization_enabled and cfg.language == "Chinese":
        return normalize_units(text)
    return text


class EventCallback(Protocol):
    def on_partial(self, utterance_id: int, text: str, utterance_started_at: float) -> None: ...
    def on_final(self, utterance_id: int, text: str, utterance_started_at: float) -> None: ...
    def on_filtered(self, utterance_id: int, text: str, reason: str, utterance_started_at: float) -> None: ...
    def on_error(self, message: str) -> None: ...
    def on_warning(self, message: str, code: str) -> None: ...


@dataclasses.dataclass(frozen=True)
class _SpeculativeFinal:
    last_voice_at: float
    final_block_count: int
    system_prompt: str
    oral_polish_enabled: bool
    hypothesis: str
    is_prompt_echo: bool
    polish_result: PolishResult | None
    asr_ms: float
    cached_blocks: int
    output_language: str = ""
    translation_domain: str = ""
    input_language: str = ""
    input_language_epoch: int | None = None
    polish_source: str | None = None
    unit_normalization_enabled: bool = True

    def matches_config(
        self,
        cfg: AsrConfig,
        prompt: str,
        domain: str,
        *,
        input_language_epoch: int | None = None,
    ) -> bool:
        return (
            self.system_prompt == prompt
            and self.oral_polish_enabled == cfg.oral_polish_enabled
            and self.unit_normalization_enabled == cfg.unit_normalization_enabled
            and (not self.input_language or self.input_language == cfg.language)
            and (
                input_language_epoch is None
                or self.input_language_epoch is None
                or self.input_language_epoch == input_language_epoch
            )
            and (not self.output_language or self.output_language == cfg.effective_output_language())
            and (not self.translation_domain or self.translation_domain == domain)
        )


@dataclasses.dataclass
class _UtteranceState:
    utterance_id: int
    blocks: list[AudioBlock]
    started_at: float
    last_voice_at: float
    # First block of the continuous voiced run, excluding pre-roll silence.
    speech_started_at: float
    speech_started_at_unix: float | None = None
    silence_run_seconds: float = 0.0
    last_partial_at: float = 0.0
    partial_count: int = 0
    last_partial_text: str = ""
    last_partial_voice_at: float | None = None
    transcript: RollingTranscript = dataclasses.field(default_factory=RollingTranscript)
    audio_seconds: float = 0.0
    voiced_seconds: float | None = None
    last_checkpoint_audio_seconds: float | None = None
    window_has_voice: bool = True
    streaming_session: Qwen3StreamingSession | None = None
    max_partial_ms: float = 0.0
    first_partial_decode_ms: float | None = None
    first_emit_at: float | None = None
    first_emit_kind: str = ""
    session_utterance_index: int = 0
    max_queue_depth: int = 0
    max_backlog_ms: float = 0.0
    native_seal_count: int = 0
    speculative_final: _SpeculativeFinal | None = None
    prompt_echo_count: int = 0
    suppress_system_prompt: bool = False
    audio_incomplete: bool = False
    encoder_frames: int = 0
    reused_frames: int = 0
    spec_aborted_count: int = 0

    def record_encoder(self, step: StreamingStepResult) -> None:
        # Sum actual decoder calls across seals, retries and speculative passes.
        # Reading an already computed final does not visit the encoder again.
        # Decoders without frame telemetry must still be able to emit text.
        total = getattr(step, "encoder_frames", 0)
        reused = getattr(step, "reused_frames", None)
        if isinstance(total, int) and isinstance(reused, int) and 0 <= reused <= total:
            self.encoder_frames += total
            self.reused_frames += reused


@dataclasses.dataclass(frozen=True)
class _DiscardUtterance:
    before: float


@dataclasses.dataclass(frozen=True)
class _FlushUtterance:
    before: float
    done: threading.Event
    abandon: bool = False


@dataclasses.dataclass(frozen=True)
class _ConfigurePolisher:
    enabled: bool
    target_language: str | None = None


@dataclasses.dataclass(frozen=True)
class _RecalibrateNoise:
    pass


class PartialEngine:
    """Capture for calibration or an active session. VAD/ASR run on the worker.

    MLX inference must stay on the worker thread that loads the model
    (see RuntimeError: There is no Stream(gpu, 1) in current thread).
    """

    def __init__(
        self,
        config: AsrConfig,
        callback: EventCallback,
    ) -> None:
        self._model = None
        self._config = config
        self._callback = callback
        # One minute of mono 16 kHz float32 is ~3.8 MB. Keep a bounded reserve
        # beyond the stop deadline, while shedding optional work much earlier.
        capacity = max(1, round(60 / max(0.005, config.input_block_seconds)))
        self._audio_queue: queue.Queue[AudioBlock] = queue.Queue(maxsize=capacity)
        self._catching_up = False
        self._dropped_blocks = 0
        self._input_overflows = 0
        self._gap_pending = False
        self._gap_in_run = False
        self._loss_reported = False
        self._flush_pending: threading.Event | None = None
        self._flush_timeout_seconds = 30.0
        self._control_queue: queue.Queue[
            tuple[str, threading.Event]
            | _DiscardUtterance
            | _FlushUtterance
            | _ConfigurePolisher
            | _RecalibrateNoise
        ] = queue.Queue()
        self._polisher = OralPolisher(resolve_model=self._resolve_polisher_model)
        self._download_thread: threading.Thread | None = None
        self._download_retry_at = 0.0
        self._downloaded_polisher: tuple[str, str] | None = None
        # AudioBlock timestamps use perf_counter; IPC timestamps use UNIX seconds.
        self._clock_offset: Callable[[], float] = lambda: time.time() - time.perf_counter()
        self._discard_before = float("-inf")
        self._pending_audio_blocks: Deque[AudioBlock] = deque()
        self._listening = False
        self._listen_stopped_at: float | None = None
        self._utterance_id = 0
        self._utterance: Optional[_UtteranceState] = None
        self._pre_roll: Deque[AudioBlock] = deque()
        self._voiced_run_seconds = 0.0
        self._voiced_run_started_at: float | None = None
        # Retain silence across natural finals, but never across recording boundaries.
        self._pause_samples: int | None = None
        self._active_threshold = 0.0
        self._measured_noise_floor = 0.0
        # 区分「启动校准阶段已完成(_calibrated)」与「已有真实环境噪声样本(_noise_floor_measured)」。
        # Silero 启动时跳过 3 秒静音采样以零阻塞就绪；运行期间持续收集 Silero 确认的非人声块 RMS，
        # 万一运行中降级至 RMS，可立即估出真实噪声底门限，若样本仍不足则在空闲时补采校准。
        self._ambient_noise_samples: Deque[float] = deque(maxlen=150)
        self._pending_ambient_rms: list[float] = []
        self._noise_floor_measured = False
        self._pending_rms_calibration = False
        # 1B：构造期默认挂接无状态 RMS 检测器（保持既有单元测试在不跑 _worker_loop 时 100% 兼容）；
        # 真实守护进程启动时在 _worker_loop 内初始化 Silero ONNX 神经网络 VAD（不可用自动降级 RMS）。
        self._vad: SpeechActivityDetector = RmsSpeechDetector()
        self._calibrated = False
        self._model_loaded = False
        self._warmed_up = False
        self._load_stage = "starting"
        self._download_progress: float | None = None
        self._downloaded_bytes = 0
        self._total_bytes = 0
        self._recalibrating = False
        self._level_peak_rms = 0.0
        self._last_level_emit_at = 0.0
        self._stream: object | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._lock = threading.Lock()
        self._stream_lock = threading.RLock()
        self._stream_token: object | None = None
        self._route_changed = threading.Event()
        self._silent_seconds = 0.0
        self._next_zero_check = 4.0
        self._recovering_since: float | None = None
        self._recovering_reason: str = ""
        self._last_signal_at = 0.0
        self._digital_silence_device = False
        self._after_signal_zero_logged = False
        self._mic_open_attempts = 3
        self._mic_open_retry_seconds = 0.4
        self._listen_started_at = 0.0
        self._last_audio_at = 0.0
        self._mic_silent_warned = False
        # 会话级延迟观测与按需预热状态（均使用单调时钟，绝不阻塞开麦或每句重复预热）。
        self._session_seq = 0
        self._session_utterance_count = 0
        self._last_asr_activity_at: float | None = None
        self._session_idle_seconds: float | None = None
        self._pending_session_warmup_seq: int | None = None
        self._session_warmed_seq = -1

    @property
    def model_loaded(self) -> bool:
        return self._model_loaded

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def warmed_up(self) -> bool:
        return self._warmed_up

    @property
    def active_threshold(self) -> float:
        return self._active_threshold

    @property
    def noise_floor(self) -> float:
        return self._measured_noise_floor

    @property
    def vad_backend(self) -> str:
        """当前实际生效的 VAD 后端名称（"silero" 或 "rms"）。"""
        return self._vad.backend_name

    @property
    def recalibrating(self) -> bool:
        with self._lock:
            return self._recalibrating

    def load_status(self) -> dict[str, object]:
        with self._lock:
            return {
                "stage": self._load_stage,
                "download_progress": self._download_progress,
                "downloaded_bytes": self._downloaded_bytes,
                "total_bytes": self._total_bytes,
            }

    def _set_load_status(
        self,
        stage: str,
        progress: float | None = None,
        downloaded_bytes: int = 0,
        total_bytes: int = 0,
    ) -> None:
        with self._lock:
            self._load_stage = stage
            self._download_progress = progress
            self._downloaded_bytes = max(0, int(downloaded_bytes))
            self._total_bytes = max(0, int(total_bytes))

    @property
    def recording_active(self) -> bool:
        with self._stream_lock:
            return self._stream is not None

    def set_listening(self, listening: bool) -> None:
        with self._lock:
            if not listening and self._listening:
                # This is the stop barrier, before the separate flush command
                # can wait behind an in-flight model call.
                self._listen_stopped_at = time.perf_counter()
            self._listening = listening
            if listening:
                self._listen_stopped_at = None
                now = time.perf_counter()
                self._listen_started_at = now
                self._last_audio_at = now
                self._last_level_emit_at = now
                self._level_peak_rms = 0.0
                self._mic_silent_warned = False
                self._silent_seconds = 0.0
                self._next_zero_check = 4.0
                self._recovering_since = None
                self._recovering_reason = ""
                self._last_signal_at = 0.0
                self._digital_silence_device = False
                self._after_signal_zero_logged = False
                self._session_seq += 1
                self._session_utterance_count = 0
                self._pause_samples = None
                self._pending_session_warmup_seq = None
                self._session_idle_seconds = (
                    max(0.0, now - self._last_asr_activity_at)
                    if self._last_asr_activity_at is not None
                    else 0.0
                )
            else:
                self._pending_session_warmup_seq = None
        self._wake_event.set()
        logger.info("listening=%s", listening)

    def is_listening(self) -> bool:
        with self._lock:
            return self._listening

    def flush_on_stop(self) -> bool:
        """Force-finalize the active utterance (PTT key-up) on the MLX worker thread."""
        done = threading.Event()
        with self._lock:
            before = self._listen_stopped_at
        if before is None:
            before = time.perf_counter()
        # Stop capture before waiting on a slow model. Keep all queued blocks
        # through the timestamp barrier and never reset live MLX state here.
        self._close_mic_stream()
        if self._stop_event.is_set():
            return False
        self._flush_pending = done
        self._control_queue.put(_FlushUtterance(before=before, done=done))
        self._wake_event.set()
        if not done.wait(timeout=self._flush_timeout_seconds):
            logger.error("flush_on_stop timed out waiting for worker")
            return False
        return not self._stop_event.is_set()

    def discard_utterance(self, before: float) -> None:
        """Queue an input reset without stopping the microphone or touching MLX here."""
        self._control_queue.put(_DiscardUtterance(before=before))
        self._wake_event.set()

    def set_oral_polish_enabled(self, enabled: bool) -> None:
        """Queue polisher load/unload on the MLX worker thread."""
        self._config.oral_polish_enabled = bool(enabled)
        self.sync_post_processor()

    def sync_post_processor(self) -> None:
        """Queue polisher/translator load, prefix-KV warm, or unload on the MLX worker thread."""
        cfg = self._config
        target = cfg.effective_output_language() if cfg.translation_active else None
        self._control_queue.put(_ConfigurePolisher(enabled=cfg.requires_post_processor_llm, target_language=target))
        self._wake_event.set()

    def _resolve_polisher_model(self, model_id: str) -> str | None:
        """Never run network I/O or wait on a partially populated snapshot on the MLX worker."""
        download_thread = self._download_thread
        if download_thread is not None and download_thread.is_alive():
            return None
        if Path(model_id).is_dir():
            return model_id
        if self._downloaded_polisher is not None and self._downloaded_polisher[0] == model_id:
            return self._downloaded_polisher[1]
        if time.monotonic() < self._download_retry_at:
            return None
        cached = OralPolisher._resolve_local_cache(model_id)
        if cached:
            return cached

        def download() -> None:
            try:
                from asr.model_download import resolve_or_download_model

                directory = resolve_or_download_model(model_id)
                if not Path(directory).is_dir():
                    raise FileNotFoundError("post-processor download did not return a local directory")
                self._downloaded_polisher = (model_id, directory)
            except Exception:
                self._download_retry_at = time.monotonic() + 60.0
                logger.exception("post-processor download failed")
                return
            # Resolve against *current* preferences. No model or GPU work here.
            self._download_thread = None
            if not self._stop_event.is_set() and self._config.requires_post_processor_llm:
                self.sync_post_processor()

        self._download_thread = threading.Thread(target=download, name="polisher-download", daemon=True)
        self._download_thread.start()
        return None

    def request_session_warmup(self) -> None:
        """Schedule a non-blocking, coalesced one-shot warmup on the MLX worker thread.

        Runs at most once per listening session and yields to real speech whenever enough
        voiced audio for a live partial has already arrived.
        """
        if not self._config.session_warmup_enabled:
            return
        with self._lock:
            if not self._listening:
                return
            self._pending_session_warmup_seq = self._session_seq
        self._wake_event.set()

    def request_recalibrate_noise(self) -> bool:
        """Queue an on-demand background noise recalibration when idle."""
        with self._lock:
            if self._listening or self._recalibrating or self._flush_in_progress():
                return False
            self._recalibrating = True
        self._control_queue.put(_RecalibrateNoise())
        self._wake_event.set()
        return True

    def start_recording(self) -> None:
        if self._stop_event.is_set() or self._recalibrating or self._flush_in_progress():
            raise RuntimeError("Microphone unavailable while the previous session is draining or restarting")
        self._clear_audio_state()
        self._open_mic_stream()

    def stop_recording(self) -> None:
        self._close_mic_stream()
        if not self._flush_in_progress() and not self._stop_event.is_set():
            self._clear_audio_state(clear_gpu_cache=True)

    def _flush_in_progress(self) -> bool:
        return self._flush_pending is not None and not self._flush_pending.is_set()

    def abandon_recording(self) -> None:
        """Release an orphaned mic immediately. Reset MLX only after in-flight inference."""
        self._close_mic_stream()
        if self._thread is None or not self._thread.is_alive():
            self._clear_audio_state()
            return
        self._flush_pending = threading.Event()
        self._control_queue.put(_FlushUtterance(time.perf_counter(), self._flush_pending, abandon=True))
        self._wake_event.set()

    def input_device_changed(self) -> None:
        """Coalesce CoreAudio route notifications. Never switch an explicit device."""
        if self._config.device is None:
            self._digital_silence_device = False
            self._route_changed.set()
            self._wake_event.set()

    def start_background_mic(self) -> None:
        require_runtime_dependencies()
        assert sd is not None
        if self._thread is not None and self._thread.is_alive():
            return

        self._configure_pre_roll()
        # Default Silero VAD needs zero startup mic calibration; avoid opening the
        # microphone (orange indicator / Bluetooth HFP switch) during model download/load.
        cfg = self._config
        expects_silero = (cfg.vad_backend or "silero").strip().lower() in {"silero", "auto"} and cfg.vad_rms_threshold <= 0
        if not expects_silero and cfg.noise_calibration_seconds > 0:
            try:
                self._open_mic_stream()
            except Exception:
                logger.exception("mic stream open failed at worker start; model will still load")
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="partial-engine-worker", daemon=True)
        self._thread.start()
        logger.info("background worker started")

    def _configure_pre_roll(self) -> None:
        cfg = self._config
        block_seconds = cfg.input_block_seconds
        pre_roll_blocks = max(1, int(round(cfg.vad_pre_roll_seconds / block_seconds)))
        self._pre_roll = deque(maxlen=pre_roll_blocks)

    def _open_mic_stream(self) -> None:
        require_runtime_dependencies()
        assert sd is not None
        with self._stream_lock:
            if self._stream is not None:
                return
            if self._route_changed.is_set():
                self._route_changed.clear()
                self._digital_silence_device = False
                self._refresh_audio_devices()
            self._start_input_stream()

    def _start_input_stream(self) -> None:
        last_error: Exception | None = None
        attempts = max(1, self._mic_open_attempts)
        for attempt in range(1, attempts + 1):
            stream = None
            try:
                stream = self._create_input_stream()
                stream.start()  # type: ignore[union-attr]
                self._stream = stream
                blocksize = max(160, int(self._config.sample_rate * self._config.input_block_seconds))
                logger.info("mic stream opened blocksize=%s attempt=%s", blocksize, attempt)
                return
            except Exception as exc:
                self._stream_token = None
                last_error = exc
                logger.warning("mic open failed attempt=%s/%s: %s", attempt, attempts, exc)
                if stream is not None:
                    try:
                        stream.close()  # type: ignore[attr-defined]
                    except Exception:
                        pass
                if attempt < attempts:
                    self._refresh_audio_devices()
                    time.sleep(max(0.0, self._mic_open_retry_seconds))
        assert last_error is not None
        raise last_error

    def _create_input_stream(self):
        assert sd is not None
        cfg = self._config
        block_seconds = cfg.input_block_seconds
        blocksize = max(160, int(cfg.sample_rate * block_seconds))
        token = self._stream_token = object()

        def callback(indata, frames, time_info, status):
            if token is not self._stream_token:
                return
            self._last_audio_at = time.perf_counter()
            if getattr(status, "input_overflow", False):
                self._input_overflows += 1
                self._gap_pending = True
            block = AudioBlock(
                samples=indata[:, 0].astype(np.float32, copy=True),
                captured_at=self._last_audio_at,
                gap_before=self._gap_pending,
            )
            try:
                self._audio_queue.put_nowait(block)
                self._gap_pending = False
            except queue.Full:
                self._dropped_blocks += 1
                self._gap_pending = True
            self._wake_event.set()

        input_kwargs: dict = {
            "samplerate": cfg.sample_rate,
            "channels": 1,
            "dtype": "float32",
            "blocksize": blocksize,
            "callback": callback,
        }
        if cfg.device is not None:
            input_kwargs["device"] = cfg.device
        return sd.InputStream(**input_kwargs)

    def _refresh_audio_devices(self) -> None:
        if sd is None:
            return
        try:
            sd.query_devices()
        except Exception:
            logger.debug("query_devices after mic open failure failed", exc_info=True)
        terminate = getattr(sd, "_terminate", None)
        initialize = getattr(sd, "_initialize", None)
        if callable(terminate) and callable(initialize):
            try:
                terminate()
                initialize()
            except Exception:
                logger.debug("portaudio reinit failed", exc_info=True)

    def _close_mic_stream(self) -> None:
        with self._stream_lock:
            stream = self._stream
            self._stream = None
            self._stream_token = None
            if stream is None:
                return
            try:
                stream.stop()  # type: ignore[attr-defined]
            except Exception as exc:
                logger.warning("stop mic stream: %s", exc)
            try:
                stream.close()  # type: ignore[attr-defined]
                logger.info("mic stream closed")
            except Exception as exc:
                logger.warning("close mic stream: %s", exc)

    @staticmethod
    def _reset_streaming_session(session: Any, *, clear_gpu_cache: bool) -> None:
        if session is None:
            return
        try:
            session.reset(clear_gpu_cache=clear_gpu_cache)
        except TypeError:
            session.reset()

    def _clear_audio_state(self, *, clear_gpu_cache: bool = False) -> None:
        self._catching_up = False
        self._dropped_blocks = self._input_overflows = 0
        self._gap_pending = self._gap_in_run = self._loss_reported = False
        with self._lock:
            self._pause_samples = None
            old_utterance = self._utterance
            self._utterance = None
            self._pre_roll.clear()
            self._voiced_run_seconds = 0.0
            self._voiced_run_started_at = None
            self._pending_audio_blocks.clear()
            # 1B：清空音频态时同步复位 VAD（清零 Silero LSTM 隐状态与未满帧缓冲），防止跨会话串扰。
            self._vad.reset()
            self._pending_ambient_rms.clear()
        if old_utterance is not None and old_utterance.streaming_session is not None:
            self._reset_streaming_session(old_utterance.streaming_session, clear_gpu_cache=clear_gpu_cache)
        if clear_gpu_cache and self._model is not None and supports_native_streaming(self._model):
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                pass
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        self._close_mic_stream()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _worker_loop(self) -> None:
        cfg = self._config

        try:
            logger.info("loading model on worker thread: %s", cfg.model)
            self._set_load_status("loading")
            self._model = load_model(
                cfg.model,
                on_progress=self._set_load_status,
                hf_endpoint_mode=cfg.hf_endpoint_mode,
                audio_encoder_quant_bits=cfg.audio_encoder_quant_bits,
            )
            if cfg.mlx_cache_limit_mb > 0 and (
                supports_native_streaming(self._model) or cfg.requires_post_processor_llm
            ):
                try:
                    import mlx.core as mx

                    limit_bytes = int(cfg.mlx_cache_limit_mb) * 1024 * 1024
                    prev_bytes = mx.set_cache_limit(limit_bytes)
                    logger.info(
                        "mlx_cache_limit set limit_mb=%s prev_mb=%.1f",
                        cfg.mlx_cache_limit_mb,
                        prev_bytes / (1024.0 * 1024.0),
                    )
                except Exception:
                    logger.debug("mlx.set_cache_limit skipped", exc_info=True)
            if cfg.warmup_enabled:
                self._set_load_status("warming_up")
                try:
                    stats = warm_up_asr_model(self._model, cfg)
                    self._warmed_up = True
                    self._last_asr_activity_at = time.perf_counter()
                    logger.info(
                        "ASR warmup complete stream_ms=%.1f generate_ms=%.1f",
                        stats["stream_ms"],
                        stats["generate_ms"],
                    )
                except Exception:
                    self._warmed_up = False
                    logger.exception("ASR warmup failed; continuing without warmup")
            if cfg.requires_post_processor_llm:
                target = cfg.effective_output_language() if cfg.translation_active else None
                try:
                    self._polisher.preload_if_cached(cfg.oral_polish_model, target_language=target)
                except TypeError:
                    self._polisher.preload_if_cached(cfg.oral_polish_model)
            # P1-A：启动阶段的一次性预热/预载会在 MLX 缓冲池留下大量临时显存碎片；
            # 就绪前清池一次可立省数百 MiB 空闲物理内存，且不释放任何模型权重或 KV 缓存。
            if supports_native_streaming(self._model) or cfg.requires_post_processor_llm:
                try:
                    import mlx.core as mx

                    mx.clear_cache()
                except Exception:
                    logger.debug("startup mx.clear_cache skipped", exc_info=True)
            self._model_loaded = True
            # 1B：在 worker 线程初始化 Silero ONNX 神经网络 VAD（纯 CPU 推理，~27ms 加载；
            # 缺失依赖/离线无缓存/显式配置 RMS 时自动降级，绝不中断守护进程启动）。
            self._vad = create_speech_detector(cfg)
            if self._vad.backend_name != "silero" and cfg.noise_calibration_seconds > 0 and not self.recording_active:
                try:
                    self._open_mic_stream()
                except Exception:
                    logger.exception("mic stream open failed before RMS calibration")
            self._set_load_status("calibrating")
            self._calibrate_noise(cfg)
            self._close_mic_stream()
            self._set_load_status("ready")
            phys_mb, rss_mb = get_process_memory_mb()
            if phys_mb is not None and rss_mb is not None:
                logger.info(
                    "daemon_ready model=%s native_streaming=%s mem_mb=%.1f rss_mb=%.1f",
                    cfg.model,
                    self._use_native_streaming(),
                    phys_mb,
                    rss_mb,
                )
            while not self._stop_event.is_set():
                self._drain_control_queue()
                self._drain_audio_blocks()
                self._maybe_warn_silent_mic()
                if not self.is_listening():
                    if self._control_queue.empty():
                        self._maybe_run_pending_rms_calibration()
                        self._maybe_unload_idle_polisher()
                        self._wake_event.wait(timeout=0.25)
                        self._wake_event.clear()
                    continue
                # A discard may have arrived while draining a long audio backlog.
                self._drain_control_queue()
                if not self._catching_up:
                    self._maybe_run_pending_session_warmup()
                self._process_active_utterance(max(0.05, cfg.vad_end_silence_seconds))
                if (
                    self._audio_queue.empty()
                    and not self._pending_audio_blocks
                    and self._control_queue.empty()
                ):
                    self._wake_event.wait(timeout=0.02)
                    self._wake_event.clear()
        except Exception as exc:
            logger.exception("worker loop failed")
            self._stop_event.set()
            self.set_listening(False)
            self._close_mic_stream()
            if self._flush_pending is not None:
                self._flush_pending.set()
            self._callback.on_error(str(exc))
        finally:
            self._polisher.unload()

    def _drain_control_queue(self) -> None:
        while True:
            try:
                cmd = self._control_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(cmd, _DiscardUtterance):
                self._discard_utterance_before(cmd.before)
                continue
            if isinstance(cmd, _ConfigurePolisher):
                if cmd.enabled:
                    # Lazy loading on the next eligible final is preferable to
                    # scheduling a model warm-up ahead of queued speech or stop.
                    if self._flush_in_progress() or self._audio_queue.qsize() * self._config.input_block_seconds >= 2.0:
                        continue
                    eager_download = os.environ.get("MACOSASR_EAGER_POLISHER_DOWNLOAD") == "1"
                    preload_fn = (
                        getattr(self._polisher, "preload_or_download", None)
                        if eager_download
                        else None
                    )
                    if not callable(preload_fn):
                        preload_fn = self._polisher.preload_if_cached
                    try:
                        preload_fn(
                            self._config.oral_polish_model,
                            target_language=cmd.target_language,
                        )
                    except TypeError:
                        preload_fn(self._config.oral_polish_model)
                else:
                    self._polisher.unload()
                continue
            if isinstance(cmd, _RecalibrateNoise):
                self._run_recalibrate_noise()
                continue
            if isinstance(cmd, _FlushUtterance) or (isinstance(cmd, tuple) and cmd[0] == "flush"):
                if isinstance(cmd, _FlushUtterance) and cmd.abandon:
                    self._clear_audio_state(clear_gpu_cache=True)
                    cmd.done.set()
                    continue
                before, done = (cmd.before, cmd.done) if isinstance(cmd, _FlushUtterance) else (time.perf_counter(), cmd[1])
                self._check_audio_pressure()
                # set_listening(False) happens before this command is queued.
                # Consume audio already captured at stop, including backlog left
                # behind by bounded window processing, before the semantic final.
                while self._pending_audio_blocks or not self._audio_queue.empty():
                    reached_stop = self._drain_audio_blocks(listening_override=True, before=before)
                    if self._audio_processing_due():
                        self._process_active_utterance(max(0.05, self._config.vad_end_silence_seconds))
                    if reached_stop:
                        break
                with self._lock:
                    utterance = self._utterance
                    self._utterance = None
                    self._pre_roll.clear()
                    self._voiced_run_seconds = 0.0
                    self._voiced_run_started_at = None
                if utterance is not None:
                    # If stop followed the last dropped block, there was no
                    # subsequent accepted block on which to carry a gap marker.
                    utterance.audio_incomplete |= self._gap_pending
                    self._finalize_utterance(utterance, force_short=True, reason="flush")
                elif not self.is_listening() and self._model is not None and supports_native_streaming(self._model):
                    # Release transient Metal scratch pool right at session end even when
                    # the final utterance already settled before stop, keeping weights & KV hot.
                    try:
                        import mlx.core as mx
                        mx.clear_cache()
                    except Exception:
                        pass
                if self._dropped_blocks or self._input_overflows:
                    logger.warning("audio_loss dropped_blocks=%d input_overflows=%d",
                                   self._dropped_blocks, self._input_overflows)
                done.set()

    def _discard_utterance_before(self, before: float) -> None:
        """Worker-only reset; preserve audio captured after the user interaction."""
        cutoff = before - self._clock_offset()
        with self._lock:
            if cutoff <= self._discard_before:
                return
            self._discard_before = cutoff
            self._pause_samples = None
            utterance = self._utterance
            replay: list[AudioBlock] = []
            if utterance is not None and utterance.speech_started_at <= cutoff:
                replay = [block for block in utterance.blocks if block.captured_at > cutoff]
                if utterance.streaming_session is not None:
                    self._reset_streaming_session(
                        utterance.streaming_session,
                        clear_gpu_cache=not self._listening,
                    )
                self._utterance = None
                self._pre_roll.clear()
                self._voiced_run_seconds = 0.0
                self._voiced_run_started_at = None
            elif utterance is not None:
                trimmed_blocks = [block for block in utterance.blocks if block.captured_at > cutoff]
                if len(trimmed_blocks) != len(utterance.blocks) and utterance.streaming_session is not None:
                    self._reset_streaming_session(
                        utterance.streaming_session,
                        clear_gpu_cache=not self._listening,
                    )
                utterance.blocks = trimmed_blocks
            elif self._voiced_run_started_at is not None and self._voiced_run_started_at <= cutoff:
                replay = [block for block in self._pre_roll if block.captured_at > cutoff]
                self._pre_roll.clear()
                self._voiced_run_seconds = 0.0
                self._voiced_run_started_at = None

            self._pre_roll = deque(
                (block for block in self._pre_roll if block.captured_at > cutoff),
                maxlen=self._pre_roll.maxlen,
            )
            # These frames precede audio still in the queue. Replaying them lets
            # the next sentence start immediately, even during an in-flight ASR.
            self._pending_audio_blocks.extendleft(reversed(replay))
            # 1B：用户输入打断并丢弃未定稿语音后，复位 Silero 隐状态，避免旧句上下文污染回放帧。
            self._vad.reset()
            self._pending_ambient_rms.clear()
        logger.debug("utterance discarded before=%.6f replay_blocks=%s", before, len(replay))

    def _release_utterance(self) -> None:
        with self._lock:
            self._utterance = None
            self._pre_roll.clear()
            self._voiced_run_seconds = 0.0
            self._voiced_run_started_at = None
            # 1B：每句定稿释放后复位 Silero 隐状态（句末已经历 0.65~1.5s 静音），防止长会话数值漂移。
            self._vad.reset()
            self._pending_ambient_rms.clear()

    def _maybe_unload_idle_polisher(self) -> None:
        """Worker only: release post-processor LLM weights after prolonged idle to avoid swap thrashing."""
        if self.is_listening() or self._flush_in_progress():
            return
        threshold = float(self._config.polisher_idle_unload_seconds)
        if threshold <= 0.0:
            return
        if not bool(getattr(self._polisher, "is_loaded", False)):
            return
        idle_fn = getattr(self._polisher, "idle_seconds", None)
        if not callable(idle_fn):
            return
        idle_s = idle_fn()
        with self._lock:
            stopped_at = self._listen_stopped_at
        if idle_s is not None and stopped_at is not None:
            # Idle means "not dictating": short sentences never touch the polisher.
            idle_s = min(idle_s, time.perf_counter() - stopped_at)
        if idle_s is None or idle_s < threshold:
            return
        try:
            self._polisher.unload(reason=f"idle({idle_s:.0f}s)")
        except TypeError:
            self._polisher.unload()

    def _maybe_run_pending_session_warmup(self) -> None:
        with self._lock:
            seq = self._pending_session_warmup_seq
            if seq is None:
                return
            self._pending_session_warmup_seq = None
        self._run_session_warmup(seq)

    def _run_session_warmup(self, session_seq: int) -> None:
        """Warm ASR Layer 1 Prompt KV and (when idle) AudioEncoder on the MLX worker thread.

        Speech-first design:
        - Runs at most once per listening session (never per utterance, never background polling).
        - Strictly owns ASR readiness ONLY: never synchronously touches OralPolisher on the
          session-start critical path, because post-processing is not needed until sentence end
          and paging a second 1.7B model in at hotkey-press freezes live audio capture.
        - Drains queued audio before AND between Prompt KV and dummy AudioEncoder steps so real
          speech or session stop immediately preempts dummy encoder work.
        """
        cfg = self._config
        if not cfg.session_warmup_enabled or self._model is None:
            return
        with self._lock:
            if not self._listening or self._session_seq != session_seq or self._session_warmed_seq == session_seq:
                return
            idle_s = (
                self._session_idle_seconds
                if self._session_idle_seconds is not None
                else (
                    max(0.0, time.perf_counter() - self._last_asr_activity_at)
                    if self._last_asr_activity_at is not None
                    else 0.0
                )
            )
            self._session_warmed_seq = session_seq

        def _speech_or_stop_ready() -> bool:
            self._drain_audio_blocks()
            with self._lock:
                if not self._listening or self._session_seq != session_seq or self._catching_up:
                    return True
                utt = self._utterance
                return (
                    utt is not None
                    and self._has_min_partial_audio(utt, self._audio_seconds(utt.blocks))
                )

        # Drain any frames already captured while mic opened so real speech priority is accurate.
        speech_ready = _speech_or_stop_ready()
        with self._lock:
            if not self._listening or self._session_seq != session_seq:
                return

        idle_threshold = max(0.0, float(cfg.session_warmup_idle_seconds))
        needs_idle_recovery = idle_s >= idle_threshold
        native = cfg.native_streaming_enabled and supports_native_streaming(self._model)
        if not native:
            if needs_idle_recovery and not speech_ready:
                try:
                    stats = warm_up_asr_model(self._model, cfg)
                    self._last_asr_activity_at = time.perf_counter()
                    logger.info(
                        "session_warmup idle_s=%.1f prompt_kv=fallback encoder=True skipped_for_speech=False elapsed_ms=%.1f",
                        idle_s,
                        stats.get("stream_ms", 0.0) + stats.get("generate_ms", 0.0),
                    )
                except Exception:
                    logger.debug("session_warmup fallback failed", exc_info=True)
            return

        prompt_cached = has_cached_prompt_kv(self._model, cfg.language, cfg.system_prompt or None)
        warm_encoder = needs_idle_recovery and not speech_ready

        # Fast-path hit: prompt KV is already hot and no idle encoder recovery is needed.
        if prompt_cached and not warm_encoder:
            logger.info(
                "session_warmup idle_s=%.1f prompt_kv=hit encoder=False decoder_touch=False polisher_warm=False polisher_ms=0.0 skipped_for_speech=%s elapsed_ms=0.0",
                idle_s,
                bool(needs_idle_recovery and speech_ready),
            )
            return

        asr_result: dict[str, object] = {
            "prompt_kv": "hit" if prompt_cached else "skipped",
            "encoder": False,
            "decoder_touch": False,
            "yielded": False,
            "elapsed_ms": 0.0,
        }
        if not prompt_cached or warm_encoder:
            try:
                try:
                    asr_result = warm_up_session_for_streaming(
                        self._model,
                        cfg,
                        warm_encoder=warm_encoder,
                        touch_decoder_if_cached=warm_encoder,
                        encoder_frames=cfg.session_warmup_encoder_frames,
                        should_yield=_speech_or_stop_ready if warm_encoder else None,
                    )
                except TypeError:
                    asr_result = warm_up_session_for_streaming(
                        self._model,
                        cfg,
                        warm_encoder=warm_encoder,
                        touch_decoder_if_cached=warm_encoder,
                        encoder_frames=cfg.session_warmup_encoder_frames,
                    )
                if asr_result.get("prompt_kv") == "built" or asr_result.get("encoder") or asr_result.get("decoder_touch"):
                    self._last_asr_activity_at = time.perf_counter()
            except Exception:
                logger.debug("session_warmup ASR step failed; continuing with normal decode", exc_info=True)

        logger.info(
            "session_warmup idle_s=%.1f prompt_kv=%s encoder=%s decoder_touch=%s polisher_warm=False polisher_ms=0.0 skipped_for_speech=%s elapsed_ms=%.1f",
            idle_s,
            asr_result.get("prompt_kv", "none"),
            bool(asr_result.get("encoder", False)),
            bool(asr_result.get("decoder_touch", False)),
            bool((needs_idle_recovery and speech_ready) or asr_result.get("yielded", False)),
            float(asr_result.get("elapsed_ms", 0.0)),
        )

    def _run_recalibrate_noise(self) -> None:
        """Temporarily open the mic while idle, re-measure noise floor, then close."""
        cfg = self._config
        if self.is_listening():
            with self._lock:
                self._recalibrating = False
            on_failed = getattr(self._callback, "on_calibration_failed", None)
            if callable(on_failed):
                on_failed("cannot recalibrate while dictation is active")
            return

        on_started = getattr(self._callback, "on_calibration_started", None)
        if callable(on_started):
            on_started(max(0.0, float(cfg.noise_calibration_seconds)))

        opened_here = False
        try:
            self._clear_audio_state()
            if not self.recording_active:
                self._open_mic_stream()
                opened_here = True
            self._calibrate_noise(cfg)
        except Exception as exc:
            logger.warning("recalibrate_noise failed: %s", exc)
            on_failed = getattr(self._callback, "on_calibration_failed", None)
            if callable(on_failed):
                on_failed(str(exc))
        else:
            on_done = getattr(self._callback, "on_calibration_done", None)
            if callable(on_done):
                on_done(self._measured_noise_floor, self._active_threshold)
        finally:
            if opened_here and not self.is_listening():
                self._close_mic_stream()
            self._clear_audio_state()
            with self._lock:
                self._recalibrating = False

    def _prepare_audio_level_emit(
        self,
        block_rms: float,
        speaking: bool,
    ) -> tuple[Callable[[float, bool], None], float, bool] | None:
        on_level = getattr(self._callback, "on_audio_level", None)
        if not callable(on_level):
            return None
        if block_rms > self._level_peak_rms:
            self._level_peak_rms = block_rms
        now = time.perf_counter()
        if now - self._last_level_emit_at < 0.065:
            return None
        peak = self._level_peak_rms
        self._level_peak_rms = 0.0
        self._last_level_emit_at = now
        # Normalize relative to active VAD threshold for consistent visual bar motion.
        ref = max(self._active_threshold * 5.0, 0.03)
        normalized = min(1.0, max(0.0, (peak / ref) ** 0.65))
        return on_level, normalized, speaking

    def _invoke_audio_level_emit(
        self,
        emit: tuple[Callable[[float, bool], None], float, bool] | None,
    ) -> None:
        if emit is None:
            return
        on_level, normalized, speaking_flag = emit
        try:
            on_level(normalized, speaking_flag)
        except Exception:
            logger.debug("audio level callback failed", exc_info=True)

    def _emit_audio_level_if_due(self, block_rms: float, speaking: bool) -> None:
        self._invoke_audio_level_emit(self._prepare_audio_level_emit(block_rms, speaking))

    def _calibrate_noise(self, cfg: AsrConfig, *, stop_on_listen: bool = False) -> bool:
        """Estimate room noise floor and update active RMS threshold.

        Returns True when backed by real measured samples (or an explicit manual
        ``vad_rms_threshold > 0``); returns False when startup completed without
        ambient samples (e.g. Silero zero-wait startup or interrupted idle calibration).
        """
        if cfg.noise_calibration_seconds <= 0:
            self._measured_noise_floor = 0.0
            self._set_threshold(cfg, 0.0)
            self._noise_floor_measured = cfg.vad_rms_threshold > 0
            self._pending_rms_calibration = False
            self._calibrated = True
            return self._noise_floor_measured

        block_seconds = max(0.005, float(cfg.input_block_seconds))
        target_blocks = max(1, int(round(cfg.noise_calibration_seconds / block_seconds)))
        max_block_age = max(cfg.noise_calibration_seconds * 2.0, 6.0)

        # Reuse fresh ambient blocks already captured while model load + warmup ran in parallel.
        # Stale blocks from a long first-run download (or empty queue on manual recalibrate)
        # are skipped so calibration always reflects current room acoustics.
        now = time.perf_counter()
        calibration_rms: list[float] = []
        while True:
            try:
                block = self._audio_queue.get_nowait()
            except queue.Empty:
                break
            if now - block.captured_at <= max_block_age:
                calibration_rms.append(audio_rms(block.samples))
                self._pre_roll.append(block)

        if len(calibration_rms) > target_blocks:
            calibration_rms = calibration_rms[-target_blocks:]

        buffered_seconds = len(calibration_rms) * block_seconds
        # 1B：Silero 神经网络 VAD 启动时不再强求额外 3 秒安静等待；仅零阻塞复用加载期间已采集的
        # 环境块来初始化 HUD 7 柱声波刻度与 RMS 兜底阈值。用户手动点击 Recalibrate Noise 时仍完整采样。
        if self._vad.backend_name == "silero" and not self._recalibrating:
            remaining_seconds = 0.0
        else:
            remaining_seconds = max(0.0, cfg.noise_calibration_seconds - buffered_seconds)
        wait_started_at = time.perf_counter()
        if remaining_seconds > 0.0:
            logger.info(
                "Calibrating noise for %.2fs (reused %.2fs buffered) — stay quiet",
                remaining_seconds,
                buffered_seconds,
            )
            calibration_deadline = wait_started_at + remaining_seconds
            while (
                len(calibration_rms) < target_blocks
                and time.perf_counter() < calibration_deadline
                and not self._stop_event.is_set()
                and not (stop_on_listen and self.is_listening())
            ):
                remaining = max(0.0, calibration_deadline - time.perf_counter())
                timeout = min(0.05 if stop_on_listen else 0.1, remaining) if remaining > 0 else 0.05
                try:
                    block = self._audio_queue.get(timeout=timeout)
                except queue.Empty:
                    continue
                calibration_rms.append(audio_rms(block.samples))
                self._pre_roll.append(block)
        waited_seconds = time.perf_counter() - wait_started_at

        # Use 60th percentile rather than 90th so a brief click or cough during
        # the 3s startup calibration cannot inflate the threshold 3x.
        min_cal_samples = 5 if (self._vad.backend_name == "silero" and not self._recalibrating) else 1
        has_samples = len(calibration_rms) >= min_cal_samples
        if calibration_rms:
            self._ambient_noise_samples.extend(rms for rms in calibration_rms if rms > 0.0)
        measured = float(np.percentile(calibration_rms, 60)) if calibration_rms else 0.0
        self._measured_noise_floor = measured
        self._set_threshold(cfg, measured)
        self._noise_floor_measured = has_samples or (cfg.vad_rms_threshold > 0)
        if self._noise_floor_measured:
            self._pending_rms_calibration = False
        self._calibrated = True
        logger.info(
            "VAD threshold=%.3f noise_floor=%.4f backend=%s samples=%d measured=%s buffered_s=%.2f waited_s=%.2f",
            self._active_threshold,
            self._measured_noise_floor,
            self._vad.backend_name,
            len(calibration_rms),
            self._noise_floor_measured,
            buffered_seconds,
            waited_seconds,
        )
        return self._noise_floor_measured

    def _apply_rms_fallback_threshold(self, entry: str) -> None:
        """运行中降级至 RMS 时刷新噪声底门限：优先复用 Silero 确认的环境块，不足则安排空闲补采。"""
        cfg = self._config
        self._pending_ambient_rms.clear()
        if cfg.vad_rms_threshold > 0:
            self._noise_floor_measured = True
            self._pending_rms_calibration = False
            return
        if self._noise_floor_measured:
            self._pending_rms_calibration = False
            return

        min_ambient_samples = 5
        samples = list(self._ambient_noise_samples)
        if samples:
            measured = float(np.percentile(samples, 60))
            self._measured_noise_floor = measured
            self._set_threshold(cfg, measured)
            enough = len(samples) >= min_ambient_samples
            self._noise_floor_measured = enough
            self._pending_rms_calibration = (not enough) and (cfg.noise_calibration_seconds > 0)
            logger.info(
                "RMS fallback threshold estimated from %d ambient blocks (entry=%s): "
                "noise_floor=%.4f threshold=%.3f pending_idle_cal=%s",
                len(samples),
                entry,
                self._measured_noise_floor,
                self._active_threshold,
                self._pending_rms_calibration,
            )
            return

        if cfg.noise_calibration_seconds > 0:
            self._pending_rms_calibration = True
            logger.info(
                "RMS fallback has no measured ambient samples yet (entry=%s); "
                "keeping threshold=%.3f and scheduling idle calibration",
                entry,
                self._active_threshold,
            )

    def _maybe_run_pending_rms_calibration(self) -> None:
        """空闲时对运行中降级但缺环境样本的 RMS VAD 补采噪声底；用户一旦开麦立即让出。"""
        cfg = self._config
        if (
            not self._pending_rms_calibration
            or self._vad.backend_name != "rms"
            or cfg.vad_rms_threshold > 0
            or cfg.noise_calibration_seconds <= 0
            or self.is_listening()
            or self._stop_event.is_set()
        ):
            return
        self._pending_rms_calibration = False
        opened_here = False
        try:
            if not self.recording_active:
                self._open_mic_stream()
                opened_here = True
            measured = self._calibrate_noise(cfg, stop_on_listen=True)
            if not measured and self.is_listening() and not self._stop_event.is_set():
                self._pending_rms_calibration = True
        except Exception as exc:
            logger.warning("idle RMS calibration after VAD fallback failed: %s", exc)
        finally:
            if opened_here and not self.is_listening():
                self._close_mic_stream()

    def _set_threshold(self, cfg: AsrConfig, measured_noise_floor: float) -> None:
        if cfg.vad_rms_threshold > 0:
            self._active_threshold = cfg.vad_rms_threshold
        else:
            raw = max(
                cfg.noise_margin,
                measured_noise_floor * cfg.noise_multiplier + cfg.noise_margin,
            )
            cap = cfg.noise_max_threshold if cfg.noise_max_threshold > 0 else raw
            self._active_threshold = min(raw, cap)

    def _check_audio_pressure(self) -> None:
        """Worker only. Preserve ordered VAD, checkpoints and final decoding."""
        depth = self._audio_queue.qsize() + len(self._pending_audio_blocks)
        seconds = depth * self._config.input_block_seconds
        if not self._catching_up and seconds >= 2.0:
            self._catching_up = True
            logger.warning("audio_catchup active=True buffered_s=%.2f", seconds)
        elif self._catching_up and seconds <= 0.4:
            self._catching_up = False
            logger.info("audio_catchup active=False buffered_s=%.2f", seconds)
        if (self._input_overflows or self._dropped_blocks) and not self._loss_reported:
            self._loss_reported = True
            self._callback.on_warning("Audio gap detected. Check the last sentence.", "audio_loss")

    def _maybe_warn_silent_mic(self) -> None:
        if not self.is_listening() or self._stop_event.is_set():
            return
        now = time.perf_counter()
        changed = self._route_changed.is_set()
        no_audio = now - self._last_audio_at >= 2.0 and now - self._listen_started_at >= 3.0
        # Exact digital silence is distinct from low-level room noise. Count
        # consecutive samples, including after a healthy start to the session.
        silent = (
            self._silent_seconds + 1e-9 >= self._next_zero_check
            and self._audio_queue.empty() and not self._pending_audio_blocks
        )
        if self._recovering_since is not None and not changed:
            if self._last_signal_at >= self._recovering_since:
                logger.info("mic_signal_restored elapsed_s=%.2f", now - self._recovering_since)
                self._recovering_since = None
                self._recovering_reason = ""
                self._mic_silent_warned = False
                self._callback.on_warning("Microphone signal restored.", "mic_recovered")
            elif no_audio and now - self._recovering_since >= 3.0:
                raise RuntimeError("No microphone data after reconnect. Check the input device and restart dictation.")
            elif (
                not no_audio
                and self._recovering_reason == "zero_samples"
                and not self._digital_silence_device
                and self._silent_seconds + 1e-9 >= 2.0
            ):
                # Reopening succeeded with live callbacks yet still delivers exact zeros:
                # this input hardware/DSP uses a digital silence gate (or hardware mute).
                self._digital_silence_device = True
                logger.info(
                    "mic_zero_check phase=after_reopen zero_s=%.2f input=%s action=mark_digital_silence",
                    self._silent_seconds,
                    "default" if self._config.device is None else "pinned",
                )
            # A muted or noise-gated input may continue sending zeros. Do not reopen it in a loop.
            return
        if not changed and (self._mic_silent_warned or not (no_audio or silent)):
            return
        if not changed and not no_audio:
            has_signal = self._last_signal_at > 0.0
            if has_signal:
                # Same open stream already delivered live audio and callbacks are still on time
                # with no route change. Exact digital zeros here indicate a hardware noise gate /
                # Voice Isolation / Bluetooth DTX rather than a dead stream.
                if self._silent_seconds + 1e-9 >= 8.0 and not self._after_signal_zero_logged:
                    self._after_signal_zero_logged = True
                    self._digital_silence_device = True
                    logger.info(
                        "mic_zero_check phase=after_signal zero_s=%.2f input=%s action=ignore_digital_silence",
                        self._silent_seconds,
                        "default" if self._config.device is None else "pinned",
                    )
                self._next_zero_check = self._silent_seconds + 4.0
                return
            if self._digital_silence_device:
                # Current input device was already observed delivering valid digital silence on
                # this route; wait quietly for speech while keeping no_callback/route recovery live.
                self._next_zero_check = self._silent_seconds + 4.0
                return
            # A healthy stream can supply digital silence. Probe only on the
            # worker, and never infer a pinned input's state from the default.
            muted = default_input_muted() if self._config.device is None else None
            reopen = muted is not True and self._silent_seconds + 1e-9 >= 8.0
            if self._next_zero_check == 4.0 or reopen:
                logger.info(
                    "mic_zero_check phase=startup zero_s=%.2f input=%s muted=%s action=%s",
                    self._silent_seconds, "default" if self._config.device is None else "pinned",
                    "unknown" if muted is None else muted, "reopen" if reopen else "wait",
                )
            if not reopen:
                self._next_zero_check += 4.0
                return
        self._mic_silent_warned = True
        reason = "route" if changed else ("no_callback" if no_audio else "zero_samples")
        logger.warning("mic_reconnect reason=%s audio_age=%.1fs", reason, now - self._last_audio_at)
        self._callback.on_warning("Reconnecting microphone. Check for missed words.",
                                  "mic_switching" if changed else "mic_silent")
        with self._stream_lock:
            if self._stream is None or not self.is_listening() or self._stop_event.is_set():
                return
            self._close_mic_stream()
            if self._config.device is None:
                self._route_changed.set()
            self._silent_seconds = 0.0
            self._next_zero_check = 4.0
            self._recovering_since = self._last_audio_at = time.perf_counter()
            self._recovering_reason = reason
            # Do not call start_recording(): already buffered speech belongs to this session.
            self._open_mic_stream()
            if not self.is_listening() or self._stop_event.is_set():
                self._close_mic_stream()

    def _drain_audio_blocks(self, *, listening_override: bool | None = None, before: float | None = None) -> bool:
        """Accept one bounded window; return True at an explicit stop barrier.

        Audio is ordered by capture time. Leave the first post-stop frame in
        the queue instead of chasing frames still arriving from the open mic.
        Ordinary draining pauses immediately when listening is disabled, so
        the later worker flush still owns all audio already captured at stop.
        """
        cfg = self._config
        listening = self.is_listening() if listening_override is None else listening_override
        if not listening:
            return False
        self._check_audio_pressure()
        start_speech_threshold = max(cfg.input_block_seconds, cfg.vad_start_speech_seconds)

        while True:
            if listening_override is None and not self.is_listening():
                return False
            # Bound inference input even when the microphone queue contains a
            # long backlog. The worker processes this window before accepting
            # more frames, rather than draining arbitrarily many seconds first.
            if listening and self._audio_processing_due():
                break
            if self._pending_audio_blocks:
                block = self._pending_audio_blocks.popleft()
            else:
                try:
                    block = self._audio_queue.get_nowait()
                except queue.Empty:
                    break
            frame_samples = max(1, int(round(cfg.sample_rate * cfg.input_block_seconds)))
            if len(block.samples) > frame_samples:
                self._pending_audio_blocks.appendleft(AudioBlock(
                    samples=block.samples[frame_samples:],
                    captured_at=block.captured_at + frame_samples / float(cfg.sample_rate),
                ))
                block = AudioBlock(samples=block.samples[:frame_samples], captured_at=block.captured_at,
                                   gap_before=block.gap_before)
            if block.captured_at <= self._discard_before:
                continue
            if before is not None and block.captured_at > before:
                self._pending_audio_blocks.appendleft(block)
                return True

            block_rms = audio_rms(block.samples)
            resume_gap = None
            level_emit: tuple[Callable[[float, bool], None], float, bool] | None = None
            with self._lock:
                # Stop may have raced with dequeue/RMS calculation. Put this
                # frame back for the timestamp-bounded flush, without loss.
                if listening_override is None and not self._listening:
                    self._pending_audio_blocks.appendleft(block)
                    return False
                # 1B：必须在确认本帧被正式消费后再送入 VAD（避免退回队列的帧被 Silero LSTM 重复读取）。
                # Silero 生效时按神经网络人声概率 + 双阈值迟滞判定；RMS 模式下等价于 block_rms >= _active_threshold。
                # 运行中若 VAD 后端抛错，一次性永久切回 RMS、用已积累环境噪声块刷新门限，并对当前块继续判定。
                was_non_rms = self._vad.backend_name != "rms"
                try:
                    is_speech = self._vad.process_block(
                        block.samples,
                        block_rms=block_rms,
                        rms_threshold=self._active_threshold,
                    ).is_speech
                except Exception as exc:
                    rms = self._fallback_vad_to_rms("process_block", exc)
                    is_speech = rms.process_block(
                        block.samples,
                        block_rms=block_rms,
                        rms_threshold=self._active_threshold,
                    ).is_speech
                else:
                    if was_non_rms and self._vad.backend_name == "rms":
                        self._apply_rms_fallback_threshold("process_block")
                        is_speech = block_rms >= self._active_threshold
                    elif self._vad.backend_name != "rms":
                        if not is_speech and block_rms > 0.0 and (
                            self._utterance is None or self._utterance.silence_run_seconds >= 0.20
                        ):
                            if getattr(self._vad, "evaluated_frames", 1) > 0:
                                if self._pending_ambient_rms:
                                    self._ambient_noise_samples.extend(self._pending_ambient_rms)
                                    self._pending_ambient_rms.clear()
                                self._ambient_noise_samples.append(block_rms)
                            else:
                                self._pending_ambient_rms.append(block_rms)
                        else:
                            self._pending_ambient_rms.clear()
                self._pre_roll.append(block)
                if block_rms == 0:
                    self._silent_seconds += len(block.samples) / float(cfg.sample_rate)
                else:
                    self._silent_seconds = 0.0
                    self._next_zero_check = 4.0
                    self._last_signal_at = block.captured_at
                utterance = self._utterance
                if block.gap_before:
                    self._pause_samples = None
                    if utterance is not None:
                        utterance.audio_incomplete = True
                    else:
                        self._gap_in_run = True
                speaking_now = bool(
                    (utterance is not None and utterance.silence_run_seconds < 0.25)
                    or is_speech
                )
                if listening_override is None:
                    level_emit = self._prepare_audio_level_emit(block_rms, speaking_now)
                if utterance is None:
                    if is_speech:
                        if self._voiced_run_started_at is None:
                            self._voiced_run_started_at = block.captured_at
                        self._voiced_run_seconds += len(block.samples) / float(cfg.sample_rate)
                        if self._voiced_run_seconds >= start_speech_threshold:
                            self._utterance_id += 1
                            self._session_utterance_count += 1
                            self._utterance = _UtteranceState(
                                utterance_id=self._utterance_id,
                                blocks=list(self._pre_roll),
                                started_at=self._pre_roll[0].captured_at if self._pre_roll else block.captured_at,
                                last_voice_at=block.captured_at,
                                speech_started_at=self._voiced_run_started_at,
                                speech_started_at_unix=self._voiced_run_started_at + self._clock_offset(),
                                audio_seconds=self._audio_seconds(list(self._pre_roll)),
                                voiced_seconds=self._voiced_run_seconds,
                                session_utterance_index=self._session_utterance_count,
                                audio_incomplete=self._gap_in_run,
                            )
                            self._gap_in_run = False
                            self._voiced_run_seconds = 0.0
                            self._voiced_run_started_at = None
                            logger.debug("utterance started")
                    else:
                        # A rejected false start belongs to the gap between accepted runs.
                        if self._pause_samples is not None and self._voiced_run_seconds:
                            self._pause_samples += round(self._voiced_run_seconds * cfg.sample_rate)
                        self._gap_in_run = False
                        self._voiced_run_seconds = 0.0
                        self._voiced_run_started_at = None
                        # Slowly relax an inflated startup noise floor downward
                        # during verified quiet idle frames (never raises it).
                        if (
                            cfg.vad_rms_threshold <= 0
                            and self._calibrated
                            and 0.0 < block_rms < self._measured_noise_floor
                        ):
                            self._measured_noise_floor = 0.98 * self._measured_noise_floor + 0.02 * block_rms
                            self._set_threshold(cfg, self._measured_noise_floor)
                else:
                    utterance.blocks.append(block)
                    utterance.audio_seconds += len(block.samples) / float(cfg.sample_rate)
                    # Record queue backlog telemetry (only meaningful on real perf_counter timestamps).
                    qdepth = self._audio_queue.qsize() + len(self._pending_audio_blocks)
                    if qdepth > utterance.max_queue_depth:
                        utterance.max_queue_depth = qdepth
                    age_ms = (time.perf_counter() - block.captured_at) * 1000.0
                    if 0.0 <= age_ms <= 60_000.0 and age_ms > utterance.max_backlog_ms:
                        utterance.max_backlog_ms = age_ms
                    if is_speech:
                        utterance.window_has_voice = True
                        utterance.last_voice_at = block.captured_at
                        utterance.silence_run_seconds = 0.0
                        utterance.speculative_final = None
                        if utterance.voiced_seconds is not None:
                            utterance.voiced_seconds += len(block.samples) / float(cfg.sample_rate)
                    else:
                        utterance.silence_run_seconds += len(block.samples) / float(cfg.sample_rate)
                # Count audio samples, not worker time. A new sentence must pass
                # the start-of-speech gate, whose voiced frames are not silence.
                if is_speech and self._utterance is not None:
                    if self._pause_samples:
                        resume_gap = (self._utterance.utterance_id, self._pause_samples * 1000 / cfg.sample_rate)
                    self._pause_samples = 0
                elif not is_speech and self._pause_samples is not None:
                    self._pause_samples += len(block.samples)
            if resume_gap is not None:
                logger.info("speech_resume u=%s resume_gap_ms=%.1f", *resume_gap)
            # Emit audio level strictly outside self._lock so a slow socket sendall never stalls audio state.
            self._invoke_audio_level_emit(level_emit)
        return False

    def _audio_seconds(self, blocks: list[AudioBlock]) -> float:
        return sum(len(block.samples) for block in blocks) / float(self._config.sample_rate)

    def _has_min_partial_audio(self, utterance: _UtteranceState, utterance_seconds: float) -> bool:
        cfg = self._config
        if utterance_seconds < cfg.partial_min_audio_seconds:
            return False
        if utterance.voiced_seconds is None:
            return True
        # Pre-roll silence (default 0.50s = ~0.30s silence + 0.20s speech) inflates
        # utterance_seconds at utterance start; require enough genuine voiced speech
        # before the first partial so Qwen3-ASR does not decode a mostly-silent clip
        # and echo system_prompt.
        min_voiced = min(cfg.partial_min_audio_seconds, max(0.0, cfg.partial_min_voiced_seconds))
        return utterance.voiced_seconds >= min_voiced - 1e-9

    def _use_native_streaming(self) -> bool:
        return (
            self._config.native_streaming_enabled
            and supports_native_streaming(self._model)
        )

    def _get_streaming_session(self, utterance: _UtteranceState) -> Qwen3StreamingSession:
        if utterance.streaming_session is None:
            utterance.streaming_session = Qwen3StreamingSession(self._model)
        return utterance.streaming_session

    def _native_seal_reason(self, seconds: float, utterance: _UtteranceState) -> str | None:
        cfg = self._config
        max_sec = max(cfg.input_block_seconds, cfg.streaming_max_audio_seconds)
        if seconds >= max_sec:
            return "streaming_max_audio"
        roll_silence = max(cfg.input_block_seconds, cfg.partial_roll_silence_seconds)
        if (
            cfg.streaming_seal_min_seconds > 0
            and cfg.partial_roll_silence_seconds > 0
            and seconds >= cfg.streaming_seal_min_seconds
            and utterance.silence_run_seconds >= roll_silence
        ):
            return "streaming_pause_seal"
        return None

    def _checkpoint_due(self, utterance: _UtteranceState, seconds: float) -> bool:
        if self._use_native_streaming():
            return self._native_seal_reason(seconds, utterance) is not None
        if seconds >= max(self._config.input_block_seconds, self._config.rolling_max_audio_seconds):
            return True
        reason = self._utterance_roll_reason(seconds, utterance)
        if reason is None:
            return False
        previous = utterance.last_checkpoint_audio_seconds
        retry = max(self._config.input_block_seconds, self._config.rolling_retry_audio_seconds)
        return previous is None or seconds - previous >= retry - 1e-9

    def _endpoint_decision(self, utterance: _UtteranceState, base_end_silence: float) -> EndpointDecision:
        partial_fresh = (
            utterance.last_partial_voice_at is not None
            and utterance.last_partial_voice_at >= utterance.last_voice_at - 1e-9
        )
        return compute_end_silence_threshold(
            base_end_silence,
            utterance.last_partial_text,
            partial_fresh=partial_fresh,
            config=self._config,
        )

    def _audio_processing_due(self) -> bool:
        utterance = self._utterance
        if utterance is None:
            return False
        end_decision = self._endpoint_decision(utterance, max(0.05, self._config.vad_end_silence_seconds))
        return (
            utterance.silence_run_seconds >= end_decision.threshold_seconds - 1e-9
            or self._checkpoint_due(utterance, self._audio_seconds(utterance.blocks))
        )

    def _process_active_utterance(self, end_silence_threshold: float) -> None:
        cfg = self._config
        assert self._model is not None
        now = time.perf_counter()

        with self._lock:
            utterance = self._utterance

        if utterance is None:
            return

        utterance_seconds = self._audio_seconds(utterance.blocks)
        end_decision = self._endpoint_decision(utterance, end_silence_threshold)
        # Finalize before refreshing partial text to avoid transcribing the same
        # audio twice when an utterance ends on a partial refresh tick.
        if utterance.silence_run_seconds >= end_decision.threshold_seconds - 1e-9:
            self._release_utterance()
            if not utterance.audio_incomplete and max(utterance.audio_seconds, utterance_seconds) < cfg.vad_min_utterance_seconds:
                self._reset_streaming_session(
                    utterance.streaming_session,
                    clear_gpu_cache=not self.is_listening(),
                )
                return
            self._finalize_utterance(utterance, reason="silence", endpoint=end_decision)
            return

        if self._checkpoint_due(utterance, utterance_seconds):
            if self._use_native_streaming():
                self._seal_native_streaming_window(utterance)
            else:
                self._checkpoint_utterance(utterance)
            return

        if self._catching_up or utterance.audio_incomplete:
            return

        if self._use_native_streaming():
            if self._should_prefetch_speculative_final(utterance, utterance_seconds, end_decision):
                self._prefetch_speculative_final(utterance, end_decision=end_decision)
                return
            # Avoid redundant partial decodes during silence once speculative final is ready for this pause.
            if (
                utterance.speculative_final is not None
                and utterance.speculative_final.last_voice_at == utterance.last_voice_at
                and (not cfg.requires_post_processor_llm or utterance.speculative_final.polish_result is not None)
            ):
                return
            if (
                self._has_min_partial_audio(utterance, utterance_seconds)
                and now - utterance.last_partial_at >= cfg.partial_interval_seconds
            ):
                partial_call_at = time.perf_counter()
                voice_snapshot = utterance.last_voice_at
                effective_cfg = self._config_for_utterance(utterance)
                session = self._get_streaming_session(utterance)
                step = session.decode(utterance.blocks, effective_cfg, is_final=False)
                utterance.record_encoder(step)
                self._last_asr_activity_at = time.perf_counter()
                utterance.last_partial_at = partial_call_at
                if utterance.first_partial_decode_ms is None:
                    utterance.first_partial_decode_ms = step.elapsed_ms
                utterance.max_partial_ms = max(utterance.max_partial_ms, step.elapsed_ms)
                if is_prompt_echo_hallucination(step.text, effective_cfg.system_prompt, utterance_seconds):
                    utterance.prompt_echo_count += 1
                    if utterance.prompt_echo_count >= 2:
                        utterance.suppress_system_prompt = True
                    utterance.speculative_final = None
                    rec_text, rec_ms, recovered_ran = self._recover_prompt_echo(
                        utterance, session,
                        utterance.blocks,
                        effective_cfg,
                        is_final=False,
                    )
                    if recovered_ran:
                        utterance.max_partial_ms = max(utterance.max_partial_ms, step.elapsed_ms + rec_ms)
                        if rec_text and not should_drop_final_text(rec_text, cfg):
                            utterance.last_partial_voice_at = voice_snapshot
                            partial_text = utterance.transcript.update(rec_text)
                            self._publish_partial(utterance, partial_text, partial_call_at)
                            logger.info(
                                "recovered prompt_echo partial u=%s audio_s=%.2f ms=%.1f len=%s suppressed=%s",
                                utterance.utterance_id,
                                utterance_seconds,
                                rec_ms,
                                len(rec_text),
                                utterance.suppress_system_prompt,
                            )
                        else:
                            logger.info(
                                "suppressed silent prompt_echo partial u=%s audio_s=%.2f ms=%.1f",
                                utterance.utterance_id,
                                utterance_seconds,
                                rec_ms,
                            )
                        return
                    # Legacy fallback when session does not expose clear_decode_state().
                    self._reset_streaming_session(session, clear_gpu_cache=not self.is_listening())
                    logger.warning("dropped prompt_echo partial u=%s audio_s=%.2f", utterance.utterance_id, utterance_seconds)
                    return
                utterance.last_partial_voice_at = voice_snapshot
                partial_text = utterance.transcript.update(step.text)
                self._publish_partial(utterance, partial_text, partial_call_at)
                logger.debug(
                    "stream_partial u=%s audio_s=%.2f ms=%.1f pref=%s gen=%s cached=%s enc=%s",
                    utterance.utterance_id,
                    utterance_seconds,
                    step.elapsed_ms,
                    step.prefix_tokens,
                    step.generated_tokens,
                    step.cached_blocks,
                    step.encoded_blocks,
                )
            return

        partial_limit = (
            cfg.rolling_max_audio_seconds
            if cfg.partial_max_audio_seconds > 0 and cfg.rolling_max_audio_seconds > cfg.partial_max_audio_seconds
            else cfg.partial_max_audio_seconds
        )
        within_partial_window = (
            partial_limit <= 0
            or utterance_seconds <= partial_limit
        )

        if (
            self._has_min_partial_audio(utterance, utterance_seconds)
            and within_partial_window
            and now - utterance.last_partial_at >= cfg.partial_interval_seconds
        ):
            partial_call_at = time.perf_counter()
            voice_snapshot = utterance.last_voice_at
            effective_cfg = self._config_for_utterance(utterance)
            hypothesis = stream_utterance_text(self._model, utterance.blocks, effective_cfg)
            decode_ms = (time.perf_counter() - partial_call_at) * 1000.0
            self._last_asr_activity_at = time.perf_counter()
            if utterance.first_partial_decode_ms is None:
                utterance.first_partial_decode_ms = decode_ms
            utterance.max_partial_ms = max(utterance.max_partial_ms, decode_ms)
            utterance.last_partial_at = partial_call_at
            utterance.last_partial_voice_at = voice_snapshot
            partial_text = utterance.transcript.update(hypothesis)
            self._publish_partial(utterance, partial_text, partial_call_at)

    def _seal_native_streaming_window(self, utterance: _UtteranceState) -> None:
        """Bound native streaming audio length on very long utterances without ending the sentence."""
        seconds = self._audio_seconds(utterance.blocks)
        utterance.audio_seconds = max(utterance.audio_seconds, seconds)
        reason = self._native_seal_reason(seconds, utterance) or "streaming_max_audio"
        called_at = time.perf_counter()
        _, _, cfg = self._config.snapshot_for_decode()
        effective_cfg = self._config_for_utterance(utterance, cfg)
        session = self._get_streaming_session(utterance)
        step = session.decode(utterance.blocks, effective_cfg, is_final=True)
        utterance.record_encoder(step)
        hypothesis = step.text
        if is_prompt_echo_hallucination(hypothesis, effective_cfg.system_prompt, seconds):
            hypothesis, _, _ = self._recover_prompt_echo(
                utterance, session, utterance.blocks, effective_cfg, is_final=True
            )
            if should_drop_final_text(hypothesis, cfg):
                self._reject_window(utterance)
                hypothesis = ""
        visible = utterance.transcript.seal_window(hypothesis)
        self._reset_streaming_session(session, clear_gpu_cache=not self.is_listening())
        utterance.blocks = []
        utterance.window_has_voice = False
        utterance.speculative_final = None
        utterance.last_partial_at = called_at
        utterance.native_seal_count += 1
        self._publish_partial(utterance, visible, called_at)
        logger.info(
            "stream_seal_metrics u=%s reason=%s audio_seconds=%.2f ms=%.1f pref=%s gen=%s cached=%s",
            utterance.utterance_id,
            reason,
            seconds,
            step.elapsed_ms,
            step.prefix_tokens,
            step.generated_tokens,
            step.cached_blocks,
        )

    def _reject_window(self, utterance: _UtteranceState) -> None:
        # A failed retry is not an ordinary blank final. Never promote the
        # previous partial from the rejected window to a confirmed sentence.
        utterance.transcript.discard_draft()
        self._callback.on_warning("Could not confirm a speech segment.", "unconfirmed_segment")

    @staticmethod
    def _recover_prompt_echo(
        utterance: _UtteranceState,
        session: Qwen3StreamingSession,
        blocks: list[AudioBlock],
        effective_cfg: AsrConfig,
        *,
        is_final: bool,
    ) -> tuple[str, float, bool]:
        """Re-decode cached audio features without system_prompt after an echo hallucination."""
        clear_fn = getattr(session, "clear_decode_state", None)
        if not effective_cfg.system_prompt or not callable(clear_fn):
            return "", 0.0, False
        clear_fn()
        zero_prompt_cfg = dataclasses.replace(effective_cfg, system_prompt="")
        rec_step = session.decode(blocks, zero_prompt_cfg, is_final=is_final, mutate_session=False)
        utterance.record_encoder(rec_step)
        seconds = sum(len(b.samples) for b in blocks) / float(effective_cfg.sample_rate)
        if is_prompt_echo_hallucination(rec_step.text, effective_cfg.system_prompt, seconds, explicit_only=True):
            return "", rec_step.elapsed_ms, True
        return rec_step.text, rec_step.elapsed_ms, True

    def _config_for_utterance(self, utterance: _UtteranceState, cfg: AsrConfig | None = None) -> AsrConfig:
        cfg = cfg or self._config
        if utterance.suppress_system_prompt:
            return dataclasses.replace(cfg, system_prompt="") if cfg.system_prompt else cfg
        committed = utterance.transcript.committed
        if not cfg.previous_final_context_enabled or not committed:
            return cfg
        merged_prompt = merge_context_system_prompt(
            cfg.system_prompt,
            committed,
            cfg.previous_final_context_chars,
        )
        if merged_prompt == cfg.system_prompt:
            return cfg
        return dataclasses.replace(cfg, system_prompt=merged_prompt)

    def _publish_partial(self, utterance: _UtteranceState, text: str, called_at: float) -> None:
        del called_at
        if text and text != utterance.last_partial_text:
            utterance.partial_count += 1
            utterance.last_partial_text = text
            if utterance.first_emit_at is None:
                utterance.first_emit_at = time.perf_counter()
                utterance.first_emit_kind = "partial"
            self._emit_partial(utterance, text)

    def _overlap_audio_blocks(self, blocks: list[AudioBlock]) -> list[AudioBlock]:
        """Keep actual tail audio, cutting at the center of a sustained quiet valley."""
        if len(blocks) < 2:
            return []
        seconds = self._audio_seconds(blocks)
        block_sec = max(1e-3, seconds / len(blocks))
        overlap = min(max(self._config.input_block_seconds, self._config.rolling_overlap_seconds), seconds / 2)
        target = seconds - overlap
        min_side = min(max(self._config.input_block_seconds, 1.2), seconds * 0.25)
        search_low = max(min_side, target - 1.2)
        search_high = min(seconds - min_side, target + 0.8)

        frame_sq = [audio_rms(block.samples) ** 2 for block in blocks]
        win_frames = max(1, min(int(round(0.16 / block_sec)), max(1, len(blocks) // 3)))
        half_left = win_frames // 2
        half_right = max(1, win_frames - half_left)
        quiet_floor = self._active_threshold * 0.5 if self._active_threshold > 0 else 0.0

        elapsed = 0.0
        candidates: list[tuple[float, float, int]] = []
        for index, block in enumerate(blocks):
            if index and search_low - 1e-9 <= elapsed <= search_high + 1e-9:
                lo = max(0, index - half_left)
                hi = min(len(blocks), index + half_right)
                window_rms = float(np.sqrt(sum(frame_sq[lo:hi]) / max(1, hi - lo)))
                effective_rms = max(window_rms, quiet_floor)
                candidates.append((effective_rms, abs(elapsed - target), index))
            elapsed += len(block.samples) / float(self._config.sample_rate)
        if candidates:
            _, _, start = min(candidates)
        else:
            start = max(1, len(blocks) // 2)
        return blocks[start:]

    def _fallback_vad_to_rms(self, entry: str, exc: Exception) -> RmsSpeechDetector:
        """运行中 VAD 后端抛错时一次性永久切回 RMS，刷新环境门限并保持工作线程存活。"""
        old_backend = self._vad.backend_name
        logger.warning(
            "VAD backend=%s failed in %s (%s: %s); switching permanently to rms VAD",
            old_backend,
            entry,
            type(exc).__name__,
            exc,
        )
        rms = RmsSpeechDetector()
        self._vad = rms
        self._apply_rms_fallback_threshold(entry)
        return rms

    def _blocks_have_speech(self, blocks: list[AudioBlock]) -> bool:
        """检查音频块切片是否含有效人声（Silero 走无状态批量校验，RMS 维持逐块门限）。"""
        if not blocks:
            return False
        if self._vad.backend_name == "rms":
            return any(audio_rms(b.samples) >= self._active_threshold for b in blocks)
        joined = np.concatenate([b.samples for b in blocks])
        try:
            result = self._vad.has_speech(joined, rms_threshold=self._active_threshold)
        except Exception as exc:
            self._fallback_vad_to_rms("has_speech", exc)
            return any(audio_rms(b.samples) >= self._active_threshold for b in blocks)
        if self._vad.backend_name == "rms":
            self._apply_rms_fallback_threshold("has_speech")
            return any(audio_rms(b.samples) >= self._active_threshold for b in blocks)
        return result

    def _checkpoint_utterance(self, utterance: _UtteranceState) -> None:
        """Move a bounded compute window while retaining sentence ownership."""
        cfg = self._config
        assert self._model is not None
        seconds = self._audio_seconds(utterance.blocks)
        utterance.audio_seconds = max(utterance.audio_seconds, seconds)
        reason = self._utterance_roll_reason(seconds, utterance) or "resource_limit"
        called_at = time.perf_counter()
        voice_snapshot = utterance.last_voice_at
        _, _, cfg = self._config.snapshot_for_decode()
        effective_cfg = self._config_for_utterance(utterance, cfg)
        hypothesis = generate_utterance_text(self._model, utterance.blocks, effective_cfg)
        if is_prompt_echo_hallucination(hypothesis, effective_cfg.system_prompt, seconds):
            hypothesis = generate_utterance_text(
                self._model, utterance.blocks, dataclasses.replace(effective_cfg, system_prompt="")
            )
            if (should_drop_final_text(hypothesis, cfg)
                    or is_prompt_echo_hallucination(hypothesis, effective_cfg.system_prompt, seconds, explicit_only=True)):
                # At a soft checkpoint the original audio is still available.
                # Defer; only discard when the hard memory limit forces a cut.
                if seconds < max(cfg.input_block_seconds, cfg.rolling_max_audio_seconds) - 1e-9:
                    utterance.last_checkpoint_audio_seconds = seconds
                    return
                self._reject_window(utterance)
                hypothesis = ""
        visible = utterance.transcript.update(hypothesis)
        utterance.last_partial_at = called_at
        utterance.last_partial_voice_at = voice_snapshot
        overlap_blocks = self._overlap_audio_blocks(utterance.blocks)
        prefix_blocks = utterance.blocks[:len(utterance.blocks) - len(overlap_blocks)]
        overlap_hypothesis = (
            generate_utterance_text(self._model, overlap_blocks, effective_cfg)
            if self._blocks_have_speech(overlap_blocks)
            else ""
        )
        # A suffix alone does not establish the audio/text boundary: an
        # overlap decode can omit its first words. Independently decode the
        # audio leaving the window only when overlap already matches the suffix,
        # avoiding wasted GPU decodes on rejected checkpoints.
        prefix_hypothesis = (
            generate_utterance_text(self._model, prefix_blocks, effective_cfg)
            if (
                utterance.transcript.can_anchor_overlap(hypothesis, overlap_hypothesis)
                and self._blocks_have_speech(prefix_blocks)
            )
            else ""
        )
        accepted = utterance.transcript.checkpoint(hypothesis, overlap_hypothesis, prefix_hypothesis)
        error = utterance.transcript.last_error
        hard_limit = max(cfg.input_block_seconds, cfg.rolling_max_audio_seconds)
        fallback = not accepted and seconds >= hard_limit - 1e-9
        if accepted:
            utterance.blocks = overlap_blocks
            utterance.window_has_voice = self._blocks_have_speech(overlap_blocks)
            utterance.last_checkpoint_audio_seconds = None
        elif fallback:
            visible = utterance.transcript.seal_window(hypothesis)
            utterance.blocks = []
            utterance.window_has_voice = False
            utterance.last_checkpoint_audio_seconds = None
            message = f"utterance {utterance.utterance_id}: audio alignment failed at resource limit; sealed window"
            logger.warning("rolling_fallback u=%s audio_seconds=%.2f error=%s", utterance.utterance_id, seconds, error)
            self._callback.on_warning(message, "rolling_alignment_fallback")
        else:
            utterance.last_checkpoint_audio_seconds = seconds
        self._publish_partial(utterance, visible, called_at)
        logger.info(
            "checkpoint_metrics u=%s reason=%s audio_seconds=%.2f retained_seconds=%.2f "
            "accepted=%s fallback=%s alignment_error=%s checkpoint_ms=%.1f",
            utterance.utterance_id, reason, seconds, self._audio_seconds(utterance.blocks),
            accepted, fallback, error, (time.perf_counter() - called_at) * 1000,
        )

    def _emit_partial(self, utterance: _UtteranceState, text: str) -> None:
        if utterance.audio_incomplete:
            return
        logger.debug("partial u=%s len=%s", utterance.utterance_id, len(text))
        self._callback.on_partial(
            utterance.utterance_id, text, self._utterance_timestamp(utterance)
        )

    def _utterance_timestamp(self, utterance: _UtteranceState) -> float:
        if utterance.speech_started_at_unix is None:
            utterance.speech_started_at_unix = utterance.speech_started_at + self._clock_offset()
        return utterance.speech_started_at_unix

    def _should_prefetch_speculative_final(
        self,
        utterance: _UtteranceState,
        utterance_seconds: float,
        end_decision: EndpointDecision,
    ) -> bool:
        cfg = self._config
        if not cfg.speculative_final_prefetch_enabled or not utterance.window_has_voice:
            return False
        if max(utterance.audio_seconds, utterance_seconds) < cfg.vad_min_utterance_seconds:
            return False
        min_silence = max(
            cfg.final_trailing_silence_keep_seconds + 0.02,
            cfg.speculative_prefetch_silence_seconds,
        )
        if utterance.silence_run_seconds < min_silence - 1e-9:
            return False
        if utterance.silence_run_seconds >= end_decision.threshold_seconds - 1e-9:
            return False
        effective_cfg = self._config_for_utterance(utterance)
        spec = utterance.speculative_final
        current_domain = detect_translation_domain(cfg.session_context) if cfg.translation_active else ""
        asr_spec_valid = (
            spec is not None
            and spec.last_voice_at == utterance.last_voice_at
            and spec.matches_config(
                cfg,
                effective_cfg.system_prompt,
                current_domain,
                input_language_epoch=cfg.input_language_epoch,
            )
        )
        if not asr_spec_valid:
            return True
        # Stage 1 (ASR) already completed; trigger Stage 2 (OralPolisher / translate) only once
        # we enter the finalization lead window so brief mid-sentence pauses never block live ASR.
        if (
            cfg.requires_post_processor_llm
            and spec is not None
            and not spec.is_prompt_echo
            and spec.polish_result is None
            and self._ready_for_speculative_polish(utterance, end_decision)
        ):
            return True
        return False

    def _ready_for_speculative_polish(
        self,
        utterance: _UtteranceState,
        end_decision: EndpointDecision | None,
    ) -> bool:
        if end_decision is None:
            return True
        lead = max(0.20, float(self._config.speculative_polish_lead_seconds))
        remaining = end_decision.threshold_seconds - utterance.silence_run_seconds
        return remaining <= lead + 1e-9

    def _prefetch_speculative_final(
        self,
        utterance: _UtteranceState,
        *,
        end_decision: EndpointDecision | None = None,
    ) -> None:
        """Two-stage speculative prefetch: Stage 1 runs fast ASR at 0.32s silence; Stage 2 runs
        OralPolisher/translation only after confirming no new speech arrived and within the lead window."""
        # IPC may switch languages while decoding. Take an atomic config snapshot so
        # language/output_language pairs are never torn, and never stamp an old
        # hypothesis with the new language or prompt at the end of prefetch.
        _, decode_input_epoch, cfg = self._config.snapshot_for_decode()
        final_blocks = self._final_audio_blocks(utterance)
        if not final_blocks:
            return
        final_audio_seconds = self._audio_seconds(final_blocks)
        effective_cfg = self._config_for_utterance(utterance, cfg)
        voice_snapshot = utterance.last_voice_at
        current_domain = detect_translation_domain(cfg.session_context) if cfg.translation_active else ""
        existing = utterance.speculative_final
        reuse_stage1 = (
            existing is not None
            and existing.last_voice_at == voice_snapshot
            and existing.final_block_count == len(final_blocks)
            and existing.matches_config(
                cfg,
                effective_cfg.system_prompt,
                current_domain,
                input_language_epoch=decode_input_epoch,
            )
        )

        polish_source = None
        if reuse_stage1 and existing is not None:
            hypothesis = existing.hypothesis
            is_echo = existing.is_prompt_echo
            asr_ms = existing.asr_ms
            cached_blocks = existing.cached_blocks
            polish_result = existing.polish_result
            polish_source = existing.polish_source
        else:
            called_at = time.perf_counter()
            session = self._get_streaming_session(utterance)
            step = session.decode(final_blocks, effective_cfg, is_final=True, mutate_session=False)
            utterance.record_encoder(step)
            self._last_asr_activity_at = time.perf_counter()
            hypothesis = step.text
            asr_ms = step.elapsed_ms
            cached_blocks = step.cached_blocks
            is_echo = bool(
                hypothesis
                and is_prompt_echo_hallucination(hypothesis, effective_cfg.system_prompt, final_audio_seconds)
            )
            if is_echo:
                rec_text, rec_ms, recovered_ran = self._recover_prompt_echo(
                    utterance, session,
                    final_blocks,
                    effective_cfg,
                    is_final=True,
                )
                if recovered_ran and rec_text and not should_drop_final_text(rec_text, cfg):
                    hypothesis = rec_text
                    is_echo = False
                    logger.info(
                        "recovered prompt_echo prefetch u=%s audio_s=%.2f ms=%.1f len=%s",
                        utterance.utterance_id,
                        final_audio_seconds,
                        rec_ms,
                        len(rec_text),
                    )
                elif not recovered_ran:
                    self._reset_streaming_session(session, clear_gpu_cache=False)

            # A settings change during decode invalidates this draft as well
            # as its final. Do not publish it under the new language route.
            _, cur_input_epoch, cur_cfg = self._config.snapshot_for_decode()
            if (decode_input_epoch != cur_input_epoch
                    or cfg.language != cur_cfg.language
                    or cfg.effective_output_language() != cur_cfg.effective_output_language()
                    or cfg.system_prompt != cur_cfg.system_prompt):
                utterance.speculative_final = None
                return
            # Refresh live partial text with the clean trimmed hypothesis so semantic endpointing sees closing punctuation.
            if hypothesis and not is_echo:
                utterance.last_partial_at = called_at
                utterance.last_partial_voice_at = voice_snapshot
                partial_text = utterance.transcript.update(hypothesis)
                self._publish_partial(utterance, partial_text, called_at)
                # Re-evaluate endpointing now that fresh closing punctuation is visible!
                end_decision = self._endpoint_decision(utterance, max(0.05, cfg.vad_end_silence_seconds))
            polish_result = None

        # Before spending 100–900ms on OralPolisher / translation, check whether the user already
        # resumed speaking during Stage 1, and wait if we are still in a long thinking pause.
        if end_decision is None:
            end_decision = self._endpoint_decision(utterance, max(0.05, cfg.vad_end_silence_seconds))
        run_stage2 = (
            not is_echo
            and not self._catching_up
            and cfg.requires_post_processor_llm
            and polish_result is None
            and self._ready_for_speculative_polish(utterance, end_decision)
        )
        if run_stage2:
            if not self._audio_queue.empty():
                self._drain_audio_blocks()
                if (utterance.audio_incomplete
                        or utterance.last_voice_at != voice_snapshot
                        or utterance.silence_run_seconds <= 0.0):
                    # User resumed speaking mid-prefetch: drop stale Stage 1 & skip Stage 2.
                    utterance.speculative_final = None
                    return
                if self._catching_up:
                    # Backlog accumulated during Stage 1 without new speech on this utterance:
                    # keep Stage 1 ASR cached so finalize does not re-decode the whole utterance.
                    run_stage2 = False
        if run_stage2:
            candidate_final = utterance.transcript.preview_finish(hypothesis)
            if candidate_final and not should_drop_final_text(candidate_final, cfg):
                polish_source = candidate_final  # Cache identity uses the unmodified transcript.
                candidate_final = _prepare_final(candidate_final, cfg)
                process_fn = getattr(self._polisher, "process_final", None)

                def _utterance_committed() -> bool:
                    return (
                        end_decision is not None
                        and utterance.silence_run_seconds >= end_decision.threshold_seconds - 1e-9
                    )

                def _abort_for_live_speech() -> bool:
                    if not self.is_listening() or not self._control_queue.empty():
                        return True
                    # Once silence has crossed the endpoint threshold, this utterance is already
                    # committed to finalize (no longer speculative): stop calling _drain_audio_blocks()
                    # (which breaks immediately on _audio_processing_due and would otherwise let
                    # trailing silence pile up into a false audio_catchup self-abort) and finish polish.
                    if _utterance_committed():
                        return False
                    if cfg.final_audio_trim_enabled and not self._audio_queue.empty():
                        self._drain_audio_blocks()
                    if _utterance_committed():
                        return False
                    return (
                        self._catching_up
                        or utterance.audio_incomplete
                        or utterance.last_voice_at != voice_snapshot
                        or utterance.silence_run_seconds <= 0.0
                    )

                if callable(process_fn):
                    try:
                        polish_result = process_fn(
                            candidate_final,
                            cfg,
                            should_abort=_abort_for_live_speech,
                        )
                    except TypeError:
                        polish_result = process_fn(candidate_final, cfg)
                else:
                    polish_result = self._polisher.polish(candidate_final, cfg)

                resumed_or_invalid = (
                    utterance.audio_incomplete
                    or utterance.last_voice_at != voice_snapshot
                    or utterance.silence_run_seconds <= 0.0
                )
                if (polish_result is not None and polish_result.mode == "aborted") or resumed_or_invalid:
                    utterance.spec_aborted_count += 1
                    utterance.speculative_final = None
                    return

        utterance.speculative_final = _SpeculativeFinal(
            last_voice_at=voice_snapshot,
            final_block_count=len(self._final_audio_blocks(utterance)),
            system_prompt=effective_cfg.system_prompt,
            oral_polish_enabled=cfg.oral_polish_enabled,
            hypothesis="" if is_echo else hypothesis,
            is_prompt_echo=is_echo,
            polish_result=polish_result,
            asr_ms=asr_ms,
            cached_blocks=cached_blocks,
            output_language=cfg.effective_output_language(),
            translation_domain=current_domain,
            input_language=cfg.language,
            input_language_epoch=decode_input_epoch,
            polish_source=polish_source,
            unit_normalization_enabled=cfg.unit_normalization_enabled,
        )
        logger.debug(
            "speculative_prefetch u=%s stage2=%s asr_ms=%.1f polish_ms=%.1f",
            utterance.utterance_id,
            polish_result is not None,
            asr_ms,
            polish_result.elapsed_ms if polish_result is not None else 0.0,
        )

    def _post_process_final_for_route(
        self,
        utterance_id: int,
        raw_final_text: str,
        decoded_lang: str,
        route_cfg: AsrConfig,
        *,
        cached_polish: PolishResult | None = None,
    ) -> tuple[str, bool, str, str, bool]:
        """Run polish/translation strictly aligned with ``route_cfg``'s confirmed output language.

        Returns ``(final_text, translation_failed, polish_suffix, desired_output_language, needs_translation)``.
        """
        desired_out = route_cfg.effective_output_language()
        needs_translation = desired_out.lower() != decoded_lang.lower()
        effective_post_cfg = dataclasses.replace(
            route_cfg,
            language=decoded_lang,
            output_language=desired_out,
        )
        if not raw_final_text or should_drop_final_text(raw_final_text, effective_post_cfg):
            return raw_final_text, False, "", desired_out, needs_translation
        if cached_polish is None:
            raw_final_text = _prepare_final(raw_final_text, effective_post_cfg)
        if not effective_post_cfg.requires_post_processor_llm:
            return raw_final_text, False, "", desired_out, False

        polish_res = cached_polish
        if polish_res is None:
            # A long final decode can itself have accumulated new speech.
            if self._audio_queue.qsize() * effective_post_cfg.input_block_seconds >= 2.0:
                self._check_audio_pressure()
            if self._catching_up and not needs_translation:
                polish_res = PolishResult(
                    clean_oral_rules(raw_final_text) or raw_final_text,
                    "rules_only",
                    "backlog",
                    0.0,
                )
            else:
                if needs_translation or needs_polish_model(clean_oral_rules(raw_final_text), effective_post_cfg):
                    on_polishing = getattr(self._callback, "on_polishing", None)
                    if callable(on_polishing):
                        on_polishing(utterance_id)
                process_fn = getattr(self._polisher, "process_final", None)
                polish_res = (process_fn if callable(process_fn) else self._polisher.polish)(
                    raw_final_text,
                    effective_post_cfg,
                )

        translation_failed = False
        if needs_translation:
            target_mode = f"translate_{desired_out}"
            translation_failed = polish_res.mode not in (target_mode, target_mode + "_tech")
        final_text = "" if translation_failed else polish_res.text
        polish_suffix = f" polish={polish_res.mode}({polish_res.reason},{polish_res.elapsed_ms:.0f}ms)"
        # Only log the attempts for the selected final (including prefetch hits).
        for prefix, check in zip(("tr_", "tr_retry_"), getattr(polish_res, "translation_checks", ())):
            polish_suffix += check.log_fields(prefix)
        return final_text, translation_failed, polish_suffix, desired_out, needs_translation

    def _finalize_utterance(
        self,
        utterance: _UtteranceState,
        *,
        force_short: bool = False,
        reason: str = "final",
        endpoint: EndpointDecision | None = None,
    ) -> None:
        # Take an atomic config snapshot + input-language epoch at decode start so
        # multi-field IPC updates cannot tear (language, output_language) and a
        # mid-decode input-language switch never writes old history into the new language.
        _, decode_input_epoch, cfg = self._config.snapshot_for_decode()
        assert self._model is not None
        window_seconds = self._audio_seconds(utterance.blocks)
        utterance_seconds = max(utterance.audio_seconds, window_seconds)
        if utterance.audio_incomplete:
            logger.warning("filtered u=%s reason=audio_loss", utterance.utterance_id)
            self._callback.on_filtered(utterance.utterance_id, "", "audio_loss", self._utterance_timestamp(utterance))
            self._reset_streaming_session(utterance.streaming_session, clear_gpu_cache=not self.is_listening())
            return
        if not force_short and utterance_seconds < cfg.vad_min_utterance_seconds:
            return

        final_blocks = self._final_audio_blocks(utterance)
        final_audio_seconds = self._audio_seconds(final_blocks)
        final_start = time.perf_counter()
        # A resource fallback can leave only newly captured silence. Do not
        # decode that silence or discard text confirmed in earlier windows.
        effective_cfg = self._config_for_utterance(utterance, cfg)
        native_streaming = self._use_native_streaming()
        cached_blocks = 0

        current_domain = detect_translation_domain(cfg.session_context) if cfg.translation_active else ""
        spec = utterance.speculative_final
        spec_asr_hit = (
            spec is not None
            and spec.last_voice_at == utterance.last_voice_at
            and spec.final_block_count == len(final_blocks)
            and spec.matches_config(
                cfg,
                effective_cfg.system_prompt,
                current_domain,
                input_language_epoch=decode_input_epoch,
            )
        )
        speculative_hit = spec_asr_hit and (
            not cfg.requires_post_processor_llm
            or (spec is not None and (spec.is_prompt_echo or spec.polish_result is not None))
        )
        spec_miss_reason = ""
        if not speculative_hit:
            if spec_asr_hit:
                spec_miss_reason = "asr_only_hit"
            elif spec is None:
                spec_miss_reason = "flush" if reason == "flush" else "no_prefetch"
            elif spec.last_voice_at != utterance.last_voice_at or spec.final_block_count != len(final_blocks):
                spec_miss_reason = "voice_changed"
            else:
                spec_miss_reason = "config_changed"
        utterance.speculative_final = None

        polish_suffix = ""
        if spec_asr_hit:
            assert spec is not None
            cached_blocks = spec.cached_blocks
            if spec.is_prompt_echo:
                logger.warning("filtered prompt_echo final u=%s final_audio_seconds=%.2f", utterance.utterance_id, final_audio_seconds)
                if not utterance.transcript.committed:
                    self._callback.on_filtered(utterance.utterance_id, "", "prompt_echo", self._utterance_timestamp(utterance))
                    self._reset_streaming_session(utterance.streaming_session, clear_gpu_cache=not self.is_listening())
                    return
                self._reject_window(utterance)
                hypothesis = ""
            else:
                hypothesis = spec.hypothesis
        else:
            if final_blocks and utterance.window_has_voice:
                if native_streaming:
                    session = self._get_streaming_session(utterance)
                    step = session.decode(final_blocks, effective_cfg, is_final=True)
                    utterance.record_encoder(step)
                    self._last_asr_activity_at = time.perf_counter()
                    hypothesis = step.text
                    cached_blocks = step.cached_blocks
                else:
                    hypothesis = generate_utterance_text(self._model, final_blocks, effective_cfg)
                    self._last_asr_activity_at = time.perf_counter()
            else:
                hypothesis = ""
            if hypothesis and is_prompt_echo_hallucination(hypothesis, effective_cfg.system_prompt, final_audio_seconds):
                recovered_final = False
                if native_streaming:
                    session = self._get_streaming_session(utterance)
                    rec_text, rec_ms, recovered_ran = self._recover_prompt_echo(
                        utterance, session,
                        final_blocks,
                        effective_cfg,
                        is_final=True,
                    )
                    if recovered_ran and rec_text and not should_drop_final_text(rec_text, cfg):
                        hypothesis = rec_text
                        recovered_final = True
                        logger.info(
                            "recovered prompt_echo final u=%s audio_s=%.2f ms=%.1f len=%s",
                            utterance.utterance_id,
                            final_audio_seconds,
                            rec_ms,
                            len(rec_text),
                        )
                if not recovered_final:
                    logger.warning("filtered prompt_echo final u=%s final_audio_seconds=%.2f", utterance.utterance_id, final_audio_seconds)
                    hypothesis = ""
                    if not utterance.transcript.committed:
                        self._callback.on_filtered(utterance.utterance_id, "", "prompt_echo", self._utterance_timestamp(utterance))
                        self._reset_streaming_session(
                            utterance.streaming_session,
                            clear_gpu_cache=not self.is_listening(),
                        )
                        return
                    self._reject_window(utterance)
        # Re-read the confirmed output route atomically AFTER ASR decode so hot-switching
        # output_language during decode never leaks untranslated source text into final.
        raw_final_text = utterance.transcript.finish(hypothesis)
        decoded_lang = cfg.language
        _, post_cfg = self._config.snapshot()
        desired_out = post_cfg.effective_output_language()
        post_domain = detect_translation_domain(post_cfg.session_context) if desired_out.lower() != decoded_lang.lower() else ""
        cached_polish: PolishResult | None = None
        if spec_asr_hit and spec is not None and spec.polish_result is not None:
            spec_matches_post = (
                not spec.is_prompt_echo
                # A single-window result can be identified by the hypothesis
                # itself. After a seal the entire composed source must match.
                and (spec.polish_source if spec.polish_source is not None else spec.hypothesis) == raw_final_text
                and (not spec.output_language or spec.output_language.lower() == desired_out.lower())
                and spec.oral_polish_enabled == post_cfg.oral_polish_enabled
                and spec.unit_normalization_enabled == post_cfg.unit_normalization_enabled
                and (not post_domain or not spec.translation_domain or spec.translation_domain == post_domain)
            )
            if spec_matches_post:
                cached_polish = spec.polish_result
            else:
                speculative_hit = False
                spec_miss_reason = "config_changed"
        elif desired_out.lower() != cfg.effective_output_language().lower() or post_cfg.oral_polish_enabled != cfg.oral_polish_enabled:
            speculative_hit = False
            spec_miss_reason = "config_changed"

        final_text, translation_failed, polish_suffix, emitted_out_lang, emitted_translation = (
            self._post_process_final_for_route(
                utterance.utterance_id,
                raw_final_text,
                decoded_lang,
                post_cfg,
                cached_polish=cached_polish,
            )
        )

        # Re-check one final time right before emit in case output_language changed during LLM post-processing.
        _, emit_cfg = self._config.snapshot()
        if (emit_cfg.effective_output_language().lower() != emitted_out_lang.lower()
                or emit_cfg.unit_normalization_enabled != post_cfg.unit_normalization_enabled):
            speculative_hit = False
            spec_miss_reason = "config_changed"
            final_text, translation_failed, polish_suffix, emitted_out_lang, emitted_translation = (
                self._post_process_final_for_route(
                    utterance.utterance_id,
                    raw_final_text,
                    decoded_lang,
                    emit_cfg,
                    cached_polish=None,
                )
            )
            _, verify_cfg = self._config.snapshot()
            if verify_cfg.effective_output_language().lower() != emitted_out_lang.lower():
                # Route kept changing mid-retranslation: fail safe rather than leaking wrong-language text.
                translation_failed = True
                final_text = ""

        final_ms = (time.perf_counter() - final_start) * 1000.0
        uid = utterance.utterance_id
        utterance_started_at = self._utterance_timestamp(utterance)
        endpoint_suffix = (
            f" endpoint={endpoint.mode}({endpoint.reason}) end_threshold={endpoint.threshold_seconds:.2f}s"
            if endpoint is not None
            else ""
        )
        spec_suffix = " speculative_hit=True" if speculative_hit else f" spec_miss={spec_miss_reason}"
        if spec_asr_hit and spec is not None:
            spec_suffix += f" spec_asr_ms={spec.asr_ms:.1f}"
        if utterance.spec_aborted_count > 0:
            spec_suffix += f" spec_aborts={utterance.spec_aborted_count}"
        queue_suffix = (
            f" queue_peak={utterance.max_queue_depth} backlog_ms={utterance.max_backlog_ms:.0f}"
            if utterance.max_queue_depth > 0 or utterance.max_backlog_ms > 0.0
            else ""
        )
        encoder_suffix = (
            f" encoder_reuse_ratio={utterance.reused_frames / utterance.encoder_frames:.4f}"
            if utterance.encoder_frames else ""
        )
        raw_len_suffix = f" raw_len={len(raw_final_text)}" if polish_suffix else ""
        will_emit_final = bool(final_text) and not should_drop_final_text(final_text, emit_cfg)
        if will_emit_final and utterance.first_emit_at is None:
            utterance.first_emit_at = time.perf_counter()
            utterance.first_emit_kind = "final"
        first_emit_suffix = ""
        if utterance.first_emit_at is not None:
            first_emit_ms = max(0.0, (utterance.first_emit_at - utterance.speech_started_at) * 1000.0)
            first_emit_suffix = (
                f" first_emit_ms={first_emit_ms:.1f} first_emit_kind={utterance.first_emit_kind or 'unknown'}"
            )
        first_partial_suffix = (
            f" first_partial_ms={utterance.first_partial_decode_ms:.1f}"
            if utterance.first_partial_decode_ms is not None
            else ""
        )
        session_suffix = ""
        if utterance.session_utterance_index > 0:
            session_suffix = f" session_utt={utterance.session_utterance_index}"
            if utterance.session_utterance_index == 1 and self._session_idle_seconds is not None:
                session_suffix += f" idle_s={self._session_idle_seconds:.1f}"
        phys_mb, _ = get_process_memory_mb()
        mem_suffix = f" mem_mb={phys_mb:.1f}" if phys_mb is not None else ""
        logger.info(
            "final_metrics u=%s reason=%s utterance_seconds=%.2f final_audio_seconds=%.2f "
            "trimmed_seconds=%.2f final_ms=%.1f partial_count=%s final_len=%s%s silence_seconds=%.2f"
            "%s%s%s%s%s%s%s%s",
            uid,
            reason,
            utterance_seconds,
            final_audio_seconds,
            max(0.0, window_seconds - final_audio_seconds),
            final_ms,
            utterance.partial_count,
            len(final_text),
            raw_len_suffix,
            utterance.silence_run_seconds,
            endpoint_suffix,
            polish_suffix,
            spec_suffix,
            (
                f" native_streaming=True max_partial_ms={utterance.max_partial_ms:.1f} "
                f"cached_blocks={cached_blocks} seals={utterance.native_seal_count}"
                if native_streaming
                else ""
            ),
            first_emit_suffix,
            first_partial_suffix,
            session_suffix,
            queue_suffix + encoder_suffix + mem_suffix,
        )

        if translation_failed:
            self._callback.on_filtered(uid, "", "translation_failed", utterance_started_at)
            self._callback.on_warning("Translation unavailable. No source text inserted.", "translation_failed")
        elif final_text and should_drop_final_text(final_text, emit_cfg):
            reason = "filler_or_short"
            logger.debug("filtered u=%s reason=%s", uid, reason)
            self._callback.on_filtered(uid, final_text, reason, utterance_started_at)
        elif final_text:
            logger.debug("final u=%s len=%s", uid, len(final_text))
            if emitted_translation and raw_final_text:
                on_source_final = getattr(self._callback, "on_source_final", None)
                if callable(on_source_final):
                    on_source_final(uid, raw_final_text)
            on_final_route = getattr(self._callback, "on_final_route", None)
            if callable(on_final_route):
                try:
                    on_final_route(
                        uid,
                        emitted_out_lang,
                        emitted_translation,
                        source_language=decoded_lang,
                        input_language_epoch=decode_input_epoch,
                        speech_ended_at=utterance.last_voice_at + self._clock_offset(),
                    )
                except TypeError:
                    on_final_route(uid, emitted_out_lang, emitted_translation)
            self._callback.on_final(uid, final_text, utterance_started_at)
        else:
            self._callback.on_filtered(uid, "", "empty", utterance_started_at)

        # Release utterance block/KV references AFTER emitting on_final; keep MLX's reusable
        # Metal buffer pool warm while still actively listening and clear GPU cache once on stop.
        self._reset_streaming_session(
            utterance.streaming_session,
            clear_gpu_cache=not self.is_listening(),
        )

    def _final_audio_blocks(self, utterance: _UtteranceState) -> list[AudioBlock]:
        cfg = self._config
        if not cfg.final_audio_trim_enabled:
            return utterance.blocks

        keep_until = utterance.last_voice_at + max(0.0, cfg.final_trailing_silence_keep_seconds)
        trimmed = [block for block in utterance.blocks if block.captured_at <= keep_until]
        if not trimmed:
            return utterance.blocks
        return trimmed

    def _utterance_roll_reason(self, utterance_seconds: float, utterance: _UtteranceState) -> str | None:
        """Select a compute checkpoint, never a semantic sentence boundary."""
        cfg = self._config
        roll_silence = max(cfg.input_block_seconds, cfg.partial_roll_silence_seconds)
        if (
            cfg.partial_max_audio_seconds > 0
            and
            cfg.partial_roll_min_seconds > 0
            and cfg.partial_roll_silence_seconds > 0
            and utterance_seconds >= cfg.partial_roll_min_seconds
            and utterance.silence_run_seconds >= roll_silence
        ):
            return "roll_silence"
        if cfg.partial_max_audio_seconds > 0 and utterance_seconds >= cfg.partial_max_audio_seconds:
            return "max_audio_window"
        if self._should_soft_break_utterance(utterance_seconds, utterance):
            return "soft_silence"
        if cfg.vad_max_utterance_seconds > 0 and utterance_seconds >= cfg.vad_max_utterance_seconds:
            return "max_utterance"
        return None

    def _should_soft_break_utterance(self, utterance_seconds: float, utterance: _UtteranceState) -> bool:
        cfg = self._config
        if cfg.vad_soft_max_utterance_seconds <= 0 or cfg.vad_soft_break_silence_seconds <= 0:
            return False
        if utterance_seconds < cfg.vad_soft_max_utterance_seconds:
            return False

        soft_break_silence = max(cfg.input_block_seconds, cfg.vad_soft_break_silence_seconds)
        return utterance.silence_run_seconds >= soft_break_silence
