"""Session controller — bridges IPC and PartialEngine."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Callable

from asr.config import AsrConfig
from asr.dictation_terms import merge_terms, topic_terms
from asr.oral_polisher import normalize_output_language
from asr.partial_engine import EventCallback, PartialEngine

EventEmitter = Callable[[dict], None]

logger = logging.getLogger(__name__)


class SessionController(EventCallback):
    def __init__(
        self,
        engine: PartialEngine,
        config: AsrConfig,
        emit: EventEmitter,
    ) -> None:
        self._engine = engine
        self._config = config
        self._emit = emit
        # Share the exact same RLock with AsrConfig / DaemonServer so config mutations,
        # dynamic prompt updates, and snapshots never tear or deadlock.
        self._lock = config.sync_lock
        self._session_id: str | None = None
        self._base_system_prompt = config.system_prompt
        self._session_context = ""
        self._session_window_context = ""
        self._previous_final_text = ""
        self._recent_topics: tuple[tuple[str, ...], ...] = ()
        self._pending_source_final: tuple[int, str] | None = None
        self._pending_final_route: tuple[int, str, bool, str | None, int | None, float | None] | None = None

    @property
    def session_id(self) -> str | None:
        with self._lock:
            return self._session_id

    def update_base_context(self, base_prompt: str | None = None, *, language_changed: bool = False) -> None:
        """Refresh once after all fields of a full or incremental config update."""
        with self._lock:
            if base_prompt is not None:
                self._base_system_prompt = base_prompt.strip()
                logger.info("base_context_updated chars=%s", len(self._base_system_prompt))
            if language_changed or self._config.translation_active:
                self._recent_topics = ()
            if language_changed:
                self._previous_final_text = ""
                self._pending_source_final = None
                self._config.bump_input_language_epoch()
            self._apply_dynamic_system_prompt()

    def start_session(
        self,
        language: str | None = None,
        session_context: str | None = None,
        output_language: str | None = None,
    ) -> str:
        with self._lock:
            existing_sid = self._session_id
        if existing_sid is not None:
            logger.warning("session already active: %s", existing_sid)
            # Reconnecting clients still need an acknowledgement. They must discard
            # pre-reconnect audio before accepting results from this resumed session.
            self._emit({
                "protocol": 1,
                "type": "session_started",
                "session_id": existing_sid,
                "resumed": True,
            })
            return existing_sid

        post_processor_changed = False
        with self._lock:
            if language:
                if self._config.language != language:
                    self._config.language = language
                    post_processor_changed = True
            if output_language is not None:
                normalized_out = normalize_output_language(output_language)
                if normalized_out is not None and self._config.output_language != normalized_out:
                    self._config.output_language = normalized_out
                    post_processor_changed = True

            self._previous_final_text = ""
            self._recent_topics = ()
            self._pending_source_final = None
            self._pending_final_route = None
            self._session_context = self._normalize_session_context(session_context)
            self._session_window_context = self._extract_window_context(self._session_context)
            self._config.bump_input_language_epoch()
            self._apply_dynamic_system_prompt()
            self._config.bump_version()
            base_ctx_chars = len(self._base_system_prompt)
            session_ctx_chars = len(self._session_context)
            lang = self._config.language
            out_lang = self._config.effective_output_language()

        if post_processor_changed:
            sync_fn = getattr(self._engine, "sync_post_processor", None)
            if callable(sync_fn):
                sync_fn()

        try:
            self._engine.start_recording()
        except Exception:
            with self._lock:
                self._session_window_context = ""
                self._reset_previous_final_context()
            logger.exception("start_recording failed")
            raise

        sid = f"s-{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._session_id = sid
        self._emit(
            {
                "protocol": 1,
                "type": "session_started",
                "session_id": sid,
            }
        )
        self._engine.set_listening(True)
        warmup_fn = getattr(self._engine, "request_session_warmup", None)
        if callable(warmup_fn):
            warmup_fn()
        logger.info(
            "session_started id=%s lang=%s out_lang=%s base_ctx_chars=%s session_ctx_chars=%s",
            sid,
            lang,
            out_lang,
            base_ctx_chars,
            session_ctx_chars,
        )
        return sid

    def stop_session(self, *, abandon: bool = False) -> None:
        with self._lock:
            sid = self._session_id
        if sid is None:
            return

        self._engine.set_listening(False)
        try:
            if abandon:
                with self._lock:
                    self._session_id = None
                self._engine.abandon_recording()
                logger.warning("session_abandoned id=%s owner disconnected", sid)
                return
            complete = self._engine.flush_on_stop() is not False
        finally:
            with self._lock:
                self._session_id = None
                self._session_window_context = ""
                self._pending_source_final = None
                self._pending_final_route = None
                self._config.bump_input_language_epoch()
                self._reset_previous_final_context()
            if not abandon:
                self._engine.stop_recording()
        if not complete:
            logger.error("session_flush_failed id=%s", sid)
            self._emit({
                "protocol": 1, "type": "error", "code": "flush_timeout", "session_id": sid,
                "message": "Dictation stopped without confirming the last sentence. Check the text before continuing.",
            })
            return
        self._emit(
            {
                "protocol": 1,
                "type": "session_stopped",
                "session_id": sid,
            }
        )
        logger.info("session_stopped id=%s", sid)

    def discard_utterance(self, session_id: str, before: float) -> bool:
        with self._lock:
            if self._session_id is None or session_id != self._session_id:
                return False
            self._config.bump_input_language_epoch()
            self._reset_previous_final_context()
        self._engine.discard_utterance(before)
        return True

    def on_partial(self, utterance_id: int, text: str, utterance_started_at: float) -> None:
        with self._lock:
            sid = self._session_id
            lang = self._config.language
            out_lang = self._config.effective_output_language()
            translation_active = self._config.translation_active
        if sid is None:
            return
        now_unix = time.time()
        self._emit(
            {
                "protocol": 1,
                "type": "partial",
                "session_id": sid,
                "utterance_id": utterance_id,
                "utterance_started_at": utterance_started_at,
                "emitted_at": now_unix,
                "text": text,
                "language": lang,
                "output_language": out_lang,
                "translation_active": translation_active,
                "ts": now_unix,
            }
        )

    def on_source_final(self, utterance_id: int, text: str) -> None:
        with self._lock:
            if self._session_id is not None:
                self._pending_source_final = (utterance_id, text)

    def on_final_route(
        self,
        utterance_id: int,
        output_language: str,
        translation_active: bool,
        *,
        source_language: str | None = None,
        input_language_epoch: int | None = None,
        speech_ended_at: float | None = None,
    ) -> None:
        with self._lock:
            if self._session_id is not None:
                self._pending_final_route = (
                    utterance_id,
                    output_language,
                    bool(translation_active),
                    source_language,
                    input_language_epoch,
                    speech_ended_at,
                )

    def on_final(self, utterance_id: int, text: str, utterance_started_at: float) -> None:
        with self._lock:
            sid = self._session_id
            if sid is None:
                return
            source_lang: str | None = None
            source_epoch: int | None = None
            speech_ended_at: float | None = None
            if self._pending_final_route is not None and self._pending_final_route[0] == utterance_id:
                _, out_lang, trans_active, source_lang, source_epoch, speech_ended_at = self._pending_final_route
            else:
                out_lang = self._config.effective_output_language()
                trans_active = self._config.translation_active
            self._pending_final_route = None
        now_unix = time.time()
        self._emit(
            {
                "protocol": 1,
                "type": "final",
                **({"speech_ended_at": speech_ended_at} if speech_ended_at is not None else {}),
                "session_id": sid,
                "utterance_id": utterance_id,
                "utterance_started_at": utterance_started_at,
                "emitted_at": now_unix,
                "text": text,
                "output_language": out_lang,
                "translation_active": trans_active,
                "ts": now_unix,
            }
        )
        with self._lock:
            if self._session_id != sid:
                return
            context_text = text
            if self._pending_source_final is not None and self._pending_source_final[0] == utterance_id:
                context_text = self._pending_source_final[1]
            self._pending_source_final = None
            # Never write cleared history from an older input-language epoch back into a new one
            # (including switching Chinese -> English or Chinese -> English -> Chinese mid-decode).
            if source_epoch is not None and source_epoch != self._config.input_language_epoch:
                return
            if source_lang is not None and source_lang.lower() != self._config.language.lower():
                return
            self._update_previous_final_context(context_text)

    def on_filtered(self, utterance_id: int, text: str, reason: str, utterance_started_at: float) -> None:
        with self._lock:
            sid = self._session_id
        if sid is None:
            return
        self._emit(
            {
                "protocol": 1,
                "type": "filtered",
                "session_id": sid,
                "utterance_id": utterance_id,
                "utterance_started_at": utterance_started_at,
                "text": text,
                "reason": reason,
                "ts": time.time(),
            }
        )

    def on_error(self, message: str) -> None:
        self._emit(
            {
                "protocol": 1,
                "type": "error",
                "message": message,
            }
        )

    def on_warning(self, message: str, code: str = "") -> None:
        self._emit(
            {
                "protocol": 1,
                "type": "warning",
                "message": message,
                "code": code,
            }
        )

    def on_audio_level(self, level: float, speaking: bool) -> None:
        with self._lock:
            sid = self._session_id
        if sid is None:
            return
        self._emit(
            {
                "protocol": 1,
                "type": "audio_level",
                "session_id": sid,
                "level": round(max(0.0, min(1.0, float(level))), 3),
                "speaking": bool(speaking),
            }
        )

    def on_polishing(self, utterance_id: int) -> None:
        with self._lock:
            sid = self._session_id
        if sid is None:
            return
        self._emit(
            {
                "protocol": 1,
                "type": "polishing",
                "session_id": sid,
                "utterance_id": utterance_id,
            }
        )

    def on_calibration_started(self, duration_seconds: float) -> None:
        self._emit(
            {
                "protocol": 1,
                "type": "calibration_started",
                "duration_seconds": round(float(duration_seconds), 2),
            }
        )

    def on_calibration_done(self, noise_floor: float, threshold: float) -> None:
        self._emit(
            {
                "protocol": 1,
                "type": "calibration_done",
                "noise_floor": round(float(noise_floor), 5),
                "threshold": round(float(threshold), 5),
            }
        )

    def on_calibration_failed(self, message: str) -> None:
        self._emit(
            {
                "protocol": 1,
                "type": "calibration_failed",
                "message": message,
            }
        )

    def status_payload(self) -> dict:
        with self._lock:
            sid = self._session_id
            model = self._config.model
            lang = self._config.language
            out_lang = self._config.effective_output_language()
        return {
            "protocol": 1,
            "type": "status",
            "listening": self._engine.is_listening(),
            "session_id": sid,
            "model": model,
            "calibrated": self._engine.calibrated,
            "warmed_up": self._engine.warmed_up,
            "recording_active": self._engine.recording_active,
            "language": lang,
            "output_language": out_lang,
            "noise_floor": round(float(getattr(self._engine, "noise_floor", 0.0)), 5),
            "vad_threshold": round(float(getattr(self._engine, "active_threshold", 0.0)), 5),
            # 1B：透出当前生效的 VAD 后端（"silero" | "rms"），方便诊断确认神经网络 VAD 是否命中。
            "vad_backend": str(getattr(self._engine, "vad_backend", "rms")),
        }

    def _normalize_session_context(self, session_context: str | None) -> str:
        if not isinstance(session_context, str):
            return ""
        normalized = " ".join(session_context.strip().split())
        return normalized[:240]

    @staticmethod
    def _extract_window_context(session_context: str) -> str:
        if not session_context:
            return ""
        if "当前窗口：" in session_context:
            return session_context.split("；", 1)[0].strip()
        return ""

    def _reset_previous_final_context(self) -> None:
        self._previous_final_text = ""
        self._recent_topics = ()
        self._session_context = ""
        self._apply_dynamic_system_prompt()

    def _update_previous_final_context(self, text: str) -> None:
        if not self._config.previous_final_context_enabled:
            return

        limit = max(0, self._config.previous_final_context_chars)
        normalized = " ".join(text.strip().split())
        self._previous_final_text = normalized[-limit:] if limit > 0 else ""
        # Only the previous final is needed verbatim. Older entries retain
        # vocabulary IDs only, and an unrelated sentence ages the history.
        if limit and self._config.language == "Chinese" and not self._config.translation_active:
            self._recent_topics = (topic_terms(self._previous_final_text), *self._recent_topics[:2])
        else:
            self._recent_topics = ()
        self._apply_dynamic_system_prompt()
        logger.debug("previous final context chars=%s", len(self._previous_final_text))

    def _apply_dynamic_system_prompt(self) -> None:
        self._config.session_context = self._session_context or self._session_window_context
        parts: list[str] = []
        base = self._base_system_prompt
        if self._config.language == "Chinese" and not self._config.translation_active:
            recent = self._recent_topics if self._config.previous_final_context_enabled else ()
            hints = next((terms for terms in recent if terms), ())
            base = merge_terms(base, hints or topic_terms(self._session_window_context))
        if base:
            parts.append(base)
        if self._session_context:
            parts.append(self._session_context)
        if self._config.previous_final_context_enabled and self._previous_final_text:
            parts.append(f"前文：{self._previous_final_text}")
        self._config.system_prompt = "\n".join(parts)
        self._config.bump_version()
