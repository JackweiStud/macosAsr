"""Unix domain socket server — JSON-lines IPC (SDD §5)."""

from __future__ import annotations

import json
import logging
import math
import os
import socket
import threading
from pathlib import Path
from typing import Callable

from asr.asr_core import format_hotwords_prompt, require_runtime_dependencies
from asr.config import AsrConfig, normalize_hf_endpoint_mode
from asr.oral_polisher import normalize_output_language
from asr.partial_engine import EventCallback, PartialEngine
from asr_daemon.session import SessionController

logger = logging.getLogger(__name__)

EventEmitter = Callable[[dict], None]
PROTOCOL_VERSION = 1


class _CallbackBridge(EventCallback):
    """Deferred binding so PartialEngine can register SessionController as handler."""

    def __init__(self) -> None:
        self._target: EventCallback | None = None

    def bind(self, target: EventCallback) -> None:
        self._target = target

    def on_partial(self, utterance_id: int, text: str, utterance_started_at: float) -> None:
        if self._target:
            self._target.on_partial(utterance_id, text, utterance_started_at)

    def on_final(self, utterance_id: int, text: str, utterance_started_at: float) -> None:
        if self._target:
            self._target.on_final(utterance_id, text, utterance_started_at)

    def on_source_final(self, utterance_id: int, text: str) -> None:
        if self._target:
            fn = getattr(self._target, "on_source_final", None)
            if callable(fn):
                fn(utterance_id, text)

    def on_filtered(self, utterance_id: int, text: str, reason: str, utterance_started_at: float) -> None:
        if self._target:
            self._target.on_filtered(utterance_id, text, reason, utterance_started_at)

    def on_error(self, message: str) -> None:
        if self._target:
            self._target.on_error(message)

    def on_warning(self, message: str, code: str = "") -> None:
        if self._target:
            self._target.on_warning(message, code)

    def on_audio_level(self, level: float, speaking: bool) -> None:
        if self._target:
            fn = getattr(self._target, "on_audio_level", None)
            if callable(fn):
                fn(level, speaking)

    def on_polishing(self, utterance_id: int) -> None:
        if self._target:
            fn = getattr(self._target, "on_polishing", None)
            if callable(fn):
                fn(utterance_id)

    def on_calibration_started(self, duration_seconds: float) -> None:
        if self._target:
            fn = getattr(self._target, "on_calibration_started", None)
            if callable(fn):
                fn(duration_seconds)

    def on_calibration_done(self, noise_floor: float, threshold: float) -> None:
        if self._target:
            fn = getattr(self._target, "on_calibration_done", None)
            if callable(fn):
                fn(noise_floor, threshold)

    def on_calibration_failed(self, message: str) -> None:
        if self._target:
            fn = getattr(self._target, "on_calibration_failed", None)
            if callable(fn):
                fn(message)


class DaemonServer:
    def __init__(self, socket_path: Path, config: AsrConfig, *, skip_model: bool = False) -> None:
        self._socket_path = socket_path
        self._config = config
        self._skip_model = skip_model
        self._engine: PartialEngine | None = None
        self._session: SessionController | None = None
        self._clients: list[socket.socket] = []
        self._clients_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self._session_owner: socket.socket | None = None
        self._running = False
        self._server_sock: socket.socket | None = None

    @property
    def model_loaded(self) -> bool:
        return self._engine.model_loaded if self._engine else False

    @property
    def warmed_up(self) -> bool:
        return self._engine.warmed_up if self._engine else False

    def start(self) -> None:
        if not self._skip_model:
            require_runtime_dependencies()
            bridge = _CallbackBridge()
            self._engine = PartialEngine(self._config, bridge)
            self._session = SessionController(self._engine, self._config, self._broadcast)
            bridge.bind(self._session)
            self._engine.start_background_mic()

        self._socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self._socket_path.exists():
            self._socket_path.unlink()

        self._server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server_sock.bind(str(self._socket_path))
        os.chmod(self._socket_path, 0o600)
        self._server_sock.listen(4)
        self._running = True
        logger.info("daemon listening on %s", self._socket_path)

        while self._running:
            try:
                self._server_sock.settimeout(1.0)
                conn, _ = self._server_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                if self._running:
                    logger.exception("accept failed")
                break
            threading.Thread(
                target=self._handle_client,
                args=(conn,),
                name="daemon-client",
                daemon=True,
            ).start()

    def stop(self) -> None:
        self._running = False
        with self._session_lock:
            if self._session is not None:
                self._session.stop_session()
            self._session_owner = None
        if self._engine is not None:
            self._engine.stop()
        if self._server_sock:
            try:
                self._server_sock.close()
            except OSError:
                pass
        with self._clients_lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients.clear()
        if self._socket_path.exists():
            try:
                self._socket_path.unlink()
            except OSError:
                pass

    def _broadcast(self, event: dict) -> None:
        line = json.dumps(event, ensure_ascii=False) + "\n"
        data = line.encode("utf-8")
        with self._clients_lock:
            dead: list[socket.socket] = []
            if self._session_owner is None and "session_id" in event:
                return
            for conn in self._clients:
                if self._session_owner is not None and conn is not self._session_owner:
                    continue
                try:
                    conn.sendall(data)
                except OSError:
                    dead.append(conn)
            for conn in dead:
                self._clients.remove(conn)
                # Wake the reader so its finally block releases an orphaned mic.
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def _handle_client(self, conn: socket.socket) -> None:
        with self._clients_lock:
            self._clients.append(conn)
        logger.debug("client connected")
        buffer = ""
        try:
            # A stalled client must not indefinitely block audio processing or
            # mic release in sendall. Idle connections are still long-lived.
            conn.settimeout(2.0)
            while self._running:
                try:
                    chunk = conn.recv(4096)
                except TimeoutError:
                    continue
                if not chunk:
                    break
                buffer += chunk.decode("utf-8", errors="replace")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError as exc:
                        self._send(conn, {"protocol": 1, "type": "error", "message": f"invalid json: {exc}"})
                        continue
                    try:
                        events = self._dispatch_client(conn, msg)
                    except Exception as exc:
                        logger.exception("dispatch failed")
                        self._send(
                            conn,
                            {
                                "protocol": 1,
                                "type": "error",
                                "message": str(exc),
                                "code": "dispatch_failed",
                            },
                        )
                        continue
                    for event in events:
                        self._send(conn, event)
        except OSError as exc:
            logger.debug("client disconnected: %s", exc)
        finally:
            with self._clients_lock:
                if conn in self._clients:
                    self._clients.remove(conn)
            with self._session_lock:
                if self._session_owner is conn:
                    try:
                        if self._session is not None:
                            self._session.stop_session(abandon=True)
                    finally:
                        self._session_owner = None
            try:
                conn.close()
            except OSError:
                pass

    def _send(self, conn: socket.socket, event: dict) -> None:
        line = json.dumps(event, ensure_ascii=False) + "\n"
        try:
            with self._clients_lock:
                conn.sendall(line.encode("utf-8"))
        except OSError as exc:
            logger.warning("send failed: %s", exc)
            conn.shutdown(socket.SHUT_RDWR)

    def _dispatch_client(self, conn: socket.socket, msg: dict) -> list[dict]:
        cmd = msg.get("cmd")
        if cmd in ("ping", "get_status"):
            return self._dispatch(msg)
        # Serialize ownership changes, never hold the broadcast lock while waiting for MLX.
        with self._session_lock:
            if self._session_owner is not None and self._session_owner is not conn:
                return [{"protocol": 1, "type": "error", "code": "session_busy",
                         "message": "Another client is dictating."}]
            if not self._running:
                return []
            if cmd == "session_start":
                self._session_owner = conn
            try:
                return self._dispatch(msg)
            finally:
                if self._session is None or self._session.session_id is None:
                    self._session_owner = None

    def _apply_config_update(self, msg: dict) -> None:
        """热更新断句等待、live 刷新、自定义热词、顺稿开关与输出语言；立即写回内存中的 AsrConfig。"""
        post_processor_changed = False
        old_language = self._config.language
        old_output = self._config.effective_output_language()
        formatted = None
        if msg.get("input_device_changed") is True and self._engine is not None:
            self._engine.input_device_changed()
        if "partial_interval_seconds" in msg:
            try:
                self._config.partial_interval_seconds = max(0.05, float(msg["partial_interval_seconds"]))
            except (TypeError, ValueError):
                logger.warning("config_update ignored invalid partial_interval_seconds=%r", msg.get("partial_interval_seconds"))
        if "vad_end_silence_seconds" in msg:
            try:
                self._config.vad_end_silence_seconds = max(0.05, float(msg["vad_end_silence_seconds"]))
            except (TypeError, ValueError):
                logger.warning("config_update ignored invalid vad_end_silence_seconds=%r", msg.get("vad_end_silence_seconds"))
        if "language" in msg:
            raw_lang = msg.get("language")
            if isinstance(raw_lang, str) and raw_lang.strip() in {"Chinese", "English"}:
                self._config.language = raw_lang.strip()
                post_processor_changed = True
            else:
                logger.warning("config_update ignored invalid language=%r", raw_lang)
        if "output_language" in msg:
            raw_out = msg.get("output_language")
            normalized_out = normalize_output_language(raw_out)
            if normalized_out is not None:
                self._config.output_language = normalized_out
                post_processor_changed = True
            else:
                logger.warning("config_update ignored invalid output_language=%r", raw_out)
        if "custom_hotwords" in msg:
            raw_hotwords = msg.get("custom_hotwords")
            if isinstance(raw_hotwords, str):
                formatted = format_hotwords_prompt(raw_hotwords)
            else:
                logger.warning("config_update ignored non-string custom_hotwords")
        if "oral_polish_enabled" in msg:
            raw_polish = msg.get("oral_polish_enabled")
            if isinstance(raw_polish, bool):
                self._config.oral_polish_enabled = raw_polish
                post_processor_changed = True
            else:
                logger.warning("config_update ignored non-bool oral_polish_enabled=%r", raw_polish)
        if "hf_endpoint_mode" in msg:
            normalized_hf = normalize_hf_endpoint_mode(msg.get("hf_endpoint_mode"))
            if normalized_hf is not None:
                self._config.hf_endpoint_mode = normalized_hf
                os.environ["MACOSASR_HF_ENDPOINT_MODE"] = normalized_hf
            else:
                logger.warning("config_update ignored invalid hf_endpoint_mode=%r", msg.get("hf_endpoint_mode"))
        input_changed = old_language != self._config.language
        if formatted is not None or input_changed or old_output != self._config.effective_output_language():
            if self._session is not None:
                self._session.update_base_context(formatted, language_changed=input_changed)
            elif formatted is not None:
                self._config.system_prompt = formatted
        if post_processor_changed and self._engine is not None:
            sync_fn = getattr(self._engine, "sync_post_processor", None)
            if callable(sync_fn):
                sync_fn()
            else:
                self._engine.set_oral_polish_enabled(self._config.oral_polish_enabled)
        logger.info(
            "config_updated partial_interval=%.2fs vad_end_silence=%.2fs context_chars=%s oral_polish=%s output_language=%s",
            self._config.partial_interval_seconds,
            self._config.vad_end_silence_seconds,
            len(self._config.system_prompt),
            self._config.oral_polish_enabled,
            self._config.effective_output_language(),
        )

    def _dispatch(self, msg: dict) -> list[dict]:
        if msg.get("protocol") != PROTOCOL_VERSION:
            return [{"protocol": 1, "type": "error", "message": "unsupported protocol", "code": "bad_protocol"}]

        cmd = msg.get("cmd")
        if cmd == "ping":
            load_status = self._engine.load_status() if self._engine else {
                "stage": "starting",
                "download_progress": None,
                "downloaded_bytes": 0,
                "total_bytes": 0,
            }
            pong = {
                "protocol": 1,
                "type": "pong",
                "model_loaded": self.model_loaded,
                "warmed_up": self.warmed_up,
                "calibrated": self._engine.calibrated if self._engine else False,
                "stage": load_status.get("stage", "starting"),
            }
            if load_status.get("download_progress") is not None:
                pong["download_progress"] = round(float(load_status["download_progress"]), 4)
                pong["downloaded_bytes"] = int(load_status.get("downloaded_bytes", 0))
                pong["total_bytes"] = int(load_status.get("total_bytes", 0))
            return [pong]
        if cmd == "get_status":
            if self._session is None:
                return [
                    {
                        "protocol": 1,
                        "type": "status",
                        "listening": False,
                        "model": self._config.model,
                        "calibrated": False,
                    }
                ]
            return [self._session.status_payload()]

        if cmd == "config_update":
            self._apply_config_update(msg)
            return [
                {
                    "protocol": 1,
                    "type": "config_updated",
                    "partial_interval_seconds": self._config.partial_interval_seconds,
                    "vad_end_silence_seconds": self._config.vad_end_silence_seconds,
                    "context_chars": len(self._config.system_prompt),
                    "oral_polish_enabled": self._config.oral_polish_enabled,
                    "output_language": self._config.effective_output_language(),
                }
            ]

        if self._session is None:
            return [{"protocol": 1, "type": "error", "message": "model not loaded", "code": "no_model"}]

        if cmd == "session_start":
            try:
                session_context = msg.get("session_context")
                start_kwargs: dict[str, object] = {"language": msg.get("language")}
                if isinstance(session_context, str) and session_context.strip():
                    start_kwargs["session_context"] = session_context
                if "output_language" in msg and msg.get("output_language") is not None:
                    start_kwargs["output_language"] = msg.get("output_language")
                try:
                    self._session.start_session(**start_kwargs)  # type: ignore[arg-type]
                except TypeError:
                    start_kwargs.pop("output_language", None)
                    self._session.start_session(**start_kwargs)  # type: ignore[arg-type]
            except Exception as exc:
                logger.exception("session_start failed")
                return [
                    {
                        "protocol": 1,
                        "type": "error",
                        "message": str(exc),
                        "code": "mic_open_failed",
                    }
                ]
            return []
        if cmd == "session_stop":
            self._session.stop_session()
            return []
        if cmd == "discard_utterance":
            before = msg.get("before")
            try:
                cutoff = float(before) if isinstance(before, (int, float)) and not isinstance(before, bool) else float("nan")
            except OverflowError:
                cutoff = float("nan")
            if not math.isfinite(cutoff):
                return [{"protocol": 1, "type": "error", "message": "before must be a finite timestamp", "code": "invalid_before"}]
            session_id = msg.get("session_id")
            discarded = self._session.discard_utterance(session_id, cutoff)
            # A click queued just before stop/restart is harmless, not a daemon failure.
            return [{"protocol": 1, "type": "utterance_discarded", "session_id": session_id, "before": cutoff, "discarded": discarded}]
        if cmd == "recalibrate_noise":
            if self._engine is None or not self.model_loaded:
                return [{"protocol": 1, "type": "error", "message": "model not loaded", "code": "not_ready"}]
            if self._session.session_id is not None or self._engine.is_listening():
                return [
                    {
                        "protocol": 1,
                        "type": "error",
                        "message": "stop dictation before recalibrating noise",
                        "code": "session_active",
                    }
                ]
            accepted = self._engine.request_recalibrate_noise()
            return [{"protocol": 1, "type": "recalibrate_accepted", "accepted": accepted}]
        if cmd == "shutdown":
            threading.Thread(target=self.stop, daemon=True).start()
            return [{"protocol": 1, "type": "error", "message": "shutting down", "code": "shutdown"}]

        return [{"protocol": 1, "type": "error", "message": f"unknown cmd: {cmd}", "code": "unknown_cmd"}]
