"""Unix domain socket server — JSON-lines IPC (SDD §5)."""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import math
import os
import socket
import stat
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
        if self._target:
            fn = getattr(self._target, "on_final_route", None)
            if callable(fn):
                try:
                    fn(
                        utterance_id,
                        output_language,
                        translation_active,
                        source_language=source_language,
                        input_language_epoch=input_language_epoch,
                        speech_ended_at=speech_ended_at,
                    )
                except TypeError:
                    fn(utterance_id, output_language, translation_active)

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
        self._stop_lock = threading.Lock()
        # Plain bool updated lock-free from signal handlers; never reset by start().
        self._stop_requested = False
        self._stopped = False
        self._session_owner: socket.socket | None = None
        self._running = False
        self._server_sock: socket.socket | None = None
        self._bound_socket_identity: tuple[int, int] | None = None
        self._instance_lock_fd: int | None = None

    @property
    def model_loaded(self) -> bool:
        return self._engine.model_loaded if self._engine else False

    @property
    def warmed_up(self) -> bool:
        return self._engine.warmed_up if self._engine else False

    def start(self) -> None:
        try:
            if self._stop_requested:
                return
            self._socket_path.parent.mkdir(parents=True, exist_ok=True)
            # Single-instance mutex held for the ENTIRE socket lifecycle (covering
            # stale-socket cleanup, bind->listen window, accept loop, and teardown unlink).
            self._acquire_instance_lock()
            if self._stop_requested:
                return
            self._prepare_socket_path()

            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._server_sock = sock
            sock.bind(str(self._socket_path))
            st = os.lstat(self._socket_path)
            self._bound_socket_identity = (st.st_dev, st.st_ino)
            os.chmod(self._socket_path, 0o600)
            sock.listen(4)
            if self._stop_requested:
                return

            if not self._skip_model:
                require_runtime_dependencies()
                bridge = _CallbackBridge()
                self._engine = PartialEngine(self._config, bridge)
                self._session = SessionController(self._engine, self._config, self._broadcast)
                bridge.bind(self._session)
                self._engine.start_background_mic()

            if self._stop_requested:
                return
            self._running = True
            logger.info("daemon listening on %s", self._socket_path)

            while self._running and not self._stop_requested:
                try:
                    sock.settimeout(0.25)
                    conn, _ = sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    if self._running and not self._stop_requested:
                        logger.exception("accept failed")
                    break
                if self._stop_requested:
                    try:
                        conn.close()
                    except OSError:
                        pass
                    break
                threading.Thread(
                    target=self._handle_client,
                    args=(conn,),
                    name="daemon-client",
                    daemon=True,
                ).start()
        finally:
            self.stop()

    def request_stop(self) -> None:
        """Lock-free, signal-safe request to exit start()/accept and run cleanup on main thread."""
        self._stop_requested = True
        self._running = False

    def stop(self) -> None:
        self._stop_requested = True
        self._running = False
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        logger.info("daemon stopping")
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
            self._server_sock = None
        with self._clients_lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients.clear()
        self._cleanup_owned_socket()
        self._release_instance_lock()

    def _acquire_instance_lock(self) -> None:
        """Acquire an exclusive non-blocking flock on ``<socket_path>.lock``.

        The companion lock file is never unlinked so concurrent processes and threads
        always contend on the exact same inode, eliminating the bind->listen ECONNREFUSED
        race and preventing multiple entrypoints from deleting a live or starting socket.
        """
        lock_path = Path(f"{self._socket_path}.lock")
        open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        for _ in range(3):
            try:
                fd = os.open(str(lock_path), open_flags, 0o600)
            except OSError as exc:
                raise RuntimeError(f"cannot open daemon lock file {lock_path}: {exc}") from exc
            try:
                st_fd = os.fstat(fd)
                if not stat.S_ISREG(st_fd.st_mode):
                    raise RuntimeError(f"refusing non-regular daemon lock path: {lock_path}")
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError(
                        f"another daemon instance is already active for {self._socket_path}"
                    ) from exc
                try:
                    st_path = os.lstat(lock_path)
                except FileNotFoundError:
                    os.close(fd)
                    continue
                if (st_path.st_dev, st_path.st_ino) != (st_fd.st_dev, st_fd.st_ino):
                    os.close(fd)
                    continue
                self._instance_lock_fd = fd
                return
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
        raise RuntimeError(f"could not stabilize daemon lock file: {lock_path}")

    def _release_instance_lock(self) -> None:
        fd = self._instance_lock_fd
        self._instance_lock_fd = None
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    def _prepare_socket_path(self) -> None:
        """Remove a confirmed stale Unix socket, refusing to take over live listeners or non-sockets."""
        try:
            st = os.lstat(self._socket_path)
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(st.st_mode):
            raise RuntimeError(f"refusing to overwrite non-socket path: {self._socket_path}")

        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        try:
            probe.connect(str(self._socket_path))
        except FileNotFoundError:
            return
        except OSError as exc:
            if exc.errno != errno.ECONNREFUSED:
                raise RuntimeError(
                    f"cannot take over existing socket {self._socket_path}: {exc}"
                ) from exc
        else:
            raise RuntimeError(
                f"another daemon instance is already listening on {self._socket_path}"
            )
        finally:
            try:
                probe.close()
            except OSError:
                pass

        # Re-verify identity right before unlinking the confirmed stale socket.
        try:
            st2 = os.lstat(self._socket_path)
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(st2.st_mode) or (st2.st_dev, st2.st_ino) != (st.st_dev, st.st_ino):
            raise RuntimeError(f"socket path changed during startup probe: {self._socket_path}")
        try:
            self._socket_path.unlink()
        except FileNotFoundError:
            pass

    def _cleanup_owned_socket(self) -> None:
        """Unlink socket ONLY if this instance bound it and (st_dev, st_ino) still matches."""
        identity = self._bound_socket_identity
        self._bound_socket_identity = None
        if identity is None:
            return
        try:
            st = os.lstat(self._socket_path)
        except OSError:
            return
        if not stat.S_ISSOCK(st.st_mode):
            logger.warning("skipping socket cleanup: path is not a socket (%s)", self._socket_path)
            return
        if (st.st_dev, st.st_ino) != identity:
            logger.warning("skipping socket cleanup: path replaced by another instance (%s)", self._socket_path)
            return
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
        buffer = bytearray()
        try:
            # A stalled client must not indefinitely block audio processing or
            # mic release in sendall. Idle connections are still long-lived.
            conn.settimeout(2.0)
            while self._running and not self._stop_requested:
                try:
                    chunk = conn.recv(4096)
                except TimeoutError:
                    continue
                if not chunk:
                    break
                buffer.extend(chunk)
                while True:
                    nl = buffer.find(b"\n")
                    if nl < 0:
                        break
                    raw_line = bytes(buffer[:nl])
                    del buffer[: nl + 1]
                    line = raw_line.decode("utf-8", errors="replace").strip()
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
        """原子热更新断句等待、live 刷新、自定义热词、顺稿开关与输出语言，避免跨字段撕裂。"""
        post_processor_changed = False
        new_partial: float | None = None
        new_vad_end: float | None = None
        new_language: str | None = None
        new_output: str | None = None
        new_polish: bool | None = None
        new_hf_mode: str | None = None
        formatted: str | None = None

        if msg.get("input_device_changed") is True and self._engine is not None:
            self._engine.input_device_changed()
        if "partial_interval_seconds" in msg:
            try:
                new_partial = max(0.05, float(msg["partial_interval_seconds"]))
            except (TypeError, ValueError):
                logger.warning("config_update ignored invalid partial_interval_seconds=%r", msg.get("partial_interval_seconds"))
        if "vad_end_silence_seconds" in msg:
            try:
                new_vad_end = max(0.05, float(msg["vad_end_silence_seconds"]))
            except (TypeError, ValueError):
                logger.warning("config_update ignored invalid vad_end_silence_seconds=%r", msg.get("vad_end_silence_seconds"))
        if "language" in msg:
            raw_lang = msg.get("language")
            if isinstance(raw_lang, str) and raw_lang.strip() in {"Chinese", "English"}:
                new_language = raw_lang.strip()
                post_processor_changed = True
            else:
                logger.warning("config_update ignored invalid language=%r", raw_lang)
        if "output_language" in msg:
            raw_out = msg.get("output_language")
            normalized_out = normalize_output_language(raw_out)
            if normalized_out is not None:
                new_output = normalized_out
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
                new_polish = raw_polish
                post_processor_changed = True
            else:
                logger.warning("config_update ignored non-bool oral_polish_enabled=%r", raw_polish)
        if "hf_endpoint_mode" in msg:
            normalized_hf = normalize_hf_endpoint_mode(msg.get("hf_endpoint_mode"))
            if normalized_hf is not None:
                new_hf_mode = normalized_hf
            else:
                logger.warning("config_update ignored invalid hf_endpoint_mode=%r", msg.get("hf_endpoint_mode"))

        with self._config.sync_lock:
            old_language = self._config.language
            old_output = self._config.effective_output_language()
            if new_partial is not None:
                self._config.partial_interval_seconds = new_partial
            if new_vad_end is not None:
                self._config.vad_end_silence_seconds = new_vad_end
            if new_language is not None:
                self._config.language = new_language
            if new_output is not None:
                self._config.output_language = new_output
            if isinstance(msg.get("unit_normalization_enabled"), bool):
                self._config.unit_normalization_enabled = msg["unit_normalization_enabled"]
            if new_polish is not None:
                self._config.oral_polish_enabled = new_polish
            if new_hf_mode is not None:
                self._config.hf_endpoint_mode = new_hf_mode
                os.environ["MACOSASR_HF_ENDPOINT_MODE"] = new_hf_mode

            input_changed = old_language != self._config.language
            output_changed = old_output != self._config.effective_output_language()
            if formatted is not None or input_changed or output_changed:
                if self._session is not None:
                    self._session.update_base_context(formatted, language_changed=input_changed)
                else:
                    if input_changed:
                        self._config.bump_input_language_epoch()
                    if formatted is not None:
                        self._config.system_prompt = formatted
            self._config.bump_version()
            snap_partial = self._config.partial_interval_seconds
            snap_vad_end = self._config.vad_end_silence_seconds
            snap_ctx_chars = len(self._config.system_prompt)
            snap_polish = self._config.oral_polish_enabled
            snap_out = self._config.effective_output_language()

        if post_processor_changed and self._engine is not None:
            sync_fn = getattr(self._engine, "sync_post_processor", None)
            if callable(sync_fn):
                sync_fn()
            else:
                self._engine.set_oral_polish_enabled(snap_polish)
        logger.info(
            "config_updated partial_interval=%.2fs vad_end_silence=%.2fs context_chars=%s oral_polish=%s output_language=%s",
            snap_partial,
            snap_vad_end,
            snap_ctx_chars,
            snap_polish,
            snap_out,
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
            _, snap = self._config.snapshot()
            return [
                {
                    "protocol": 1,
                    "type": "config_updated",
                    "language": snap.language,
                    "partial_interval_seconds": snap.partial_interval_seconds,
                    "vad_end_silence_seconds": snap.vad_end_silence_seconds,
                    "context_chars": len(snap.system_prompt),
                    "unit_normalization_enabled": snap.unit_normalization_enabled,
                    "oral_polish_enabled": snap.oral_polish_enabled,
                    "output_language": snap.effective_output_language(),
                }
            ]

        if cmd == "shutdown":
            # Signal main accept loop to exit and run synchronous cleanup (works even with --skip-model).
            self.request_stop()
            return [{"protocol": 1, "type": "error", "message": "shutting down", "code": "shutdown"}]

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

        return [{"protocol": 1, "type": "error", "message": f"unknown cmd: {cmd}", "code": "unknown_cmd"}]
