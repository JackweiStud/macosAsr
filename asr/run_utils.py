"""Async, size-capped rotating log tee for asr_daemon stdout/stderr."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import queue
import sys
import threading
from typing import TextIO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DAEMON_LOG = PROJECT_ROOT / "log" / "daemon.log"

DEFAULT_LOG_MAX_BYTES = 2 * 1024 * 1024  # 2 MiB per active file
DEFAULT_LOG_BACKUP_COUNT = 2             # active + .1 + .2 => max ~6 MiB on disk
_QUEUE_CAPACITY = 4096
_FLUSH_SENTINEL = object()
_STOP_SENTINEL = object()

_ACTIVE_WRITER: RotatingLogWriter | None = None


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, min(maximum, parsed))


class RotatingLogWriter:
    """Non-blocking, batched, size-capped rotating file writer on a dedicated background thread."""

    def __init__(
        self,
        log_file: Path,
        *,
        max_bytes: int | None = None,
        backup_count: int | None = None,
    ) -> None:
        self._path = log_file.expanduser().resolve()
        self._max_bytes = (
            max(256, int(max_bytes))
            if max_bytes is not None
            else _env_int("MACOSASR_LOG_MAX_BYTES", DEFAULT_LOG_MAX_BYTES, minimum=4096, maximum=64 * 1024 * 1024)
        )
        self._backup_count = (
            max(0, min(10, int(backup_count)))
            if backup_count is not None
            else _env_int("MACOSASR_LOG_BACKUP_COUNT", DEFAULT_LOG_BACKUP_COUNT, minimum=0, maximum=10)
        )
        self._queue: queue.Queue[object] = queue.Queue(maxsize=_QUEUE_CAPACITY)
        self._closed = False
        self._close_lock = threading.Lock()
        self._file: TextIO | None = None
        self._current_bytes = 0

        self._open_file()
        self._thread = threading.Thread(
            target=self._writer_loop,
            name="daemon-log-writer",
            daemon=True,
        )
        self._thread.start()

    def write(self, data: str) -> int:
        if not data or self._closed:
            return len(data)
        try:
            self._queue.put_nowait(data)
        except queue.Full:
            # Never block audio/inference threads under extreme burst: drop one oldest chunk.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(data)
            except queue.Full:
                pass
        return len(data)

    def flush(self, timeout: float = 0.5) -> None:
        if self._closed or not self._thread.is_alive():
            return
        done = threading.Event()
        try:
            self._queue.put((_FLUSH_SENTINEL, done), timeout=max(0.05, timeout))
            done.wait(timeout=max(0.05, timeout))
        except queue.Full:
            pass

    def close(self, timeout: float = 1.0) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._queue.put(_STOP_SENTINEL, timeout=0.2)
        except queue.Full:
            pass
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=max(0.1, timeout))
        self._close_file()

    def _writer_loop(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is _STOP_SENTINEL:
                    break

                batch: list[str] = []
                flush_events: list[threading.Event] = []
                stop_after = False

                def _consume(entry: object) -> None:
                    nonlocal stop_after
                    if entry is _STOP_SENTINEL:
                        stop_after = True
                    elif isinstance(entry, tuple) and len(entry) == 2 and entry[0] is _FLUSH_SENTINEL:
                        flush_events.append(entry[1])
                    elif isinstance(entry, str):
                        batch.append(entry)

                _consume(item)
                # Drain any immediately available records so bursts collapse into a single write().
                while len(batch) < 256:
                    try:
                        nxt = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    _consume(nxt)
                    if stop_after:
                        break

                if batch:
                    self._write_entries(batch)
                for ev in flush_events:
                    ev.set()
                if stop_after:
                    break
        finally:
            self._close_file()

    def _open_file(self) -> None:
        self._close_file()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.exists():
            try:
                if self._path.stat().st_size >= self._max_bytes:
                    self._rotate_files()
            except OSError:
                pass
        self._file = self._path.open("a", encoding="utf-8")
        try:
            self._current_bytes = self._path.stat().st_size
        except OSError:
            self._current_bytes = 0

    def _close_file(self) -> None:
        if self._file is not None:
            try:
                self._file.flush()
            except OSError:
                pass
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None

    def _rotate_files(self) -> None:
        self._close_file()
        if self._backup_count <= 0:
            try:
                self._path.unlink(missing_ok=True)
            except OSError:
                pass
            self._current_bytes = 0
            return

        oldest = Path(f"{self._path}.{self._backup_count}")
        try:
            oldest.unlink(missing_ok=True)
        except OSError:
            pass

        for idx in range(self._backup_count - 1, 0, -1):
            src = Path(f"{self._path}.{idx}")
            dst = Path(f"{self._path}.{idx + 1}")
            if src.exists():
                try:
                    os.replace(src, dst)
                except OSError:
                    pass

        if self._path.exists():
            try:
                os.replace(self._path, Path(f"{self._path}.1"))
            except OSError:
                pass
        self._current_bytes = 0

    def _flush_buffer(self, text: str, encoded_len: int) -> None:
        if not text:
            return
        if self._file is None:
            self._open_file()
        if self._file is None:
            return
        try:
            self._file.write(text)
            self._file.flush()
            self._current_bytes += encoded_len
        except OSError:
            self._open_file()
            if self._file is not None:
                try:
                    self._file.write(text)
                    self._file.flush()
                    self._current_bytes += encoded_len
                except OSError:
                    pass

    def _write_entries(self, entries: list[str]) -> None:
        """Write queued entries in coalesced slices while enforcing max_bytes at record boundaries.

        Policy for a single record whose UTF-8 size itself exceeds ``max_bytes``:
        rotate first if the active file is non-empty, then write the single record intact
        (never slicing mid-UTF-8 character); the next record triggers immediate rotation.
        """
        if self._file is None:
            self._open_file()
        buf: list[str] = []
        buf_bytes = 0
        for entry in entries:
            parts = entry.splitlines(keepends=True) or [entry]
            for part in parts:
                part_bytes = len(part.encode("utf-8", errors="replace"))
                if self._current_bytes + buf_bytes > 0 and self._current_bytes + buf_bytes + part_bytes > self._max_bytes:
                    if buf:
                        self._flush_buffer("".join(buf), buf_bytes)
                        buf.clear()
                        buf_bytes = 0
                    self._rotate_files()
                    self._open_file()
                if part_bytes >= self._max_bytes:
                    if buf:
                        self._flush_buffer("".join(buf), buf_bytes)
                        buf.clear()
                        buf_bytes = 0
                        self._rotate_files()
                        self._open_file()
                    self._flush_buffer(part, part_bytes)
                    continue
                buf.append(part)
                buf_bytes += part_bytes
        if buf:
            self._flush_buffer("".join(buf), buf_bytes)


class TeeStream:
    """Thread-safe stream tee forwarding writes to console and an async rotating file writer."""

    def __init__(self, console: TextIO, writer: RotatingLogWriter) -> None:
        self.console = console
        self._writer = writer
        self._console_lock = threading.Lock()

    def write(self, data: str) -> int:
        if not data:
            return 0
        with self._console_lock:
            try:
                self.console.write(data)
            except OSError:
                pass
        self._writer.write(data)
        return len(data)

    def flush(self) -> None:
        with self._console_lock:
            try:
                self.console.flush()
            except OSError:
                pass

    def isatty(self) -> bool:
        try:
            return self.console.isatty()
        except Exception:
            return False

    def fileno(self) -> int:
        return self.console.fileno()


def setup_tee(
    log_file: Path | None,
    *,
    max_bytes: int | None = None,
    backup_count: int | None = None,
) -> RotatingLogWriter | None:
    global _ACTIVE_WRITER
    if log_file is None:
        return None
    log_file = log_file.expanduser()
    if not log_file.is_absolute():
        log_file = PROJECT_ROOT / log_file
    writer = RotatingLogWriter(log_file, max_bytes=max_bytes, backup_count=backup_count)
    _ACTIVE_WRITER = writer
    atexit.register(writer.close)
    sys.stdout = TeeStream(sys.stdout, writer)  # type: ignore[assignment]
    sys.stderr = TeeStream(sys.stderr, writer)  # type: ignore[assignment]
    return writer


def flush_tee(timeout: float = 0.5) -> None:
    writer = _ACTIVE_WRITER
    if writer is not None:
        writer.flush(timeout=timeout)
