from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

from asr.asr_core import AudioBlock
from asr.config import AsrConfig
from asr.model_download import make_progress_tqdm_class
from asr.oral_polisher import OralPolisher, PolishResult
import asr.partial_engine as partial_engine
from asr.partial_engine import PartialEngine, _SpeculativeFinal, _UtteranceState
from asr.run_utils import RotatingLogWriter
from asr_daemon.server import DaemonServer, _CallbackBridge
from asr_daemon.session import SessionController

ROOT = Path(__file__).resolve().parents[1]


class _NoopCallback:
    def on_partial(self, utterance_id: int, text: str, utterance_started_at: float) -> None:
        pass

    def on_final(self, utterance_id: int, text: str, utterance_started_at: float) -> None:
        pass

    def on_filtered(self, utterance_id: int, text: str, reason: str, utterance_started_at: float) -> None:
        pass

    def on_error(self, message: str) -> None:
        pass

    def on_warning(self, message: str, code: str = "") -> None:
        pass


class _FakeNativeStep:
    def __init__(self, text: str) -> None:
        self.text = text
        self.elapsed_ms = 5.0
        self.cached_blocks = 0
        self.prefix_tokens = 0
        self.generated_tokens = 1
        self.encoded_blocks = 1


class _FakeNativeSession:
    def __init__(self, decode_fn) -> None:
        self._decode_fn = decode_fn

    def decode(self, blocks, config, *, is_final: bool = False, mutate_session: bool = True):
        return _FakeNativeStep(self._decode_fn(blocks, config, is_final))

    def reset(self, *, clear_gpu_cache: bool = True) -> None:
        pass


def _make_utterance(uid: int = 1, n_blocks: int = 40) -> _UtteranceState:
    samples = np.full(320, 0.1, dtype=np.float32)
    t0 = time.perf_counter() - 2.0
    blocks = [AudioBlock(samples=samples, captured_at=t0 + i * 0.02) for i in range(n_blocks)]
    return _UtteranceState(
        utterance_id=uid,
        blocks=blocks,
        started_at=blocks[0].captured_at,
        last_voice_at=blocks[-1].captured_at,
        speech_started_at=blocks[0].captured_at,
        speech_started_at_unix=time.time() - 2.0,
        audio_seconds=n_blocks * 0.02,
        voiced_seconds=n_blocks * 0.02,
    )


class Phase1And2HardeningTests(unittest.TestCase):
    def test_rotating_log_writer_rotates_on_startup_and_enforces_per_file_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "daemon.log"
            log_path.write_text("X" * 1500, encoding="utf-8")

            writer = RotatingLogWriter(log_path, max_bytes=1024, backup_count=2)
            try:
                writer.write("first-after-rotate\n")
                writer.flush(timeout=2.0)
                self.assertTrue(Path(f"{log_path}.1").exists())
                self.assertIn("first-after-rotate", log_path.read_text(encoding="utf-8"))

                # Burst 40 short Chinese records (~225B each): coalesced writes must still
                # rotate at record boundaries so active and every backup stay <= 1024 bytes.
                for i in range(40):
                    writer.write(f"seq={i} " + ("日志轮转测试" * 12) + "\n")
                writer.flush(timeout=2.0)

                for p in (log_path, Path(f"{log_path}.1"), Path(f"{log_path}.2")):
                    self.assertTrue(p.exists(), f"missing {p.name}")
                    size = p.stat().st_size
                    self.assertGreater(size, 0)
                    self.assertLessEqual(size, 1024, f"{p.name} exceeded 1024B cap: {size}")
                    text = p.read_text(encoding="utf-8")
                    self.assertNotIn("\ufffd", text)
                self.assertFalse(Path(f"{log_path}.3").exists())
                self.assertIn("seq=39", log_path.read_text(encoding="utf-8"))

                # Oversized single record (>1024B) stays intact without UTF-8 corruption and rotates on next write.
                huge = "HUGE_" + ("超长单条日志" * 90) + "\n"
                self.assertGreater(len(huge.encode("utf-8")), 1024)
                writer.write(huge)
                writer.write("after-huge\n")
                writer.flush(timeout=2.0)
            finally:
                writer.close(timeout=2.0)

            self.assertIn("after-huge", log_path.read_text(encoding="utf-8"))
            self.assertIn(huge, Path(f"{log_path}.1").read_text(encoding="utf-8"))

    def test_download_progress_reports_bytes_even_when_tqdm_disabled(self) -> None:
        events: list[tuple[str, float | None, int, int]] = []
        with patch.dict(
            os.environ,
            {"HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1"},
            clear=False,
        ):
            tqdm_cls = make_progress_tqdm_class(
                lambda stage, prog, dl, total: events.append((stage, prog, dl, total)),
                min_interval_seconds=0.0,
            )
            bar = tqdm_cls(total=0, unit="B", desc="Downloading")
            bar.total += 1000
            bar.refresh()
            bar.update(250)
            bar.update(500)
            bar.set_description("Download complete")
            bar.close()

        ratios = [round(e[1], 2) for e in events if e[1] is not None]
        self.assertIn(0.25, ratios)
        self.assertIn(0.75, ratios)
        self.assertEqual(ratios[-1], 1.0)

    def test_daemon_server_protocol_shutdown_and_split_utf8_json_over_unix_socket(self) -> None:
        with tempfile.TemporaryDirectory(prefix="asrh-") as tmp:
            sock_path = Path(tmp) / "d.sock"
            cfg = AsrConfig()
            server = DaemonServer(sock_path, cfg, skip_model=True)
            t = threading.Thread(target=server.start, daemon=True)
            t.start()

            deadline = time.monotonic() + 3.0
            while not sock_path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(sock_path.exists())

            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.settimeout(3.0)
            try:
                client.connect(str(sock_path))
            except PermissionError:
                client.close()
                server.request_stop()
                t.join(timeout=3.0)
                self.skipTest("Unix socket connect blocked in restricted sandbox")

            try:
                # Split a 3-byte Chinese UTF-8 char across two socket writes.
                hotwords = "常用术语：" + ("中文热词边界," * 40)
                payload = json.dumps(
                    {"protocol": 1, "cmd": "config_update", "custom_hotwords": hotwords},
                    ensure_ascii=False,
                ).encode("utf-8") + b"\n"
                mid = payload.index("中".encode("utf-8")) + 1
                client.sendall(payload[:mid])
                time.sleep(0.02)
                client.sendall(payload[mid:])

                resp = client.recv(4096).decode("utf-8")
                obj = json.loads(resp.strip())
                self.assertEqual(obj["type"], "config_updated")
                self.assertNotIn("\ufffd", cfg.system_prompt)
                self.assertIn("中文热词边界", cfg.system_prompt)

                # Send REAL protocol shutdown over Unix socket (must work even with --skip-model).
                client.sendall(b'{"protocol": 1, "cmd": "shutdown"}\n')
                shutdown_resp = json.loads(client.recv(4096).decode("utf-8").strip())
                self.assertEqual(shutdown_resp.get("code"), "shutdown")
            finally:
                client.close()

            t.join(timeout=3.0)
            self.assertFalse(t.is_alive(), "server loop did not exit cleanly after protocol shutdown")
            self.assertFalse(sock_path.exists(), "socket file was not cleaned up on shutdown")

    def test_startup_sigterm_right_after_listen_exits_promptly_and_cleans_socket(self) -> None:
        with tempfile.TemporaryDirectory(prefix="asrsig-") as tmp:
            sock_path = Path(tmp) / "sig.sock"
            log_path = Path(tmp) / "sig.log"
            hook_script = f"""
import os, signal, socket, sys
from pathlib import Path
from asr_daemon.__main__ import main

orig_listen = socket.socket.listen
fired = False
def hooked_listen(self, backlog=128):
    global fired
    res = orig_listen(self, backlog)
    if not fired:
        fired = True
        os.kill(os.getpid(), signal.SIGTERM)
    return res
socket.socket.listen = hooked_listen
raise SystemExit(main(["--skip-model", "--socket", {str(sock_path)!r}, "--log-file", {str(log_path)!r}]))
"""
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT)
            with subprocess.Popen(
                [sys.executable, "-B", "-c", hook_script],
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as proc:
                try:
                    rc = proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
                    self.fail("daemon missed SIGTERM sent during startup listen()")

            self.assertEqual(rc, 0)
            self.assertFalse(sock_path.exists(), "socket leaked after startup SIGTERM")

    def test_translation_hot_switch_mid_decode_never_emits_source_in_native_and_fallback(self) -> None:
        for native_mode in (True, False):
            with self.subTest(native_mode=native_mode):
                cfg = AsrConfig(
                    language="Chinese",
                    output_language="Chinese",
                    oral_polish_enabled=False,
                    native_streaming_enabled=native_mode,
                    vad_min_utterance_seconds=0.1,
                )
                emitted: list[dict] = []
                bridge = _CallbackBridge()
                engine = PartialEngine(cfg, bridge)
                engine._model = object()
                session = SessionController(engine, cfg, emitted.append)
                bridge.bind(session)
                server = DaemonServer(Path("/tmp/unused-route-test.sock"), cfg, skip_model=True)
                server._engine = engine
                server._session = session
                session._session_id = "s-route"

                entered_decode = threading.Event()
                release_decode = threading.Event()

                def _blocking_decode(*_args, **_kwargs) -> str:
                    entered_decode.set()
                    self.assertTrue(release_decode.wait(3.0))
                    return "请把这份报告发给团队。"

                def _fake_process_final(text: str, active_cfg: AsrConfig) -> PolishResult:
                    if active_cfg.translation_active and active_cfg.effective_output_language() == "English":
                        return PolishResult("Please send this report to the team.", "translate_English", "ok", 5.0)
                    return PolishResult(text, "disabled", "disabled", 0.0)

                utterance = _make_utterance(uid=1)
                if native_mode:
                    utterance.streaming_session = _FakeNativeSession(_blocking_decode)  # type: ignore[assignment]

                def _run_finalize() -> None:
                    with (
                        patch.object(engine, "_use_native_streaming", return_value=native_mode),
                        patch("asr.partial_engine.generate_utterance_text", side_effect=_blocking_decode),
                        patch.object(engine._polisher, "process_final", side_effect=_fake_process_final),
                    ):
                        engine._finalize_utterance(utterance, reason="silence")

                worker = threading.Thread(target=_run_finalize)
                worker.start()
                self.assertTrue(entered_decode.wait(3.0))

                # Switch to English output while Chinese ASR final decode is in flight.
                resp = server._dispatch({"protocol": 1, "cmd": "config_update", "output_language": "English"})
                self.assertEqual(resp[0]["type"], "config_updated")
                self.assertEqual(resp[0]["output_language"], "English")

                release_decode.set()
                worker.join(timeout=3.0)

                finals = [e for e in emitted if e.get("type") == "final"]
                self.assertEqual(len(finals), 1)
                self.assertEqual(finals[0]["text"], "Please send this report to the team.")
                self.assertEqual(finals[0]["output_language"], "English")
                self.assertTrue(finals[0]["translation_active"])

    def test_atomic_bidirectional_language_flip_never_exposes_torn_pair_and_blocks_stale_spec(self) -> None:
        cfg = AsrConfig(language="Chinese", output_language="English", oral_polish_enabled=False)
        server = DaemonServer(Path("/tmp/unused-atomic-test.sock"), cfg, skip_model=True)
        torn_pairs: list[tuple[str, str]] = []
        stop_flag = threading.Event()

        def _reader() -> None:
            while not stop_flag.is_set():
                _, snap = cfg.snapshot()
                pair = (snap.language, snap.effective_output_language())
                if pair not in {("Chinese", "English"), ("English", "Chinese")}:
                    torn_pairs.append(pair)

        reader_thread = threading.Thread(target=_reader)
        reader_thread.start()
        try:
            for i in range(150):
                if i % 2 == 0:
                    server._dispatch({"protocol": 1, "cmd": "config_update", "language": "English", "output_language": "Chinese"})
                else:
                    server._dispatch({"protocol": 1, "cmd": "config_update", "language": "Chinese", "output_language": "English"})
        finally:
            stop_flag.set()
            reader_thread.join(timeout=3.0)

        self.assertEqual(torn_pairs, [], f"observed torn (language, output_language) pairs: {torn_pairs[:5]}")

        # Verify stale speculative English polish is invalidated when switched to French before flush final,
        # and if translation fails, raw source text is blocked (emits filtered + warning).
        cfg2 = AsrConfig(language="Chinese", output_language="English", vad_min_utterance_seconds=0.1)
        emitted: list[dict] = []
        bridge = _CallbackBridge()
        engine = PartialEngine(cfg2, bridge)
        engine._model = object()
        session = SessionController(engine, cfg2, emitted.append)
        bridge.bind(session)
        session._session_id = "s-spec"

        u = _make_utterance(uid=2)
        u.speculative_final = _SpeculativeFinal(
            last_voice_at=u.last_voice_at,
            final_block_count=len(u.blocks),
            system_prompt=cfg2.system_prompt,
            oral_polish_enabled=False,
            hypothesis="这是一段测试文本。",
            is_prompt_echo=False,
            polish_result=PolishResult("This is a test text.", "translate_English", "ok", 5.0),
            asr_ms=5.0,
            cached_blocks=0,
            output_language="English",
            translation_domain="general",
            input_language="Chinese",
        )
        # Switch output to French right before finalization; simulate translation unavailable.
        with cfg2.sync_lock:
            cfg2.output_language = "French"
            cfg2.bump_version()
        with (
            patch.object(engine, "_use_native_streaming", return_value=False),
            patch("asr.partial_engine.generate_utterance_text", return_value="这是一段测试文本。"),
            patch.object(
                engine._polisher,
                "process_final",
                return_value=PolishResult("这是一段测试文本。", "fallback_rules", "model_unavailable", 1.0),
            ),
        ):
            engine._finalize_utterance(u, force_short=True, reason="flush")

        self.assertEqual([e for e in emitted if e.get("type") == "final"], [])
        self.assertTrue(any(e.get("type") == "filtered" and e.get("reason") == "translation_failed" for e in emitted))
        self.assertTrue(any(e.get("type") == "warning" and e.get("code") == "translation_failed" for e in emitted))

    def test_audio_level_callback_runs_outside_partial_engine_lock(self) -> None:
        lock_acquired_inside_cb: list[bool] = []

        class _LockCheckCallback(_NoopCallback):
            def __init__(self, eng: PartialEngine) -> None:
                self._eng = eng

            def on_audio_level(self, level: float, speaking: bool) -> None:
                got = self._eng._lock.acquire(blocking=False)
                lock_acquired_inside_cb.append(got)
                if got:
                    self._eng._lock.release()

        cfg = AsrConfig(vad_backend="rms", vad_rms_threshold=0.05, noise_calibration_seconds=0)
        engine = PartialEngine(cfg, _NoopCallback())
        engine._callback = _LockCheckCallback(engine)
        engine._configure_pre_roll()
        engine.set_listening(True)
        engine._last_level_emit_at = 0.0
        samples = np.full(320, 0.1, dtype=np.float32)
        engine._audio_queue.put(AudioBlock(samples=samples, captured_at=time.perf_counter()))
        engine._drain_audio_blocks()

        self.assertEqual(lock_acquired_inside_cb, [True])

    def test_default_silero_defers_mic_open_during_startup(self) -> None:
        class _FakeSD:
            def __init__(self) -> None:
                self.open_count = 0

            def InputStream(self, **kwargs):
                self.open_count += 1
                raise AssertionError("mic should not open eagerly during Silero startup")

        cfg = AsrConfig(vad_backend="silero", noise_calibration_seconds=3.0)
        engine = PartialEngine(cfg, _NoopCallback())
        fake_sd = _FakeSD()
        ready = threading.Event()

        def _fake_status(stage: str, *_args, **_kwargs) -> None:
            if stage == "ready":
                ready.set()

        class _FakeSilero:
            backend_name = "silero"

            def reset(self) -> None:
                pass

        with (
            patch.object(partial_engine, "sd", fake_sd),
            patch.object(partial_engine, "require_runtime_dependencies"),
            patch.object(engine, "_set_load_status", side_effect=_fake_status),
            patch("asr.partial_engine.load_model", return_value=object()),
            patch("asr.partial_engine.warm_up_asr_model", return_value={"stream_ms": 0.0, "generate_ms": 0.0}),
            patch("asr.partial_engine.create_speech_detector", return_value=_FakeSilero()),
        ):
            engine.start_background_mic()
            try:
                self.assertTrue(ready.wait(3.0))
                self.assertEqual(fake_sd.open_count, 0)
                self.assertFalse(engine.recording_active)
            finally:
                engine.stop()

    def test_oral_polisher_real_prefix_cache_skip_and_lru_eviction(self) -> None:
        """Exercise real _ensure_loaded / _ensure_mode_prefix_cache (loader=None, generator=None)."""
        class _FakeLayerCache:
            def __init__(self) -> None:
                self.state = ("k0", "v0")

        class _FakeModel:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, arr, cache=None):
                self.calls += 1
                if cache:
                    cache[0].state = (f"k{self.calls}", f"v{self.calls}")
                return arr

        class _FakeTok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
                return f"{messages[0]['content']}||{messages[-1]['content']}||END"

            def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
                return [1, 2, 3, len(text)]

        fake_mx = types.SimpleNamespace(array=lambda x: x, eval=lambda _xs: None)
        fake_cache_mod = types.SimpleNamespace(make_prompt_cache=lambda _m: [_FakeLayerCache()])
        fake_mlx_lm = types.SimpleNamespace(load=lambda _p: (_FakeModel(), _FakeTok()))

        polisher = OralPolisher(resolve_model=lambda mid: f"/fake/{mid}")
        warmup_calls: list[str] = []

        with (
            patch.dict(
                sys.modules,
                {
                    "mlx": types.SimpleNamespace(core=fake_mx),
                    "mlx.core": fake_mx,
                    "mlx_lm": fake_mlx_lm,
                    "mlx_lm.models": types.SimpleNamespace(cache=fake_cache_mod),
                    "mlx_lm.models.cache": fake_cache_mod,
                },
            ),
            patch.object(polisher, "_resolve_local_cache", return_value="/fake/model"),
            patch.object(polisher, "_generate_copy_speculative", side_effect=lambda *_a, **_kw: warmup_calls.append("warm") or "ok"),
        ):
            # 1. Translation-only preload must NOT warm or cache Chinese "polish".
            self.assertTrue(polisher.preload_if_cached("mlx-community/Qwen3-1.7B-4bit", target_language="English"))
            self.assertEqual(warmup_calls, [])
            self.assertEqual(list(polisher._mode_prefix_caches.keys()), ["translate:English"])
            self.assertIsNone(polisher._prefix_cache_states)

            # 2. Building "polish" via real _ensure_mode_prefix_cache adds it (2/2) and populates _prefix_cache_states.
            self.assertIsNotNone(polisher._ensure_mode_prefix_cache("polish"))
            self.assertEqual(list(polisher._mode_prefix_caches.keys()), ["translate:English", "polish"])
            self.assertIsNotNone(polisher._prefix_cache_states)

            # 3. Touching translate:English refreshes its LRU recency so "polish" becomes oldest.
            self.assertIsNotNone(polisher._ensure_mode_prefix_cache("translate:English", target_language="English"))
            self.assertEqual(list(polisher._mode_prefix_caches.keys()), ["polish", "translate:English"])

            # 4. Adding translate:French evicts "polish" and clears _prefix_cache_states so GPU tensors can free.
            self.assertIsNotNone(polisher._ensure_mode_prefix_cache("translate:French", target_language="French"))
            self.assertEqual(list(polisher._mode_prefix_caches.keys()), ["translate:English", "translate:French"])
            self.assertIsNone(polisher._prefix_cache_states)

            # 5. Switching back to polish lazily rebuilds "polish" and sets _prefix_cache_states again.
            self.assertIsNotNone(polisher._ensure_mode_prefix_cache("polish"))
            self.assertEqual(list(polisher._mode_prefix_caches.keys()), ["translate:French", "polish"])
            self.assertIsNotNone(polisher._prefix_cache_states)

    def test_session_controller_concurrent_context_updates_and_finals(self) -> None:
        class _MiniEngine:
            calibrated = True
            warmed_up = True
            recording_active = False

            def start_recording(self) -> None:
                self.recording_active = True

            def stop_recording(self) -> None:
                self.recording_active = False

            def set_listening(self, _v: bool) -> None:
                pass

            def is_listening(self) -> bool:
                return True

            def flush_on_stop(self) -> bool:
                return True

        cfg = AsrConfig(language="Chinese", output_language="Chinese")
        emitted: list[dict] = []
        controller = SessionController(_MiniEngine(), cfg, emitted.append)  # type: ignore[arg-type]
        controller.start_session()
        v0 = cfg.config_version
        errors: list[Exception] = []

        def _updater() -> None:
            try:
                for i in range(50):
                    controller.update_base_context(f"常用术语：Term{i}")
            except Exception as exc:
                errors.append(exc)

        def _finals() -> None:
            try:
                for i in range(50):
                    controller.on_final(i + 1, f"这是第{i}句测试文本。", time.time())
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_updater)
        t2 = threading.Thread(target=_finals)
        t1.start()
        t2.start()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        controller.stop_session()
        self.assertEqual(errors, [])
        self.assertGreater(cfg.config_version, v0)
        finals = [e for e in emitted if e.get("type") == "final"]
        self.assertEqual(len(finals), 50)
        self.assertTrue(all(e.get("output_language") == "Chinese" for e in finals))

    def test_build_macapp_preserves_existing_bundle_on_compile_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="asrbuild-") as tmp:
            fake_root = Path(tmp) / "repo"
            (fake_root / "scripts").mkdir(parents=True)
            (fake_root / "MacApp" / "macosAsrApp").mkdir(parents=True)
            (fake_root / "MacApp" / "Assets").mkdir(parents=True)
            prev_bin = fake_root / "MacApp" / "build" / "macosAsrApp.app" / "Contents" / "MacOS" / "macosAsrApp"
            prev_bin.parent.mkdir(parents=True)
            prev_bin.write_text("#!/bin/sh\necho PREVIOUS_OK\n", encoding="utf-8")
            prev_bin.chmod(prev_bin.stat().st_mode | stat.S_IXUSR)

            shutil.copy2(ROOT / "scripts" / "build_macapp.sh", fake_root / "scripts" / "build_macapp.sh")
            shutil.copy2(ROOT / "MacApp" / "macosAsrApp" / "Info.plist", fake_root / "MacApp" / "macosAsrApp" / "Info.plist")
            shutil.copy2(ROOT / "MacApp" / "Assets" / "AppIcon.icns", fake_root / "MacApp" / "Assets" / "AppIcon.icns")

            fake_bin_dir = Path(tmp) / "fakebin"
            fake_bin_dir.mkdir()
            fake_swiftc = fake_bin_dir / "swiftc"
            fake_swiftc.write_text("#!/bin/sh\nexit 11\n", encoding="utf-8")
            fake_swiftc.chmod(0o755)

            env = dict(os.environ)
            env["PATH"] = f"{fake_bin_dir}:{env.get('PATH', '/usr/bin:/bin')}"
            proc = subprocess.run(
                ["bash", str(fake_root / "scripts" / "build_macapp.sh")],
                cwd=str(fake_root),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 11)
            self.assertTrue(prev_bin.is_file(), "failed build destroyed previous app binary")
            out = subprocess.check_output([str(prev_bin)], text=True).strip()
            self.assertEqual(out, "PREVIOUS_OK")

    def test_input_language_switch_mid_decode_never_restores_cleared_history(self) -> None:
        def _run_mid_decode_switch(
            *,
            init_lang: str,
            init_out: str,
            updates: list[dict],
        ) -> tuple[AsrConfig, list[dict]]:
            cfg = AsrConfig(
                language=init_lang,
                output_language=init_out,
                oral_polish_enabled=False,
                native_streaming_enabled=False,
                vad_min_utterance_seconds=0.1,
            )
            emitted: list[dict] = []
            bridge = _CallbackBridge()
            engine = PartialEngine(cfg, bridge)
            engine._model = object()
            session = SessionController(engine, cfg, emitted.append)
            bridge.bind(session)
            server = DaemonServer(Path("/tmp/unused-history-test.sock"), cfg, skip_model=True)
            server._engine = engine
            server._session = session
            session._session_id = "s-hist"
            cfg.bump_input_language_epoch()

            entered = threading.Event()
            release = threading.Event()

            def _blocking_decode(*_args, **_kwargs) -> str:
                entered.set()
                self.assertTrue(release.wait(3.0))
                return "上一句是中文。"

            def _fake_process(text: str, active_cfg: AsrConfig) -> PolishResult:
                out_lang = active_cfg.effective_output_language()
                if active_cfg.translation_active:
                    return PolishResult(f"[{out_lang}] translated", f"translate_{out_lang}", "ok", 4.0)
                return PolishResult(text, "disabled", "disabled", 0.0)

            u = _make_utterance(uid=1)

            def _worker() -> None:
                with (
                    patch.object(engine, "_use_native_streaming", return_value=False),
                    patch("asr.partial_engine.generate_utterance_text", side_effect=_blocking_decode),
                    patch.object(engine._polisher, "process_final", side_effect=_fake_process),
                ):
                    engine._finalize_utterance(u, reason="silence")

            t = threading.Thread(target=_worker)
            t.start()
            self.assertTrue(entered.wait(3.0))
            for upd in updates:
                resp = server._dispatch({"protocol": 1, "cmd": "config_update", **upd})
                self.assertEqual(resp[0]["type"], "config_updated")
            release.set()
            t.join(timeout=3.0)
            return cfg, emitted

        # 1. Chinese->English mid-decode switched to English->French:
        #    old sentence still translates to French, but MUST NOT write Chinese history back into English prompt.
        cfg1, emitted1 = _run_mid_decode_switch(
            init_lang="Chinese",
            init_out="English",
            updates=[{"language": "English", "output_language": "French"}],
        )
        finals1 = [e for e in emitted1 if e.get("type") == "final"]
        self.assertEqual(len(finals1), 1)
        self.assertEqual(finals1[0]["output_language"], "French")
        self.assertEqual(cfg1.system_prompt, "")

        # 2. Chinese->English switched to English->French and then BACK to Chinese->English mid-decode:
        #    input_language_epoch incremented twice, so cleared history must STILL NOT be written back.
        cfg2, emitted2 = _run_mid_decode_switch(
            init_lang="Chinese",
            init_out="English",
            updates=[
                {"language": "English", "output_language": "French"},
                {"language": "Chinese", "output_language": "English"},
            ],
        )
        finals2 = [e for e in emitted2 if e.get("type") == "final"]
        self.assertEqual(len(finals2), 1)
        self.assertEqual(cfg2.system_prompt, "")

        # 3. Control group: switching ONLY output_language (Chinese->Chinese to Chinese->English)
        #    keeps the same input-language epoch and preserves Chinese source history.
        cfg3, emitted3 = _run_mid_decode_switch(
            init_lang="Chinese",
            init_out="Chinese",
            updates=[{"output_language": "English"}],
        )
        finals3 = [e for e in emitted3 if e.get("type") == "final"]
        self.assertEqual(len(finals3), 1)
        self.assertEqual(finals3[0]["output_language"], "English")
        self.assertIn("前文：上一句是中文。", cfg3.system_prompt)

        # 4. Control group: updating a regular setting mid-decode neither drops the sentence nor blocks history.
        cfg4, emitted4 = _run_mid_decode_switch(
            init_lang="Chinese",
            init_out="Chinese",
            updates=[{"vad_end_silence_seconds": 2.0}],
        )
        finals4 = [e for e in emitted4 if e.get("type") == "final"]
        self.assertEqual(len(finals4), 1)
        self.assertIn("前文：上一句是中文。", cfg4.system_prompt)

    def test_daemon_server_socket_ownership_and_liveness(self) -> None:
        with tempfile.TemporaryDirectory(prefix="asrsock-") as tmp:
            sock_path = Path(tmp) / "live.sock"

            # Listener A owns sock_path.
            listener_a = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                listener_a.bind(str(sock_path))
                listener_a.listen(4)

                # Probe whether this sandbox allows AF_UNIX connect() at all.
                probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    probe.connect(str(sock_path))
                    conn_a, _ = listener_a.accept()
                    conn_a.close()
                except PermissionError:
                    self.skipTest("Unix socket connect blocked in restricted sandbox")
                finally:
                    probe.close()

                # Path 1: Unbound DaemonServer B (request_stop before start) must NEVER unlink A's socket.
                server_b = DaemonServer(sock_path, AsrConfig(), skip_model=True)
                server_b.request_stop()
                server_b.start()
                self.assertTrue(sock_path.exists())
                c1 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    c1.connect(str(sock_path))
                    a1, _ = listener_a.accept()
                    a1.close()
                finally:
                    c1.close()

                # Path 2: DaemonServer C attempting normal start on live socket A must refuse takeover & keep A alive.
                server_c = DaemonServer(sock_path, AsrConfig(), skip_model=True)
                with self.assertRaises(RuntimeError):
                    server_c.start()
                self.assertTrue(sock_path.exists())
                c2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    c2.connect(str(sock_path))
                    a2, _ = listener_a.accept()
                    a2.close()
                finally:
                    c2.close()
            finally:
                listener_a.close()

            # Path 3: Regular file at target path must NEVER be deleted or overwritten.
            reg_path = Path(tmp) / "not-a-socket.txt"
            reg_path.write_text("KEEP_ME", encoding="utf-8")
            server_reg = DaemonServer(reg_path, AsrConfig(), skip_model=True)
            with self.assertRaises(RuntimeError):
                server_reg.start()
            self.assertEqual(reg_path.read_text(encoding="utf-8"), "KEEP_ME")

            # Path 4: Confirmed stale socket (listener_a closed, file left behind -> ECONNREFUSED)
            #         is cleaned up and replaced by DaemonServer D; if external actor replaces path
            #         while D runs, D's stop() must NOT delete the replacement (inode mismatch).
            self.assertTrue(sock_path.exists())
            server_d = DaemonServer(sock_path, AsrConfig(), skip_model=True)
            t_d = threading.Thread(target=server_d.start, daemon=True)
            t_d.start()
            deadline = time.monotonic() + 3.0
            while server_d._bound_socket_identity is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertIsNotNone(server_d._bound_socket_identity)

            # Externally replace sock_path with a different inode.
            sock_path.unlink()
            sock_path.write_text("REPLACED_OWNER", encoding="utf-8")
            server_d.request_stop()
            t_d.join(timeout=3.0)
            self.assertEqual(sock_path.read_text(encoding="utf-8"), "REPLACED_OWNER")

            # Path 5: Normal own-socket lifecycle removes its own socket cleanly on stop().
            own_sock = Path(tmp) / "own.sock"
            server_e = DaemonServer(own_sock, AsrConfig(), skip_model=True)
            t_e = threading.Thread(target=server_e.start, daemon=True)
            t_e.start()
            deadline = time.monotonic() + 3.0
            while server_e._bound_socket_identity is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(own_sock.exists())
            server_e.request_stop()
            t_e.join(timeout=3.0)
            self.assertFalse(own_sock.exists())

            # Path 6: Exact bind->listen window race!
            # Pause Daemon 1 immediately AFTER bind() and BEFORE listen(), where connect() would
            # otherwise see ECONNREFUSED. Daemon 2 MUST be blocked by flock without deleting Daemon 1's socket!
            race_sock = Path(tmp) / "bind-listen-race.sock"
            bound_event = threading.Event()
            allow_listen_event = threading.Event()
            orig_listen = socket.socket.listen

            def _delayed_listen(sock_obj: socket.socket, backlog: int = 4) -> None:
                if sock_obj.family == socket.AF_UNIX and sock_obj is server_race1._server_sock:
                    bound_event.set()
                    self.assertTrue(allow_listen_event.wait(3.0))
                orig_listen(sock_obj, backlog)

            server_race1 = DaemonServer(race_sock, AsrConfig(), skip_model=True)
            with patch.object(socket.socket, "listen", _delayed_listen):
                t_r1 = threading.Thread(target=server_race1.start, daemon=True)
                t_r1.start()
                self.assertTrue(bound_event.wait(3.0))
                self.assertTrue(race_sock.exists(), "Daemon 1 did not bind socket before pause")

                # While Daemon 1 is paused between bind() and listen(), start Daemon 2 on same path.
                server_race2 = DaemonServer(race_sock, AsrConfig(), skip_model=True)
                with self.assertRaises(RuntimeError):
                    server_race2.start()
                self.assertTrue(race_sock.exists(), "Daemon 2 deleted Daemon 1's bound-but-unlistening socket!")

                # Also verify a separate subprocess DaemonServer is blocked by the cross-process flock.
                sub_code = (
                    "import sys; from pathlib import Path; "
                    "from asr.config import AsrConfig; from asr_daemon.server import DaemonServer; "
                    f"s = DaemonServer(Path({str(race_sock)!r}), AsrConfig(), skip_model=True)\n"
                    "try:\n    s.start()\nexcept RuntimeError:\n    sys.exit(42)\nsys.exit(0)\n"
                )
                sub = subprocess.run(
                    [sys.executable, "-B", "-c", sub_code],
                    cwd=str(ROOT),
                    env={**os.environ, "PYTHONPATH": str(ROOT)},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(sub.returncode, 42, sub.stderr)
                self.assertTrue(race_sock.exists(), "Subprocess Daemon deleted Daemon 1's socket during bind->listen!")

                allow_listen_event.set()
                deadline = time.monotonic() + 3.0
                while not server_race1._running and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(server_race1._running)

                # Verify Daemon 1's socket is genuinely live and answers ping!
                rc_client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                rc_client.settimeout(2.0)
                try:
                    rc_client.connect(str(race_sock))
                    rc_client.sendall(b'{"protocol": 1, "cmd": "ping"}\n')
                    pong = json.loads(rc_client.recv(1024).decode("utf-8").strip())
                    self.assertEqual(pong["type"], "pong")
                finally:
                    rc_client.close()

                server_race1.request_stop()
                t_r1.join(timeout=3.0)
            self.assertFalse(race_sock.exists())

    def test_build_macapp_signing_verify_rollback_and_signal_safety(self) -> None:
        def _setup_fake_repo(base: Path) -> tuple[Path, Path, Path]:
            fake_root = base / "repo"
            (fake_root / "scripts").mkdir(parents=True)
            (fake_root / "MacApp" / "macosAsrApp").mkdir(parents=True)
            (fake_root / "MacApp" / "Assets").mkdir(parents=True)
            app_path = fake_root / "MacApp" / "build" / "macosAsrApp.app"
            prev_bin = app_path / "Contents" / "MacOS" / "macosAsrApp"
            prev_bin.parent.mkdir(parents=True)
            prev_bin.write_text("#!/bin/sh\necho PREVIOUS_OK\n", encoding="utf-8")
            prev_bin.chmod(0o755)
            shutil.copy2(ROOT / "scripts" / "build_macapp.sh", fake_root / "scripts" / "build_macapp.sh")
            shutil.copy2(ROOT / "MacApp" / "macosAsrApp" / "Info.plist", fake_root / "MacApp" / "macosAsrApp" / "Info.plist")
            shutil.copy2(ROOT / "MacApp" / "Assets" / "AppIcon.icns", fake_root / "MacApp" / "Assets" / "AppIcon.icns")

            fake_bin = base / "fakebin"
            fake_bin.mkdir()
            # Fake swiftc that writes a runnable NEW_OK binary to the -o target.
            (fake_bin / "swiftc").write_text(
                "#!/bin/sh\n"
                "out=''\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
                "  shift\n"
                "done\n"
                "printf '#!/bin/sh\\necho NEW_OK\\n' > \"$out\"\n"
                "chmod 755 \"$out\"\n",
                encoding="utf-8",
            )
            (fake_bin / "swiftc").chmod(0o755)
            # Fake security: cert not found -> exercises ad-hoc path deterministically.
            (fake_bin / "security").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            (fake_bin / "security").chmod(0o755)
            return fake_root, fake_bin, prev_bin

        # Case 1: ad-hoc codesign exits 14 -> script MUST exit 14 and preserve PREVIOUS_OK.
        with tempfile.TemporaryDirectory(prefix="asrbuild-sign-") as tmp:
            fake_root, fake_bin, prev_bin = _setup_fake_repo(Path(tmp))
            (fake_bin / "codesign").write_text("#!/bin/sh\nexit 14\n", encoding="utf-8")
            (fake_bin / "codesign").chmod(0o755)
            env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
            proc = subprocess.run(
                ["bash", str(fake_root / "scripts" / "build_macapp.sh")],
                cwd=str(fake_root), env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 14, proc.stderr)
            self.assertEqual(subprocess.check_output([str(prev_bin)], text=True).strip(), "PREVIOUS_OK")

        # Case 2: codesign --verify --deep --strict exits 15 -> script MUST exit 15 and preserve PREVIOUS_OK.
        with tempfile.TemporaryDirectory(prefix="asrbuild-verify-") as tmp:
            fake_root, fake_bin, prev_bin = _setup_fake_repo(Path(tmp))
            (fake_bin / "codesign").write_text(
                "#!/bin/sh\n"
                "for a in \"$@\"; do [ \"$a\" = '--verify' ] && exit 15; done\n"
                "exit 0\n",
                encoding="utf-8",
            )
            (fake_bin / "codesign").chmod(0o755)
            env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
            proc = subprocess.run(
                ["bash", str(fake_root / "scripts" / "build_macapp.sh")],
                cwd=str(fake_root), env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 15, proc.stderr)
            self.assertEqual(subprocess.check_output([str(prev_bin)], text=True).strip(), "PREVIOUS_OK")

        # Case 3: install mv fails, rollback succeeds -> non-zero exit & PREVIOUS_OK restored at APP.
        with tempfile.TemporaryDirectory(prefix="asrbuild-rb-ok-") as tmp:
            fake_root, fake_bin, prev_bin = _setup_fake_repo(Path(tmp))
            (fake_bin / "codesign").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            (fake_bin / "codesign").chmod(0o755)
            count_file = Path(tmp) / "mv.count"
            (fake_bin / "mv").write_text(
                f"#!/bin/sh\n"
                f"n=0; [ -f '{count_file}' ] && n=$(cat '{count_file}')\n"
                f"n=$((n + 1)); echo \"$n\" > '{count_file}'\n"
                f"if [ \"$n\" -eq 2 ]; then exit 21; fi\n"
                f"exec /bin/mv \"$@\"\n",
                encoding="utf-8",
            )
            (fake_bin / "mv").chmod(0o755)
            env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
            proc = subprocess.run(
                ["bash", str(fake_root / "scripts" / "build_macapp.sh")],
                cwd=str(fake_root), env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(subprocess.check_output([str(prev_bin)], text=True).strip(), "PREVIOUS_OK")

        # Case 4: install mv fails AND rollback mv ALSO fails -> non-zero exit & backup preserved at logged path!
        with tempfile.TemporaryDirectory(prefix="asrbuild-rb-fail-") as tmp:
            fake_root, fake_bin, _ = _setup_fake_repo(Path(tmp))
            (fake_bin / "codesign").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            (fake_bin / "codesign").chmod(0o755)
            count_file = Path(tmp) / "mv.count"
            (fake_bin / "mv").write_text(
                f"#!/bin/sh\n"
                f"n=0; [ -f '{count_file}' ] && n=$(cat '{count_file}')\n"
                f"n=$((n + 1)); echo \"$n\" > '{count_file}'\n"
                f"if [ \"$n\" -ge 2 ]; then exit 22; fi\n"
                f"exec /bin/mv \"$@\"\n",
                encoding="utf-8",
            )
            (fake_bin / "mv").chmod(0o755)
            env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
            proc = subprocess.run(
                ["bash", str(fake_root / "scripts" / "build_macapp.sh")],
                cwd=str(fake_root), env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("recoverable backup preserved at:", proc.stderr)
            marker = "recoverable backup preserved at: "
            backup_app = Path(proc.stderr.split(marker, 1)[1].splitlines()[0].strip())
            backup_bin = backup_app / "Contents" / "MacOS" / "macosAsrApp"
            self.assertTrue(backup_bin.is_file(), f"backup missing at {backup_bin}")
            self.assertEqual(subprocess.check_output([str(backup_bin)], text=True).strip(), "PREVIOUS_OK")

        # Case 5: SIGTERM arrives between mv 1 (APP->BACKUP) and mv 2 (STAGED->APP) -> PREVIOUS_OK restored!
        with tempfile.TemporaryDirectory(prefix="asrbuild-term-") as tmp:
            fake_root, fake_bin, prev_bin = _setup_fake_repo(Path(tmp))
            (fake_bin / "codesign").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            (fake_bin / "codesign").chmod(0o755)
            count_file = Path(tmp) / "mv.count"
            # On the 1st mv (APP -> BACKUP), complete the move and send SIGTERM to the parent build shell
            # right before returning, simulating interruption between the two moves.
            (fake_bin / "mv").write_text(
                f"#!/bin/sh\n"
                f"n=0; [ -f '{count_file}' ] && n=$(cat '{count_file}')\n"
                f"n=$((n + 1)); echo \"$n\" > '{count_file}'\n"
                f"/bin/mv \"$@\"\n"
                f"rc=$?\n"
                f"if [ \"$n\" -eq 1 ]; then kill -TERM \"$PPID\"; fi\n"
                f"exit $rc\n",
                encoding="utf-8",
            )
            (fake_bin / "mv").chmod(0o755)
            env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
            proc = subprocess.run(
                ["bash", str(fake_root / "scripts" / "build_macapp.sh")],
                cwd=str(fake_root), env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertTrue(prev_bin.is_file(), f"SIGTERM between moves lost previous bundle! stderr={proc.stderr}")
            self.assertEqual(subprocess.check_output([str(prev_bin)], text=True).strip(), "PREVIOUS_OK")

    def test_build_and_launch_scripts_safety_guardrails(self) -> None:
        for script_rel in ("scripts/build_macapp.sh", "scripts/build_release.sh"):
            src = (ROOT / script_rel).read_text(encoding="utf-8")
            plist_set_pos = src.index("Set :CFBundleIdentifier com.macosasr.app")
            swiftc_pos = src.index("swiftc -O -whole-module-optimization")
            self.assertLess(plist_set_pos, swiftc_pos, f"{script_rel} must expand Info.plist before swiftc")
            self.assertNotIn("Resources/macosAsrApp.entitlements", src)

        build_src = (ROOT / "scripts/build_macapp.sh").read_text(encoding="utf-8")
        self.assertNotIn("SecurityAgent", build_src)
        self.assertIn("codesign --verify --deep --strict", build_src)

        launch_src = (ROOT / "scripts/launch_macapp.sh").read_text(encoding="utf-8")
        self.assertIn('[[ ! -x "$APP_BIN" ]]', launch_src)
        self.assertIn("seq 1 60", launch_src)
        self.assertIn("STILL_ALIVE", launch_src)
        # Single-owner socket lifecycle: launch_macapp.sh must never delete .sock out-of-band.
        self.assertNotIn('rm -f "$SOCK"', launch_src)
        self.assertNotIn("macosasr.sock", "\n".join(
            line for line in launch_src.splitlines() if not line.lstrip().startswith("#")
        ))


if __name__ == "__main__":
    unittest.main()
