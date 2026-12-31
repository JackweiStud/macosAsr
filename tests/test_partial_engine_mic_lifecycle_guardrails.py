from __future__ import annotations

from pathlib import Path
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from asr.config import AsrConfig
import asr.partial_engine as partial_engine
from asr.partial_engine import PartialEngine
from asr_daemon.session import SessionController

ROOT = Path(__file__).resolve().parents[1]


class _Callback:
    def on_partial(self, utterance_id: int, text: str, utterance_started_at: float) -> None:
        pass

    def on_final(self, utterance_id: int, text: str, utterance_started_at: float) -> None:
        pass

    def on_filtered(self, utterance_id: int, text: str, reason: str, utterance_started_at: float) -> None:
        pass

    def on_error(self, message: str) -> None:
        pass

    def on_warning(self, message: str, code: str) -> None:
        pass


class _FakeStream:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class _FakeSoundDevice:
    def __init__(self) -> None:
        self.streams: list[_FakeStream] = []
        self.opened = threading.Event()

    def InputStream(self, **kwargs) -> _FakeStream:
        stream = _FakeStream(**kwargs)
        self.streams.append(stream)
        self.opened.set()
        return stream

    def query_devices(self) -> list:
        return []


class _FailingSoundDevice:
    def __init__(self) -> None:
        self.calls = 0

    def InputStream(self, **kwargs) -> _FakeStream:
        self.calls += 1
        raise RuntimeError("Internal PortAudio error [PaErrorCode -9986]")

    def query_devices(self) -> list:
        return []


class _FlakySoundDevice(_FakeSoundDevice):
    def __init__(self, fail_times: int = 2) -> None:
        super().__init__()
        self.fail_times = fail_times
        self.calls = 0

    def InputStream(self, **kwargs) -> _FakeStream:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("Internal PortAudio error [PaErrorCode -9986]")
        return super().InputStream(**kwargs)


class _WarningCallback(_Callback):
    def __init__(self) -> None:
        super().__init__()
        self.warnings: list[tuple[str, str]] = []

    def on_warning(self, message: str, code: str) -> None:
        self.warnings.append((code, message))


class PartialEngineMicLifecycleGuardrailTests(unittest.TestCase):
    def test_vad_failure_keeps_mic_closed_after_stop_and_preserves_restart_audio(self) -> None:
        device = _FakeSoundDevice()
        cfg = AsrConfig(warmup_enabled=False, vad_start_speech_seconds=0.04)
        callback = Mock(spec=_Callback)
        engine = PartialEngine(cfg, callback)
        controller = SessionController(engine, cfg, lambda event: None)
        session = Mock()
        session.run.side_effect = [
            (np.array([[0.01]], dtype=np.float32), np.zeros((2, 1, 128), dtype=np.float32)),
            RuntimeError("first live Silero frame failed"),
        ]

        def feed(level: float) -> None:
            stream = device.streams[-1]
            stream.kwargs["callback"](np.full((320, 1), level, dtype=np.float32), 320, None, None)

        with (
            patch.object(partial_engine, "sd", device),
            patch.object(partial_engine, "require_runtime_dependencies"),
            patch.object(partial_engine, "load_model", return_value=object()),
            patch("asr.vad._create_silero_session", return_value=session),
            patch.object(partial_engine, "generate_utterance_text", return_value="重新开始听写"),
        ):
            engine.start_background_mic()
            try:
                deadline = time.monotonic() + 3
                while engine.load_status()["stage"] != "ready" and time.monotonic() < deadline:
                    time.sleep(0.005)
                self.assertEqual(engine.load_status()["stage"], "ready")
                controller.start_session()
                device.opened.clear()
                feed(0.0)
                feed(0.0)
                controller.stop_session()
                self.assertEqual(engine.vad_backend, "rms")
                self.assertFalse(device.opened.wait(0.1), "fallback reopened the mic while idle")
                self.assertFalse(engine.recording_active)
                self.assertTrue(device.streams[0].closed)

                # Exactly two 20 ms blocks must reach the 40 ms onset, including the first.
                controller.start_session()
                self.assertTrue(engine.recording_active)
                feed(0.025)
                feed(0.025)
                controller.stop_session()
                self.assertEqual(len(device.streams), 2)
                self.assertTrue(device.streams[-1].closed)
                callback.on_final.assert_called_once()
                callback.on_error.assert_not_called()
            finally:
                engine.stop()

    def test_partial_engine_can_close_mic_after_calibration_and_reopen_for_sessions(self) -> None:
        source = (ROOT / "asr/partial_engine.py").read_text()

        self.assertIn("def start_recording(self) -> None", source)
        self.assertIn("def stop_recording(self) -> None", source)
        self.assertIn("def _open_mic_stream(self) -> None", source)
        self.assertIn("def _close_mic_stream(self) -> None", source)
        self.assertIn("self._close_mic_stream()", source.split("self._calibrate_noise(cfg)", 1)[1])

    def test_status_payload_exposes_recording_state_for_privacy_debugging(self) -> None:
        partial_engine = (ROOT / "asr/partial_engine.py").read_text()
        session = (ROOT / "asr_daemon/session.py").read_text()

        self.assertIn("def recording_active(self) -> bool", partial_engine)
        self.assertIn('"recording_active": self._engine.recording_active', session)

    def test_open_and_close_mic_stream_updates_recording_state(self) -> None:
        fake_sd = _FakeSoundDevice()
        engine = PartialEngine(AsrConfig(noise_calibration_seconds=0), _Callback())

        with (
            patch.object(partial_engine, "sd", fake_sd),
            patch.object(partial_engine, "require_runtime_dependencies"),
        ):
            engine._configure_pre_roll()
            engine._open_mic_stream()
            self.assertTrue(engine.recording_active)
            self.assertEqual(len(fake_sd.streams), 1)
            self.assertTrue(fake_sd.streams[0].started)

            engine._close_mic_stream()
            self.assertFalse(engine.recording_active)
            self.assertTrue(fake_sd.streams[0].stopped)
            self.assertTrue(fake_sd.streams[0].closed)

    def test_open_mic_stream_retries_then_succeeds(self) -> None:
        fake_sd = _FlakySoundDevice(fail_times=2)
        engine = PartialEngine(AsrConfig(noise_calibration_seconds=0), _Callback())
        engine._mic_open_retry_seconds = 0.0

        with (
            patch.object(partial_engine, "sd", fake_sd),
            patch.object(partial_engine, "require_runtime_dependencies"),
        ):
            engine._configure_pre_roll()
            engine._open_mic_stream()
            self.assertEqual(fake_sd.calls, 3)
            self.assertTrue(engine.recording_active)

    def test_open_mic_stream_raises_after_retries(self) -> None:
        fake_sd = _FailingSoundDevice()
        engine = PartialEngine(AsrConfig(noise_calibration_seconds=0), _Callback())
        engine._mic_open_retry_seconds = 0.0

        with (
            patch.object(partial_engine, "sd", fake_sd),
            patch.object(partial_engine, "require_runtime_dependencies"),
        ):
            engine._configure_pre_roll()
            with self.assertRaises(RuntimeError):
                engine._open_mic_stream()
            self.assertEqual(fake_sd.calls, 3)
            self.assertFalse(engine.recording_active)

    def test_silent_mic_warns_once_after_listen_window(self) -> None:
        callback = _WarningCallback()
        engine = PartialEngine(AsrConfig(noise_calibration_seconds=0), callback)
        engine.set_listening(True)
        engine._listen_started_at -= 4.0
        engine._last_audio_at -= 3.0

        engine._maybe_warn_silent_mic()
        engine._maybe_warn_silent_mic()

        self.assertEqual(len(callback.warnings), 1)
        self.assertEqual(callback.warnings[0][0], "mic_silent")


if __name__ == "__main__":
    unittest.main()
