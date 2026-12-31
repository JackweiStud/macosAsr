"""Unit and integration tests for 1B Silero neural VAD & PartialEngine isolation."""

from __future__ import annotations

from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np

from asr.asr_core import AudioBlock
from asr.config import AsrConfig
from asr.partial_engine import PartialEngine
from asr.vad import (
    RmsSpeechDetector,
    SileroVadDetector,
    SpeechDecision,
    create_speech_detector,
    resolve_silero_onnx_path,
)
from asr_daemon.__main__ import apply_env_overrides
from asr_daemon.session import SessionController


class _NoopCallback:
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


class _StubOnnxSession:
    """Deterministic fake Silero ONNX session for testing framing, state, and hysteresis."""

    def __init__(self, probs: list[float]) -> None:
        self._probs = list(probs)
        self.calls: list[dict[str, np.ndarray]] = []

    def run(self, _output_names, inputs: dict[str, np.ndarray]):
        idx = len(self.calls)
        self.calls.append({k: np.array(v, copy=True) for k, v in inputs.items()})
        prob = self._probs[idx] if idx < len(self._probs) else self._probs[-1]
        next_state = np.full((2, 1, 128), float(idx + 1), dtype=np.float32)
        return np.array([[prob]], dtype=np.float32), next_state


class _ScriptedVad:
    """Controllable SpeechActivityDetector stub to test PartialEngine integration directly."""

    def __init__(self, predicate) -> None:
        self._predicate = predicate
        self.reset_count = 0
        self.block_count = 0

    @property
    def backend_name(self) -> str:
        return "silero"

    def process_block(self, samples: np.ndarray, *, block_rms: float, rms_threshold: float) -> SpeechDecision:
        self.block_count += 1
        prob = float(self._predicate(samples, block_rms))
        return SpeechDecision(is_speech=prob >= 0.5, probability=prob, backend="silero")

    def has_speech(self, samples: np.ndarray, *, rms_threshold: float) -> bool:
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if samples.size else 0.0
        return float(self._predicate(samples, rms)) >= 0.5

    def reset(self) -> None:
        self.reset_count += 1


class SileroVadUnitTests(unittest.TestCase):
    def test_framing_bridges_20ms_blocks_to_512_sample_windows_with_64_sample_context(self) -> None:
        stub = _StubOnnxSession([0.1, 0.85, 0.40, 0.20])
        vad = SileroVadDetector(stub, sample_rate=16_000, speech_threshold=0.50, release_threshold=0.35)

        # Block 1 (320 samples < 512): buffers without running inference yet.
        d1 = vad.process_block(np.full(320, 0.1, dtype=np.float32), block_rms=0.1, rms_threshold=0.05)
        self.assertEqual(len(stub.calls), 0)
        self.assertFalse(d1.is_speech)

        # Block 2 (total 640 samples): runs 1st 512-sample frame, leaves 128 pending.
        d2 = vad.process_block(np.full(320, 0.2, dtype=np.float32), block_rms=0.2, rms_threshold=0.05)
        self.assertEqual(len(stub.calls), 1)
        self.assertEqual(stub.calls[0]["input"].shape, (1, 576))  # 64 context + 512 frame
        self.assertEqual(stub.calls[0]["state"].shape, (2, 1, 128))
        self.assertEqual(int(stub.calls[0]["sr"]), 16_000)
        self.assertTrue(np.all(stub.calls[0]["input"][0, :64] == 0.0))
        self.assertFalse(d2.is_speech)

        # Block 3 (128 + 320 = 448 < 512): still carries previous decision.
        d3 = vad.process_block(np.full(320, 0.3, dtype=np.float32), block_rms=0.3, rms_threshold=0.05)
        self.assertEqual(len(stub.calls), 1)
        self.assertFalse(d3.is_speech)

        # Block 4 (448 + 320 = 768): runs 2nd frame (prob=0.85 -> enters speech), verifies context & state propagation.
        d4 = vad.process_block(np.full(320, 0.4, dtype=np.float32), block_rms=0.4, rms_threshold=0.05)
        self.assertEqual(len(stub.calls), 2)
        self.assertTrue(np.allclose(stub.calls[1]["state"], 1.0))
        self.assertTrue(np.allclose(stub.calls[1]["input"][0, :64], 0.2))
        self.assertTrue(d4.is_speech)
        self.assertAlmostEqual(d4.probability or 0.0, 0.85, places=5)

        # Hysteresis check: prob=0.40 is between release (0.35) and start (0.50) -> MUST stay in speech!
        d5 = vad.process_block(np.full(512, 0.5, dtype=np.float32), block_rms=0.5, rms_threshold=0.05)
        self.assertEqual(len(stub.calls), 3)
        self.assertTrue(d5.is_speech)

        # Drop below release threshold (0.20 < 0.35) -> cleanly exits speech.
        d6 = vad.process_block(np.full(512, 0.0, dtype=np.float32), block_rms=0.0, rms_threshold=0.05)
        self.assertEqual(len(stub.calls), 4)
        self.assertFalse(d6.is_speech)

    def test_reset_clears_lstm_state_context_pending_and_hysteresis(self) -> None:
        stub = _StubOnnxSession([0.9, 0.4])
        vad = SileroVadDetector(stub, sample_rate=16_000, speech_threshold=0.50, release_threshold=0.35)

        d1 = vad.process_block(np.ones(600, dtype=np.float32), block_rms=1.0, rms_threshold=0.1)
        self.assertTrue(d1.is_speech)
        self.assertEqual(len(stub.calls), 1)

        vad.reset()
        # After reset, prob=0.4 (which would have stayed True under hysteresis) must be False,
        # and state/context passed to ONNX must be freshly zeroed.
        d2 = vad.process_block(np.ones(512, dtype=np.float32), block_rms=1.0, rms_threshold=0.1)
        self.assertFalse(d2.is_speech)
        self.assertTrue(np.all(stub.calls[1]["state"] == 0.0))
        self.assertTrue(np.all(stub.calls[1]["input"][0, :64] == 0.0))

    def test_has_speech_is_stateless_and_does_not_mutate_streaming_state(self) -> None:
        stub = _StubOnnxSession([0.9, 0.1, 0.4])
        vad = SileroVadDetector(stub, sample_rate=16_000, speech_threshold=0.50, release_threshold=0.35)

        d1 = vad.process_block(np.ones(512, dtype=np.float32), block_rms=1.0, rms_threshold=0.1)
        self.assertTrue(d1.is_speech)

        # Stateless batch check returns False (prob=0.1) without resetting live hysteresis or state.
        self.assertFalse(vad.has_speech(np.zeros(512, dtype=np.float32), rms_threshold=0.1))

        # Next live frame gets prob=0.4 and MUST still stay in speech with state=1.0 from d1.
        d2 = vad.process_block(np.ones(512, dtype=np.float32), block_rms=1.0, rms_threshold=0.1)
        self.assertTrue(d2.is_speech)
        self.assertTrue(np.allclose(stub.calls[2]["state"], 1.0))

    def test_create_speech_detector_respects_rms_overrides_and_graceful_fallback(self) -> None:
        # 1. Explicit fixed vad_rms_threshold > 0 forces RMS without invoking Silero.
        called = False

        def _never_called(_path: Path):
            nonlocal called
            called = True
            raise AssertionError("should not load Silero")

        det1 = create_speech_detector(AsrConfig(vad_rms_threshold=0.05), session_factory=_never_called)
        self.assertEqual(det1.backend_name, "rms")
        self.assertFalse(called)

        # 2. Explicit vad_backend="rms" selects RMS.
        det2 = create_speech_detector(AsrConfig(vad_backend="rms"), session_factory=_never_called)
        self.assertEqual(det2.backend_name, "rms")
        self.assertFalse(called)

        # 3. Any runtime/download failure falls back cleanly to RMS instead of crashing daemon.
        def _boom(**_kwargs):
            raise RuntimeError("offline / missing onnxruntime")

        det3 = create_speech_detector(AsrConfig(vad_backend="silero"), download_fn=_boom)
        self.assertIsInstance(det3, RmsSpeechDetector)
        self.assertEqual(det3.backend_name, "rms")

    def test_resolve_silero_onnx_path_prefers_local_cache_before_network(self) -> None:
        calls: list[dict] = []

        def _fake_download(**kwargs):
            calls.append(kwargs)
            return __file__  # existing file path

        resolved = resolve_silero_onnx_path("onnx-community/silero-vad", "onnx/model.onnx", download_fn=_fake_download)
        self.assertEqual(resolved, Path(__file__))
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].get("local_files_only"))


class PartialEngineNeuralVadIntegrationTests(unittest.TestCase):
    def test_loud_non_speech_clicks_never_trigger_utterance_or_reset_silence(self) -> None:
        cfg = AsrConfig(
            sample_rate=16_000,
            input_block_seconds=0.02,
            vad_start_speech_seconds=0.06,
            vad_end_silence_seconds=1.5,
            noise_calibration_seconds=0.0,
        )
        engine = PartialEngine(cfg, _NoopCallback())
        engine._configure_pre_roll()
        engine._active_threshold = 0.05
        # Marker convention: samples[0] > 0.5 == real speech; samples[0] < 0 == loud keyboard click.
        vad = _ScriptedVad(lambda samples, _rms: 0.92 if float(samples[0]) > 0.5 else 0.02)
        engine._vad = vad
        engine.set_listening(True)

        # 1. Idle loud clicks (RMS=0.8 >> threshold=0.05) must NOT open an utterance.
        t = 10.0
        for _ in range(10):
            click = np.full(320, -0.8, dtype=np.float32)
            engine._audio_queue.put_nowait(AudioBlock(samples=click, captured_at=t))
            t += 0.02
        engine._drain_audio_blocks()
        self.assertIsNone(engine._utterance)

        # 2. Genuine speech opens utterance.
        for _ in range(5):
            speech = np.full(320, 0.8, dtype=np.float32)
            engine._audio_queue.put_nowait(AudioBlock(samples=speech, captured_at=t))
            t += 0.02
        engine._drain_audio_blocks()
        self.assertIsNotNone(engine._utterance)
        assert engine._utterance is not None
        self.assertAlmostEqual(engine._utterance.silence_run_seconds, 0.0, places=5)

        # 3. Loud click during trailing silence MUST accumulate silence (never reset to 0).
        for _ in range(5):
            click = np.full(320, -0.8, dtype=np.float32)
            engine._audio_queue.put_nowait(AudioBlock(samples=click, captured_at=t))
            t += 0.02
        engine._drain_audio_blocks()
        self.assertAlmostEqual(engine._utterance.silence_run_seconds, 0.10, places=5)

    def test_quiet_speech_below_rms_threshold_still_opens_utterance_under_neural_vad(self) -> None:
        cfg = AsrConfig(
            sample_rate=16_000,
            input_block_seconds=0.02,
            vad_start_speech_seconds=0.06,
            noise_calibration_seconds=0.0,
        )
        engine = PartialEngine(cfg, _NoopCallback())
        engine._configure_pre_roll()
        engine._active_threshold = 0.05  # High RMS floor that would have swallowed quiet speech.
        engine._vad = _ScriptedVad(lambda _samples, _rms: 0.88)
        engine.set_listening(True)

        t = 20.0
        for _ in range(4):
            quiet_voice = np.full(320, 0.004, dtype=np.float32)
            engine._audio_queue.put_nowait(AudioBlock(samples=quiet_voice, captured_at=t))
            t += 0.02
        engine._drain_audio_blocks()
        self.assertIsNotNone(engine._utterance)

    def test_silero_startup_calibration_does_not_block_waiting_for_3s_quiet_room(self) -> None:
        cfg = AsrConfig(
            sample_rate=16_000,
            input_block_seconds=0.02,
            noise_calibration_seconds=3.0,
        )
        engine = PartialEngine(cfg, _NoopCallback())
        engine._configure_pre_roll()
        engine._vad = _ScriptedVad(lambda _samples, _rms: 0.01)

        t0 = time.perf_counter()
        engine._calibrate_noise(cfg)
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 0.25)
        self.assertTrue(engine.calibrated)

    def test_lifecycle_resets_propagate_to_vad(self) -> None:
        engine = PartialEngine(AsrConfig(noise_calibration_seconds=0.0), _NoopCallback())
        vad = _ScriptedVad(lambda _samples, _rms: 0.0)
        engine._vad = vad

        engine._clear_audio_state()
        self.assertEqual(vad.reset_count, 1)

        engine._release_utterance()
        self.assertEqual(vad.reset_count, 2)

        engine._discard_utterance_before(time.time())
        self.assertEqual(vad.reset_count, 3)

    def test_env_overrides_and_session_status_expose_vad_backend(self) -> None:
        cfg = AsrConfig()
        apply_env_overrides(
            cfg,
            {
                "MACOSASR_VAD_BACKEND": "rms",
                "MACOSASR_VAD_SPEECH_THRESHOLD": "0.62",
                "MACOSASR_VAD_RELEASE_THRESHOLD": "0.28",
                "MACOSASR_VAD_SILERO_MODEL": " /tmp/custom_silero.onnx ",
            },
        )
        self.assertEqual(cfg.vad_backend, "rms")
        self.assertAlmostEqual(cfg.vad_speech_threshold, 0.62, places=4)
        self.assertAlmostEqual(cfg.vad_release_threshold, 0.28, places=4)
        self.assertEqual(cfg.vad_silero_model_path, "/tmp/custom_silero.onnx")
        self.assertIn("vad_backend=rms", cfg.log_summary())

        engine = PartialEngine(cfg, _NoopCallback())
        engine._vad = _ScriptedVad(lambda _s, _r: 0.0)
        session = SessionController(engine, cfg, lambda _e: None)
        payload = session.status_payload()
        self.assertEqual(payload["vad_backend"], "silero")

    def test_real_silero_onnx_rejects_clicks_and_white_noise_without_onnxruntime(self) -> None:
        from asr.silero_numpy import SileroNumpySession

        cfg = AsrConfig(vad_backend="silero", sample_rate=16_000)
        detector = create_speech_detector(cfg)
        self.assertEqual(detector.backend_name, "silero")
        self.assertIsInstance(detector._session, SileroNumpySession)

        # 1. Pure silence -> False.
        for _ in range(10):
            dec = detector.process_block(np.zeros(320, dtype=np.float32), block_rms=0.0, rms_threshold=0.01)
            self.assertFalse(dec.is_speech)

        # 2. Loud sharp click (+0.8 impulse) -> False.
        detector.reset()
        rng = np.random.default_rng(7)
        for idx in range(15):
            block = np.zeros(320, dtype=np.float32)
            if idx == 5:
                block[80:110] = rng.uniform(-0.8, 0.8, size=30).astype(np.float32)
            dec = detector.process_block(block, block_rms=0.25, rms_threshold=0.01)
            self.assertFalse(dec.is_speech)

        # 3. Loud stationary white noise (RMS ~0.08) -> False.
        detector.reset()
        for _ in range(30):
            noise = rng.normal(0.0, 0.08, size=320).astype(np.float32)
            dec = detector.process_block(noise, block_rms=0.08, rms_threshold=0.01)
            self.assertFalse(dec.is_speech)

        # 4. 8 kHz branch also runs cleanly via pure NumPy without onnxruntime.
        det_8k = create_speech_detector(AsrConfig(vad_backend="silero", sample_rate=8_000))
        self.assertEqual(det_8k.backend_name, "silero")
        self.assertIsInstance(det_8k._session, SileroNumpySession)
        dec_8k = det_8k.process_block(np.zeros(256, dtype=np.float32), block_rms=0.0, rms_threshold=0.01)
        self.assertFalse(dec_8k.is_speech)
        self.assertIsNotNone(dec_8k.probability)

    def test_silero_numpy_rejects_corrupt_onnx_and_falls_back_to_rms(self) -> None:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".onnx") as tmp:
            tmp.write(b"not-a-valid-onnx-model")
            tmp.flush()
            det = create_speech_detector(
                AsrConfig(vad_backend="silero", vad_silero_model_path=tmp.name),
            )
        self.assertIsInstance(det, RmsSpeechDetector)
        self.assertEqual(det.backend_name, "rms")


if __name__ == "__main__":
    unittest.main()
