"""Unit and integration tests for 1B Silero neural VAD & PartialEngine isolation."""

from __future__ import annotations

from pathlib import Path
import hashlib
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch
import wave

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

    def test_real_silero_onnx_detects_speech_and_rejects_noise_at_16k_and_8k_without_ort(self) -> None:
        from asr.silero_numpy import SUPPORTED_SILERO_ONNX_SHA256, SileroNumpySession

        bundled = Path(__file__).resolve().parent.parent / "asr" / "assets" / "silero_vad.onnx"
        self.assertIn(hashlib.sha256(bundled.read_bytes()).hexdigest(), SUPPORTED_SILERO_ONNX_SHA256)

        def _make_voiced_speech(sr: int, duration_s: float = 2.0) -> np.ndarray:
            t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
            f0 = 140.0 + 25.0 * np.sin(2.0 * np.pi * 1.5 * t)
            phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
            sig = np.zeros_like(t)
            for k in range(1, 20):
                freq = k * 140.0
                gain = (
                    1.0 / (1.0 + ((freq - 500.0) / 120.0) ** 2)
                    + 0.7 / (1.0 + ((freq - 1500.0) / 180.0) ** 2)
                    + 0.4 / (1.0 + ((freq - 2500.0) / 250.0) ** 2)
                )
                sig += gain * np.sin(k * phase)
            env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.5 * t - 0.5))
            sig = (sig * env).astype(np.float32)
            return sig / (max(1e-6, float(np.max(np.abs(sig)))) * 3.0)

        for sr, block_len in ((16_000, 320), (8_000, 160)):
            cfg = AsrConfig(vad_backend="silero", sample_rate=sr)
            detector = create_speech_detector(cfg)
            self.assertEqual(detector.backend_name, "silero")
            self.assertIsInstance(detector._session, SileroNumpySession)
            # Pre-ready probe must leave the detector in a completely clean initial state.
            self.assertTrue(np.all(detector._state == 0.0))
            self.assertTrue(np.all(detector._context == 0.0))
            self.assertEqual(detector._pending.size, 0)
            self.assertFalse(detector._in_speech)
            self.assertEqual(detector._last_probability, 0.0)

            # 1. Pure silence -> False.
            for _ in range(12):
                dec = detector.process_block(
                    np.zeros(block_len, dtype=np.float32), block_rms=0.0, rms_threshold=0.01
                )
                self.assertFalse(dec.is_speech)

            # 2. Loud sharp click (+0.8 impulse) -> False.
            detector.reset()
            rng = np.random.default_rng(7)
            for idx in range(15):
                block = np.zeros(block_len, dtype=np.float32)
                if idx == 5:
                    hi = min(block_len, 110)
                    lo = max(0, hi - 30)
                    block[lo:hi] = rng.uniform(-0.8, 0.8, size=hi - lo).astype(np.float32)
                dec = detector.process_block(block, block_rms=0.25, rms_threshold=0.01)
                self.assertFalse(dec.is_speech)

            # 3. Loud stationary white noise (RMS ~0.08) -> False.
            detector.reset()
            for _ in range(30):
                noise = rng.normal(0.0, 0.08, size=block_len).astype(np.float32)
                dec = detector.process_block(noise, block_rms=0.08, rms_threshold=0.01)
                self.assertFalse(dec.is_speech)

            # 4. Positive voiced speech -> True via both process_block and has_speech.
            detector.reset()
            speech = _make_voiced_speech(sr)
            speech_hits = 0
            max_prob = 0.0
            for offset in range(0, speech.size, block_len):
                chunk = speech[offset : offset + block_len]
                dec = detector.process_block(chunk, block_rms=0.1, rms_threshold=0.01)
                if dec.probability is not None and dec.probability > max_prob:
                    max_prob = dec.probability
                if dec.is_speech:
                    speech_hits += 1
            self.assertGreater(speech_hits, 20, f"expected positive speech at sr={sr}, max_prob={max_prob}")
            self.assertGreaterEqual(max_prob, 0.50)
            self.assertTrue(detector.has_speech(speech, rms_threshold=0.01))

        # Optional check on local real speech fixture when present (never modifies repo assets).
        real_wav = Path(__file__).resolve().parent.parent / "eval_data" / "audio" / "A1_short_tech.wav"
        if real_wav.is_file():
            with wave.open(str(real_wav), "rb") as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            for sr, samples in ((16_000, pcm), (8_000, pcm[::2])):
                det = create_speech_detector(AsrConfig(vad_backend="silero", sample_rate=sr))
                self.assertTrue(det.has_speech(samples, rms_threshold=0.01))

    def test_custom_onnx_variants_reject_fixed_numpy_route_to_ort_or_fallback_rms(self) -> None:
        from asr.silero_numpy import SileroNumpySession

        bundled = Path(__file__).resolve().parent.parent / "asr" / "assets" / "silero_vad.onnx"
        original_bytes = bundled.read_bytes()
        original_sha = hashlib.sha256(original_bytes).hexdigest()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # Variant A: Relu -> Tanh (all 10 NodeProto op_type occurrences)
            relu_needle = b"\x22\x04Relu"
            self.assertEqual(original_bytes.count(relu_needle), 10)
            tanh_path = tmp / "silero_tanh.onnx"
            tanh_path.write_bytes(original_bytes.replace(relu_needle, b"\x22\x04Tanh"))

            # Variant B: unit Conv stride 1 -> 0
            stride_needle = b"\x0a\x07strides\x40\x01"
            self.assertGreater(original_bytes.count(stride_needle), 0)
            stride0_path = tmp / "silero_stride0.onnx"
            stride0_path.write_bytes(original_bytes.replace(stride_needle, b"\x0a\x07strides\x40\x00", 1))

            # Variant C: truncated by 1 trailing byte + truncated header
            trunc_tail_path = tmp / "silero_trunc_tail.onnx"
            trunc_tail_path.write_bytes(original_bytes[:-1])
            trunc_head_path = tmp / "silero_trunc_head.onnx"
            trunc_head_path.write_bytes(original_bytes[:128])
            corrupt_path = tmp / "silero_corrupt.onnx"
            corrupt_path.write_bytes(b"not-a-valid-onnx-model")

            # 1. Fixed pure-NumPy runtime must reject ALL mutated/truncated/corrupt variants.
            for bad_path in (tanh_path, stride0_path, trunc_tail_path, trunc_head_path, corrupt_path):
                with self.assertRaises(ValueError):
                    SileroNumpySession(bad_path)

            # 2. Without onnxruntime installed: all custom/broken files cleanly fall back to RMS.
            with patch.dict(sys.modules, {"onnxruntime": None}):
                for bad_path in (tanh_path, stride0_path, trunc_tail_path, trunc_head_path, corrupt_path):
                    det = create_speech_detector(
                        AsrConfig(vad_backend="silero", vad_silero_model_path=str(bad_path))
                    )
                    self.assertIsInstance(det, RmsSpeechDetector)
                    self.assertEqual(det.backend_name, "rms")

            # 3. With CPU onnxruntime available:
            #    - valid custom graph (Relu->Tanh) routes to CPU ORT and passes pre-ready probe cleanly;
            #    - broken graph failing at session init or probe (e.g. stride=0 / NaN / bad state) falls back to RMS.
            ort_calls: list[tuple[str, list[str]]] = []

            class _FakeSessionOptions:
                intra_op_num_threads = 0
                inter_op_num_threads = 0
                log_severity_level = 0

            class _FakeOrtSession:
                def __init__(self, model_file: str, sess_options=None, providers=None) -> None:
                    del sess_options
                    ort_calls.append((model_file, list(providers or [])))
                    self.model_file = model_file
                    self.run_count = 0
                    if model_file.endswith("trunc_tail.onnx") or model_file.endswith("corrupt.onnx"):
                        raise RuntimeError("InvalidProtobuf")

                def run(self, _names, _inputs):
                    self.run_count += 1
                    if self.model_file.endswith("stride0.onnx"):
                        raise ZeroDivisionError("division by zero on stride=0")
                    return np.array([[0.25]], dtype=np.float32), np.zeros((2, 1, 128), dtype=np.float32)

            fake_ort = types.ModuleType("onnxruntime")
            fake_ort.SessionOptions = _FakeSessionOptions  # type: ignore[attr-defined]
            fake_ort.InferenceSession = _FakeOrtSession  # type: ignore[attr-defined]

            with patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                det_tanh = create_speech_detector(
                    AsrConfig(vad_backend="silero", vad_silero_model_path=str(tanh_path))
                )
                self.assertIsInstance(det_tanh, SileroVadDetector)
                self.assertEqual(det_tanh.backend_name, "silero")
                self.assertIsInstance(det_tanh._session, _FakeOrtSession)
                # Probe ran once and reset back to clean state.
                self.assertEqual(det_tanh._session.run_count, 1)
                self.assertTrue(np.all(det_tanh._state == 0.0))
                self.assertTrue(np.all(det_tanh._context == 0.0))
                self.assertEqual(ort_calls[-1], (str(tanh_path), ["CPUExecutionProvider"]))

                # stride=0 fails during pre-ready probe -> falls back to RMS before reporting ready.
                det_stride0 = create_speech_detector(
                    AsrConfig(vad_backend="silero", vad_silero_model_path=str(stride0_path))
                )
                self.assertIsInstance(det_stride0, RmsSpeechDetector)
                self.assertEqual(det_stride0.backend_name, "rms")

                # Truncated file rejected by ORT -> falls back to RMS.
                det_trunc = create_speech_detector(
                    AsrConfig(vad_backend="silero", vad_silero_model_path=str(trunc_tail_path))
                )
                self.assertIsInstance(det_trunc, RmsSpeechDetector)

            # 4. Pre-ready probe also rejects NaN probabilities and invalid state shapes.
            class _BadProbSession:
                def run(self, _names, _inputs):
                    return np.array([[float("nan")]], dtype=np.float32), np.zeros((2, 1, 128), dtype=np.float32)

            class _BadStateSession:
                def run(self, _names, _inputs):
                    return np.array([[0.1]], dtype=np.float32), np.zeros((2, 1, 64), dtype=np.float32)

            for bad_cls in (_BadProbSession, _BadStateSession):
                det_bad = create_speech_detector(
                    AsrConfig(vad_backend="silero"),
                    session_factory=lambda _p, _cls=bad_cls: _cls(),
                )
                self.assertIsInstance(det_bad, RmsSpeechDetector)

        # Ensure bundled model was never modified.
        self.assertEqual(hashlib.sha256(bundled.read_bytes()).hexdigest(), original_sha)

    def test_runtime_vad_errors_in_both_entrypoints_switch_once_to_rms_and_keep_worker_alive(self) -> None:
        import asr.partial_engine as partial_engine

        # 1. SileroVadDetector.process_block runtime error: one-shot switch to RMS, current block still judged.
        class _FailOnSecondCallSession:
            def __init__(self) -> None:
                self.calls = 0

            def run(self, _names, _inputs):
                self.calls += 1
                if self.calls == 1:
                    return np.array([[0.1]], dtype=np.float32), np.zeros((2, 1, 128), dtype=np.float32)
                raise ZeroDivisionError("runtime conv stride=0")

        sess1 = _FailOnSecondCallSession()
        det1 = SileroVadDetector(sess1, sample_rate=16_000)
        det1.verify_ready()  # call 1 succeeds and resets cleanly
        self.assertEqual(det1.backend_name, "silero")

        with self.assertLogs("asr.vad", level="WARNING") as logs1:
            dec_err = det1.process_block(
                np.full(512, 0.2, dtype=np.float32), block_rms=0.2, rms_threshold=0.05
            )
        self.assertEqual(det1.backend_name, "rms")
        self.assertEqual(dec_err.backend, "rms")
        self.assertTrue(dec_err.is_speech)
        self.assertIsNone(dec_err.probability)
        self.assertTrue(any("process_block" in msg and "ZeroDivisionError" in msg for msg in logs1.output))

        # Subsequent blocks must NOT call the broken session again.
        calls_after_switch = sess1.calls
        dec_next = det1.process_block(
            np.zeros(512, dtype=np.float32), block_rms=0.0, rms_threshold=0.05
        )
        self.assertFalse(dec_next.is_speech)
        self.assertEqual(dec_next.backend, "rms")
        self.assertEqual(sess1.calls, calls_after_switch)

        # 2. SileroVadDetector.has_speech runtime error: one-shot switch to RMS, current clip still judged.
        sess2 = _FailOnSecondCallSession()
        det2 = SileroVadDetector(sess2, sample_rate=16_000)
        det2.verify_ready()
        with self.assertLogs("asr.vad", level="WARNING") as logs2:
            has_voice = det2.has_speech(np.full(640, 0.2, dtype=np.float32), rms_threshold=0.05)
        self.assertTrue(has_voice)
        self.assertEqual(det2.backend_name, "rms")
        self.assertTrue(any("has_speech" in msg and "ZeroDivisionError" in msg for msg in logs2.output))
        calls_after_switch2 = sess2.calls
        self.assertFalse(det2.has_speech(np.zeros(640, dtype=np.float32), rms_threshold=0.05))
        self.assertEqual(sess2.calls, calls_after_switch2)

        # 3. Full PartialEngine worker loop survives a stride=0 custom model AND runtime errors in both entrypoints.
        bundled = Path(__file__).resolve().parent.parent / "asr" / "assets" / "silero_vad.onnx"
        stride_needle = b"\x0a\x07strides\x40\x01"
        with tempfile.TemporaryDirectory() as tmpdir:
            stride0_path = Path(tmpdir) / "stride0.onnx"
            stride0_path.write_bytes(
                bundled.read_bytes().replace(stride_needle, b"\x0a\x07strides\x40\x00", 1)
            )
            errors: list[str] = []

            class _ErrTrackCb(_NoopCallback):
                def on_error(self, message: str) -> None:
                    errors.append(message)

            cfg = AsrConfig(
                sample_rate=16_000,
                input_block_seconds=0.02,
                vad_backend="silero",
                vad_silero_model_path=str(stride0_path),
                vad_start_speech_seconds=0.04,
                noise_calibration_seconds=0.0,
                warmup_enabled=False,
                oral_polish_enabled=False,
            )
            engine = PartialEngine(cfg, _ErrTrackCb())
            ready = threading.Event()
            orig_status = engine._set_load_status

            def _status(stage: str, *args) -> None:
                orig_status(stage, *args)
                if stage == "ready":
                    ready.set()

            with (
                patch.dict(sys.modules, {"onnxruntime": None}),
                patch.object(partial_engine, "require_runtime_dependencies"),
                patch.object(engine, "_set_load_status", side_effect=_status),
                patch("asr.partial_engine.load_model", return_value=object()),
            ):
                engine.start_background_mic()
                try:
                    self.assertTrue(ready.wait(3.0))
                    self.assertEqual(engine.vad_backend, "rms")
                    engine.set_listening(True)
                    t = 100.0
                    for _ in range(4):
                        engine._audio_queue.put_nowait(
                            AudioBlock(samples=np.full(320, 0.2, dtype=np.float32), captured_at=t)
                        )
                        t += 0.02
                    engine._wake_event.set()
                    deadline = time.monotonic() + 2.0
                    while engine._utterance is None and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertIsNotNone(engine._utterance)
                    self.assertTrue(engine._thread is not None and engine._thread.is_alive())
                    self.assertEqual(errors, [])
                finally:
                    engine.stop()

        # 3b. Live PartialEngine worker thread with a SileroVadDetector that passes ready-probe
        #     and THEN fails mid-stream on the 2nd 20ms block (when 512 samples trigger inference):
        #     worker thread MUST survive, switch once to rms, log warning, and open utterance.
        sess_live = _FailOnSecondCallSession()
        errors_live: list[str] = []

        class _ErrTrackCbLive(_NoopCallback):
            def on_error(self, message: str) -> None:
                errors_live.append(message)

        cfg_live = AsrConfig(
            sample_rate=16_000,
            input_block_seconds=0.02,
            vad_backend="silero",
            vad_start_speech_seconds=0.04,
            noise_calibration_seconds=0.0,
            warmup_enabled=False,
            oral_polish_enabled=False,
        )
        eng_live = PartialEngine(cfg_live, _ErrTrackCbLive())
        ready_live = threading.Event()
        orig_status_live = eng_live._set_load_status

        def _status_live(stage: str, *args) -> None:
            orig_status_live(stage, *args)
            if stage == "ready":
                ready_live.set()

        det_live = SileroVadDetector(sess_live, sample_rate=16_000)
        det_live.verify_ready()  # probe succeeds (call 1)

        with (
            patch.object(partial_engine, "require_runtime_dependencies"),
            patch.object(eng_live, "_set_load_status", side_effect=_status_live),
            patch("asr.partial_engine.load_model", return_value=object()),
            patch("asr.partial_engine.create_speech_detector", return_value=det_live),
        ):
            eng_live.start_background_mic()
            try:
                self.assertTrue(ready_live.wait(3.0))
                self.assertEqual(eng_live.vad_backend, "silero")
                eng_live.set_listening(True)
                with self.assertLogs("asr.vad", level="WARNING") as live_logs:
                    t = 200.0
                    for _ in range(4):
                        eng_live._audio_queue.put_nowait(
                            AudioBlock(samples=np.full(320, 0.2, dtype=np.float32), captured_at=t)
                        )
                        t += 0.02
                    eng_live._wake_event.set()
                    deadline = time.monotonic() + 2.0
                    while eng_live._utterance is None and time.monotonic() < deadline:
                        time.sleep(0.01)
                self.assertIsNotNone(eng_live._utterance)
                self.assertEqual(eng_live.vad_backend, "rms")
                self.assertTrue(eng_live._thread is not None and eng_live._thread.is_alive())
                self.assertEqual(errors_live, [])
                self.assertEqual(sess_live.calls, 2)  # 1 probe + 1 failing live call, never retried
                self.assertTrue(any("process_block" in m for m in live_logs.output))
            finally:
                eng_live.stop()

        # 4. PartialEngine also guards non-Silero custom VAD objects throwing directly in process_block / has_speech.
        class _RaisingVad:
            backend_name = "custom"

            def process_block(self, *_args, **_kwargs):
                raise RuntimeError("boom in process_block")

            def has_speech(self, *_args, **_kwargs):
                raise RuntimeError("boom in has_speech")

            def reset(self) -> None:
                pass

        eng_pb = PartialEngine(
            AsrConfig(sample_rate=16_000, input_block_seconds=0.02, vad_start_speech_seconds=0.04),
            _NoopCallback(),
        )
        eng_pb._configure_pre_roll()
        eng_pb._active_threshold = 0.05
        eng_pb._vad = _RaisingVad()
        eng_pb.set_listening(True)
        for i in range(3):
            eng_pb._audio_queue.put_nowait(
                AudioBlock(samples=np.full(320, 0.2, dtype=np.float32), captured_at=10.0 + i * 0.02)
            )
        with self.assertLogs("asr.partial_engine", level="WARNING") as logs_pb:
            eng_pb._drain_audio_blocks()
        self.assertEqual(eng_pb.vad_backend, "rms")
        self.assertIsNotNone(eng_pb._utterance)
        self.assertTrue(any("process_block" in m and "RuntimeError" in m for m in logs_pb.output))

        eng_hs = PartialEngine(AsrConfig(sample_rate=16_000), _NoopCallback())
        eng_hs._active_threshold = 0.05
        eng_hs._vad = _RaisingVad()
        loud_blocks = [AudioBlock(samples=np.full(320, 0.2, dtype=np.float32), captured_at=1.0)]
        with self.assertLogs("asr.partial_engine", level="WARNING") as logs_hs:
            self.assertTrue(eng_hs._blocks_have_speech(loud_blocks))
        self.assertEqual(eng_hs.vad_backend, "rms")
        self.assertTrue(any("has_speech" in m and "RuntimeError" in m for m in logs_hs.output))

    def test_fallback_excludes_unexamined_speech_after_a_quiet_silero_frame(self) -> None:
        for rate in (8_000, 16_000):
            with self.subTest(rate=rate):
                cfg = AsrConfig(sample_rate=rate, vad_start_speech_seconds=0.04)
                engine = PartialEngine(cfg, _NoopCallback())
                session = _StubOnnxSession([0.02, float("nan")])
                engine._vad = SileroVadDetector(session, sample_rate=rate)
                engine._calibrate_noise(cfg)
                engine.set_listening(True)

                # The first 32 ms are quiet. The tail of block 2 and all of
                # block 3 have not been evaluated when the next frame fails.
                samples = np.full(rate // 10, 0.025, dtype=np.float32)
                samples[:rate * 32 // 1000] = 0.005
                with self.assertLogs("asr.vad", level="WARNING"):
                    for i, block in enumerate(np.split(samples, 5)):
                        engine._audio_queue.put_nowait(AudioBlock(block, 1.0 + i * 0.02))
                    engine._drain_audio_blocks()
                self.assertEqual(engine.vad_backend, "rms")
                self.assertAlmostEqual(engine.noise_floor, 0.005, places=5)
                self.assertAlmostEqual(engine.active_threshold, 0.018, places=5)
                self.assertIsNotNone(engine._utterance)

    def test_runtime_fallback_to_rms_estimates_ambient_floor_and_rejects_room_noise(self) -> None:
        """P2 regression: Silero skips 3s startup sampling, yet runtime fallback to RMS must
        reuse Silero-verified ambient noise blocks so 0.005 white noise never opens a false
        utterance while real speech still opens and closes cleanly on pause.
        """
        import asr.partial_engine as partial_engine

        rng = np.random.default_rng(123)

        def _make_noise_block(target_rms: float = 0.005) -> np.ndarray:
            raw = rng.normal(0.0, 1.0, size=320).astype(np.float32)
            cur = float(np.sqrt(np.mean(np.square(raw, dtype=np.float64))))
            return (raw * (target_rms / max(cur, 1e-9))).astype(np.float32)

        class _ToggleFailSession:
            def __init__(self) -> None:
                self.fail = False
                self.calls = 0
                self.fail_calls = 0

            def run(self, _names, _inputs):
                self.calls += 1
                if self.fail:
                    self.fail_calls += 1
                    raise RuntimeError("injected Silero backend failure")
                return np.array([[0.02]], dtype=np.float32), np.zeros((2, 1, 128), dtype=np.float32)

        # --- Case 1: process_block runtime fallback on 0.005 white noise ---
        finals: list[str] = []

        class _FinalTrackCb(_NoopCallback):
            def on_final(self, _uid: int, text: str, _started_at: float) -> None:
                finals.append(text)

        cfg = AsrConfig(
            sample_rate=16_000,
            input_block_seconds=0.02,
            vad_backend="silero",
            vad_start_speech_seconds=0.06,
            vad_end_silence_seconds=0.20,
            vad_min_utterance_seconds=0.06,
            noise_calibration_seconds=3.0,
            noise_multiplier=3.0,
            noise_margin=0.003,
            oral_polish_enabled=False,
            filter_fillers=False,
            min_final_chars=1,
            semantic_endpointing_enabled=False,
        )
        sess = _ToggleFailSession()
        det = SileroVadDetector(sess, sample_rate=16_000)
        det.verify_ready()

        engine = PartialEngine(cfg, _FinalTrackCb())
        engine._configure_pre_roll()
        engine._model = object()
        engine._vad = det
        # Startup calibration with Silero skips 3s wait -> calibrated=True, measured=False, threshold=0.003.
        t0 = time.perf_counter()
        engine._calibrate_noise(cfg)
        self.assertLess(time.perf_counter() - t0, 0.25)
        self.assertTrue(engine.calibrated)
        self.assertFalse(engine._noise_floor_measured)
        self.assertAlmostEqual(engine.active_threshold, 0.003, places=4)

        engine.set_listening(True)
        t = 10.0
        # 15 blocks (300ms) of 0.005 white noise under healthy Silero -> no utterance, ambient samples recorded.
        for _ in range(15):
            engine._audio_queue.put_nowait(AudioBlock(samples=_make_noise_block(0.005), captured_at=t))
            t += 0.02
        engine._drain_audio_blocks()
        self.assertIsNone(engine._utterance)
        self.assertEqual(engine.vad_backend, "silero")
        # 300 ms contains nine complete 32 ms Silero windows and a pending tail.
        self.assertEqual(len(engine._ambient_noise_samples), 9)

        # Inject runtime failure and replay 15 blocks of identical 0.005 white noise.
        sess.fail = True
        with self.assertLogs("asr.vad", level="WARNING"):
            for _ in range(15):
                engine._audio_queue.put_nowait(AudioBlock(samples=_make_noise_block(0.005), captured_at=t))
                t += 0.02
            engine._drain_audio_blocks()

        # Switched permanently to RMS exactly once; threshold jumped to ~0.018; pure noise did NOT open utterance!
        self.assertEqual(engine.vad_backend, "rms")
        self.assertEqual(sess.fail_calls, 1)
        self.assertTrue(engine._noise_floor_measured)
        self.assertGreater(engine.active_threshold, 0.015)
        self.assertAlmostEqual(engine.active_threshold, 0.018, delta=0.002)
        self.assertIsNone(engine._utterance)

        # Subsequent real speech (RMS=0.12) MUST open an utterance cleanly.
        for _ in range(6):
            engine._audio_queue.put_nowait(AudioBlock(samples=np.full(320, 0.12, dtype=np.float32), captured_at=t))
            t += 0.02
        engine._drain_audio_blocks()
        self.assertIsNotNone(engine._utterance)

        # Returning to 0.005 room noise past vad_end_silence_seconds MUST end and finalize the utterance.
        for _ in range(15):
            engine._audio_queue.put_nowait(AudioBlock(samples=_make_noise_block(0.005), captured_at=t))
            t += 0.02
        engine._drain_audio_blocks()
        with patch("asr.partial_engine.generate_utterance_text", return_value="测试正常收句"):
            engine._process_active_utterance(cfg.vad_end_silence_seconds)
        self.assertIsNone(engine._utterance)
        self.assertEqual(finals, ["测试正常收句"])
        self.assertEqual(sess.fail_calls, 1)

        # --- Case 2: has_speech runtime fallback reuses ambient floor and switches once ---
        sess_hs = _ToggleFailSession()
        det_hs = SileroVadDetector(sess_hs, sample_rate=16_000)
        det_hs.verify_ready()
        eng_hs = PartialEngine(cfg, _NoopCallback())
        eng_hs._configure_pre_roll()
        eng_hs._vad = det_hs
        eng_hs._calibrate_noise(cfg)
        eng_hs.set_listening(True)
        for i in range(15):
            eng_hs._audio_queue.put_nowait(AudioBlock(samples=_make_noise_block(0.005), captured_at=50.0 + i * 0.02))
        eng_hs._drain_audio_blocks()
        self.assertEqual(eng_hs.vad_backend, "silero")

        sess_hs.fail = True
        noise_clip = [AudioBlock(samples=_make_noise_block(0.005), captured_at=60.0 + i * 0.02) for i in range(4)]
        speech_clip = [AudioBlock(samples=np.full(320, 0.12, dtype=np.float32), captured_at=61.0)]
        with self.assertLogs("asr.vad", level="WARNING"):
            self.assertFalse(eng_hs._blocks_have_speech(noise_clip))
        self.assertEqual(eng_hs.vad_backend, "rms")
        self.assertEqual(sess_hs.fail_calls, 1)
        self.assertAlmostEqual(eng_hs.active_threshold, 0.018, delta=0.002)
        self.assertTrue(eng_hs._blocks_have_speech(speech_clip))
        self.assertEqual(sess_hs.fail_calls, 1)

        # --- Case 3: no ambient samples -> keep the first speech, learn only from live quiet blocks ---
        sess_zero = _ToggleFailSession()
        det_zero = SileroVadDetector(sess_zero, sample_rate=16_000)
        det_zero.verify_ready()
        cfg_idle = AsrConfig(
            sample_rate=16_000,
            input_block_seconds=0.02,
            vad_backend="silero",
            vad_start_speech_seconds=0.04,
            noise_calibration_seconds=0.12,
            noise_multiplier=3.0,
            noise_margin=0.003,
            oral_polish_enabled=False,
        )
        eng_idle = PartialEngine(cfg_idle, _NoopCallback())
        eng_idle._configure_pre_roll()
        eng_idle._vad = det_zero
        eng_idle._calibrate_noise(cfg_idle)
        self.assertFalse(eng_idle._noise_floor_measured)

        # Fail immediately on the first evaluated frame while speech is arriving -> instant decision, no blocking.
        sess_zero.fail = True
        eng_idle.set_listening(True)
        with self.assertLogs("asr.vad", level="WARNING"):
            for i in range(3):
                eng_idle._audio_queue.put_nowait(
                    AudioBlock(samples=np.full(320, 0.12, dtype=np.float32), captured_at=70.0 + i * 0.02)
                )
            eng_idle._drain_audio_blocks()
        self.assertEqual(eng_idle.vad_backend, "rms")
        self.assertIsNotNone(eng_idle._utterance)
        self.assertTrue(eng_idle._pending_rms_calibration)

        eng_idle._release_utterance()
        eng_idle.set_listening(False)
        # Stop-time draining and digital silence are not calibration samples.
        for i in range(6):
            eng_idle._audio_queue.put_nowait(AudioBlock(_make_noise_block(0.001), 71.0 + i * 0.02))
        eng_idle._drain_audio_blocks(listening_override=True)
        self.assertAlmostEqual(eng_idle.active_threshold, 0.003)
        eng_idle.set_listening(True)
        for i in range(6):
            eng_idle._audio_queue.put_nowait(AudioBlock(np.zeros(320, dtype=np.float32), 72.0 + i * 0.02))
        eng_idle._drain_audio_blocks()
        self.assertTrue(eng_idle._pending_rms_calibration)
        for i in range(5):
            eng_idle._audio_queue.put_nowait(AudioBlock(_make_noise_block(0.002), 73.0 + i * 0.02))
        eng_idle._drain_audio_blocks()
        self.assertFalse(eng_idle._pending_rms_calibration)
        self.assertTrue(eng_idle._noise_floor_measured)
        self.assertAlmostEqual(eng_idle.active_threshold, 0.009, places=5)
        self.assertIsNone(eng_idle._utterance)

        # --- Case 4: explicit manual vad_rms_threshold > 0 is never overwritten on fallback ---
        cfg_manual = AsrConfig(
            sample_rate=16_000,
            input_block_seconds=0.02,
            vad_backend="silero",
            vad_rms_threshold=0.004,
            noise_calibration_seconds=3.0,
        )
        eng_manual = PartialEngine(cfg_manual, _NoopCallback())
        eng_manual._active_threshold = 0.004
        eng_manual._ambient_noise_samples.extend([0.02] * 20)
        eng_manual._apply_rms_fallback_threshold("process_block")
        self.assertAlmostEqual(eng_manual.active_threshold, 0.004, places=5)
        self.assertFalse(eng_manual._pending_rms_calibration)


if __name__ == "__main__":
    unittest.main()
