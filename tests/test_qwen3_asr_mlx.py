"""Unit tests for the self-contained Qwen3-ASR MLX loader and pure-NumPy Silero runtime."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import wave

import numpy as np

from asr.config import AsrConfig
from asr.qwen3_asr_mlx.config import AudioEncoderConfig, ModelConfig, TextConfig
from asr.qwen3_asr_mlx.loader import load_model


class Qwen3AsrMlxLoaderUnitTests(unittest.TestCase):
    def test_model_config_unwraps_thinker_config_and_ignores_unknown_keys(self) -> None:
        raw = {
            "model_type": "qwen3_asr",
            "unknown_top_key": 123,
            "thinker_config": {
                "audio_token_id": 151676,
                "audio_start_token_id": 151669,
                "audio_end_token_id": 151670,
                "audio_config": {
                    "num_mel_bins": 128,
                    "encoder_layers": 18,
                    "d_model": 896,
                    "n_window_infer": 800,
                    "extra_audio_key": True,
                },
                "text_config": {
                    "hidden_size": 1024,
                    "num_hidden_layers": 28,
                    "vocab_size": 151936,
                    "extra_text_key": "ignored",
                },
            },
        }
        cfg = ModelConfig.from_dict(raw)
        self.assertIsInstance(cfg.audio_config, AudioEncoderConfig)
        self.assertIsInstance(cfg.text_config, TextConfig)
        self.assertEqual(cfg.audio_config.encoder_layers, 18)
        self.assertEqual(cfg.audio_config.d_model, 896)
        self.assertEqual(cfg.text_config.hidden_size, 1024)
        self.assertEqual(cfg.audio_token_id, 151676)

    def test_load_model_rejects_unsupported_model_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "config.json").write_text(
                json.dumps({"model_type": "whisper"}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_model(tmpdir)

    def test_importing_asr_core_does_not_import_heavy_removed_deps(self) -> None:
        import asr.asr_core  # noqa: F401
        import asr.vad  # noqa: F401

        for forbidden in ("mlx_audio", "scipy", "miniaudio"):
            self.assertNotIn(forbidden, sys.modules)

    def test_stdlib_wav_loader_reads_and_resamples_pcm16_without_scipy(self) -> None:
        from asr.qwen3_asr_mlx.loader import load_wav_audio

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "tone_8k_stereo.wav"
            sr = 8000
            n_frames = 800
            t = np.arange(n_frames, dtype=np.float32) / sr
            mono = (0.5 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2")
            stereo = np.stack([mono, mono], axis=1).reshape(-1)
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(stereo.tobytes())

            audio = load_wav_audio(str(wav_path), sample_rate=16000)
            self.assertEqual(audio.dtype, np.float32)
            self.assertEqual(audio.ndim, 1)
            self.assertEqual(audio.size, 1600)
            self.assertLessEqual(float(np.max(np.abs(audio))), 0.55)
            self.assertGreater(float(np.max(np.abs(audio))), 0.45)

    def test_sanitize_handles_thinker_prefix_and_conv2d_layout(self) -> None:
        from asr.qwen3_asr_mlx.loader import sanitize_weights

        fake_conv = np.zeros((4, 1, 3, 3), dtype=np.float32)
        raw = {
            "thinker.audio_tower.conv2d1.weight": fake_conv,
            "thinker.lm_head.weight": np.zeros((10, 8), dtype=np.float32),
            "thinker.model.norm.weight": np.ones((8,), dtype=np.float32),
        }
        cleaned = sanitize_weights(raw)
        self.assertIn("audio_tower.conv2d1.weight", cleaned)
        self.assertEqual(tuple(cleaned["audio_tower.conv2d1.weight"].shape), (4, 3, 3, 1))
        self.assertNotIn("lm_head.weight", cleaned)
        self.assertIn("model.norm.weight", cleaned)

        # Already-formatted MLX weights must not be transposed a second time.
        already = {"audio_tower.conv2d1.weight": np.zeros((4, 3, 3, 1), dtype=np.float32)}
        cleaned2 = sanitize_weights(already)
        self.assertEqual(tuple(cleaned2["audio_tower.conv2d1.weight"].shape), (4, 3, 3, 1))

    def test_audio_encoder_quant_bits_config_and_env_override(self) -> None:
        from asr.config import AsrConfig
        from asr.qwen3_asr_mlx.loader import normalize_audio_encoder_quant_bits
        from asr_daemon.__main__ import apply_env_overrides

        cfg = AsrConfig()
        self.assertEqual(cfg.audio_encoder_quant_bits, 8)
        self.assertIn("audio_encoder_quant_bits=8", cfg.log_summary())

        self.assertEqual(normalize_audio_encoder_quant_bits(0), 0)
        self.assertEqual(normalize_audio_encoder_quant_bits("8"), 8)
        self.assertEqual(normalize_audio_encoder_quant_bits("6"), 6)
        self.assertEqual(normalize_audio_encoder_quant_bits("4"), 4)
        self.assertIsNone(normalize_audio_encoder_quant_bits("7"))
        self.assertIsNone(normalize_audio_encoder_quant_bits("bf16"))
        self.assertIsNone(normalize_audio_encoder_quant_bits(True))

        apply_env_overrides(cfg, {"MACOSASR_AUDIO_ENCODER_QUANT_BITS": "0"})
        self.assertEqual(cfg.audio_encoder_quant_bits, 0)

        apply_env_overrides(cfg, {"MACOSASR_AUDIO_ENCODER_QUANT_BITS": "invalid"})
        self.assertEqual(cfg.audio_encoder_quant_bits, 0)

        apply_env_overrides(cfg, {"MACOSASR_AUDIO_ENCODER_QUANT_BITS": "6"})
        self.assertEqual(cfg.audio_encoder_quant_bits, 6)

    def test_load_model_rejects_invalid_audio_encoder_quant_bits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "config.json").write_text(
                json.dumps({"model_type": "qwen3_asr"}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_model(tmpdir, audio_encoder_quant_bits=5)

    def test_quantize_audio_encoder_converts_linear_and_is_idempotent(self) -> None:
        try:
            import mlx.core as mx
            import mlx.nn as nn

            _ = mx.zeros((1,))
            mx.eval(_)
        except Exception as exc:
            self.skipTest(f"Metal GPU unavailable in test environment: {exc}")

        from asr.qwen3_asr_mlx.loader import _quantize_audio_encoder

        class _ToyAudioTower(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv2d1 = nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1)
                self.ln = nn.LayerNorm(128)
                self.fc1 = nn.Linear(128, 256)
                self.fc2 = nn.Linear(256, 128)

        class _ToyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.audio_tower = _ToyAudioTower()
                self.decoder_proj = nn.Linear(128, 128)

        m = _ToyModel()
        count1 = _quantize_audio_encoder(m, bits=8, group_size=64)
        self.assertEqual(count1, 2)
        self.assertIsInstance(m.audio_tower.fc1, nn.QuantizedLinear)
        self.assertIsInstance(m.audio_tower.fc2, nn.QuantizedLinear)
        self.assertIsInstance(m.audio_tower.conv2d1, nn.Conv2d)
        self.assertIsInstance(m.audio_tower.ln, nn.LayerNorm)
        # Decoder linear outside audio_tower must remain untouched.
        self.assertIsInstance(m.decoder_proj, nn.Linear)
        self.assertNotIsInstance(m.decoder_proj, nn.QuantizedLinear)

        # Calling a second time must be a safe no-op (never double-quantize).
        count2 = _quantize_audio_encoder(m, bits=8, group_size=64)
        self.assertEqual(count2, 0)

    def test_asr_core_load_model_preserves_bitwidth_and_never_retries_internal_type_error(self) -> None:
        import asr.asr_core as asr_core

        for bits in (0, 4, 6, 8):
            resolve_calls: list[tuple[str, object, object]] = []
            progress_events: list[str] = []
            loader_calls: list[tuple[str, int]] = []

            def _fake_resolve(model_name: str, *, on_progress=None, hf_endpoint_mode=None):
                resolve_calls.append((model_name, on_progress, hf_endpoint_mode))
                return f"/resolved/{model_name}"

            def _fake_loader(resolved: str, *, audio_encoder_quant_bits: int = 8):
                loader_calls.append((resolved, audio_encoder_quant_bits))
                return {"model": resolved, "bits": audio_encoder_quant_bits}

            def _on_progress(stage: str, *_args) -> None:
                progress_events.append(stage)

            with (
                patch.object(asr_core, "resolve_or_download_model", side_effect=_fake_resolve),
                patch.object(asr_core, "load_asr_model", side_effect=_fake_loader),
            ):
                loaded = asr_core.load_model(
                    "dummy-qwen",
                    on_progress=_on_progress,
                    hf_endpoint_mode="mirror",
                    audio_encoder_quant_bits=bits,
                )
            self.assertEqual(loaded, {"model": "/resolved/dummy-qwen", "bits": bits})
            self.assertEqual(loader_calls, [("/resolved/dummy-qwen", bits)])
            self.assertEqual(len(resolve_calls), 1)
            self.assertEqual(resolve_calls[0][2], "mirror")
            self.assertIn("loading", progress_events)

            # Inject an internal TypeError (e.g. n_fft=None in preprocessor_config.json):
            # must call underlying loader ONCE and re-raise the original exception verbatim.
            fail_calls: list[int] = []

            def _failing_loader(_resolved: str, *, audio_encoder_quant_bits: int = 8):
                fail_calls.append(audio_encoder_quant_bits)
                raise TypeError(f"internal n_fft=None failure at bits={audio_encoder_quant_bits}")

            with (
                patch.object(asr_core, "resolve_or_download_model", return_value="/resolved/bad"),
                patch.object(asr_core, "load_asr_model", side_effect=_failing_loader),
            ):
                with self.assertRaises(TypeError) as ctx:
                    asr_core.load_model("bad-qwen", audio_encoder_quant_bits=bits)
            self.assertEqual(fail_calls, [bits])
            self.assertIn(f"bits={bits}", str(ctx.exception))

    def test_partial_engine_worker_forwards_bitwidth_and_fails_once_on_type_error(self) -> None:
        import asr.asr_core as asr_core
        import asr.partial_engine as partial_engine
        from asr.partial_engine import PartialEngine
        from asr.vad import RmsSpeechDetector

        class _RecordingCallback:
            def __init__(self) -> None:
                self.errors: list[str] = []
                self.error_event = threading.Event()

            def on_partial(self, *_args) -> None:
                pass

            def on_final(self, *_args) -> None:
                pass

            def on_filtered(self, *_args) -> None:
                pass

            def on_error(self, message: str) -> None:
                self.errors.append(message)
                self.error_event.set()

            def on_warning(self, *_args) -> None:
                pass

        # 1. Normal path: 0, 4, 6, 8 all reach underlying load_asr_model verbatim.
        for bits in (0, 4, 6, 8):
            seen_bits: list[int] = []
            ready = threading.Event()
            cb = _RecordingCallback()
            cfg = AsrConfig(
                model="dummy-qwen",
                audio_encoder_quant_bits=bits,
                warmup_enabled=False,
                noise_calibration_seconds=0.0,
                vad_backend="rms",
                oral_polish_enabled=False,
            )
            engine = PartialEngine(cfg, cb)
            orig_status = engine._set_load_status

            def _status(stage: str, *args, _orig=orig_status, _ready=ready) -> None:
                _orig(stage, *args)
                if stage == "ready":
                    _ready.set()

            def _ok_loader(_resolved: str, *, audio_encoder_quant_bits: int = 8):
                seen_bits.append(audio_encoder_quant_bits)
                return object()

            with (
                patch.object(partial_engine, "require_runtime_dependencies"),
                patch.object(engine, "_set_load_status", side_effect=_status),
                patch.object(asr_core, "resolve_or_download_model", return_value="/resolved/ok"),
                patch.object(asr_core, "load_asr_model", side_effect=_ok_loader),
                patch.object(partial_engine, "create_speech_detector", return_value=RmsSpeechDetector()),
            ):
                engine.start_background_mic()
                try:
                    self.assertTrue(ready.wait(3.0))
                finally:
                    engine.stop()
            self.assertEqual(seen_bits, [bits])
            self.assertEqual(cb.errors, [])

        # 2. Internal TypeError in underlying loader: called ONCE, error callback ONCE, original error preserved.
        for bits in (0, 4, 6, 8):
            fail_calls: list[int] = []
            cb = _RecordingCallback()
            cfg = AsrConfig(
                model="broken-qwen",
                audio_encoder_quant_bits=bits,
                warmup_enabled=False,
                noise_calibration_seconds=0.0,
                vad_backend="rms",
                oral_polish_enabled=False,
            )
            engine = PartialEngine(cfg, cb)

            def _boom_loader(_resolved: str, *, audio_encoder_quant_bits: int = 8):
                fail_calls.append(audio_encoder_quant_bits)
                raise TypeError("simulated preprocessor n_fft=None TypeError")

            with (
                patch.object(partial_engine, "require_runtime_dependencies"),
                patch.object(asr_core, "resolve_or_download_model", return_value="/resolved/broken"),
                patch.object(asr_core, "load_asr_model", side_effect=_boom_loader),
            ):
                engine.start_background_mic()
                try:
                    self.assertTrue(cb.error_event.wait(3.0))
                finally:
                    engine.stop()
            self.assertEqual(fail_calls, [bits])
            self.assertEqual(len(cb.errors), 1)
            self.assertIn("simulated preprocessor n_fft=None TypeError", cb.errors[0])

        # 3. Trap stub failing ONLY at 0-bit and succeeding at 8-bit must NOT silently start at 8-bit.
        trap_calls: list[int] = []
        cb_trap = _RecordingCallback()
        cfg_trap = AsrConfig(
            model="trap-qwen",
            audio_encoder_quant_bits=0,
            warmup_enabled=False,
            noise_calibration_seconds=0.0,
            vad_backend="rms",
            oral_polish_enabled=False,
        )
        engine_trap = PartialEngine(cfg_trap, cb_trap)

        def _fail_only_zero(_resolved: str, *, audio_encoder_quant_bits: int = 8):
            trap_calls.append(audio_encoder_quant_bits)
            if audio_encoder_quant_bits == 0:
                raise TypeError("zero-bit failure must not fall back to 8-bit")
            return object()

        with (
            patch.object(partial_engine, "require_runtime_dependencies"),
            patch.object(asr_core, "resolve_or_download_model", return_value="/resolved/trap"),
            patch.object(asr_core, "load_asr_model", side_effect=_fail_only_zero),
        ):
            engine_trap.start_background_mic()
            try:
                self.assertTrue(cb_trap.error_event.wait(3.0))
            finally:
                engine_trap.stop()
        self.assertEqual(trap_calls, [0])
        self.assertFalse(engine_trap._model_loaded)
        self.assertEqual(len(cb_trap.errors), 1)
        self.assertIn("zero-bit failure must not fall back to 8-bit", cb_trap.errors[0])

    def test_notice_and_readmes_include_upstream_mit_notices(self) -> None:
        root = Path(__file__).resolve().parent.parent
        notice = (root / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("Copyright (c) 2024 Prince Canuma", notice)
        self.assertIn("Permission is hereby granted, free of charge", notice)
        self.assertIn('THE SOFTWARE IS PROVIDED "AS IS"', notice)

        for readme_name in ("README.md", "README.zh-CN.md"):
            text = (root / readme_name).read_text(encoding="utf-8")
            self.assertNotIn("Apache-2.0 / MIT", text)


if __name__ == "__main__":
    unittest.main()
