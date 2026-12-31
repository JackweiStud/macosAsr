"""Unit tests for the self-contained Qwen3-ASR MLX loader and pure-NumPy Silero runtime."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

import numpy as np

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


if __name__ == "__main__":
    unittest.main()
