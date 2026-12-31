"""Lean, self-contained MLX loader and model implementation for Qwen3-ASR.

Derived from mlx-audio (MIT License, Copyright 2025 Prince Canuma and contributors,
https://github.com/Blaizzy/mlx-audio), trimmed strictly to Qwen3-ASR so macosAsr
runs directly on ``mlx`` + ``mlx-lm`` without pulling in ``mlx-audio``, ``scipy``,
or ``miniaudio``.
"""

from .config import AudioEncoderConfig, ModelConfig, TextConfig
from .loader import load_model

__all__ = [
    "AudioEncoderConfig",
    "ModelConfig",
    "TextConfig",
    "load_model",
]
