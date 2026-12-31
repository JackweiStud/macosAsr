# Copyright 2025, Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
# Licensed under the MIT License. Trimmed standalone loader for Qwen3-ASR in macosAsr.

from __future__ import annotations

import glob
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Union
import wave

import numpy as np

from .config import ModelConfig

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_ENCODER_QUANT_BITS = (0, 4, 6, 8)


def normalize_audio_encoder_quant_bits(value: Any) -> Optional[int]:
    """Parse ``audio_encoder_quant_bits`` into one of ``{0, 4, 6, 8}``, or ``None`` if invalid."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value in SUPPORTED_AUDIO_ENCODER_QUANT_BITS else None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            parsed = int(raw)
        except ValueError:
            return None
        return parsed if parsed in SUPPORTED_AUDIO_ENCODER_QUANT_BITS else None
    return None

_DEFAULT_ALLOW_PATTERNS: List[str] = [
    "*.json",
    "*.safetensors",
    "*.py",
    "*.model",
    "*.tiktoken",
    "*.txt",
    "*.jsonl",
    "*.yaml",
    "*.npz",
    "*.pth",
]


def _is_local_path(path: str) -> bool:
    return (
        path.startswith(".")
        or path.startswith("/")
        or path.startswith("~")
        or (len(path) > 1 and path[1] == ":")
    )


def _resolve_model_dir(
    path_or_hf_repo: Union[str, Path],
    *,
    revision: Optional[str] = None,
    force_download: bool = False,
) -> Path:
    if isinstance(path_or_hf_repo, Path):
        if path_or_hf_repo.exists():
            return path_or_hf_repo
        raise FileNotFoundError(f"Local path not found: {path_or_hf_repo}")

    model_path = Path(path_or_hf_repo).expanduser()
    if model_path.exists():
        return model_path
    if _is_local_path(path_or_hf_repo):
        raise FileNotFoundError(f"Local path not found: {path_or_hf_repo}")

    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            path_or_hf_repo,
            revision=revision,
            allow_patterns=_DEFAULT_ALLOW_PATTERNS,
            force_download=force_download,
        )
    )


def _load_config(model_path: Path) -> Dict[str, Any]:
    config_file = model_path / "config.json"
    if not config_file.is_file():
        raise FileNotFoundError(f"Config not found at {model_path}")
    with config_file.open(encoding="utf-8") as handle:
        return json.load(handle)


def _load_weights(model_path: Path) -> Dict[str, Any]:
    import mlx.core as mx

    weight_files = sorted(glob.glob(str(model_path / "*.safetensors")))
    if not weight_files:
        weight_files = sorted(glob.glob(str(model_path / "*.npz")))
    if not weight_files:
        raise FileNotFoundError(
            f"No weight files (safetensors or npz) found in {model_path}"
        )

    weights: Dict[str, Any] = {}
    for wf in weight_files:
        weights.update(mx.load(wf))
    return weights


def _apply_quantization(
    model: Any,
    config: Dict[str, Any],
    weights: Dict[str, Any],
    model_quant_predicate: Optional[Callable[[str, Any], Any]] = None,
) -> None:
    import mlx.nn as nn

    quantization = config.get("quantization") or config.get("quantization_config")
    if quantization is None:
        return
    group_size = quantization.get("group_size", 64)

    def get_class_predicate(p: str, m: Any):
        if not hasattr(m, "to_quantized"):
            return False
        if hasattr(m, "weight") and m.weight.shape[-1] % group_size != 0:
            return False
        if model_quant_predicate is not None:
            pred_result = model_quant_predicate(p, m)
            if isinstance(pred_result, dict):
                return pred_result
            if not pred_result:
                return False
        if p in quantization:
            return quantization[p]
        return f"{p}.scales" in weights

    nn.quantize(
        model,
        group_size=group_size,
        bits=quantization["bits"],
        mode=quantization.get("mode", "affine"),
        class_predicate=get_class_predicate,
    )


def load_wav_audio(file_path: str, sample_rate: int = 16000) -> np.ndarray:
    """Load mono float32 PCM audio from a WAV file using stdlib ``wave`` (no scipy/miniaudio)."""
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    try:
        with wave.open(str(path), "rb") as wf:
            src_sr = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
    except wave.Error as exc:
        raise ValueError(
            f"Unsupported audio file format for {path} (only PCM WAV is supported without external decoders)"
        ) from exc

    if sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1, dtype=np.float32)

    if src_sr != sample_rate and audio.size > 0:
        target_len = max(1, int(round(audio.size * float(sample_rate) / float(src_sr))))
        x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    return audio.astype(np.float32, copy=False)


def sanitize_weights(weights: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize HuggingFace/PyTorch Qwen3-ASR weights to MLX layout."""
    sanitized: Dict[str, Any] = {}
    is_formatted = not any(k.startswith("thinker.") for k in weights.keys())

    for k, v in weights.items():
        if k.startswith("thinker."):
            k = k[len("thinker.") :]
        if k == "lm_head.weight":
            continue
        if (
            not is_formatted
            and "conv2d" in k
            and "weight" in k
            and len(v.shape) == 4
        ):
            v = v.transpose(0, 2, 3, 1)
        sanitized[k] = v

    return sanitized


def _quantize_audio_encoder(
    model: Any,
    *,
    bits: int,
    group_size: int = 64,
) -> int:
    """Quantize BF16 Linear layers inside ``model.audio_tower`` in-place (leaving Conv2d/LayerNorm intact)."""
    import mlx.core as mx
    import mlx.nn as nn

    audio_tower = getattr(model, "audio_tower", None)
    if audio_tower is None:
        return 0

    t0 = time.perf_counter()
    quantized_layers = 0

    def _predicate(_path: str, module: Any) -> bool:
        nonlocal quantized_layers
        if isinstance(module, nn.QuantizedLinear):
            return False
        if not isinstance(module, nn.Linear) or not hasattr(module, "to_quantized"):
            return False
        if hasattr(module, "weight") and module.weight.shape[-1] % group_size != 0:
            return False
        quantized_layers += 1
        return True

    nn.quantize(
        audio_tower,
        group_size=group_size,
        bits=bits,
        class_predicate=_predicate,
    )
    if quantized_layers > 0:
        mx.eval(audio_tower.parameters())
        mx.clear_cache()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "audio_encoder quantized bits=%d group_size=%d layers=%d elapsed_ms=%.1f",
            bits,
            group_size,
            quantized_layers,
            elapsed_ms,
        )
    return quantized_layers


def load_model(
    model_path: Union[str, Path],
    *,
    lazy: bool = False,
    strict: bool = False,
    revision: Optional[str] = None,
    force_download: bool = False,
    audio_encoder_quant_bits: int = 8,
):
    """Load a Qwen3-ASR model checkpoint from a local directory or Hugging Face repo."""
    normalized_bits = normalize_audio_encoder_quant_bits(audio_encoder_quant_bits)
    if normalized_bits is None:
        raise ValueError(
            f"Unsupported audio_encoder_quant_bits={audio_encoder_quant_bits!r}; "
            f"expected one of {SUPPORTED_AUDIO_ENCODER_QUANT_BITS}"
        )

    resolved_path = _resolve_model_dir(
        model_path,
        revision=revision,
        force_download=force_download,
    )
    config = _load_config(resolved_path)
    config["model_path"] = str(resolved_path)

    model_type = str(config.get("model_type", "")).lower()
    has_qwen3_asr_layout = (
        model_type == "qwen3_asr"
        or "thinker_config" in config
        or ("audio_config" in config and "text_config" in config)
    )
    if not has_qwen3_asr_layout:
        raise ValueError(
            f"Unsupported ASR model_type={model_type!r} at {resolved_path}; "
            "expected a Qwen3-ASR checkpoint."
        )

    import mlx.core as mx

    from .qwen3_asr import Qwen3ASRModel

    model_config = ModelConfig.from_dict(config)
    model = Qwen3ASRModel(model_config)

    weights = _load_weights(resolved_path)
    weights = model.sanitize(weights)
    _apply_quantization(model, config, weights, model.model_quant_predicate)

    model.load_weights(list(weights.items()), strict=strict)
    del weights

    if normalized_bits > 0:
        _quantize_audio_encoder(model, bits=normalized_bits, group_size=64)

    if not lazy:
        mx.eval(model.parameters())
        if normalized_bits > 0:
            mx.clear_cache()
    model.eval()

    return Qwen3ASRModel.post_load_hook(model, resolved_path)
