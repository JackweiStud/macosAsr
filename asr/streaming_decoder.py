"""Native MLX streaming decoder for Qwen3-ASR (Tier 2 optimized).

Exploits four architectural properties of Qwen3-ASR:
1. AudioEncoder applies block-diagonal self-attention in disjoint windows of
   ``n_window_infer`` mel frames (800 frames = 8.0s). Completed 8s blocks
   produce invariant embeddings and are cached across partials.
2. Incremental Whisper STFT/Mel computes only newly captured audio frames
   while preserving exact global log-mel max normalization.
3. Three-layer Decoder Prefix KV Cache freezes both the static system prompt
   (hotwords/context) and completed 8s audio block KV states across ticks,
   eliminating redundant prefill and CPU-GPU index syncs.
4. Monotonic Assistant Prefix Rollback + 1-Pass Partial-Draft Speculative
   Verification verifies the previous partial's unfixed tail in a single
   forward pass on ``final`` (mathematically bit-exact to greedy decode).
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Callable
import weakref

import numpy as np

from asr.asr_core import AudioBlock, is_prompt_echo_hallucination, normalize_text
from asr.config import AsrConfig
from asr.oral_polisher import verify_speculative_step

_EOS_TOKEN_IDS = {151645, 151643}
_STFT_EDGE_MARGIN_FRAMES = 4
_WHISPER_N_FFT = 400
_WHISPER_HOP = 160
_WHISPER_PAD = _WHISPER_N_FFT // 2
_HANN_WINDOW = np.hanning(_WHISPER_N_FFT + 1)[:-1].astype(np.float32)


@dataclasses.dataclass(frozen=True)
class StreamingStepResult:
    text: str
    prefix_tokens: int
    generated_tokens: int
    cached_blocks: int
    encoded_blocks: int
    elapsed_ms: float
    encoder_frames: int = 0
    reused_frames: int = 0


@dataclasses.dataclass
class _PromptKVEntry:
    key: tuple[int, str | None, str]
    suffix_embeds: Any
    prefix_kv_states: list[tuple[Any, Any]]


# Module-level scan-resistant bounded cache per model (auto-evicts on model GC):
# - Empty prompt ("") recovery entry: preserved per language, never evicted by normal prompts.
# - Reusable baseline prompts (hotwords + window context, without transient `前文：`):
#   true-LRU bounded to `_PROMPT_KV_CACHE_MAX_BASELINES` so hot session re-entries and
#   alternating between active apps hit the cache without rebuilding.
# - Transient previous-final prompts (containing `前文：`): bounded to 1 slot so per-sentence
#   history updates replace each other instead of evicting reusable baseline prompts.
_PROMPT_KV_CACHE: dict[int, dict[tuple[str | None, str], _PromptKVEntry]] = {}
_PROMPT_KV_CACHE_MAX_BASELINES = 2
_PROMPT_KV_CACHE_MAX_TRANSIENT = 1


def _is_transient_previous_final_prompt(norm_sys: str) -> bool:
    return bool(norm_sys) and ("\n前文：" in norm_sys or norm_sys.startswith("前文："))


def _unwrap_qwen3_model(model: Any) -> Any | None:
    if model is None:
        return None
    inner = getattr(model, "_model", model)
    required = ("get_audio_features", "_feature_extractor", "_tokenizer", "_build_prompt", "config")
    if not all(hasattr(inner, attr) for attr in required):
        return None
    audio_cfg = getattr(inner.config, "audio_config", None)
    if audio_cfg is None or not hasattr(audio_cfg, "n_window_infer"):
        return None
    return inner


def supports_native_streaming(model: Any) -> bool:
    """Return True when model exposes the MLX Qwen3-ASR internals for block-cached streaming."""
    return _unwrap_qwen3_model(model) is not None


def has_cached_prompt_kv(
    model: Any,
    language: str | None,
    system_prompt: str | None,
) -> bool:
    """Return True when Layer 1 Decoder KV for ``(language, system_prompt)`` is already cached."""
    inner = _unwrap_qwen3_model(model)
    if inner is None:
        return False
    model_key = id(inner)
    norm_sys = system_prompt or ""
    sub_key = (language, norm_sys)
    entry_key = (model_key, language, norm_sys)
    model_cache = _PROMPT_KV_CACHE.get(model_key)
    if isinstance(model_cache, dict):
        cached = model_cache.get(sub_key)
        return cached is not None and cached.key == entry_key
    return False


def warm_up_session_for_streaming(
    model: Any,
    config: AsrConfig,
    *,
    warm_encoder: bool = False,
    touch_decoder_if_cached: bool = False,
    encoder_frames: int = 20,
    should_yield: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """On-demand, single-shot ASR session warmup on the MLX worker thread.

    1. Pre-builds Layer 1 static system-prompt KV (covering hotwords + fresh window/cursor
       context) during the natural pre-speech / first-450ms window so the first partial hits
       the cache instead of paying prefill latency on its critical path.
    2. When recovering from idle (``warm_encoder=True``), touches AudioEncoder with a minimal
       mel slice (default 20 frames ≈ 0.2s) and touches Decoder weights even on a prompt-KV hit
       so macOS-paged/compressed model weights and Metal buffers fault back into hot unified
       memory before real speech triggers the first partial.
    3. Checks ``should_yield`` between Step 1 and Step 2 so real speech or session stop that
       arrives while Step 1 is paging weights in immediately preempts dummy encoder work.
    """
    inner = _unwrap_qwen3_model(model)
    if inner is None:
        return {"prompt_kv": "unsupported", "encoder": False, "decoder_touch": False, "yielded": False, "elapsed_ms": 0.0}

    import mlx.core as mx

    t0 = time.perf_counter()
    was_cached = has_cached_prompt_kv(inner, config.language, config.system_prompt or None)
    prompt_entry = _get_or_build_prompt_kv(inner, config.language, config.system_prompt or None)
    if prompt_entry is None:
        prompt_status = "unavailable"
    elif was_cached:
        prompt_status = "hit"
    else:
        prompt_status = "built"

    encoder_ran = False
    decoder_touched = False
    yielded = False
    if warm_encoder:
        if should_yield is not None and should_yield():
            yielded = True
        else:
            frames = max(16, int(encoder_frames))
            fe = getattr(inner, "_feature_extractor", None)
            n_mels = int(getattr(fe, "feature_size", 128) or 128)
            mel = mx.zeros((1, n_mels, frames), dtype=mx.float32)
            feat = inner.get_audio_features(mel, None)
            mx.eval(feat)
            encoder_ran = True
            if touch_decoder_if_cached and was_cached and prompt_entry is not None:
                if should_yield is not None and should_yield():
                    yielded = True
                else:
                    # Prompt KV was already cached, so building it did not run the Decoder layers;
                    # run a minimal 1-pass suffix forward to page cold Decoder weights back in.
                    touch_embeds = prompt_entry.suffix_embeds[None, :1, :]
                    cache = _clone_kv_cache(inner, prompt_entry.prefix_kv_states)
                    hidden = inner.model(inputs_embeds=touch_embeds, cache=cache)
                    mx.eval(hidden)
                    decoder_touched = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "prompt_kv": prompt_status,
        "encoder": encoder_ran,
        "decoder_touch": decoder_touched,
        "yielded": yielded,
        "elapsed_ms": elapsed_ms,
    }


def _project_asr_logits(inner: Any, hidden: Any) -> Any:
    lm_head = getattr(inner, "lm_head", None)
    if lm_head is not None:
        return lm_head(hidden)
    return inner.model.embed_tokens.as_linear(hidden)


def _snapshot_kv_cache(
    cache: list[Any],
    *,
    limit_len: int | None = None,
) -> list[tuple[Any, Any]]:
    import mlx.core as mx

    states: list[tuple[Any, Any]] = []
    for layer in cache:
        k, v = layer.state
        if limit_len is not None:
            k = mx.contiguous(k[..., :limit_len, :])
            v = mx.contiguous(v[..., :limit_len, :])
        else:
            k = mx.array(k)
            v = mx.array(v)
        states.append((k, v))
    mx.eval([arr for pair in states for arr in pair])
    return states


def _clone_kv_cache(inner: Any, states: list[tuple[Any, Any]]) -> list[Any]:
    import mlx.core as mx

    cloned = inner.make_cache()
    for dst, (k, v) in zip(cloned, states):
        dst.state = (mx.array(k), mx.array(v))
    return cloned


def _build_prompt_parts(
    inner: Any,
    language: str | None,
    system_prompt: str | None,
) -> tuple[list[int], list[int]]:
    system_content = f"{system_prompt}\n" if system_prompt else ""
    if language is not None:
        supported = inner.config.support_languages or []
        supported_lower = {lang.lower(): lang for lang in supported}
        lang_name = supported_lower.get(language.lower(), language)
        assistant_prefix = f"language {lang_name}<asr_text>"
    else:
        assistant_prefix = ""

    prefix_str = f"<|im_start|>system\n{system_content}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    suffix_str = f"<|audio_end|><|im_end|>\n<|im_start|>assistant\n{assistant_prefix}"
    prefix_ids = [int(t) for t in inner._tokenizer.encode(prefix_str)]
    suffix_ids = [int(t) for t in inner._tokenizer.encode(suffix_str)]
    return prefix_ids, suffix_ids


def _get_or_build_prompt_kv(
    inner: Any,
    language: str | None,
    system_prompt: str | None,
) -> _PromptKVEntry | None:
    """Cache Layer 1 Decoder KV states for the static system prompt across ticks/utterances."""
    if not hasattr(inner, "make_cache") or not hasattr(inner, "model"):
        return None
    import mlx.core as mx

    model_key = id(inner)
    norm_sys = system_prompt or ""
    sub_key = (language, norm_sys)
    entry_key = (model_key, language, norm_sys)
    model_cache = _PROMPT_KV_CACHE.get(model_key)
    if isinstance(model_cache, dict):
        cached = model_cache.get(sub_key)
        if cached is not None and cached.key == entry_key:
            # Refresh LRU recency on hit.
            model_cache.pop(sub_key, None)
            model_cache[sub_key] = cached
            return cached

    prefix_ids, suffix_ids = _build_prompt_parts(inner, language, system_prompt)
    if not prefix_ids or not suffix_ids:
        return None

    prefix_arr = mx.array([prefix_ids], dtype=mx.int32)
    prefix_embeds = inner.model.embed_tokens(prefix_arr)
    suffix_arr = mx.array([suffix_ids], dtype=mx.int32)
    suffix_embeds = inner.model.embed_tokens(suffix_arr)[0]

    base_cache = inner.make_cache()
    inner.model(inputs_embeds=prefix_embeds, cache=base_cache)
    prefix_states = _snapshot_kv_cache(base_cache)
    mx.eval(suffix_embeds)

    entry = _PromptKVEntry(
        key=entry_key,
        suffix_embeds=suffix_embeds,
        prefix_kv_states=prefix_states,
    )
    if not isinstance(model_cache, dict):
        model_cache = {}
        _PROMPT_KV_CACHE[model_key] = model_cache
        try:
            weakref.finalize(inner, _PROMPT_KV_CACHE.pop, model_key, None)
        except TypeError:
            pass
    if sub_key in model_cache:
        model_cache.pop(sub_key, None)
    elif norm_sys == "":
        # Preserve at most one empty-prompt recovery entry per language (replace same key only).
        pass
    elif _is_transient_previous_final_prompt(norm_sys):
        # Transient per-sentence `前文：` prompts share a bounded slot and never evict baselines.
        transient_keys = [k for k in model_cache if _is_transient_previous_final_prompt(k[1])]
        while len(transient_keys) >= _PROMPT_KV_CACHE_MAX_TRANSIENT:
            evict_key = transient_keys.pop(0)
            model_cache.pop(evict_key, None)
    else:
        baseline_keys = [
            k for k in model_cache
            if k[1] != "" and not _is_transient_previous_final_prompt(k[1])
        ]
        while len(baseline_keys) >= _PROMPT_KV_CACHE_MAX_BASELINES:
            evict_key = baseline_keys.pop(0)
            model_cache.pop(evict_key, None)
    model_cache[sub_key] = entry
    return entry


class _IncrementalWhisperMel:
    """Incrementally computes Whisper raw log10 mel frames without re-running STFT on old audio."""

    def __init__(self, mel_filters: np.ndarray) -> None:
        self._mel_filters = np.asarray(mel_filters, dtype=np.float32)  # (201, 128)
        self._raw_log_mel: np.ndarray | None = None  # (128, n_frames)
        self._first_block_id: int | None = None
        self._wave_len: int = 0
        self._wave_buf: np.ndarray | None = None
        self._block_count: int = 0

    def reset(self) -> None:
        self._raw_log_mel = None
        self._first_block_id = None
        self._wave_len = 0
        self._wave_buf = None
        self._block_count = 0

    def compute_slice_and_total(
        self,
        blocks: list[AudioBlock],
        min_samples: int,
    ) -> tuple[np.ndarray, float, int]:
        """Return ``(raw_log_mel_2d, global_max, total_frames)`` for the current utterance blocks."""
        first_id = id(blocks[0])
        # Build or incrementally extend wave buffer.
        if (
            self._wave_buf is not None
            and self._first_block_id == first_id
            and len(blocks) >= self._block_count
            and self._block_count > 0
        ):
            if len(blocks) > self._block_count:
                # New speech replaces synthetic zeros even when the padded
                # frame count stays constant. Only the short first window
                # needs a full recompute, including the step across 1 s.
                if len(self._wave_buf) < self._wave_len:
                    self._raw_log_mel = None
                new_samples = np.concatenate([b.samples for b in blocks[self._block_count :]]).astype(
                    np.float32, copy=False
                )
                self._wave_buf = np.concatenate([self._wave_buf, new_samples])
                self._block_count = len(blocks)
            wave = self._wave_buf
        else:
            wave = np.concatenate([b.samples for b in blocks]).astype(np.float32, copy=False)
            if len(blocks) < self._block_count and self._first_block_id == first_id and self._raw_log_mel is not None:
                # Trailing-silence trim on final: strictly shorter prefix of already-computed mel!
                target_len = max(min_samples, len(wave))
                # A shorter, padded final must not inherit the removed
                # samples where its own zero padding should start.
                if len(wave) >= min_samples and target_len <= self._wave_len:
                    target_frames = target_len // _WHISPER_HOP
                    if 0 < target_frames <= self._raw_log_mel.shape[1]:
                        trimmed = self._raw_log_mel[:, :target_frames]
                        return trimmed, float(trimmed.max()), target_frames
            self._wave_buf = wave
            self._first_block_id = first_id
            self._block_count = len(blocks)
            self._raw_log_mel = None
            self._wave_len = 0

        if min_samples > 0 and len(wave) < min_samples:
            padded_wave = np.pad(wave, (0, min_samples - len(wave)))
        else:
            padded_wave = wave

        total_samples = len(padded_wave)
        target_frames = total_samples // _WHISPER_HOP
        if target_frames <= 0:
            return np.zeros((self._mel_filters.shape[1], 0), dtype=np.float32), -10.0, 0

        # Check if we can incrementally compute only the newly arrived tail frames.
        if (
            self._raw_log_mel is not None
            and self._wave_len > 0
            and total_samples >= self._wave_len
            and self._raw_log_mel.shape[1] >= 4
        ):
            if total_samples == self._wave_len:
                return self._raw_log_mel, float(self._raw_log_mel.max()), self._raw_log_mel.shape[1]
            # Recompute from (prev_frames - 2) onward so reflect-pad boundary frames are refreshed cleanly.
            stable_frames = max(0, self._raw_log_mel.shape[1] - 2)
            tail_raw = self._stft_log_mel(padded_wave, start_frame=stable_frames, end_frame=target_frames)
            if stable_frames > 0:
                self._raw_log_mel = np.concatenate([self._raw_log_mel[:, :stable_frames], tail_raw], axis=1)
            else:
                self._raw_log_mel = tail_raw
            self._wave_len = total_samples
            return self._raw_log_mel, float(self._raw_log_mel.max()), self._raw_log_mel.shape[1]

        self._raw_log_mel = self._stft_log_mel(padded_wave, start_frame=0, end_frame=target_frames)
        self._wave_len = total_samples
        return self._raw_log_mel, float(self._raw_log_mel.max()), self._raw_log_mel.shape[1]

    def _stft_log_mel(self, wave: np.ndarray, *, start_frame: int, end_frame: int) -> np.ndarray:
        n_frames = end_frame - start_frame
        if n_frames <= 0:
            return np.zeros((self._mel_filters.shape[1], 0), dtype=np.float32)

        # Whisper center reflect-pad by 200 samples on both ends.
        # Frame k reads padded[k*160 : k*160 + 400] == wave[k*160 - 200 : k*160 + 200].
        first_src = start_frame * _WHISPER_HOP - _WHISPER_PAD
        last_src = (end_frame - 1) * _WHISPER_HOP + _WHISPER_PAD
        left_pad = max(0, -first_src)
        right_pad = max(0, last_src - len(wave))
        slice_start = max(0, first_src)
        slice_end = min(len(wave), last_src)
        segment = wave[slice_start:slice_end]
        if left_pad > 0 or right_pad > 0:
            # Match np.pad(wave, (200, 200), mode="reflect") at utterance edges.
            if left_pad > 0 and right_pad > 0:
                segment = np.pad(wave, (left_pad, right_pad), mode="reflect")[
                    first_src + left_pad : last_src + left_pad
                ]
            elif left_pad > 0:
                prefix_len = min(len(wave), _WHISPER_PAD + (end_frame * _WHISPER_HOP))
                segment = np.pad(wave[:prefix_len], (left_pad, 0), mode="reflect")[: last_src - first_src]
            else:
                # Only right edge needs reflect padding from the tail of `wave`.
                tail_src = wave[slice_start:]
                segment = np.pad(tail_src, (0, right_pad), mode="reflect")[: last_src - first_src]

        segment = np.ascontiguousarray(segment, dtype=np.float32)
        stride = segment.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            segment,
            shape=(n_frames, _WHISPER_N_FFT),
            strides=(_WHISPER_HOP * stride, stride),
        )
        windowed = frames * _HANN_WINDOW
        spec = np.fft.rfft(windowed, axis=-1)
        mags = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32, copy=False)
        mel_spec = mags @ self._mel_filters
        log_spec = np.log10(np.maximum(mel_spec, 1e-10), dtype=np.float32)
        return log_spec.T  # (128, n_frames)


def _trim_safe_prefix_tokens(
    full_tokens: list[int],
    unfixed_tokens: int,
    tokenizer: Any,
    min_len: int,
) -> list[int]:
    """Roll back the unstable tail while avoiding mid-UTF-8 or mid-ASCII-word cuts."""
    if unfixed_tokens <= 0:
        return list(full_tokens)
    if len(full_tokens) <= unfixed_tokens:
        return list(full_tokens[:min_len])

    cut = len(full_tokens) - unfixed_tokens
    if cut <= min_len:
        return list(full_tokens[:min_len])

    # Avoid splitting an ASCII word token sequence (e.g. "Post" + "gre" + "SQL")
    # so the model can still revise the whole English term on the next chunk.
    while cut > min_len:
        next_piece = tokenizer.decode([full_tokens[cut]], skip_special_tokens=True)
        prev_piece = tokenizer.decode([full_tokens[cut - 1]], skip_special_tokens=True)
        if (
            next_piece
            and prev_piece
            and next_piece[0].isascii()
            and next_piece[0].isalnum()
            and prev_piece[-1].isascii()
            and prev_piece[-1].isalnum()
        ):
            cut -= 1
            continue
        break

    candidate = list(full_tokens[:cut])
    # Never leave an incomplete multi-byte UTF-8 sequence at the end of committed prefix.
    while len(candidate) > min_len:
        decoded = tokenizer.decode(candidate, skip_special_tokens=True)
        if "\ufffd" not in decoded:
            break
        candidate.pop()
    return candidate


def _fast_merge_audio_embeds(inner: Any, input_ids: Any, audio_features: Any) -> Any:
    """Merge contiguous <|audio_pad|> embeddings in O(1) MLX concat instead of per-token loop."""
    import mlx.core as mx

    inputs_embeds = inner.model.embed_tokens(input_ids)
    audio_features = audio_features.astype(inputs_embeds.dtype)

    ids_1d = input_ids[0] if input_ids.ndim > 1 else input_ids
    embeds_2d = inputs_embeds[0] if inputs_embeds.ndim > 2 else inputs_embeds
    ids_np = np.array(ids_1d)
    audio_positions = np.where(ids_np == inner.config.audio_token_id)[0]
    if len(audio_positions) == 0 or audio_features.shape[0] == 0:
        return inputs_embeds

    start = int(audio_positions[0])
    count = min(len(audio_positions), int(audio_features.shape[0]))
    end = start + count
    # Fast path when all audio tokens form a single contiguous span (always true for Qwen3-ASR).
    if len(audio_positions) == count and int(audio_positions[-1]) == end - 1:
        parts = []
        if start > 0:
            parts.append(embeds_2d[:start])
        parts.append(audio_features[:count])
        if end < embeds_2d.shape[0]:
            parts.append(embeds_2d[end:])
        merged = mx.concatenate(parts, axis=0)
        return merged[None, :, :] if inputs_embeds.ndim > 2 else merged

    return inner._build_inputs_embeds(input_ids, audio_features)


class Qwen3StreamingSession:
    """Stateful block-cached + 3-layer KV-cached + 1-pass speculative streaming decoder."""

    def __init__(self, model: Any) -> None:
        inner = _unwrap_qwen3_model(model)
        if inner is None:
            raise ValueError("Model does not support native Qwen3-ASR streaming")
        self._inner = inner
        self._block_frames = max(100, int(inner.config.audio_config.n_window_infer))
        self._cached_blocks: dict[int, Any] = {}
        self._committed_token_ids: list[int] = []
        self._last_tail_tokens: list[int] = []
        # Blocks are appended, or trimmed to a prefix, within one session.
        self._last_tail_audio: tuple[int, int, int, AudioBlock, Any] | None = None
        self._frozen_prompt_key: tuple[int, str | None, str] | None = None
        self._frozen_audio_block_count: int = 0
        self._frozen_kv_states: list[tuple[Any, Any]] | None = None
        self._step_count = 0

        fe = getattr(inner, "_feature_extractor", None)
        mel_filters = getattr(fe, "mel_filters", None)
        if (
            mel_filters is not None
            and getattr(fe, "n_fft", None) == _WHISPER_N_FFT
            and getattr(fe, "hop_length", None) == _WHISPER_HOP
        ):
            self._inc_mel: _IncrementalWhisperMel | None = _IncrementalWhisperMel(mel_filters)
        else:
            self._inc_mel = None

    @property
    def committed_token_count(self) -> int:
        return len(self._committed_token_ids)

    def clear_decode_state(self) -> None:
        """Clear token/KV decode prefix state while keeping encoded audio blocks & mel warm for instant retry."""
        self._committed_token_ids.clear()
        self._last_tail_tokens.clear()
        self._frozen_prompt_key = None
        self._frozen_audio_block_count = 0
        self._frozen_kv_states = None
        self._step_count = 0

    def reset(self, *, clear_gpu_cache: bool = True) -> None:
        had_cache = bool(self._cached_blocks) or self._frozen_kv_states is not None
        self._cached_blocks.clear()
        self._committed_token_ids.clear()
        self._last_tail_tokens.clear()
        self._last_tail_audio = None
        self._frozen_prompt_key = None
        self._frozen_audio_block_count = 0
        self._frozen_kv_states = None
        self._step_count = 0
        if self._inc_mel is not None:
            self._inc_mel.reset()
        if clear_gpu_cache and had_cache:
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                pass

    def decode(
        self,
        blocks: list[AudioBlock],
        config: AsrConfig,
        *,
        is_final: bool = False,
        mutate_session: bool = True,
    ) -> StreamingStepResult:
        if not blocks:
            return StreamingStepResult("", 0, 0, 0, 0, 0.0)

        import mlx.core as mx

        start_at = time.perf_counter()
        if mutate_session:
            self._step_count += 1
        step_num = self._step_count if mutate_session else (self._step_count + 1)
        inner = self._inner

        min_samples = int(max(0.0, config.stream_min_chunk_duration) * config.sample_rate)
        sample_count = sum(len(b.samples) for b in blocks)
        audio_seconds = sample_count / float(config.sample_rate)

        # 1. Incremental Mel extraction (fallback to HF feature_extractor for non-Whisper stubs).
        if self._inc_mel is not None:
            raw_log_mel, mel_max, total_frames = self._inc_mel.compute_slice_and_total(blocks, min_samples)
            mel_full = None
        else:
            audio_wave = np.concatenate([block.samples for block in blocks]).astype(np.float32, copy=False)
            if min_samples > 0 and len(audio_wave) < min_samples:
                audio_wave = np.pad(audio_wave, (0, min_samples - len(audio_wave)))
            audio_inputs = inner._feature_extractor(
                audio_wave,
                sampling_rate=config.sample_rate,
                return_attention_mask=True,
                truncation=False,
                padding=True,
                return_tensors="np",
            )
            mel_full = audio_inputs["input_features"]
            total_frames = int(audio_inputs["attention_mask"].sum())
            raw_log_mel = None
            mel_max = 0.0

        if total_frames <= 0:
            return StreamingStepResult("", 0, 0, 0, 0, (time.perf_counter() - start_at) * 1000.0)

        # 2. Block-cached AudioEncoder (8s disjoint blocks + exact tail reuse on final).
        audio_parts: list[Any] = []
        cached_hits = 0
        reused_frames = 0
        encoded_count = 0
        num_blocks = (total_frames + self._block_frames - 1) // self._block_frames
        contiguous_frozen_blocks = 0

        for block_idx in range(num_blocks):
            seg_start = block_idx * self._block_frames
            seg_end = min((block_idx + 1) * self._block_frames, total_frames)
            seg_frames = seg_end - seg_start
            is_full_block = seg_frames == self._block_frames
            if is_full_block and block_idx in self._cached_blocks:
                audio_parts.append(self._cached_blocks[block_idx])
                cached_hits += 1
                reused_frames += seg_frames
                if block_idx == contiguous_frozen_blocks:
                    contiguous_frozen_blocks += 1
                continue

            # Equal frame counts alone are ambiguous for padded short clips.
            if (
                (is_final or not mutate_session)
                and block_idx == num_blocks - 1
                and self._last_tail_audio is not None
                and self._last_tail_audio[0] == block_idx
                and self._last_tail_audio[1] == seg_frames
                and self._last_tail_audio[2] == sample_count
                and self._last_tail_audio[3] is blocks[-1]
            ):
                audio_parts.append(self._last_tail_audio[4])
                cached_hits += 1
                reused_frames += seg_frames
                continue

            if raw_log_mel is not None:
                raw_slice = raw_log_mel[:, seg_start:seg_end]
                norm_slice = (np.maximum(raw_slice, mel_max - 8.0) + 4.0) * 0.25
                sub_mel = mx.array(norm_slice[None, :, :], dtype=mx.float32)
            else:
                assert mel_full is not None
                sub_mel = mx.array(mel_full[:, :, seg_start:seg_end])

            encoded = inner.get_audio_features(sub_mel, None)
            mx.eval(encoded)
            encoded_count += 1
            if (
                mutate_session
                and is_full_block
                and not is_final
                and total_frames >= seg_end + _STFT_EDGE_MARGIN_FRAMES
            ):
                self._cached_blocks[block_idx] = encoded
                if block_idx == contiguous_frozen_blocks:
                    contiguous_frozen_blocks += 1
            elif mutate_session and not is_final and block_idx == num_blocks - 1:
                self._last_tail_audio = (block_idx, seg_frames, sample_count, blocks[-1], encoded)
            audio_parts.append(encoded)

        use_prefix = (
            bool(self._committed_token_ids)
            and (is_final or step_num > max(0, config.streaming_unfixed_chunks))
        )
        prefix_tokens = list(self._committed_token_ids) if use_prefix else []
        # Scale decode budget to actual audio duration so short clips cannot burn 64+
        # runaway tokens on a prompt-echo hallucination while keeping plenty of headroom.
        budget_total = max(24, int(audio_seconds * 14) + 16)
        max_new_tokens = min(512, max(16, budget_total - len(prefix_tokens)))

        # 3. Fast 3-layer Decoder KV Cache + 1-Pass Partial-Draft Speculative Verification path.
        prompt_entry = _get_or_build_prompt_kv(inner, config.language, config.system_prompt or None)
        aborted_prompt_echo = False
        if prompt_entry is not None:
            # Never exceed available blocks for frozen KV cache (e.g. if final trim shrank num_blocks).
            safe_frozen_limit = min(contiguous_frozen_blocks, max(0, num_blocks - 1))
            if (
                self._frozen_prompt_key == prompt_entry.key
                and self._frozen_kv_states is not None
                and self._frozen_audio_block_count <= safe_frozen_limit
            ):
                frozen_states = self._frozen_kv_states
                kv_covered_blocks = self._frozen_audio_block_count
            else:
                frozen_states = prompt_entry.prefix_kv_states
                kv_covered_blocks = 0

            # Single-pass causal KV freeze: when new 8s audio blocks just became frozen,
            # avoid running an extra inner.model() forward pass just to freeze their KV.
            # Because decoder attention is strictly causal, those exact KV positions can be
            # sliced straight out of this partial's single forward pass after decoding.
            freeze_end_offset: int | None = None
            if (
                mutate_session
                and not is_final
                and safe_frozen_limit > kv_covered_blocks
                and frozen_states
            ):
                base_kv_len = int(frozen_states[0][0].shape[2])
                newly_frozen_tokens = sum(
                    int(audio_parts[idx].shape[0]) for idx in range(kv_covered_blocks, safe_frozen_limit)
                )
                if newly_frozen_tokens > 0:
                    freeze_end_offset = base_kv_len + newly_frozen_tokens

            embed_dtype = prompt_entry.suffix_embeds.dtype
            tail_parts: list[Any] = [part.astype(embed_dtype) for part in audio_parts[kv_covered_blocks:]]
            tail_parts.append(prompt_entry.suffix_embeds)

            if prefix_tokens:
                prefix_arr = mx.array([prefix_tokens], dtype=mx.int32)
                tail_parts.append(inner.model.embed_tokens(prefix_arr)[0])

            # Verify the previous partial's unfixed tail tokens in ONE parallel pass on both partials and finals!
            draft_tail: list[int] = []
            if self._last_tail_tokens and max_new_tokens > 1:
                draft_tail = list(self._last_tail_tokens[: max_new_tokens - 1])
                draft_arr = mx.array([draft_tail], dtype=mx.int32)
                tail_parts.append(inner.model.embed_tokens(draft_arr)[0])

            delta_embeds = mx.concatenate(tail_parts, axis=0)[None, :, :]
            cache = _clone_kv_cache(inner, frozen_states)

            hidden = inner.model(inputs_embeds=delta_embeds, cache=cache)
            pred_count = 1 + len(draft_tail)
            tail_logits = _project_asr_logits(inner, hidden[:, -pred_count:, :])
            preds = [int(x) for x in mx.argmax(tail_logits[0], axis=-1).tolist()]

            generated: list[int] = []
            if draft_tail:
                accepted, hit_eos, trim = verify_speculative_step(draft_tail, preds, _EOS_TOKEN_IDS)
                if trim > 0:
                    for layer_cache in cache:
                        layer_cache.offset -= trim
                generated.extend(accepted)
            else:
                first_tok = preds[0]
                hit_eos = first_tok in _EOS_TOKEN_IDS
                if not hit_eos:
                    generated.append(first_tok)

            # Decode only the remaining unverified tail tokens (often 0 steps on final!).
            check_echo_abort = (
                not prefix_tokens
                and audio_seconds <= 4.5
                and bool(config.system_prompt)
            )
            while not hit_eos and len(generated) < max_new_tokens:
                step_arr = mx.array([[generated[-1]]], dtype=mx.int32)
                step_embeds = inner.model.embed_tokens(step_arr)
                step_hidden = inner.model(inputs_embeds=step_embeds, cache=cache)
                step_logits = _project_asr_logits(inner, step_hidden)
                next_tok = int(mx.argmax(step_logits[0, -1, :]).item())
                if next_tok in _EOS_TOKEN_IDS:
                    break
                generated.append(next_tok)
                if check_echo_abort and len(generated) == 10:
                    probe = inner._tokenizer.decode(generated, skip_special_tokens=True)
                    if is_prompt_echo_hallucination(probe, config.system_prompt, audio_seconds):
                        aborted_prompt_echo = True
                        break

            if freeze_end_offset is not None and all(
                int(layer.state[0].shape[2]) >= freeze_end_offset for layer in cache
            ):
                self._frozen_prompt_key = prompt_entry.key
                self._frozen_kv_states = _snapshot_kv_cache(cache, limit_len=freeze_end_offset)
                self._frozen_audio_block_count = safe_frozen_limit
        else:
            # Fallback path for mock models in unit tests without make_cache()/model.
            from mlx_lm.generate import generate_step
            from mlx_lm.sample_utils import make_sampler

            audio_features = audio_parts[0] if len(audio_parts) == 1 else mx.concatenate(audio_parts, axis=0)
            num_audio_tokens = int(audio_features.shape[0])
            input_ids = inner._build_prompt(
                num_audio_tokens,
                language=config.language,
                system_prompt=config.system_prompt or None,
            )
            if prefix_tokens:
                prefix_arr = mx.array([prefix_tokens], dtype=input_ids.dtype)
                input_ids = mx.concatenate([input_ids, prefix_arr], axis=1)
            inputs_embeds = _fast_merge_audio_embeds(inner, input_ids, audio_features)
            mx.eval(inputs_embeds)

            generated = []
            for token, _ in generate_step(
                prompt=input_ids[0],
                input_embeddings=inputs_embeds[0],
                model=inner,
                max_tokens=max_new_tokens,
                sampler=make_sampler(0.0),
            ):
                token_id = int(token)
                if token_id in _EOS_TOKEN_IDS:
                    break
                generated.append(token_id)

        full_tokens = prefix_tokens + generated
        if mutate_session and not is_final and not aborted_prompt_echo:
            if step_num >= max(1, config.streaming_unfixed_chunks):
                candidate = _trim_safe_prefix_tokens(
                    full_tokens,
                    max(0, config.streaming_unfixed_tokens),
                    inner._tokenizer,
                    min_len=len(self._committed_token_ids),
                )
                if len(candidate) > len(self._committed_token_ids):
                    self._committed_token_ids = candidate
            self._last_tail_tokens = list(full_tokens[len(self._committed_token_ids) :])

        text = normalize_text(inner._tokenizer.decode(full_tokens, skip_special_tokens=True))
        elapsed_ms = (time.perf_counter() - start_at) * 1000.0
        return StreamingStepResult(
            text=text,
            prefix_tokens=len(prefix_tokens),
            generated_tokens=len(generated),
            cached_blocks=cached_hits,
            encoded_blocks=encoded_count,
            encoder_frames=total_frames,
            reused_frames=reused_frames,
            elapsed_ms=elapsed_ms,
        )
