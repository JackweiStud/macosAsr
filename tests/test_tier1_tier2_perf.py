from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from asr.asr_core import AudioBlock, audio_rms
from asr.config import AsrConfig
from asr.oral_polisher import PolishResult, verify_speculative_step
from asr.partial_engine import PartialEngine, _UtteranceState
from asr.streaming_decoder import StreamingStepResult, _IncrementalWhisperMel


class SpeculativeVerifyTests(unittest.TestCase):
    def test_all_match_accepts_draft_plus_bonus_with_zero_trim(self) -> None:
        accepted, hit_eos, trim = verify_speculative_step(
            draft_tokens=[10, 20, 30],
            predicted_tokens=[10, 20, 30, 40],
            eos_ids={99},
        )
        self.assertEqual(accepted, [10, 20, 30, 40])
        self.assertFalse(hit_eos)
        self.assertEqual(trim, 0)

    def test_all_match_with_eos_bonus_stops_cleanly(self) -> None:
        accepted, hit_eos, trim = verify_speculative_step(
            draft_tokens=[10, 20],
            predicted_tokens=[10, 20, 99],
            eos_ids={99},
        )
        self.assertEqual(accepted, [10, 20])
        self.assertTrue(hit_eos)
        self.assertEqual(trim, 0)

    def test_mid_draft_divergence_trims_exact_stale_kv_entries(self) -> None:
        # Draft has 4 tokens; index 0 matches, index 1 diverges -> drop 4 - 1 = 3 entries.
        accepted, hit_eos, trim = verify_speculative_step(
            draft_tokens=[10, 20, 30, 40],
            predicted_tokens=[10, 25, 30, 40, 50],
            eos_ids={99},
        )
        self.assertEqual(accepted, [10, 25])
        self.assertFalse(hit_eos)
        self.assertEqual(trim, 3)

    def test_zero_index_eos_divergence_stops_and_trims_full_draft(self) -> None:
        accepted, hit_eos, trim = verify_speculative_step(
            draft_tokens=[10, 20, 30],
            predicted_tokens=[99, 20, 30, 40],
            eos_ids={99},
        )
        self.assertEqual(accepted, [])
        self.assertTrue(hit_eos)
        self.assertEqual(trim, 3)


class FastAudioAndIncrementalMelTests(unittest.TestCase):
    def test_blas_audio_rms_matches_reference(self) -> None:
        self.assertEqual(audio_rms(np.array([], dtype=np.float32)), 0.0)
        self.assertEqual(audio_rms(np.zeros(320, dtype=np.float32)), 0.0)
        rng = np.random.default_rng(42)
        samples = rng.standard_normal(1600).astype(np.float32) * 0.25
        expected = float(np.sqrt(np.mean(np.square(samples), dtype=np.float32)))
        self.assertAlmostEqual(audio_rms(samples), expected, places=6)

    def test_incremental_mel_matches_full_stft_and_fast_trims_on_final(self) -> None:
        rng = np.random.default_rng(7)
        mel_filters = np.abs(rng.standard_normal((201, 128)).astype(np.float32))
        wave = (rng.standard_normal(16000 * 3) * 0.1).astype(np.float32)
        blocks = [
            AudioBlock(samples=wave[i : i + 320], captured_at=i / 16000.0)
            for i in range(0, len(wave), 320)
        ]

        inc = _IncrementalWhisperMel(mel_filters)
        # Feed incrementally across 3 growing partials
        inc.compute_slice_and_total(blocks[:50], min_samples=16000)
        inc.compute_slice_and_total(blocks[:100], min_samples=16000)
        raw_inc, max_inc, frames_inc = inc.compute_slice_and_total(blocks, min_samples=16000)

        full = _IncrementalWhisperMel(mel_filters)
        raw_full, max_full, frames_full = full.compute_slice_and_total(blocks, min_samples=16000)

        self.assertEqual(frames_inc, frames_full)
        self.assertAlmostEqual(max_inc, max_full, places=5)
        self.assertLess(float(np.max(np.abs(raw_inc - raw_full))), 1e-4)

        # Trimming trailing silence on final reuses computed mel slice in O(1).
        trimmed_raw, _trimmed_max, trimmed_frames = inc.compute_slice_and_total(blocks[:120], min_samples=16000)
        self.assertEqual(trimmed_frames, (120 * 320) // 160)
        self.assertTrue(np.array_equal(trimmed_raw, raw_inc[:, :trimmed_frames]))


class SilenceSpeculativePrefetchTests(unittest.TestCase):
    def test_prefetch_runs_during_silence_and_hits_on_finalize_without_duplicate_decode(self) -> None:
        events: list[tuple[str, str]] = []

        class _CB:
            def on_partial(self, _u, t, _s): events.append(("partial", t))
            def on_final(self, _u, t, _s): events.append(("final", t))
            def on_filtered(self, _u, _t, r, _s): events.append(("filtered", r))
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            vad_min_utterance_seconds=0.2,
            vad_end_silence_seconds=1.0,
            final_trailing_silence_keep_seconds=0.30,
            speculative_final_prefetch_enabled=True,
            speculative_prefetch_silence_seconds=0.35,
            filter_fillers=False,
            min_final_chars=1,
            oral_polish_enabled=True,
            oral_polish_min_chars=4,
        )
        engine = PartialEngine(cfg, _CB())
        engine._model = object()

        decode_calls: list[tuple[bool, bool]] = []
        reset_calls: list[bool] = []
        polish_calls: list[str] = []

        class _StubSession:
            def decode(self, blocks, _cfg, *, is_final=False, mutate_session=True):
                decode_calls.append((is_final, mutate_session))
                return StreamingStepResult(
                    text="嗯，今天把性能优化都做完了。",
                    prefix_tokens=0,
                    generated_tokens=10,
                    cached_blocks=1,
                    encoded_blocks=1,
                    elapsed_ms=42.0,
                )

            def reset(self):
                reset_calls.append(True)

        class _StubPolisher:
            def polish(self, text: str, _cfg: AsrConfig) -> PolishResult:
                polish_calls.append(text)
                return PolishResult(text="今天把性能优化都做完了。", mode="llm", reason="ok", elapsed_ms=60.0)

            def unload(self) -> None:
                pass

        engine._polisher = _StubPolisher()  # type: ignore[assignment]
        blocks = [AudioBlock(samples=np.ones(10, dtype=np.float32), captured_at=i * 0.1) for i in range(10)]
        utterance = _UtteranceState(
            utterance_id=1,
            blocks=blocks,
            started_at=0.0,
            last_voice_at=0.5,
            speech_started_at=0.0,
            silence_run_seconds=0.40,
            audio_seconds=1.0,
            streaming_session=_StubSession(),  # type: ignore[arg-type]
        )
        engine._utterance = utterance

        with patch.object(engine, "_use_native_streaming", return_value=True):
            # 1. At 0.40s silence (< 0.80s threshold): prefetches once with mutate_session=False.
            engine._process_active_utterance(1.0)
            self.assertEqual(decode_calls, [(True, False)])
            self.assertEqual(polish_calls, ["嗯，今天把性能优化都做完了。"])
            self.assertEqual(reset_calls, [])
            self.assertIsNotNone(utterance.speculative_final)

            # 2. Second tick still in silence: skips redundant partial/prefetch completely!
            utterance.silence_run_seconds = 0.60
            engine._process_active_utterance(1.0)
            self.assertEqual(decode_calls, [(True, False)])
            self.assertEqual(polish_calls, ["嗯，今天把性能优化都做完了。"])

            # 3. Silence reaches endpoint threshold -> instant cache hit, 0 extra decodes/polishes!
            utterance.silence_run_seconds = 0.90
            with self.assertLogs("asr.partial_engine", level="INFO") as logs:
                engine._process_active_utterance(1.0)
            self.assertEqual(decode_calls, [(True, False)])
            self.assertEqual(polish_calls, ["嗯，今天把性能优化都做完了。"])
            self.assertEqual(reset_calls, [True])
            self.assertIn("speculative_hit=True", "\n".join(logs.output))
            self.assertEqual(events[-1], ("final", "今天把性能优化都做完了。"))

    def test_resumed_speech_invalidates_speculative_prefetch(self) -> None:
        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            vad_rms_threshold=0.05,
            vad_min_utterance_seconds=0.2,
        )

        class _CB:
            def on_partial(self, _u, _t, _s): pass
            def on_final(self, _u, _t, _s): pass
            def on_filtered(self, _u, _t, _r, _s): pass
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        engine = PartialEngine(cfg, _CB())
        engine._active_threshold = 0.05
        engine.set_listening(True)
        utterance = _UtteranceState(
            utterance_id=1,
            blocks=[AudioBlock(samples=np.ones(10, dtype=np.float32) * 0.2, captured_at=0.0)],
            started_at=0.0,
            last_voice_at=0.0,
            speech_started_at=0.0,
            silence_run_seconds=0.5,
            audio_seconds=0.5,
        )
        from asr.partial_engine import _SpeculativeFinal
        utterance.speculative_final = _SpeculativeFinal(
            last_voice_at=0.0,
            final_block_count=1,
            system_prompt="",
            oral_polish_enabled=False,
            hypothesis="旧句",
            is_prompt_echo=False,
            polish_result=None,
            asr_ms=20.0,
            cached_blocks=0,
        )
        engine._utterance = utterance
        # User speaks again -> voiced frame invalidates speculative_final!
        engine._audio_queue.put_nowait(AudioBlock(samples=np.ones(10, dtype=np.float32) * 0.2, captured_at=0.6))
        engine._drain_audio_blocks()
        self.assertIsNone(utterance.speculative_final)
        self.assertEqual(utterance.silence_run_seconds, 0.0)

    def test_committed_utterance_trailing_silence_does_not_self_abort_speculative_polish(self) -> None:
        events: list[tuple[str, str]] = []

        class _CB:
            def on_partial(self, _u, t, _s): events.append(("partial", t))
            def on_final(self, _u, t, _s): events.append(("final", t))
            def on_filtered(self, _u, _t, r, _s): events.append(("filtered", r))
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        # Covers both u=19 (silence crosses threshold mid-polish, then >2s trailing silence piles up)
        # and u=21 (Pass 1 stalls >2s before first should_abort poll while pure silence arrives).
        for scenario in ("after_threshold", "crosses_threshold_during_stall"):
            with self.subTest(scenario=scenario):
                events.clear()
                cfg = AsrConfig(
                    sample_rate=100,
                    input_block_seconds=0.1,
                    vad_rms_threshold=0.05,
                    vad_min_utterance_seconds=0.2,
                    vad_end_silence_seconds=1.0,
                    final_trailing_silence_keep_seconds=0.30,
                    speculative_final_prefetch_enabled=True,
                    speculative_prefetch_silence_seconds=0.35,
                    filter_fillers=False,
                    min_final_chars=1,
                    oral_polish_enabled=True,
                    oral_polish_min_chars=4,
                )
                engine = PartialEngine(cfg, _CB())
                engine._model = object()
                engine._calibrated = True
                engine._active_threshold = 0.05
                engine.set_listening(True)

                decode_calls = 0
                abort_checks: list[bool] = []

                class _StubSession:
                    def decode(self, _blocks, _cfg, *, is_final=False, mutate_session=True):
                        nonlocal decode_calls
                        decode_calls += 1
                        return StreamingStepResult("这是一段比较长的测试句子，今天顺利跑完了。", 0, 12, 1, 1, 30.0)

                    def reset(self):
                        pass

                class _SlowPolisher:
                    def process_final(self, _text: str, _cfg: AsrConfig, *, should_abort=None) -> PolishResult:
                        # Push 2.5s (25 blocks) of pure silence during generation (exceeds 2.0s catchup threshold).
                        for i in range(25):
                            engine._audio_queue.put_nowait(
                                AudioBlock(samples=np.zeros(10, dtype=np.float32), captured_at=1.0 + i * 0.1)
                            )
                        if callable(should_abort):
                            abort_checks.append(bool(should_abort()))
                            abort_checks.append(bool(should_abort()))
                        if any(abort_checks):
                            return PolishResult("", "aborted", "aborted", 10.0)
                        return PolishResult("这是一段较长的测试句子，今天顺利跑完了。", "llm", "ok", 220.0)

                    def unload(self) -> None:
                        pass

                engine._polisher = _SlowPolisher()  # type: ignore[assignment]
                blocks = [AudioBlock(samples=np.ones(10, dtype=np.float32) * 0.3, captured_at=i * 0.1) for i in range(6)]
                initial_silence = 0.65 if scenario == "after_threshold" else 0.40
                utterance = _UtteranceState(
                    utterance_id=1,
                    blocks=blocks,
                    started_at=0.0,
                    last_voice_at=0.5,
                    speech_started_at=0.0,
                    silence_run_seconds=initial_silence,
                    audio_seconds=0.6,
                    streaming_session=_StubSession(),  # type: ignore[arg-type]
                )
                engine._utterance = utterance

                with patch.object(engine, "_use_native_streaming", return_value=True):
                    if scenario == "after_threshold":
                        # Stage 1 runs while < threshold, then silence reaches threshold before polish polls.
                        utterance.silence_run_seconds = 0.50
                        for i in range(3):
                            engine._audio_queue.put_nowait(
                                AudioBlock(samples=np.zeros(10, dtype=np.float32), captured_at=0.6 + i * 0.1)
                            )
                    engine._process_active_utterance(1.0)
                    self.assertEqual(abort_checks, [False, False])
                    self.assertEqual(utterance.spec_aborted_count, 0)
                    self.assertIsNotNone(utterance.speculative_final)
                    assert utterance.speculative_final is not None
                    self.assertIsNotNone(utterance.speculative_final.polish_result)

                    # Finalize hits BOTH Stage 1 ASR and Stage 2 Polish with zero extra ASR decode!
                    utterance.silence_run_seconds = max(utterance.silence_run_seconds, 0.70)
                    with self.assertLogs("asr.partial_engine", level="INFO") as logs:
                        engine._process_active_utterance(1.0)
                    self.assertEqual(decode_calls, 1)
                    self.assertIn("speculative_hit=True", "\n".join(logs.output))
                    self.assertEqual(events[-1], ("final", "这是一段较长的测试句子，今天顺利跑完了。"))

    def test_stage1_backlog_without_speech_resume_preserves_stage1_asr_cache(self) -> None:
        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            vad_rms_threshold=0.05,
            vad_min_utterance_seconds=0.2,
            vad_end_silence_seconds=1.0,
            speculative_final_prefetch_enabled=True,
            speculative_prefetch_silence_seconds=0.35,
            oral_polish_enabled=True,
            oral_polish_min_chars=4,
        )

        class _CB:
            def on_partial(self, _u, _t, _s): pass
            def on_final(self, _u, _t, _s): pass
            def on_filtered(self, _u, _t, _r, _s): pass
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        engine = PartialEngine(cfg, _CB())
        engine._model = object()
        engine._calibrated = True
        engine._active_threshold = 0.05
        engine.set_listening(True)

        polish_calls = 0

        class _StubSession:
            def decode(self, _blocks, _cfg, *, is_final=False, mutate_session=True):
                # Simulate >=2.0s of silent backlog arriving during a slow Stage 1 ASR decode.
                for i in range(25):
                    engine._audio_queue.put_nowait(
                        AudioBlock(samples=np.zeros(10, dtype=np.float32), captured_at=1.0 + i * 0.1)
                    )
                return StreamingStepResult("这段音频已经识别完成了。", 0, 8, 1, 1, 30.0)

            def reset(self):
                pass

        class _StubPolisher:
            def process_final(self, *_a, **_kw):
                nonlocal polish_calls
                polish_calls += 1
                return PolishResult("不应运行", "llm", "ok", 10.0)

            def unload(self):
                pass

        engine._polisher = _StubPolisher()  # type: ignore[assignment]
        blocks = [AudioBlock(samples=np.ones(10, dtype=np.float32) * 0.3, captured_at=i * 0.1) for i in range(6)]
        utterance = _UtteranceState(
            utterance_id=1,
            blocks=blocks,
            started_at=0.0,
            last_voice_at=0.5,
            speech_started_at=0.0,
            silence_run_seconds=0.40,
            audio_seconds=0.6,
            streaming_session=_StubSession(),  # type: ignore[arg-type]
        )
        engine._utterance = utterance

        with patch.object(engine, "_use_native_streaming", return_value=True):
            engine._process_active_utterance(1.0)

        # Stage 2 skipped under backlog, but Stage 1 ASR stays cached so finalize avoids re-decoding!
        self.assertEqual(polish_calls, 0)
        self.assertIsNotNone(utterance.speculative_final)
        assert utterance.speculative_final is not None
        self.assertEqual(utterance.speculative_final.hypothesis, "这段音频已经识别完成了。")
        self.assertIsNone(utterance.speculative_final.polish_result)

    def test_prompt_echo_partial_resets_streaming_session_to_prevent_prefix_poisoning(self) -> None:
        events: list[tuple[str, str]] = []
        order: list[str] = []

        class _CB:
            def on_partial(self, _u, t, _s): events.append(("partial", t))
            def on_final(self, _u, t, _s):
                order.append("on_final")
                events.append(("final", t))
            def on_filtered(self, _u, _t, r, _s): events.append(("filtered", r))
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        prompt = (
            "常用术语：FastAPI\n"
            "前文：现在我来说两句，你后台看一下日志，是不是已经正常的？我现在体验起来还是挺不错的，很流畅，没有错别字，响应速度极快。"
        )
        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            partial_min_audio_seconds=0.5,
            partial_interval_seconds=0.0,
            vad_min_utterance_seconds=0.5,
            vad_end_silence_seconds=1.5,
            speculative_final_prefetch_enabled=False,
            system_prompt=prompt,
            filter_fillers=False,
            min_final_chars=1,
        )
        engine = PartialEngine(cfg, _CB())
        engine._model = object()

        class _EchoThenRealSession:
            def __init__(self) -> None:
                self.committed = ""
                self.reset_count = 0

            def decode(self, _blocks, _cfg, *, is_final=False, mutate_session=True):
                if self.reset_count == 0:
                    # Simulates Qwen3-ASR echoing previous-final body during initial 2.2s breath.
                    self.committed = "我这边看一下日志，是不是已经正常？我现在体验起来还是挺不错的，很流畅，没有错别字，响应速度极快。"
                    return StreamingStepResult(self.committed, 0, 20, 0, 1, 50.0)
                return StreamingStepResult(self.committed + "你看一下这些，是不是已经能对应到你的修改？", 0, 15, 0, 1, 50.0)

            def reset(self) -> None:
                order.append("session_reset")
                self.committed = ""
                self.reset_count += 1

        sess = _EchoThenRealSession()
        blocks = [AudioBlock(samples=np.ones(10, dtype=np.float32), captured_at=i * 0.1) for i in range(22)]
        utterance = _UtteranceState(
            utterance_id=2,
            blocks=blocks,
            started_at=0.0,
            last_voice_at=2.1,
            speech_started_at=0.0,
            silence_run_seconds=0.0,
            audio_seconds=2.2,
            streaming_session=sess,  # type: ignore[arg-type]
        )
        engine._utterance = utterance

        with patch.object(engine, "_use_native_streaming", return_value=True):
            # Step 1: echo partial dropped AND streaming session reset immediately (no poisoned prefix!).
            engine._process_active_utterance(1.5)
            self.assertEqual(sess.reset_count, 1)
            self.assertEqual(sess.committed, "")
            self.assertEqual(events, [])

            # Step 2: real speech arrives and finalizes cleanly WITHOUT duplicated previous sentence.
            utterance.silence_run_seconds = 1.6
            engine._process_active_utterance(1.5)
            self.assertEqual(events, [("final", "你看一下这些，是不是已经能对应到你的修改？")])
            # on_final must fire BEFORE final session.reset() (which calls mx.clear_cache()).
            self.assertEqual(order[-2:], ["on_final", "session_reset"])


class Tier1SwiftOptimizationGuardrails(unittest.TestCase):
    def test_release_opt_and_fast_injector_present(self) -> None:
        root = Path(__file__).resolve().parents[1]
        build_sh = (root / "scripts/build_macapp.sh").read_text()
        self.assertIn("-O -whole-module-optimization", build_sh)

        injector = (root / "MacApp/macosAsrApp/TextInjector.swift").read_text()
        self.assertIn("tryAtomicAXReplace", injector)
        self.assertIn("chunkUTF16", injector)
        self.assertIn("IsSecureEventInputEnabled()", injector)


class PlanASweetSpotPolishTests(unittest.TestCase):
    def test_single_pass_8s_boundary_kv_freeze_avoids_double_forward(self) -> None:
        import types
        try:
            import mlx.core as mx
            from mlx_lm.models.cache import KVCache
        except (ImportError, RuntimeError) as exc:
            self.skipTest(f"Metal GPU unavailable for MLX KVCache test: {exc}")
        from asr.streaming_decoder import Qwen3StreamingSession, _PROMPT_KV_CACHE

        class _FakeTok:
            def encode(self, text: str) -> list[int]:
                return [1, 2] if "system" in text else [3, 4]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return "".join("好" for _ in ids)

        class _FakeEmbeds:
            def __call__(self, ids: mx.array) -> mx.array:
                # Shape: (batch, seq, dim=4)
                return mx.ones((ids.shape[0], ids.shape[1], 4), dtype=mx.float32)

        class _FakeBackbone:
            def __init__(self) -> None:
                self.embed_tokens = _FakeEmbeds()
                self.forward_seq_lens: list[int] = []

            def __call__(self, *, inputs_embeds: mx.array, cache: list[KVCache]) -> mx.array:
                seq_len = int(inputs_embeds.shape[1])
                self.forward_seq_lens.append(seq_len)
                k = mx.ones((1, 1, seq_len, 4), dtype=mx.float32) * float(len(self.forward_seq_lens))
                v = mx.ones((1, 1, seq_len, 4), dtype=mx.float32)
                cache[0].update_and_fetch(k, v)
                return inputs_embeds

        class _FakeLMHead:
            def __call__(self, hidden: mx.array) -> mx.array:
                # Always predict EOS (151645) immediately so each decode step has 0 autoregressive loops.
                b, s, _ = hidden.shape
                logits = mx.zeros((b, s, 151646), dtype=mx.float32)
                eos_col = mx.ones((b, s, 1), dtype=mx.float32) * 10.0
                return mx.concatenate([logits[:, :, :151645], eos_col], axis=-1)

        class _FakeFE:
            n_fft = 400
            hop_length = 160
            mel_filters = np.ones((201, 128), dtype=np.float32)

        class _FakeInner:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(
                    audio_config=types.SimpleNamespace(n_window_infer=100),
                    audio_token_id=151676,
                    support_languages=["Chinese"],
                )
                self._feature_extractor = _FakeFE()
                self._tokenizer = _FakeTok()
                self.model = _FakeBackbone()
                self.lm_head = _FakeLMHead()

            def make_cache(self) -> list[KVCache]:
                return [KVCache()]

            def get_audio_features(self, sub_mel: mx.array, _mask) -> mx.array:
                # 1 audio token per 10 mel frames.
                n_tokens = max(1, int(sub_mel.shape[2]) // 10)
                return mx.ones((n_tokens, 4), dtype=mx.float32)

            def _build_prompt(self, *_args, **_kwargs):
                raise AssertionError("fast 3-layer KV path should not fall back to _build_prompt")

        inner = _FakeInner()
        _PROMPT_KV_CACHE.pop(id(inner), None)
        try:
            sess = Qwen3StreamingSession(inner)
            cfg = AsrConfig(stream_min_chunk_duration=0.0, streaming_unfixed_chunks=10)

            # Step 1: 110 frames (>= block_frames=100 + edge margin 4) -> block 0 (10 audio tokens)
            # freezes right here and block 1 (1 audio token) is the active tail.
            blocks_step1 = [AudioBlock(np.zeros(160 * 110, dtype=np.float32), captured_at=0.0)]
            first = sess.decode(blocks_step1, cfg, is_final=False)
            self.assertEqual((first.encoder_frames, first.reused_frames), (110, 0))
            # Forward #1 builds Layer 1 prompt KV (len=2); Forward #2 is the SINGLE partial pass
            # (10 frozen audio + 1 tail audio + 2 suffix = 13). NO extra freeze forward pass!
            self.assertEqual(inner.model.forward_seq_lens, [2, 13])
            self.assertEqual(sess._frozen_audio_block_count, 1)
            self.assertIsNotNone(sess._frozen_kv_states)
            self.assertEqual(int(sess._frozen_kv_states[0][0].shape[2]), 2 + 10)

            # Step 2: 140 frames -> block 0 is skipped from delta_embeds (only 4 tail audio + 2 suffix = 6)!
            blocks_step2 = [AudioBlock(np.zeros(160 * 140, dtype=np.float32), captured_at=0.0)]
            second = sess.decode(blocks_step2, cfg, is_final=False)
            self.assertEqual((second.encoder_frames, second.reused_frames), (140, 100))
            self.assertEqual(inner.model.forward_seq_lens, [2, 13, 6])
            final = sess.decode(blocks_step2, cfg, is_final=True, mutate_session=False)
            self.assertEqual((final.encoder_frames, final.reused_frames), (140, 140))
        finally:
            _PROMPT_KV_CACHE.pop(id(inner), None)

    def test_parallel_noise_calibration_reuses_fresh_buffered_blocks_and_skips_stale_blocks(self) -> None:
        import time

        class _CB:
            def on_partial(self, _u, _t, _s): pass
            def on_final(self, _u, _t, _s): pass
            def on_filtered(self, _u, _t, _r, _s): pass
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        # Case 1: 3.0s of fresh ambient audio already buffered during model load -> instant calibration.
        cfg = AsrConfig(
            sample_rate=16_000,
            input_block_seconds=0.02,
            noise_calibration_seconds=3.0,
            noise_multiplier=3.0,
            noise_margin=0.003,
        )
        engine = PartialEngine(cfg, _CB())
        engine._configure_pre_roll()
        now = time.perf_counter()
        for i in range(150):
            engine._audio_queue.put_nowait(
                AudioBlock(np.full(320, 0.004, dtype=np.float32), captured_at=now - (150 - i) * 0.02)
            )
        t0 = time.perf_counter()
        engine._calibrate_noise(cfg)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.25)
        self.assertTrue(engine.calibrated)
        self.assertAlmostEqual(engine.noise_floor, 0.004, places=5)
        self.assertAlmostEqual(engine.active_threshold, 0.004 * 3.0 + 0.003, places=5)

        # Case 2: stale loud blocks from a long download (> 6s old) must be ignored.
        cfg_short = AsrConfig(
            sample_rate=16_000,
            input_block_seconds=0.02,
            noise_calibration_seconds=0.06,
            noise_multiplier=3.0,
            noise_margin=0.003,
        )
        engine2 = PartialEngine(cfg_short, _CB())
        engine2._configure_pre_roll()
        now2 = time.perf_counter()
        for _ in range(10):
            engine2._audio_queue.put_nowait(
                AudioBlock(np.full(320, 0.5, dtype=np.float32), captured_at=now2 - 20.0)
            )
        for i in range(3):
            engine2._audio_queue.put_nowait(
                AudioBlock(np.full(320, 0.002, dtype=np.float32), captured_at=now2 - (3 - i) * 0.02)
            )
        engine2._calibrate_noise(cfg_short)
        self.assertAlmostEqual(engine2.noise_floor, 0.002, places=5)

    def test_warm_up_asr_model_uses_single_native_streaming_pass_for_qwen3(self) -> None:
        import types
        from asr.asr_core import warm_up_asr_model

        class _NativeStub:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(
                    audio_config=types.SimpleNamespace(n_window_infer=800),
                )
                self._feature_extractor = object()
                self._tokenizer = object()

            def get_audio_features(self, *_a, **_kw):
                raise AssertionError("stubbed session should handle decode")

            def _build_prompt(self, *_a, **_kw):
                raise AssertionError("stubbed session should handle decode")

            def stream_transcribe(self, *_a, **_kw):
                raise AssertionError("native warmup must not call legacy stream_transcribe")

            def generate(self, *_a, **_kw):
                raise AssertionError("native warmup must not call legacy generate")

        calls: list[tuple[bool, int]] = []
        resets: list[bool] = []

        class _StubSess:
            def __init__(self, _model) -> None:
                pass

            def decode(self, blocks, _cfg, *, is_final: bool = False):
                calls.append((is_final, len(blocks)))
                return StreamingStepResult("", 0, 0, 0, 1, 12.0)

            def reset(self) -> None:
                resets.append(True)

        with patch("asr.streaming_decoder.Qwen3StreamingSession", _StubSess):
            stats = warm_up_asr_model(_NativeStub(), AsrConfig(native_streaming_enabled=True))

        self.assertEqual(calls, [(True, 1)])
        self.assertEqual(resets, [True])
        self.assertGreaterEqual(stats["stream_ms"], 0.0)
        self.assertEqual(stats["generate_ms"], 0.0)

    def test_default_closed_sentence_endpointing_hits_065s_sweet_spot(self) -> None:
        from asr.endpointing import compute_end_silence_threshold

        cfg = AsrConfig()
        self.assertAlmostEqual(cfg.speculative_prefetch_silence_seconds, 0.32)
        self.assertAlmostEqual(cfg.semantic_fast_min_silence_seconds, 0.65)

        dec = compute_end_silence_threshold(
            cfg.vad_end_silence_seconds,
            "今天把性能优化全都做完了。",
            partial_fresh=True,
            config=cfg,
        )
        self.assertEqual(dec.mode, "fast_close")
        self.assertAlmostEqual(dec.threshold_seconds, 0.65)

        q = compute_end_silence_threshold(
            cfg.vad_end_silence_seconds,
            "这次优化提速明显吗？",
            partial_fresh=True,
            config=cfg,
        )
        self.assertEqual(q.mode, "fast_question")
        self.assertAlmostEqual(q.threshold_seconds, 0.65)

        dangling = compute_end_silence_threshold(
            cfg.vad_end_silence_seconds,
            "今天把性能优化做完以后，然后。",
            partial_fresh=True,
            config=cfg,
        )
        self.assertEqual(dangling.mode, "full_wait")
        self.assertAlmostEqual(dangling.threshold_seconds, 1.50)

    def test_first_partial_waits_for_min_voiced_audio_past_preroll(self) -> None:
        events: list[tuple[str, str]] = []

        class _CB:
            def on_partial(self, _u, t, _s): events.append(("partial", t))
            def on_final(self, _u, t, _s): events.append(("final", t))
            def on_filtered(self, _u, _t, r, _s): events.append(("filtered", r))
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.05,
            partial_interval_seconds=0.0,
            partial_min_audio_seconds=0.60,
            partial_min_voiced_seconds=0.45,
            vad_pre_roll_seconds=0.50,
            vad_start_speech_seconds=0.20,
            vad_end_silence_seconds=1.50,
            speculative_final_prefetch_enabled=False,
        )
        engine = PartialEngine(cfg, _CB())
        engine._model = object()
        engine._active_threshold = 0.05
        engine._calibrated = True
        engine._configure_pre_roll()
        engine.set_listening(True)

        decode_calls: list[int] = []

        class _CountSession:
            def decode(self, blocks, _cfg, *, is_final=False, mutate_session=True):
                decode_calls.append(len(blocks))
                return StreamingStepResult("现在开始测试。", 0, 6, 0, 1, 20.0)

            def reset(self) -> None:
                pass

        silence = np.zeros(5, dtype=np.float32)
        speech = np.full(5, 0.2, dtype=np.float32)

        # 0.30s pre-roll silence + 0.30s speech = 0.60s total, but only 0.30s voiced (< 0.45s).
        for i in range(6):
            engine._audio_queue.put_nowait(AudioBlock(silence, i * 0.05))
        for i in range(6, 12):
            engine._audio_queue.put_nowait(AudioBlock(speech, i * 0.05))
        engine._drain_audio_blocks()
        self.assertIsNotNone(engine._utterance)
        assert engine._utterance is not None
        engine._utterance.streaming_session = _CountSession()  # type: ignore[assignment]

        with patch.object(engine, "_use_native_streaming", return_value=True):
            engine._process_active_utterance(1.5)
            # Must NOT fire premature partial at 0.60s when voiced audio is only 0.30s.
            self.assertEqual(decode_calls, [])

            # Add 0.15s silence (total 0.75s, still 0.30s voiced): still suppressed.
            for i in range(12, 15):
                engine._audio_queue.put_nowait(AudioBlock(silence, i * 0.05))
            engine._drain_audio_blocks()
            engine._process_active_utterance(1.5)
            self.assertEqual(decode_calls, [])

            # Add 0.15s more speech (now 0.45s voiced): first partial fires cleanly.
            for i in range(15, 18):
                engine._audio_queue.put_nowait(AudioBlock(speech, i * 0.05))
            engine._drain_audio_blocks()
            engine._process_active_utterance(1.5)
            self.assertEqual(len(decode_calls), 1)
            self.assertEqual(events, [("partial", "现在开始测试。")])

    def test_streaming_decoder_early_aborts_prompt_echo_without_polluting_state(self) -> None:
        import types
        try:
            import mlx.core as mx
            from mlx_lm.models.cache import KVCache
        except (ImportError, RuntimeError) as exc:
            self.skipTest(f"Metal GPU unavailable for MLX KVCache test: {exc}")
        from asr.streaming_decoder import Qwen3StreamingSession, _PROMPT_KV_CACHE

        # Token ids 10..29 decode to an echo of the system_prompt ("常用术语：FastAPI").
        echo_pieces = [
            "常", "用", "术", "语", "：", "Fast", "API", "，", "Post", "gre",
            "SQL", "，", "Dock", "er", "，", "Ng", "inx", "。",
        ]

        class _FakeTok:
            def encode(self, text: str) -> list[int]:
                return [1, 2] if "system" in text else [3, 4]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return "".join(echo_pieces[i - 10] for i in ids if 10 <= i < 10 + len(echo_pieces))

        class _FakeEmbeds:
            def __call__(self, ids: mx.array) -> mx.array:
                return mx.ones((ids.shape[0], ids.shape[1], 4), dtype=mx.float32)

        class _FakeBackbone:
            def __init__(self) -> None:
                self.embed_tokens = _FakeEmbeds()
                self.step_calls = 0

            def __call__(self, *, inputs_embeds: mx.array, cache: list[KVCache]) -> mx.array:
                seq_len = int(inputs_embeds.shape[1])
                self.step_calls += 1
                k = mx.ones((1, 1, seq_len, 4), dtype=mx.float32)
                v = mx.ones((1, 1, seq_len, 4), dtype=mx.float32)
                cache[0].update_and_fetch(k, v)
                return inputs_embeds

        class _SequentialEchoLMHead:
            def __init__(self) -> None:
                self.next_tok = 10

            def __call__(self, hidden: mx.array) -> mx.array:
                b, s, _ = hidden.shape
                tok = min(self.next_tok, 10 + len(echo_pieces) - 1)
                self.next_tok += 1
                logits = np.zeros((b, s, 151646), dtype=np.float32)
                logits[:, :, tok] = 10.0
                return mx.array(logits)

        class _FakeFE:
            n_fft = 400
            hop_length = 160
            mel_filters = np.ones((201, 128), dtype=np.float32)

        class _FakeInner:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(
                    audio_config=types.SimpleNamespace(n_window_infer=800),
                    audio_token_id=151676,
                    support_languages=["Chinese"],
                )
                self._feature_extractor = _FakeFE()
                self._tokenizer = _FakeTok()
                self.model = _FakeBackbone()
                self.lm_head = _SequentialEchoLMHead()

            def make_cache(self) -> list[KVCache]:
                return [KVCache()]

            def get_audio_features(self, sub_mel: mx.array, _mask) -> mx.array:
                return mx.ones((max(1, int(sub_mel.shape[2]) // 10), 4), dtype=mx.float32)

            def _build_prompt(self, *_a, **_kw):
                raise AssertionError("fast 3-layer KV path expected")

        inner = _FakeInner()
        _PROMPT_KV_CACHE.pop(id(inner), None)
        try:
            sess = Qwen3StreamingSession(inner)
            cfg = AsrConfig(
                system_prompt="常用术语：FastAPI, PostgreSQL, Docker, Nginx",
                stream_min_chunk_duration=0.0,
                streaming_unfixed_chunks=1,
            )
            blocks = [AudioBlock(np.zeros(160 * 80, dtype=np.float32), captured_at=0.0)]  # 0.8s
            res = sess.decode(blocks, cfg, is_final=False)
            # Must early-abort at 10 generated tokens instead of running the full token budget.
            self.assertEqual(res.generated_tokens, 10)
            self.assertIn("常用术语：FastAPI", res.text)
            # Aborted echo must never commit tokens or pollute tail draft state.
            self.assertEqual(sess.committed_token_count, 0)
            self.assertEqual(sess._last_tail_tokens, [])
        finally:
            _PROMPT_KV_CACHE.pop(id(inner), None)


if __name__ == "__main__":
    unittest.main()
