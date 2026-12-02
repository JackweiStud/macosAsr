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


if __name__ == "__main__":
    unittest.main()
