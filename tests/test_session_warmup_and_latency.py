"""Unit & integration tests for Top 1 full-pipeline anti-stutter & latency timing."""

from __future__ import annotations

from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np

from asr.asr_core import AudioBlock
from asr.config import AsrConfig
from asr.oral_polisher import PolishResult
from asr.partial_engine import PartialEngine, _UtteranceState
from asr.streaming_decoder import StreamingStepResult
from asr_daemon.__main__ import apply_env_overrides
from asr_daemon.server import _CallbackBridge
from asr_daemon.session import SessionController


class _RecordingCallback:
    def __init__(self) -> None:
        self.events: list[tuple] = []

    def on_partial(self, utterance_id: int, text: str, utterance_started_at: float) -> None:
        self.events.append(("partial", utterance_id, text, utterance_started_at))

    def on_final(self, utterance_id: int, text: str, utterance_started_at: float) -> None:
        self.events.append(("final", utterance_id, text, utterance_started_at))

    def on_filtered(self, utterance_id: int, text: str, reason: str, utterance_started_at: float) -> None:
        self.events.append(("filtered", utterance_id, text, reason))

    def on_error(self, message: str) -> None:
        self.events.append(("error", message))

    def on_warning(self, message: str, code: str) -> None:
        self.events.append(("warning", code, message))


class SessionWarmupAndLatencyTests(unittest.TestCase):
    def test_env_overrides_and_log_summary_expose_session_warmup(self) -> None:
        cfg = AsrConfig()
        self.assertTrue(cfg.session_warmup_enabled)
        self.assertEqual(cfg.session_warmup_idle_seconds, 30.0)
        self.assertIn("session_warmup=True", cfg.log_summary())
        self.assertIn("session_warmup_idle=30s", cfg.log_summary())

        apply_env_overrides(
            cfg,
            {
                "MACOSASR_SESSION_WARMUP": "0",
                "MACOSASR_SESSION_WARMUP_IDLE_SECONDS": "45",
            },
        )
        self.assertFalse(cfg.session_warmup_enabled)
        self.assertEqual(cfg.session_warmup_idle_seconds, 45.0)

    def test_session_warmup_is_oneshot_per_session_and_yields_to_ready_real_speech(self) -> None:
        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            partial_min_audio_seconds=0.2,
            partial_min_voiced_seconds=0.2,
            vad_rms_threshold=0.05,
            vad_start_speech_seconds=0.1,
            session_warmup_enabled=True,
            session_warmup_idle_seconds=30.0,
            oral_polish_enabled=True,
        )
        engine = PartialEngine(cfg, _RecordingCallback())
        engine._model = object()
        engine._active_threshold = 0.05
        engine._configure_pre_roll()
        engine._last_asr_activity_at = time.perf_counter() - 120.0  # 2 min idle

        warm_calls: list[dict] = []
        polisher_touches: list[bool] = []

        class _StubPolisher:
            is_loaded = True

            def idle_seconds(self) -> float:
                return 120.0

            def warm_touch(self, _cfg: AsrConfig) -> dict:
                polisher_touches.append(True)
                return {"touched": True, "elapsed_ms": 12.0, "mode": "polish"}

            def unload(self) -> None:
                pass

        engine._polisher = _StubPolisher()  # type: ignore[assignment]

        def _fake_warm(model, config, *, warm_encoder=False, touch_decoder_if_cached=False, encoder_frames=20):
            warm_calls.append({
                "warm_encoder": warm_encoder,
                "touch_decoder_if_cached": touch_decoder_if_cached,
                "encoder_frames": encoder_frames,
            })
            return {"prompt_kv": "built", "encoder": warm_encoder, "decoder_touch": False, "elapsed_ms": 15.0}

        with (
            patch("asr.partial_engine.supports_native_streaming", return_value=True),
            patch("asr.partial_engine.has_cached_prompt_kv", return_value=False),
            patch("asr.partial_engine.warm_up_session_for_streaming", side_effect=_fake_warm),
        ):
            # Case 1: Idle recovery with no speech ready -> warms Prompt KV + AudioEncoder + Polisher ONCE.
            engine.set_listening(True)
            engine.request_session_warmup()
            engine._maybe_run_pending_session_warmup()
            self.assertEqual(len(warm_calls), 1)
            self.assertTrue(warm_calls[0]["warm_encoder"])
            self.assertEqual(len(polisher_touches), 1)

            # Calling again in the same session MUST NOT repeat warmup per utterance.
            engine.request_session_warmup()
            engine._maybe_run_pending_session_warmup()
            self.assertEqual(len(warm_calls), 1)
            self.assertEqual(len(polisher_touches), 1)

            # Case 2: New session where real speech is ALREADY ready -> yields encoder & polisher touch!
            engine.set_listening(False)
            engine._last_asr_activity_at = time.perf_counter() - 120.0
            engine.set_listening(True)
            for i in range(4):
                engine._audio_queue.put_nowait(AudioBlock(np.ones(10, dtype=np.float32) * 0.2, captured_at=10.0 + i * 0.1))
            engine.request_session_warmup()
            engine._maybe_run_pending_session_warmup()
            self.assertEqual(len(warm_calls), 2)
            # Real speech priority: prompt KV built (needed by u=1 anyway), dummy encoder & polisher skipped!
            self.assertFalse(warm_calls[1]["warm_encoder"])
            self.assertEqual(len(polisher_touches), 1)

    def test_two_stage_speculative_prefetch_defers_polish_on_long_thinking_pause_and_reuses_asr(self) -> None:
        cb = _RecordingCallback()
        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            vad_rms_threshold=0.05,
            vad_min_utterance_seconds=0.2,
            vad_end_silence_seconds=2.0,
            final_trailing_silence_keep_seconds=0.30,
            speculative_final_prefetch_enabled=True,
            speculative_prefetch_silence_seconds=0.35,
            speculative_polish_lead_seconds=0.75,
            filter_fillers=False,
            min_final_chars=1,
            oral_polish_enabled=True,
            oral_polish_min_chars=4,
        )
        engine = PartialEngine(cfg, cb)
        engine._model = object()

        decode_calls: list[tuple[bool, bool]] = []
        polish_calls: list[str] = []
        reset_flags: list[bool] = []

        class _StubSession:
            def decode(self, blocks, _cfg, *, is_final=False, mutate_session=True):
                decode_calls.append((is_final, mutate_session))
                # Dangling phrase ("然后") -> full_wait = 2.0s!
                return StreamingStepResult(
                    text="我们今天先把这个问题查一下然后",
                    prefix_tokens=0,
                    generated_tokens=10,
                    cached_blocks=0,
                    encoded_blocks=1,
                    elapsed_ms=35.0,
                )

            def reset(self, *, clear_gpu_cache: bool = True):
                reset_flags.append(clear_gpu_cache)

        class _StubPolisher:
            def polish(self, text: str, _cfg: AsrConfig) -> PolishResult:
                polish_calls.append(text)
                return PolishResult(text="我们今天先把这个问题查一下，然后", mode="llm", reason="ok", elapsed_ms=90.0)

            def unload(self) -> None:
                pass

        engine._polisher = _StubPolisher()  # type: ignore[assignment]
        engine.set_listening(True)
        blocks = [AudioBlock(samples=np.ones(10, dtype=np.float32) * 0.2, captured_at=i * 0.1) for i in range(10)]
        utterance = _UtteranceState(
            utterance_id=1,
            blocks=blocks,
            started_at=0.0,
            last_voice_at=0.5,
            speech_started_at=0.0,
            silence_run_seconds=0.40,  # remaining = 2.0 - 0.4 = 1.6s > 0.75s lead!
            audio_seconds=1.0,
            session_utterance_index=1,
            streaming_session=_StubSession(),  # type: ignore[arg-type]
        )
        engine._utterance = utterance

        with patch.object(engine, "_use_native_streaming", return_value=True):
            # Stage 1 at 0.40s: runs fast ASR ONLY; defers OralPolisher so mid-sentence pause isn't blocked!
            engine._process_active_utterance(2.0)
            self.assertEqual(decode_calls, [(True, False)])
            self.assertEqual(polish_calls, [])
            self.assertIsNotNone(utterance.speculative_final)
            assert utterance.speculative_final is not None
            self.assertIsNone(utterance.speculative_final.polish_result)

            # Still outside lead window (remaining = 1.1s > 0.75s) -> still zero polish, zero redundant ASR!
            utterance.silence_run_seconds = 0.90
            engine._process_active_utterance(2.0)
            self.assertEqual(decode_calls, [(True, False)])
            self.assertEqual(polish_calls, [])

            # Enter lead window (remaining = 0.60s <= 0.75s) -> runs Stage 2 polish reusing Stage 1 ASR!
            utterance.silence_run_seconds = 1.40
            engine._process_active_utterance(2.0)
            self.assertEqual(decode_calls, [(True, False)])  # Zero duplicate ASR!
            self.assertEqual(len(polish_calls), 1)
            self.assertIsNotNone(utterance.speculative_final.polish_result)

            # Finalize at 2.05s -> 100% speculative hit, keeps Metal pool warm while listening!
            utterance.silence_run_seconds = 2.05
            with self.assertLogs("asr.partial_engine", level="INFO") as logs:
                engine._process_active_utterance(2.0)
            self.assertEqual(decode_calls, [(True, False)])
            self.assertEqual(len(polish_calls), 1)
            self.assertEqual(reset_flags, [False])  # Metal cache kept warm mid-session!
            joined = "\n".join(logs.output)
            self.assertIn("speculative_hit=True", joined)
            self.assertIn("first_emit_ms=", joined)
            self.assertIn("session_utt=1", joined)

    def test_resume_gaps_count_audio_across_finals_but_not_discontinuities(self):
        cfg = AsrConfig(sample_rate=100, input_block_seconds=.1, vad_start_speech_seconds=.2,
                        vad_end_silence_seconds=.6, vad_rms_threshold=.05)
        engine = PartialEngine(cfg, _RecordingCallback())
        engine.set_listening(True)
        engine._active_threshold = .05
        engine._model = object()
        tick = 0

        def feed(pattern):
            nonlocal tick
            for char in pattern:
                tick += 1
                engine._audio_queue.put_nowait(AudioBlock(
                    np.full(10, .2 if char == "v" else 0., dtype=np.float32), tick / 10, gap_before=char == "!"
                ))
            engine._drain_audio_blocks()

        with self.assertLogs("asr.partial_engine", "INFO") as logs, patch(
            "asr.partial_engine.generate_utterance_text", return_value="测试文字"
        ):
            feed("...vvv..vv......")
            engine._process_active_utterance(.6)
            self.assertIsNone(engine._utterance)
            feed("..vvv")  # 600 ms before the final plus 200 ms after it.
            feed("......")
            engine._process_active_utterance(.6)
            feed("v.vv")  # The isolated 100 ms burst did not meet the 200 ms start gate.
            feed(".!.vv")
            engine._clear_audio_state()
            feed("...vv")
            engine._clock_offset = lambda: 0
            engine._discard_utterance_before(100.)
            tick = 1000
            feed("...vv")
        gaps = [r.getMessage() for r in logs.records if "resume_gap_ms" in r.getMessage()]
        self.assertEqual(gaps, [
            "speech_resume u=1 resume_gap_ms=200.0",
            "speech_resume u=2 resume_gap_ms=800.0",
            "speech_resume u=3 resume_gap_ms=800.0",
        ])
        self.assertNotIn("encoder_reuse_ratio", " ".join(logs.output))

    def test_prefetch_frame_weighting_and_last_voice_reach_final_event(self):
        cfg = AsrConfig(sample_rate=100, input_block_seconds=.1, vad_end_silence_seconds=1.,
                        final_audio_trim_enabled=False)
        bridge = _CallbackBridge()
        emitted = []
        engine = PartialEngine(cfg, bridge)
        session = SessionController(engine, cfg, emitted.append)
        bridge.bind(session)
        session._session_id = "test"
        engine._clock_offset = lambda: 1000.
        engine._model = object()
        blocks = [AudioBlock(np.ones(10, dtype=np.float32), i * .1) for i in range(10)]
        u = _UtteranceState(1, blocks, 0., .5, 0., audio_seconds=1.)
        engine._utterance = u
        calls = iter([(100, 0), (150, 100)])

        class FakeSession:
            def decode(self, *args, **kwargs):
                frames, reused = next(calls)
                return StreamingStepResult("测试文字", 0, 4, 0, 1, 10., frames, reused)

            def reset(self, **kwargs):
                pass

        u.streaming_session = FakeSession()
        with patch.object(engine, "_use_native_streaming", return_value=True), self.assertLogs(
            "asr.partial_engine", "INFO"
        ) as logs:
            engine._process_active_utterance(1.)
            u.silence_run_seconds = .4
            engine._process_active_utterance(1.)
            u.silence_run_seconds = 1.
            engine._process_active_utterance(1.)
        self.assertIn("speculative_hit=True", " ".join(logs.output))
        self.assertIn("encoder_reuse_ratio=0.4000", " ".join(logs.output))
        self.assertEqual((u.encoder_frames, u.reused_frames), (250, 100))
        self.assertEqual([e["speech_ended_at"] for e in emitted if e["type"] == "final"], [1000.5])
        self.assertTrue(all("speech_ended_at" not in e for e in emitted if e["type"] == "partial"))
        session.on_final(2, "下一句", 1005.)
        self.assertNotIn("speech_ended_at", emitted[-1])

    def test_session_events_include_emitted_at_and_short_final_records_first_emit(self) -> None:
        emitted: list[dict] = []
        cfg = AsrConfig(noise_calibration_seconds=0.0, filter_fillers=False, min_final_chars=1)
        cb = _RecordingCallback()
        engine = PartialEngine(cfg, cb)
        session = SessionController(engine, cfg, emitted.append)
        session._session_id = "s-test"

        session.on_partial(1, "你好", 1000.0)
        session.on_final(1, "你好。", 1000.0)

        self.assertEqual(len(emitted), 2)
        self.assertIn("emitted_at", emitted[0])
        self.assertIn("emitted_at", emitted[1])
        self.assertGreater(emitted[0]["emitted_at"], 0)
        self.assertGreaterEqual(emitted[1]["emitted_at"], emitted[0]["emitted_at"])

    def test_copy_speculative_polish_continues_after_pass1_mismatch(self) -> None:
        """Regression guard: _generate_copy_speculative must enter the continuation loop after a Pass-1 edit."""
        try:
            import mlx.core as mx
            from mlx_lm.models.cache import KVCache
        except (ImportError, RuntimeError) as exc:
            self.skipTest(f"Metal GPU unavailable for MLX KVCache test: {exc}")
        from asr.oral_polisher import OralPolisher

        # Target polished sequence diverges at position 2 (10 -> 99) then continues 12, 13, EOS(0).
        # Source tokens: [10, 11, 12, 13] -> Pass 1 accepts [10, 99] (mismatch!), Pass 2+ must emit [12, 13, 0].
        target_seq = [10, 99, 12, 13, 0]

        class _FakeTok:
            eos_token_id = 0
            eos_token_ids = {0}

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                if text.endswith("<END>"):
                    return [10, 11, 12, 13, 50]
                return [10, 11, 12, 13]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return ",".join(str(x) for x in ids)

        class _FakeBackbone:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, toks: mx.array, cache: list[KVCache]) -> mx.array:
                self.calls += 1
                seq_len = int(toks.shape[1])
                start_pos = cache[0].offset
                k = mx.zeros((1, 1, seq_len, 4), dtype=mx.float32)
                v = mx.zeros((1, 1, seq_len, 4), dtype=mx.float32)
                cache[0].update_and_fetch(k, v)
                # Encode the absolute position after user prompt (len=5) into channel 0 so lm_head picks target_seq.
                # Prefix cache had offset 1, user_tokens len 5 -> first prediction index is position 5 (offset 6).
                positions = mx.arange(start_pos, start_pos + seq_len, dtype=mx.float32)
                return positions[None, :, None]

        class _FakeLMHead:
            def __call__(self, hidden: mx.array) -> mx.array:
                # hidden shape: (1, S, 1) holding cache positions; offset 5 is last user token -> predicts target_seq[0].
                pos_list = [int(round(x)) for x in hidden[0, :, 0].tolist()]
                logits = np.full((1, len(pos_list), 120), -10.0, dtype=np.float32)
                for idx, pos in enumerate(pos_list):
                    gen_idx = pos - 5
                    tok = target_seq[gen_idx] if 0 <= gen_idx < len(target_seq) else 0
                    logits[0, idx, tok] = 10.0
                return mx.array(logits)

        class _FakeModel:
            def __init__(self) -> None:
                self.model = _FakeBackbone()
                self.lm_head = _FakeLMHead()

            @property
            def layers(self):
                return [object()]

        polisher = OralPolisher()
        polisher._model = _FakeModel()
        polisher._tokenizer = _FakeTok()
        polisher._prompt_suffix = "<END>"
        # 1-layer prefix KV state with length 1.
        polisher._prefix_cache_states = [
            (mx.zeros((1, 1, 1, 4), dtype=mx.float32), mx.zeros((1, 1, 1, 4), dtype=mx.float32))
        ]
        polisher._clone_prefix_cache = lambda states=None: [  # type: ignore[method-assign]
            (lambda c: (setattr(c, "state", (mx.zeros((1, 1, 1, 4)), mx.zeros((1, 1, 1, 4)))), c)[1])(KVCache())
        ]

        out = polisher._generate_copy_speculative("dummy", max_tokens=20)
        self.assertEqual(out, "10,99,12,13")
        self.assertGreaterEqual(polisher._model.model.calls, 2)
        self.assertIsNotNone(polisher.idle_seconds())

    def test_swift_security_recovery_and_latency_guardrails(self) -> None:
        root = Path(__file__).resolve().parents[1]
        app_delegate = (root / "MacApp/macosAsrApp/AppDelegate.swift").read_text()
        injector = (root / "MacApp/macosAsrApp/TextInjector.swift").read_text()
        state_machine = (root / "MacApp/macosAsrApp/InjectionStateMachine.swift").read_text()
        live_ctrl = (root / "MacApp/macosAsrApp/LiveDictationController.swift").read_text()

        # Quit clears ephemeral in-memory recovery text immediately.
        self.assertIn('recoveryStore.clear(reason: "app_terminate")', app_delegate)
        # Security checks run on every injection path & never cache sensitive text.
        self.assertIn("case blockedSecureInput", injector)
        self.assertIn("case writeUncertain(reason: String)", injector)
        self.assertIn("case axUnsupported(reason: String)", injector)
        self.assertIn("removeDraftChecked(", injector)
        # Recovery store never logs text contents (only utterance id, len, reason).
        self.assertIn("recovery_text_cached u=", state_machine)
        self.assertNotIn("text=\\(", state_machine)
        # Latency tracker records unified 3-stage metrics and session summary.
        self.assertIn("latency_first_write", live_ctrl)
        self.assertIn("latency_hud_draft", live_ctrl)
        self.assertIn("latency_session_summary", live_ctrl)


if __name__ == "__main__":
    unittest.main()
