from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from asr.asr_core import AudioBlock, is_prompt_echo_hallucination
from asr.config import AsrConfig
from asr.oral_polisher import (
    OralPolisher,
    TRANSLATION_TECH_SYSTEM_PROMPTS,
    detect_translation_domain,
)
from asr.partial_engine import PartialEngine, _UtteranceState
from asr.streaming_decoder import StreamingStepResult
from asr_daemon.session import SessionController


class PromptEchoRecoveryTests(unittest.TestCase):
    def test_slow_onset_prompt_echo_up_to_4_5s_detected(self) -> None:
        prompt = "常用术语：FastAPI\n前文：我们现在测试一下实时翻译的速度怎么样。"
        self.assertTrue(
            is_prompt_echo_hallucination(
                "我们现在测试一下实时翻译的速度怎么样。",
                prompt,
                audio_seconds=3.8,
            )
        )
        self.assertFalse(
            is_prompt_echo_hallucination(
                "今天下午把测试脚本全部跑一遍。",
                prompt,
                audio_seconds=3.8,
            )
        )

    def test_partial_echo_recovers_real_speech_in_place_and_suppresses_after_repeat(self) -> None:
        events: list[tuple[str, str]] = []

        class _CB:
            def on_partial(self, _u, t, _s): events.append(("partial", t))
            def on_final(self, _u, t, _s): events.append(("final", t))
            def on_filtered(self, _u, _t, r, _s): events.append(("filtered", r))
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        prompt = "常用术语：FastAPI, PostgreSQL\n当前窗口：T3 Code - macosAsr"
        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            partial_min_audio_seconds=0.5,
            partial_min_voiced_seconds=0.3,
            partial_interval_seconds=0.0,
            vad_min_utterance_seconds=0.5,
            vad_end_silence_seconds=1.0,
            speculative_final_prefetch_enabled=False,
            system_prompt=prompt,
        )
        engine = PartialEngine(cfg, _CB())
        engine._model = object()

        class _RecoverableSession:
            def __init__(self) -> None:
                self.clear_calls = 0
                self.reset_calls = 0
                self.seen_prompts: list[str] = []

            def clear_decode_state(self) -> None:
                self.clear_calls += 1

            def reset(self) -> None:
                self.reset_calls += 1

            def decode(self, _blocks, call_cfg: AsrConfig, *, is_final=False, mutate_session=True):
                self.seen_prompts.append(call_cfg.system_prompt)
                if call_cfg.system_prompt:
                    # Echoes system_prompt when prompt is present.
                    return StreamingStepResult("当前窗口：T3 Code - macosAsr", 0, 10, 1, 0, 40.0)
                # Zero-prompt retry recovers genuine speech!
                return StreamingStepResult("请帮我看看日志。", 0, 8, 1, 0, 22.0)

        sess = _RecoverableSession()
        blocks = [AudioBlock(samples=np.ones(10, dtype=np.float32), captured_at=i * 0.1) for i in range(10)]
        utt = _UtteranceState(
            utterance_id=1,
            blocks=blocks,
            started_at=0.0,
            last_voice_at=0.9,
            speech_started_at=0.0,
            audio_seconds=1.0,
            voiced_seconds=0.8,
            streaming_session=sess,  # type: ignore[arg-type]
        )
        engine._utterance = utt

        with patch.object(engine, "_use_native_streaming", return_value=True):
            # Tick 1: echoes with prompt -> instant zero-prompt retry recovers "请帮我看看日志。" without reset()!
            engine._process_active_utterance(1.0)
            self.assertEqual(sess.clear_calls, 1)
            self.assertEqual(sess.reset_calls, 0)
            self.assertEqual(utt.prompt_echo_count, 1)
            self.assertFalse(utt.suppress_system_prompt)
            self.assertEqual(events, [("partial", "请帮我看看日志。")])

            # Tick 2: echoes a 2nd time -> triggers suppress_system_prompt for remainder of this noisy utterance.
            utt.last_partial_text = ""
            engine._process_active_utterance(1.0)
            self.assertEqual(utt.prompt_echo_count, 2)
            self.assertTrue(utt.suppress_system_prompt)

            # Tick 3: system_prompt is now suppressed automatically (no wasted echo pass!).
            seen_before = len(sess.seen_prompts)
            utt.last_partial_text = ""
            engine._process_active_utterance(1.0)
            self.assertEqual(sess.seen_prompts[seen_before:], [""])

    def test_silent_echo_recovers_to_filler_and_is_cleanly_suppressed(self) -> None:
        events: list[tuple[str, str]] = []

        class _CB:
            def on_partial(self, _u, t, _s): events.append(("partial", t))
            def on_final(self, _u, t, _s): events.append(("final", t))
            def on_filtered(self, _u, _t, r, _s): events.append(("filtered", r))
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        prompt = "常用术语：FastAPI\n当前窗口：T3 Code"
        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            partial_min_audio_seconds=0.5,
            partial_min_voiced_seconds=0.3,
            partial_interval_seconds=0.0,
            vad_min_utterance_seconds=0.5,
            vad_end_silence_seconds=1.0,
            speculative_final_prefetch_enabled=False,
            system_prompt=prompt,
            filter_fillers=True,
            min_final_chars=2,
        )
        engine = PartialEngine(cfg, _CB())
        engine._model = object()

        class _SilentNoiseSession:
            def clear_decode_state(self) -> None:
                pass

            def reset(self) -> None:
                pass

            def decode(self, _blocks, call_cfg: AsrConfig, *, is_final=False, mutate_session=True):
                if call_cfg.system_prompt:
                    return StreamingStepResult("当前窗口：T3 Code", 0, 10, 1, 0, 35.0)
                return StreamingStepResult("嗯。", 0, 2, 1, 0, 18.0)

        blocks = [AudioBlock(samples=np.ones(10, dtype=np.float32), captured_at=i * 0.1) for i in range(10)]
        utt = _UtteranceState(
            utterance_id=1,
            blocks=blocks,
            started_at=0.0,
            last_voice_at=0.9,
            speech_started_at=0.0,
            audio_seconds=1.0,
            voiced_seconds=0.8,
            streaming_session=_SilentNoiseSession(),  # type: ignore[arg-type]
        )
        engine._utterance = utt

        with patch.object(engine, "_use_native_streaming", return_value=True):
            engine._process_active_utterance(1.0)
            self.assertEqual(events, [])
            utt.silence_run_seconds = 1.0
            engine._process_active_utterance(1.0)
            self.assertEqual(events, [("filtered", "prompt_echo")])

    def test_final_echo_recovers_real_short_utterance_instead_of_dropping(self) -> None:
        events: list[tuple[str, str]] = []

        class _CB:
            def on_partial(self, _u, t, _s): events.append(("partial", t))
            def on_final(self, _u, t, _s): events.append(("final", t))
            def on_filtered(self, _u, _t, r, _s): events.append(("filtered", r))
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        prompt = "常用术语：FastAPI\n当前窗口：T3 Code"
        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            vad_min_utterance_seconds=0.5,
            vad_end_silence_seconds=1.0,
            speculative_final_prefetch_enabled=False,
            system_prompt=prompt,
        )
        engine = PartialEngine(cfg, _CB())
        engine._model = object()

        class _FinalEchoRecoverySession:
            def clear_decode_state(self) -> None:
                pass

            def reset(self) -> None:
                pass

            def decode(self, _blocks, call_cfg: AsrConfig, *, is_final=False, mutate_session=True):
                if call_cfg.system_prompt:
                    return StreamingStepResult("当前窗口：T3 Code", 0, 10, 1, 0, 35.0)
                return StreamingStepResult("好的，没问题。", 0, 6, 1, 0, 20.0)

        blocks = [AudioBlock(samples=np.ones(10, dtype=np.float32), captured_at=i * 0.1) for i in range(10)]
        utt = _UtteranceState(
            utterance_id=1,
            blocks=blocks,
            started_at=0.0,
            last_voice_at=0.9,
            speech_started_at=0.0,
            silence_run_seconds=1.0,
            audio_seconds=1.0,
            voiced_seconds=0.8,
            streaming_session=_FinalEchoRecoverySession(),  # type: ignore[arg-type]
        )
        engine._utterance = utt

        with patch.object(engine, "_use_native_streaming", return_value=True):
            engine._process_active_utterance(1.0)

        self.assertEqual(events, [("final", "好的，没问题。")])


class TranslationDomainContextTests(unittest.TestCase):
    def test_detect_translation_domain_distinguishes_dev_and_general_apps(self) -> None:
        for tech_ctx in [
            "当前窗口：T3 Code - macosAsr；光标前文：hello",
            "当前窗口：Cursor - partial_engine.py",
            "当前窗口：Visual Studio Code - README.md",
            "当前窗口：Terminal — zsh",
            "当前窗口：iTerm2 - ssh prod",
            "当前窗口：Xcode - macosAsrApp",
            "当前窗口：Obsidian - 00-Inbox",
            "当前窗口：Code - workspace",
        ]:
            self.assertEqual(detect_translation_domain(tech_ctx), "technical", tech_ctx)

        for gen_ctx in [
            "",
            None,
            "当前窗口：WeChat - 家人群",
            "当前窗口：Mail - Inbox",
            "当前窗口：Messages",
            "当前窗口：Safari - YouTube",
            "当前窗口：Notes - 备忘录；光标前文：Cursor 提到过的概念",
        ]:
            self.assertEqual(detect_translation_domain(gen_ctx), "general", repr(gen_ctx))

    def test_polisher_uses_technical_prompt_for_dev_window_and_general_otherwise(self) -> None:
        prompts_seen: list[str] = []

        class _FakeTok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
                return "\n".join(f"{m['role']}:{m['content']}" for m in messages)

        polisher = OralPolisher(
            loader=lambda _mid: (object(), _FakeTok()),
            generator=lambda _m, _t, *, prompt, max_tokens: (
                prompts_seen.append(prompt) or "Is this a breaking change?"
            ),
        )
        cfg_tech = AsrConfig(
            language="Chinese",
            output_language="English",
            session_context="当前窗口：T3 Code - macosAsr",
        )
        res_tech = polisher.translate("这是一次颠覆性的改动吗？", cfg_tech, target_language="English")
        self.assertEqual(res_tech.mode, "translate_English_tech")
        self.assertIn(TRANSLATION_TECH_SYSTEM_PROMPTS["English"], prompts_seen[-1])

        cfg_gen = AsrConfig(
            language="Chinese",
            output_language="English",
            session_context="当前窗口：WeChat - 朋友",
        )
        res_gen = polisher.translate("这是一次颠覆性的改动吗？", cfg_gen, target_language="English")
        self.assertEqual(res_gen.mode, "translate_English")
        self.assertNotIn("for software and technical work", prompts_seen[-1])

    def test_session_controller_propagates_and_clears_session_context(self) -> None:
        class _FakeEngine:
            def start_recording(self) -> None: pass
            def stop_recording(self) -> None: pass
            def set_listening(self, _v: bool) -> None: pass
            def flush_on_stop(self) -> None: pass
            def discard_utterance(self, _b: float) -> None: pass
            def sync_post_processor(self) -> None: pass

        cfg = AsrConfig(language="Chinese", output_language="English")
        ctrl = SessionController(_FakeEngine(), cfg, lambda _e: None)  # type: ignore[arg-type]
        ctrl.start_session(session_context="当前窗口：T3 Code - macosAsr；光标前文：old text")
        self.assertEqual(cfg.session_context, "当前窗口：T3 Code - macosAsr；光标前文：old text")
        # Clicking mid-session clears stale cursor text from ASR prompt but preserves window domain for translation.
        assert ctrl.session_id is not None
        ctrl.discard_utterance(ctrl.session_id, 1000.0)
        self.assertEqual(cfg.session_context, "当前窗口：T3 Code - macosAsr")
        self.assertEqual(detect_translation_domain(cfg.session_context), "technical")
        self.assertNotIn("光标前文", cfg.system_prompt)
        ctrl.stop_session()
        self.assertEqual(cfg.session_context, "")


if __name__ == "__main__":
    unittest.main()
