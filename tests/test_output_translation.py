from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from asr.asr_core import AudioBlock
from asr.config import AsrConfig
from asr.oral_polisher import (
    OralPolisher,
    PolishResult,
    normalize_output_language,
    validate_translated_output,
)
from asr.partial_engine import PartialEngine, _ConfigurePolisher, _UtteranceState
from asr.streaming_decoder import StreamingStepResult
from asr_daemon.__main__ import apply_env_overrides
from asr_daemon.server import DaemonServer
from asr_daemon.session import SessionController


class OutputLanguageConfigTests(unittest.TestCase):
    def test_default_and_cross_language_config_flags(self) -> None:
        cfg = AsrConfig()
        self.assertEqual(cfg.effective_output_language(), "Chinese")
        self.assertFalse(cfg.translation_active)
        self.assertFalse(cfg.requires_post_processor_llm)
        self.assertIn("output_language=Chinese", cfg.log_summary())

        cfg.output_language = "English"
        self.assertEqual(cfg.effective_output_language(), "English")
        self.assertTrue(cfg.translation_active)
        self.assertTrue(cfg.requires_post_processor_llm)
        self.assertIn("output_language=English", cfg.log_summary())

        cfg.language = "English"
        self.assertFalse(cfg.translation_active)
        self.assertFalse(cfg.requires_post_processor_llm)

    def test_env_override_normalizes_supported_output_languages(self) -> None:
        self.assertEqual(normalize_output_language(" english "), "English")
        self.assertEqual(normalize_output_language("FRENCH"), "French")
        self.assertEqual(normalize_output_language("Chinese"), "Chinese")
        self.assertIsNone(normalize_output_language("Klingon"))

        cfg = AsrConfig()
        apply_env_overrides(cfg, {"MACOSASR_OUTPUT_LANGUAGE": "french"})
        self.assertEqual(cfg.output_language, "French")
        self.assertTrue(cfg.translation_active)

        apply_env_overrides(cfg, {"MACOSASR_OUTPUT_LANGUAGE": "invalid_lang"})
        self.assertEqual(cfg.output_language, "French")


class TranslationGuardrailTests(unittest.TestCase):
    def test_valid_translations_pass_guardrails(self) -> None:
        ok_en, r_en = validate_translated_output(
            "请把 FastAPI 接口连上 PostgreSQL 数据库，端口 8080 别冲突。",
            "Please connect the FastAPI endpoint to PostgreSQL and make sure port 8080 doesn't conflict.",
            "English",
        )
        self.assertTrue(ok_en, r_en)

        ok_fr, r_fr = validate_translated_output(
            "请把 Docker 和 Nginx 配好，端口 8080。",
            "Merci de configurer Docker et Nginx sur le port 8080.",
            "French",
        )
        self.assertTrue(ok_fr, r_fr)

        ok_zh, r_zh = validate_translated_output(
            "Please connect FastAPI to PostgreSQL on port 8080.",
            "请把 FastAPI 连到 8080 端口的 PostgreSQL。",
            "Chinese",
            source_language="English",
        )
        self.assertTrue(ok_zh, r_zh)

        # English sentences ending in a plain word + period ("ready.", "fast.") must not misclassify as paths.
        ok_en_zh_period, r_ep = validate_translated_output(
            "Let's check the FastAPI logs and see if PostgreSQL port 5432 is ready.",
            "我们查一下 FastAPI 日志，看看 5432 端口的 PostgreSQL 准备好了没。",
            "Chinese",
            source_language="English",
        )
        self.assertTrue(ok_en_zh_period, r_ep)

        ok_en_fr_period, r_ef = validate_translated_output(
            "I just restarted the app and it feels really fast.",
            "Je viens de redémarrer l'application et elle est vraiment rapide.",
            "French",
            source_language="English",
        )
        self.assertTrue(ok_en_fr_period, r_ef)

        # Short idiomatic translations must pass.
        ok_short, r_short = validate_translated_output("谢谢。", "Thanks.", "English")
        self.assertTrue(ok_short, r_short)

        # Small numbers rendered as English/French words/ordinals/multipliers must pass.
        for src, cand, target in [
            ("我试了2次，感觉还可以。", "I tried it twice and it seems okay.", "English"),
            ("等5分钟再试一下。", "Wait five minutes and try again.", "English"),
            ("有3个问题需要确认。", "There are three things that need to be confirmed.", "English"),
            ("有3个问题需要确认。", "Il y a trois questions à vérifier.", "French"),
            ("等1分钟再试。", "Wait a minute and try again.", "English"),
            ("第1步先看日志。", "First, check the logs.", "English"),
            # Embedded lowercase / generic English loanwords may inflect or translate naturally.
            ("刚才 merge 到 main 分支的时候有冲突吗？", "Was there a conflict when merging into the main branch?", "English"),
            ("请帮我 check 一下这个 bug。", "Veuillez vérifier ce bug.", "French"),
            ("你可以把这段代码 copy 过去再 save 一下。", "Tu peux copier ce code ici et le sauvegarder.", "French"),
            ("OK，没问题。", "Alright, no problem.", "English"),
            ("这个 App 响应挺快的。", "This software responds really fast.", "English"),
            ("测试一下 English 模式。", "Testons le mode anglais.", "French"),
            # Natural spoken openings translated from Chinese must not trigger meta_prefix false rejects.
            ("当然，我觉得这个方案不错。", "Of course, I think this approach works well.", "English"),
            ("好的，我马上看一下日志。", "Sure, I'll check the logs right away.", "English"),
            ("抱歉，我刚才忘说了。", "I'm sorry, I forgot to mention that earlier.", "English"),
            # Random ASR-capitalized ordinary words must not false-reject whole translations.
            ("这个 Feature 的 Review 已经过了一遍。", "This new capability has already been reviewed once.", "English"),
            # Short idiomatic replies remain permissive while faithful questions keep '?'.
            ("好的，没问题。", "Sure, OK.", "English"),
            ("是的，你是不是把我的内容做了一个汇总总结，而不是按照我说的每一句中文直接翻译成英文的？", "Yes, did you summarize my content instead of translating each Chinese sentence directly into English?", "English"),
            ("我想确认一下，刚才那个分支是不是已经合并到 main 了？", "I want to confirm whether that branch has already been merged into main.", "English"),
        ]:
            ok_case, r_case = validate_translated_output(src, cand, target)
            self.assertTrue(ok_case, f"{src!r} -> {cand!r} ({target}) failed: {r_case}")

    def test_invalid_translations_are_rejected(self) -> None:
        # Lost protected technical term.
        ok, reason = validate_translated_output(
            "把 FastAPI 连上 PostgreSQL 端口 8080。",
            "Connect the backend to the database on port 8080.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "lost_protected_token")

        # Lost proper technical brand (Docker / Nginx) or multi-digit port must still reject.
        ok, reason = validate_translated_output(
            "用 Docker 配好 Nginx 端口 8080。",
            "Set up the container and reverse proxy on port 8080.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "lost_protected_token")

        # Dropped small number (neither digit nor number word) must still reject,
        # and word-boundary matching must not falsely match "ten" inside "listen".
        ok, reason = validate_translated_output(
            "有3个问题需要确认。",
            "There is a problem to confirm.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "lost_protected_token")

        ok, reason = validate_translated_output(
            "等10分钟再听一下。",
            "Wait and listen again.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "lost_protected_token")

        # Untranslated Chinese echoed back.
        ok, reason = validate_translated_output(
            "现在开始测试整个流程。",
            "现在开始测试整个流程。",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "wrong_script")

        # Mostly CJK mixed with one English word.
        ok, reason = validate_translated_output(
            "我们今天来测试这个接口。",
            "我们今天来测试这个 API。",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "untranslated_cjk")

        # Even a tiny leak of 2 Chinese chars inside a long English sentence (< 25%) must now be rejected.
        ok, reason = validate_translated_output(
            "请检查一下设置窗口里面的热词配置是否正确。",
            "Please check whether the 设置 window hotword configuration is correct right now.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "untranslated_cjk")

        # User-declared hotword terms passed via extra_protected_terms must stay protected.
        ok, reason = validate_translated_output(
            "把 AcmeCorp 的配置同步一下。",
            "Sync the company configuration now.",
            "English",
            extra_protected_terms=frozenset({"acmecorp"}),
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "lost_protected_token")

        # Meta chatter prefix.
        ok, reason = validate_translated_output(
            "今天天气不错。",
            "Sure, here is the translation: The weather is nice today.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "meta_prefix")

        # Wrong script when targeting Chinese from English.
        ok, reason = validate_translated_output(
            "The server restarted cleanly.",
            "The server restarted cleanly.",
            "Chinese",
            source_language="English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "wrong_script")

        # Runaway expansion / answering instead of translating.
        ok, reason = validate_translated_output(
            "好用吗？",
            "Yes, it works really well! Here are ten detailed reasons why local dictation on Apple Silicon is awesome and fast for daily productivity workflows.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "answered_question")

        # Runaway expansion on a non-question utterance must still reject as expanded.
        ok, reason = validate_translated_output(
            "好用。",
            "It works really well and here are ten detailed reasons why local dictation on Apple Silicon is awesome and fast for daily workflows.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "expanded")

        # Assistant-hijack answering a 2nd-person dictated question instead of translating it.
        ok, reason = validate_translated_output(
            "你的意思是，我说了很长一段的中文，但是你的英文翻译似乎是很短的。我想问的是，你对我说出的中文是不是做了汇总，而不是按照我的内容一句话一句话的做了中文转英文的翻译？",
            "Yes, I summarize your input into a concise English translation. I do not translate each sentence individually.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "answered_question")

        # 2nd-person request question flipped to 1st-person assistant reply ("你能帮我...吗？" -> "I can help you...").
        ok, reason = validate_translated_output(
            "你能帮我把这个 PR 的 review 意见都看一遍，然后把需要改的地方列出来吗？",
            "I can help you go through all the review comments for this PR and list the required changes.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "answered_question")

        # Silent over-summarization of a long Chinese paragraph must be caught as truncated.
        ok, reason = validate_translated_output(
            "我刚才详细测了一遍整个语音听写和实时翻译的流程，发现了一个挺明显的问题。当我连续说上四五句话大概二十秒不停顿的时候，最后输出到输入框里的英文就会变得很短，甚至漏掉了中间好几个关键细节。",
            "I tested the workflow and found that long speech becomes short English.",
            "English",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "truncated")


class OralPolisherTranslationDispatchTests(unittest.TestCase):
    def _make_polisher(self, output_text: str) -> tuple[OralPolisher, list[str]]:
        prompts: list[str] = []

        class _FakeTok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
                return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        def _loader(_model_id: str):
            return object(), _FakeTok()

        def _gen(_model, _tok, *, prompt: str, max_tokens: int) -> str:
            prompts.append(prompt)
            return output_text

        return OralPolisher(loader=_loader, generator=_gen), prompts

    def test_process_final_translates_even_short_utterance_when_oral_polish_off(self) -> None:
        polisher, prompts = self._make_polisher("Thanks a lot.")
        cfg = AsrConfig(
            language="Chinese",
            output_language="English",
            oral_polish_enabled=False,
            oral_polish_min_chars=10,
        )
        res = polisher.process_final("嗯，谢谢。", cfg)
        self.assertEqual(res.mode, "translate_English")
        self.assertEqual(res.reason, "ok")
        self.assertEqual(res.text, "Thanks a lot.")
        self.assertEqual(len(prompts), 1)
        self.assertIn("everyday spoken English", prompts[0])
        self.assertIn("<text>谢谢。</text>", prompts[0])

    def test_process_final_strips_echoed_text_tags_and_repairs_answered_question(self) -> None:
        outputs = iter([
            "I can help you review the PR comments.",  # Pass 1 hijacked as assistant -> answered_question
            "<text>Can you help me review the PR comments?</text>",  # Pass 2 faithful + echoed tags
        ])
        prompts: list[str] = []

        class _FakeTok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
                return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        polisher = OralPolisher(
            loader=lambda _mid: (object(), _FakeTok()),
            generator=lambda _m, _t, *, prompt, max_tokens: prompts.append(prompt) or next(outputs),
        )
        cfg = AsrConfig(language="Chinese", output_language="English", oral_polish_enabled=False)
        res = polisher.process_final("你能帮我看一下 PR 评论吗？", cfg)
        self.assertEqual(res.mode, "translate_English")
        self.assertEqual(res.reason, "ok_retry")
        self.assertEqual(res.text, "Can you help me review the PR comments?")
        self.assertEqual(len(prompts), 2)
        self.assertIn("question ending with '?'", prompts[1])

    def test_process_final_falls_back_to_rule_cleaned_source_on_guardrail_reject(self) -> None:
        polisher, prompts = self._make_polisher("Connect the API server.")  # Drops PostgreSQL & 8080
        cfg = AsrConfig(language="Chinese", output_language="English", oral_polish_enabled=False)
        res = polisher.process_final("嗯，连上 PostgreSQL 端口 8080。", cfg)
        self.assertEqual(res.mode, "fallback_rules")
        self.assertEqual(res.reason, "translate_rejected:lost_protected_token")
        self.assertEqual(res.text, "连上 PostgreSQL 端口 8080。")
        # Verify 1-shot self-healing repair pass ran with explicit missing terms before giving up.
        self.assertEqual(len(prompts), 2)
        self.assertIn("PostgreSQL", prompts[1])
        self.assertIn("8080", prompts[1])

    def test_lost_negation_retry_requests_explicit_prohibition(self) -> None:
        polisher, prompts = self._make_polisher("Delete the old configuration.")
        cfg = AsrConfig(language="Chinese", output_language="English", oral_polish_enabled=False)
        res = polisher.process_final("请不要删除旧配置。", cfg)
        self.assertEqual(res.reason, "translate_rejected:lost_negation")
        self.assertEqual(len(prompts), 2)
        self.assertIn("Preserve each prohibition", prompts[1])

    def test_process_final_recovers_on_one_shot_repair_retry(self) -> None:
        outputs = iter([
            "Please check the 设置 configuration.",  # Pass 1 leaks CJK -> rejected (untranslated_cjk)
            "Please check the settings configuration.",  # Pass 2 repair -> clean English!
        ])
        prompts: list[str] = []

        class _FakeTok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
                return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        polisher = OralPolisher(
            loader=lambda _mid: (object(), _FakeTok()),
            generator=lambda _m, _t, *, prompt, max_tokens: prompts.append(prompt) or next(outputs),
        )
        cfg = AsrConfig(language="Chinese", output_language="English", oral_polish_enabled=False)
        res = polisher.process_final("请检查一下设置配置。", cfg)
        self.assertEqual(res.mode, "translate_English")
        self.assertEqual(res.reason, "ok_retry")
        self.assertEqual(res.text, "Please check the settings configuration.")
        self.assertEqual(len(prompts), 2)
        self.assertIn("ZERO Chinese characters", prompts[1])


class PartialEngineAndSessionTranslationTests(unittest.TestCase):
    def test_speculative_prefetch_translates_and_keeps_source_language_previous_context(self) -> None:
        emitted: list[dict] = []
        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            language="Chinese",
            output_language="English",
            oral_polish_enabled=False,
            previous_final_context_enabled=True,
            vad_min_utterance_seconds=0.2,
            vad_end_silence_seconds=1.0,
            final_trailing_silence_keep_seconds=0.30,
            speculative_final_prefetch_enabled=True,
            speculative_prefetch_silence_seconds=0.32,
            filter_fillers=False,
            min_final_chars=1,
        )

        class _Bridge:
            def __init__(self) -> None:
                self.session: SessionController | None = None

            def on_partial(self, uid, text, ts):
                assert self.session is not None
                self.session.on_partial(uid, text, ts)

            def on_final(self, uid, text, ts):
                assert self.session is not None
                self.session.on_final(uid, text, ts)

            def on_source_final(self, uid, text):
                assert self.session is not None
                self.session.on_source_final(uid, text)

            def on_filtered(self, uid, text, reason, ts):
                assert self.session is not None
                self.session.on_filtered(uid, text, reason, ts)

            def on_warning(self, m, c=""): pass
            def on_error(self, m): raise AssertionError(m)

        bridge = _Bridge()
        engine = PartialEngine(cfg, bridge)
        engine._model = object()
        session = SessionController(engine, cfg, emitted.append)
        bridge.session = session
        session._session_id = "s-test"

        translate_calls: list[tuple[str, str]] = []

        class _StubTranslator:
            def process_final(self, text: str, c: AsrConfig) -> PolishResult:
                translate_calls.append((text, c.effective_output_language()))
                return PolishResult(
                    text="Let's run the FastAPI tests now.",
                    mode="translate_English",
                    reason="ok",
                    elapsed_ms=180.0,
                )

            def unload(self) -> None:
                pass

        class _StubSession:
            def decode(self, _blocks, _cfg, *, is_final=False, mutate_session=True):
                return StreamingStepResult("我们现在跑一下 FastAPI 测试。", 0, 10, 0, 1, 35.0)

            def reset(self) -> None:
                pass

        engine._polisher = _StubTranslator()  # type: ignore[assignment]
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
            # Silence prefetch translates once.
            engine._process_active_utterance(1.0)
            self.assertEqual(translate_calls, [("我们现在跑一下 FastAPI 测试。", "English")])

            # Finalize hits speculative cache (0 duplicate translation calls).
            utterance.silence_run_seconds = 0.90
            engine._process_active_utterance(1.0)
            self.assertEqual(len(translate_calls), 1)

        finals = [e for e in emitted if e["type"] == "final"]
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0]["text"], "Let's run the FastAPI tests now.")
        # Partials emitted while translation_active=True must carry translation_active=True for HUD staging.
        session.on_partial(2, "测试预览", 2.0)
        partials = [e for e in emitted if e["type"] == "partial"]
        self.assertTrue(any(p.get("translation_active") is True for p in partials))
        # Critical: previous_final_context for the next Chinese utterance MUST stay Chinese!
        self.assertIn("前文：我们现在跑一下 FastAPI 测试。", cfg.system_prompt)
        self.assertNotIn("Let's run", cfg.system_prompt)

    def test_server_config_update_hot_switches_output_language_and_syncs_llm(self) -> None:
        cfg = AsrConfig(language="Chinese", output_language="Chinese", oral_polish_enabled=False)
        server = DaemonServer(Path("/tmp/nonexistent-test.sock"), cfg, skip_model=True)

        class _StubEngine:
            def __init__(self) -> None:
                self.sync_calls = 0

            def sync_post_processor(self) -> None:
                self.sync_calls += 1

        stub_engine = _StubEngine()
        server._engine = stub_engine  # type: ignore[assignment]

        events = server._dispatch({
            "protocol": 1,
            "cmd": "config_update",
            "output_language": "French",
        })
        self.assertEqual(events[0]["type"], "config_updated")
        self.assertEqual(events[0]["output_language"], "French")
        self.assertEqual(cfg.output_language, "French")
        self.assertTrue(cfg.translation_active)
        self.assertEqual(stub_engine.sync_calls, 1)

        # Switching oral_polish=False while output_language=French must keep LLM enabled on sync_post_processor.
        engine = PartialEngine(cfg, object())  # type: ignore[arg-type]
        engine.set_oral_polish_enabled(False)
        cmd = engine._control_queue.get_nowait()
        self.assertIsInstance(cmd, _ConfigurePolisher)
        self.assertTrue(cmd.enabled)
        self.assertEqual(cmd.target_language, "French")


class SwiftOutputLanguageGuardrails(unittest.TestCase):
    def test_swift_ui_exposes_three_output_languages_and_indicators(self) -> None:
        root = Path(__file__).resolve().parents[1]
        app_cfg = (root / "MacApp/macosAsrApp/AppConfig.swift").read_text()
        self.assertIn("enum OutputLanguage", app_cfg)
        self.assertIn('case chinese = "Chinese"', app_cfg)
        self.assertIn('case english = "English"', app_cfg)
        self.assertIn('case french = "French"', app_cfg)

        settings = (root / "MacApp/macosAsrApp/SettingsWindowController.swift").read_text()
        self.assertIn("Output language:", settings)
        self.assertIn("outputLanguageChanged", settings)
        # Regression guard: menu-bar language switches must not lazily instantiate SettingsWindowController
        # with empty hotwords and overwrite customHotwords on Quit.
        self.assertIn("static func refreshIfLoaded()", settings)
        self.assertIn("hasPresentedWindow && isHotwordsDirty", settings)

        delegate = (root / "MacApp/macosAsrApp/AppDelegate.swift").read_text()
        self.assertIn("Output Language", delegate)
        self.assertIn("outputLanguageBadge", delegate)
        self.assertIn("SettingsWindowController.refreshIfLoaded()", delegate)
        self.assertNotIn("SettingsWindowController.shared.refreshIfVisible()", delegate)

        hud = (root / "MacApp/macosAsrApp/FloatingHUDController.swift").read_text()
        self.assertIn("Translating…", hud)
        self.assertIn("HUDRollingDraftLayout", hud)
        self.assertIn("anchoredResizedPillOrigin", hud)
        self.assertIn("func updateDraftPreview(", hud)
        self.assertIn("draftPreviewLabel.lineBreakMode = .byWordWrapping", hud)
        self.assertIn("draftPreviewLabel.usesSingleLineMode = false", hud)

        live_ctrl = (root / "MacApp/macosAsrApp/LiveDictationController.swift").read_text()
        self.assertIn("onDraftPreviewChanged", live_ctrl)
        self.assertIn("noteObservedUtterance", live_ctrl)

        injector = (root / "MacApp/macosAsrApp/TextInjector.swift").read_text()
        self.assertIn("bulkBackspaceDelayMicros", injector)


if __name__ == "__main__":
    unittest.main()
