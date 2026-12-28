from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from asr.asr_core import AudioBlock
from asr.config import AsrConfig
from asr.oral_polisher import (
    OralPolisher,
    PolishResult,
    _evaluate_translation_length,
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

    def test_concise_long_chinese_passes_without_keyword_patches(self) -> None:
        # Spoken fillers + framing: passes Pass 1 immediately (>= 0.95x of cleaned text).
        source = "嗯，嗯，我想问一下，你明天上午有没有时间见个面？"
        self.assertEqual(validate_translated_output(source, "Can we meet tomorrow morning?", "English"), (True, "ok"))
        # Below 0.95x soft threshold on Pass 1 triggers soft retry, but passes post-retry allow_concise (>= 0.60x).
        self.assertEqual(validate_translated_output(source, "Tomorrow morning?", "English"), (False, "truncated"))
        self.assertEqual(
            validate_translated_output(source, "Tomorrow morning?", "English", allow_concise=True),
            (True, "ok"),
        )
        self.assertEqual(
            validate_translated_output(
                "嗯，嗯，嗯，嗯，嗯，我们明天上午再接着讨论一下这个问题吧。",
                "Let’s revisit this tomorrow morning.",
                "English",
            ),
            (True, "ok"),
        )
        spoken = "我想问一下，就是说，你明天上午有没有时间，我们能不能找个时间见个面，聊一聊这个事情？"
        complete = "Are you free tomorrow morning to meet and discuss this?"
        self.assertEqual(validate_translated_output(spoken, complete, "English"), (True, "ok"))

        # Normal 60+ char Chinese WITHOUT any fixed preamble keywords ("我想问一下"/"就是说")
        # must also pass Pass 1 directly when translated into natural concise English or French (~1.05x-1.25x).
        long_plain_zh = "刚才我把这个语音听写和跨应用自动翻译的几个常见场景全都实际跑了一遍，整体响应速度非常流畅，切换窗口之后也能正常落字。"
        concise_en = "I tested common voice dictation and cross-app translation cases; it felt smooth and followed window switches."
        concise_fr = "J'ai testé la dictée vocale et la traduction inter-apps ; tout est fluide et suit bien les fenêtres."
        self.assertEqual(validate_translated_output(long_plain_zh, concise_en, "English"), (True, "ok"))
        self.assertEqual(validate_translated_output(long_plain_zh, concise_fr, "French"), (True, "ok"))

    def test_mechanical_truncation_and_hard_safety_invariants(self) -> None:
        spoken = "我想问一下，就是说，你明天上午有没有时间，我们能不能找个时间见个面，聊一聊这个事情？"
        # Mechanical cut-offs (missing EOS or dangling trailing token/punctuation) must fail even with allow_concise=True.
        for cut_cand, hit_eos, target in [
            ("Are you free tomorrow morning to meet and", True, "English"),
            ("Are you free tomorrow morning to check the", True, "English"),
            ("Are you free tomorrow morning for a", True, "English"),
            ("Are you free tomorrow morning,", True, "English"),
            ("Are you free tomorrow morning...", True, "English"),
            ("Are you free tomorrow morning to meet and discuss this?", False, "English"),
            ("Es-tu disponible demain matin pour discuter et", True, "French"),
        ]:
            with self.subTest(cut_cand=cut_cand, hit_eos=hit_eos):
                self.assertEqual(
                    validate_translated_output(spoken, cut_cand, target, hit_eos=hit_eos, allow_concise=False),
                    (False, "truncated"),
                )
                self.assertEqual(
                    validate_translated_output(spoken, cut_cand, target, hit_eos=hit_eos, allow_concise=True),
                    (False, "truncated"),
                )

        # Valid stranded prepositions, uppercase "Option A", and faithful source ellipsis must NOT false-reject.
        self.assertEqual(
            validate_translated_output("这个工具到底是用来做什么的？", "What is this tool for?", "English"),
            (True, "ok"),
        )
        self.assertEqual(
            validate_translated_output("我们先选方案 A。", "Let's choose Option A.", "English"),
            (True, "ok"),
        )
        self.assertEqual(
            validate_translated_output("支持频率、速率、存储等等……", "Supports frequency, rate, storage, etc...", "English"),
            (True, "ok"),
        )

        # Catastrophic collapse (< 0.60x) must still fail even after retry (allow_concise=True).
        self.assertEqual(
            validate_translated_output(spoken, "Free tomorrow?", "English", allow_concise=True),
            (False, "truncated"),
        )

        # All 4 hard safety invariants must still block even when allow_concise=True.
        for source, candidate, reason in [
            ("嗯，嗯，我想问一下，能不能把端口 8080 改成 8081？",
             "Could we change port 8080 to 8082?", "lost_protected_token"),
            ("嗯，嗯，我想问一下，能不能把带宽设为 100 MHz？",
             "Could we set bandwidth to 100 GHz?", "lost_protected_token"),
            ("我想问一下，请不要删除这份原始的配置文件。",
             "Please delete the original config file.", "lost_negation"),
            ("我想问一下，能不能帮忙检查一下 PostgreSQL 的配置？",
             "Can you check the database config?", "lost_protected_token"),
            ("请检查一下设置窗口里面的热词配置是否正确。",
             "Please check the 设置 hotword config.", "untranslated_cjk"),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    validate_translated_output(source, candidate, "English", allow_concise=True),
                    (False, reason),
                )

    def test_integer_thresholds_do_not_round_down(self):
        # 12/21 and 19/21 previously crossed the hard and soft thresholds.
        for size, floor, soft in [(16, 10, 16), (20, 12, 19), (21, 13, 20), (37, 23, 36), (100, 60, 95)]:
            source = "文" * size
            for count, tier, retry_tier in [
                (floor - 1, "below_floor", "below_floor"),
                (floor, "soft_short", "concise_ok"),
                (soft - 1, "soft_short", "concise_ok"),
                (soft, "normal", "normal"),
            ]:
                for retry in (False, True):
                    with self.subTest(size=size, count=count, retry=retry):
                        check = _evaluate_translation_length(
                            source, source, "x" * count, "English", allow_concise=retry,
                        )
                        self.assertEqual((check.floor, check.soft), (floor, soft))
                        self.assertEqual(check.tier, retry_tier if retry else tier)
        mixed = "文" * 20 + "API"
        check = _evaluate_translation_length(mixed, mixed, "x" * 20, "French")
        self.assertEqual((check.floor, check.soft, check.tier), (14, 21, "soft_short"))

    def test_terminal_punctuation_cannot_hide_a_cut(self):
        for text, target in [
            ("Please check the.", "English"), ("We should meet and!", "English"),
            ("Please check (the report.", "English"), ("Check [the file).", "English"),
            ("Please review “the report.", "English"), ('Check "the report.', "English"),
            ("Vérifiez le rapport et.", "French"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(validate_translated_output(
                    "请检查报告。", text, target, allow_concise=True), (False, "truncated"))
        for text in ["What is it for?", "Choose Option A.", "Check (the report).",
                     "Don't change it.", "Select [A].", 'Type "and".', "Check “the report”.",]:
            with self.subTest(text=text):
                self.assertEqual(validate_translated_output("请检查报告。", text, "English"), (True, "ok"))
        for fr_text in ["Vérifie le son.", "Coupe le son.", "C'est le leur."]:
            with self.subTest(fr_text=fr_text):
                self.assertEqual(validate_translated_output("检查一下声音。", fr_text, "French"), (True, "ok"))

    def test_multiple_prohibitions_require_coverage_of_each_instruction(self):
        source = "请不要删除备份，也不要修改配置。"
        for candidate in [
            "Delete the backup, but do not change the configuration.",
            "Do not delete the backup. Change the configuration.",
            "Delete the backup, but never change or replace the configuration.",
            "Don't delete the backup, but change the configuration.",
            "Delete the backup, but do not change the configuration without permission.",
        ]:
            for retry in (False, True):
                with self.subTest(candidate=candidate, retry=retry):
                    self.assertEqual(validate_translated_output(source, candidate, "English",
                        allow_concise=retry), (False, "lost_negation"))
        for candidate in [
            "Don't delete the backup, and don't change the configuration.",
            "Do not delete the backup or change the configuration.",
            "When upgrading, do not delete the backup or change the configuration.",
            "Neither delete the backup nor change the configuration.",
            "Never delete the backup. Never change the configuration.",
        ]:
            self.assertEqual(validate_translated_output(source, candidate, "English"), (True, "ok"))
        self.assertEqual(validate_translated_output(
            "不要删除备份，也别修改配置。", "Delete the backup but don't change the configuration.",
            "English"), (False, "lost_negation"))
        self.assertEqual(validate_translated_output(source,
            "Supprime la sauvegarde, mais ne modifie pas la configuration.", "French"),
            (False, "lost_negation"))
        self.assertEqual(validate_translated_output(source,
            "Ne supprime pas la sauvegarde et ne modifie pas la configuration.", "French"), (True, "ok"))
        self.assertEqual(validate_translated_output(
            "不要删除，也不要修改，更不要上传。", "Do not delete or modify it. Upload it.", "English"),
            (False, "lost_negation"))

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

    def test_stream_requires_explicit_eos_and_does_not_reuse_last_stop(self):
        polisher = OralPolisher()
        fake_sample_utils = SimpleNamespace(make_sampler=lambda **_kw: object())
        for reason in ["stop", None, "unknown", "length", "stop"]:
            responses = [SimpleNamespace(text="Hello", finish_reason=None),
                         SimpleNamespace(text=".", finish_reason=reason)]
            fake_mlx_lm = SimpleNamespace(stream_generate=lambda *_a, **_kw: iter(responses))
            with patch.dict(
                sys.modules,
                {"mlx_lm": fake_mlx_lm, "mlx_lm.sample_utils": fake_sample_utils},
            ):
                self.assertEqual(polisher._lm_generate_with_eos("prompt", max_tokens=16), "Hello.")
                self.assertEqual(polisher._last_hit_eos, reason == "stop")

    def test_negation_failure_is_not_an_eligible_concise_fallback(self):
        cfg = AsrConfig(language="Chinese", output_language="English")
        source = "请不要删除我们昨天完成的原始备份文件，也不要修改现有的系统启动配置。"
        wrong = "Delete, but don't edit config."
        correct = "Do not delete yesterday's original backup and do not change the existing startup configuration."
        for retry in (wrong, correct):
            polisher, prompts = self._make_polisher(wrong)
            with patch.object(polisher, "_generate_translation_repair", return_value=retry) as repair:
                result = polisher.process_final(source, cfg)
            self.assertEqual((len(prompts), repair.call_count), (1, 1))
            self.assertEqual(result.translation_checks[0].tier, "soft_short")
            self.assertEqual(result.translation_checks[0].reason, "lost_negation")
            self.assertEqual(result.reason, "ok_retry" if retry == correct else "translate_rejected:lost_negation")

    def test_soft_retry_accepts_concise_pass2_keeps_safe_pass1_and_blocks_no_eos_or_collapse(self) -> None:
        cfg = AsrConfig(language="Chinese", output_language="English")
        # 40 cleaned CJK chars -> floor = 24 (0.60x), soft = 38 (0.95x).
        source = "其实我觉得吧，就是说我们今天讨论的这个方案整体方向是没有什么大问题的，可以先推进试试看。"
        concise_valid = "Our plan looks solid; let's try it."  # compact=28 (0.70x: between 24 and 38)
        full_valid = "I think the overall direction of the plan we discussed today is fine, so let's try moving forward."
        collapsed = "Looks fine."  # compact=9 (< 24 floor)
        cjk_leak = "Our 方案 looks solid; let's try it."

        # 1) Pass 1 in 0.60x-0.95x triggers 1 soft retry; if Pass 2 is also concise (>= 0.60x, EOS=True), accept it!
        polisher, prompts = self._make_polisher(concise_valid)
        with patch.object(polisher, "_generate_translation_repair", return_value=concise_valid) as repair:
            res = polisher.process_final(source, cfg)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(repair.call_count, 1)
        self.assertEqual((res.text, res.reason), (concise_valid, "ok_retry"))
        self.assertEqual([c.tier for c in res.translation_checks], ["soft_short", "concise_ok"])
        self.assertEqual([c.reason for c in res.translation_checks], ["truncated", "ok"])

        # 2) If Pass 1 was already safe & concise (soft_short) and Pass 2 glitches (leaks CJK), keep safe Pass 1!
        polisher, _ = self._make_polisher(concise_valid)
        with patch.object(polisher, "_generate_translation_repair", return_value=cjk_leak):
            res_fallback = polisher.process_final(source, cfg)
        self.assertEqual((res_fallback.text, res_fallback.reason), (concise_valid, "ok_concise"))
        self.assertEqual([c.reason for c in res_fallback.translation_checks], ["truncated", "untranslated_cjk"])

        # 3) Catastrophic collapse (< 0.60x) on both passes is rejected.
        polisher, _ = self._make_polisher(collapsed)
        with patch.object(polisher, "_generate_translation_repair", return_value=collapsed):
            res_collapsed = polisher.process_final(source, cfg)
        self.assertEqual(res_collapsed.mode, "fallback_rules")
        self.assertEqual(res_collapsed.reason, "translate_rejected:truncated")
        self.assertEqual([c.tier for c in res_collapsed.translation_checks], ["below_floor", "below_floor"])

        # 4) Missing EOS (hit max_tokens) rejects Pass 1, expands max_tokens on retry, and rejects if Pass 2 also misses EOS.
        polisher, _ = self._make_polisher(full_valid)

        def _gen_no_eos(*_args, **_kwargs):
            polisher._last_hit_eos = False
            return full_valid

        with (
            patch.object(polisher, "_generate_translation", side_effect=_gen_no_eos),
            patch.object(polisher, "_generate_translation_repair", side_effect=_gen_no_eos) as repair_no_eos,
        ):
            res_no_eos = polisher.process_final(source, cfg)
        self.assertEqual(res_no_eos.mode, "fallback_rules")
        self.assertEqual(res_no_eos.reason, "translate_rejected:truncated")
        self.assertEqual([c.tier for c in res_no_eos.translation_checks], ["no_eos", "no_eos"])
        self.assertIn("tr_eos=0", res_no_eos.translation_checks[0].log_fields("tr_"))
        self.assertGreater(repair_no_eos.call_args.kwargs["max_tokens"], int(len(source) * 2.6) + 24)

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


class FirstPrinciplesFidelityAndLatencyTests(unittest.TestCase):
    def test_object_list_does_not_cover_a_second_prohibition(self) -> None:
        src = "Don't delete backups or logs, and don't restart the service."
        for text in ("不要删除备份或日志，然后重启服务。", "不要删除备份或日志。请重启服务。"):
            for retry in (False, True):
                self.assertEqual(validate_translated_output(
                    src, text, "Chinese", source_language="English", allow_concise=retry,
                ), (False, "lost_negation"))
        for text in ("不要删除备份或日志，也不要重启服务。", "不要删除备份或日志或重启服务。"):
            self.assertEqual(validate_translated_output(
                src, text, "Chinese", source_language="English",
            ), (True, "ok"))
        self.assertEqual(validate_translated_output(
            "先保存设置，不要删除备份或日志，也不要重启服务。",
            "Save the settings first. Don't delete backups or logs. Then restart the service.",
            "English",
        ), (False, "lost_negation"))
        # Chinese internal "和" converted to English "or" must STILL not cover a dropped second prohibition.
        self.assertEqual(validate_translated_output(
            "先保存设置，不要删除备份和日志，也不要重启服务。",
            "Save the settings first. Don't delete backups or logs. Then restart the service.",
            "English",
        ), (False, "lost_negation"))
        # But when English preserves internal "and" alongside shared-scope "or", accounting stays symmetric.
        self.assertEqual(validate_translated_output(
            "不要重构焦点切换和状态机，也不要盲目调阈值。",
            "Avoid refactoring focus switching and the state machine or blindly tuning thresholds.",
            "English",
        ), (True, "ok"))
        self.assertEqual(validate_translated_output(
            "不要加关键词补丁，也不要改断句和超时阈值。",
            "Do not add keyword patches or change the endpointing and timeout thresholds.",
            "English",
        ), (True, "ok"))
        # Inter-prohibition bridge words ("and also") without a comma must not be charged as internal joins.
        self.assertEqual(validate_translated_output(
            "Do not delete backups and also do not restart the service.",
            "不要删除备份或重启服务。",
            "Chinese",
            source_language="English",
        ), (True, "ok"))
        # Hallucinated "and" in English must never compensate for a dropped second prohibition.
        self.assertEqual(validate_translated_output(
            "Don't delete backups, and don't restart the service.",
            "Don't delete backups and logs, then restart the service.",
            "English",
            source_language="English",
        ), (False, "lost_negation"))

    def test_spoken_range_endpoints_must_survive_translation(self) -> None:
        src = "等十到二十秒，再打开端口 8080。"
        for duration in ("10 to 20 seconds", "ten to twenty seconds", "10–20 seconds", "10 seconds to 20 seconds", "10s to 20s"):
            self.assertEqual(validate_translated_output(
                src, f"Wait {duration}, then open port 8080.", "English",
            ), (True, "ok"))
        for duration in ("10 seconds", "twenty seconds", "20 to 10 seconds", "10 to 20 minutes"):
            self.assertEqual(validate_translated_output(
                src, f"Wait {duration}, then open port 8080.", "English",
            ), (False, "lost_protected_token"))
        self.assertEqual(validate_translated_output(
            "请等待十到二十秒。", "Please wait 10 seconds.", "English",
        ), (False, "lost_protected_token"))
        # Natural idiomatic English ranges, percent ranges, and Chinese shared-magnitude ranges must pass,
        # while dropping an endpoint or dropping the percent sign still fails.
        self.assertEqual(validate_translated_output(
            "把阈值调高百分之十到二十。",
            "Raise the threshold by 10% to 20%.",
            "English",
        ), (True, "ok"))
        self.assertEqual(validate_translated_output(
            "把阈值调高百分之十到二十。",
            "Raise the threshold by 10%.",
            "English",
        ), (False, "lost_protected_token"))
        self.assertEqual(validate_translated_output(
            "把阈值调高百分之十到二十。",
            "Raise the threshold by 10 to 20.",
            "English",
        ), (False, "lost_protected_token"))
        self.assertEqual(validate_translated_output(
            "日活大概在十到二十万左右。",
            "Daily active users are around 100,000 to 200,000.",
            "English",
        ), (True, "ok"))
        self.assertEqual(validate_translated_output(
            "这件事我们一到两天就能做完。",
            "We can finish this in one or two days.",
            "English",
        ), (True, "ok"))
        self.assertEqual(validate_translated_output(
            "我们刚才重试了一到两次。",
            "We just retried once or twice.",
            "English",
        ), (True, "ok"))
        self.assertEqual(validate_translated_output(
            "从十二点到两点，这个时间段需要等十到二十秒。",
            "From 12 o'clock to 2 o'clock, this time frame needs to wait ten to twenty seconds.",
            "English",
        ), (True, "ok"))

    def test_entity_presence_plural_acronyms_and_mixed_cjk_numerals(self) -> None:
        # Repeated hotword / term merged via pronoun coreference ("it") must pass.
        self.assertEqual(
            validate_translated_output(
                "我先在 Codex 里跑了一遍 API，切回 Codex 之后也没丢数据。",
                "I tested the API in Codex first, and switching back to it did not lose any data.",
                "English",
                extra_protected_terms=frozenset({"codex"}),
            ),
            (True, "ok"),
        )
        # Regular acronym plurals (APIs, HUDs, PRs) and hyphenated compounds (API-based) must pass.
        self.assertEqual(
            validate_translated_output(
                "我们检查了所有的 API、PR 和 HUD 状态，这些 API 响应很稳。",
                "We checked all APIs, PRs, and HUDs; the API-based responses are stable.",
                "English",
            ),
            (True, "ok"),
        )
        # 2-letter uppercase acronym PR must NOT falsely match ordinary lowercase English words ("is", "as").
        self.assertEqual(
            validate_translated_output(
                "请帮我看一下这个 PR。",
                "Please help me check as it is ready.",
                "English",
            ),
            (False, "lost_protected_token"),
        )
        # Spoken Chinese numeral ("一点五秒") alongside normalized Arabic unit ("650 ms") must pass,
        # while hallucinated/altered numbers or corrupted units must still reject.
        mixed_src = "把断句静音阈值从一点五秒调整到 650 ms。"
        self.assertEqual(
            validate_translated_output(
                mixed_src,
                "Adjust the silence threshold from 1.5 seconds to 650 milliseconds.",
                "English",
            ),
            (True, "ok"),
        )
        self.assertEqual(
            validate_translated_output(
                mixed_src,
                "Adjust the silence threshold from 2.5 seconds to 650 milliseconds.",
                "English",
            ),
            (False, "lost_protected_token"),
        )
        self.assertEqual(
            validate_translated_output(
                mixed_src,
                "Adjust the silence threshold from 1.5 seconds to 650 seconds.",
                "English",
            ),
            (False, "lost_protected_token"),
        )

    def test_de_morgan_shared_scope_negation_and_double_negative_affirmative(self) -> None:
        # Affirmative opening clause followed by 3 serial prohibitions under "avoid" or "do not".
        src_c1 = "我们先用已有日志建立可复现基线，暂时不要重构焦点切换模块，也不要增加关键词补丁，更不要盲目调阈值。"
        for valid_en in [
            "We'll first build a reproducible baseline from existing logs, and temporarily avoid reworking the focus module, adding keyword patches, or blindly tuning thresholds.",
            "Let's build a reproducible baseline from existing logs first, and do not refactor the focus module, add keyword patches, or blindly tune thresholds.",
        ]:
            self.assertEqual(validate_translated_output(src_c1, valid_en, "English"), (True, "ok"))

        # Temporal framing + "cannot ... nor/or ...".
        src_c2 = "我们在优化延迟的时候，既不能放宽安全守卫，也不能破坏同语种听写功能。"
        self.assertEqual(
            validate_translated_output(
                src_c2,
                "While optimizing latency, we cannot relax safety guards nor break same-language dictation.",
                "English",
            ),
            (True, "ok"),
        )

        # Double-negative affirmative ("并不是不能...") + 1 genuine prohibition.
        src_c3 = "并不是不能优化翻译延迟，而是不要为了速度牺牲准确性。"
        self.assertEqual(
            validate_translated_output(
                src_c3,
                "Translation latency can certainly be optimized, just don't sacrifice accuracy for speed.",
                "English",
            ),
            (True, "ok"),
        )

        # English multi-prohibition -> Chinese shared-scope "不要 A 或/和 B" passes,
        # while flipping the first prohibition to affirmative must still fail!
        en_src = "Do not delete the backup files, and do not modify the production config."
        self.assertEqual(
            validate_translated_output(
                en_src,
                "请不要删除备份文件或修改生产配置。",
                "Chinese",
                source_language="English",
            ),
            (True, "ok"),
        )
        self.assertEqual(
            validate_translated_output(
                en_src,
                "先删除备份文件，但不要修改生产配置。",
                "Chinese",
                source_language="English",
            ),
            (False, "lost_negation"),
        )

    def test_multi_sentence_bijection_catches_dropped_sentence_and_localizes_retry(self) -> None:
        three_sents = (
            "我今天先把数据库连接池的参数调大了一倍。"
            "压测的时候发现内存占用完全没有异常增长。"
            "明天上午我们就可以准备灰度发布了。"
        )
        # Dropping the middle sentence must be caught even though length ratio > 1.7x and EOS=True!
        dropped_mid = (
            "I doubled the database connection pool parameters today. "
            "Tomorrow morning we can prepare for the canary release."
        )
        self.assertEqual(validate_translated_output(three_sents, dropped_mid, "English"), (False, "truncated"))

        # Dropping an interrogative sentence in a 2-sentence utterance must also be caught.
        q_plus_decl = "你今天看后台的报错日志了吗？我已经把测试环境的服务先重启了一遍。"
        self.assertEqual(
            validate_translated_output(
                q_plus_decl,
                "I already restarted the test environment service once today.",
                "English",
            ),
            (False, "truncated"),
        )

        # Localized retry: when 2 of 3 sentences pass and only sentence 2 leaks CJK, ONLY sentence 2 is retried!
        pass1_with_local_leak = (
            "I doubled the database connection pool parameters today. "
            "During load testing we saw zero abnormal 内存 growth. "
            "Tomorrow morning we can prepare for the canary release."
        )
        polisher = OralPolisher(loader=lambda _: (object(), object()))
        cfg = AsrConfig(language="Chinese", output_language="English")
        with (
            patch.object(polisher, "_generate_translation", return_value=pass1_with_local_leak) as gen1,
            patch.object(
                polisher,
                "_generate_translation_repair",
                return_value="During load testing we saw zero abnormal memory growth.",
            ) as rep,
        ):
            res = polisher.process_final(three_sents, cfg)
        self.assertEqual(gen1.call_count, 1)
        self.assertEqual(rep.call_count, 1)
        self.assertEqual(rep.call_args.args[0], "压测的时候发现内存占用完全没有异常增长。")
        self.assertEqual(res.reason, "ok_retry")
        self.assertNotIn("内存", res.text)
        self.assertIn("connection pool", res.text)
        self.assertIn("canary release", res.text)
        self.assertIn("tr_ms=", res.translation_checks[0].log_fields("tr_"))
        self.assertIn("tr_retry_ms=", res.translation_checks[1].log_fields("tr_retry_"))

    def test_interruptible_speculative_prefetch_yields_to_resumed_live_speech(self) -> None:
        cfg = AsrConfig(
            sample_rate=100,
            input_block_seconds=0.1,
            language="Chinese",
            output_language="English",
            vad_min_utterance_seconds=0.2,
            vad_end_silence_seconds=1.0,
            final_trailing_silence_keep_seconds=0.30,
            speculative_final_prefetch_enabled=True,
            speculative_prefetch_silence_seconds=0.32,
            vad_rms_threshold=0.05,
        )

        class _NoopCallback:
            def on_partial(self, uid, text, ts): pass
            def on_final(self, uid, text, ts): pass
            def on_filtered(self, uid, text, reason, ts): pass
            def on_warning(self, m, c=""): pass
            def on_error(self, m): raise AssertionError(m)

        engine = PartialEngine(cfg, _NoopCallback())
        engine._model = object()
        engine._calibrated = True
        engine._active_threshold = 0.05
        engine.set_listening(True)

        aborted_flag = []

        class _InterruptiblePolisher:
            def process_final(self, text: str, c: AsrConfig, *, should_abort=None) -> PolishResult:
                # Simulate new voiced frame arriving in _audio_queue mid-translation!
                engine._audio_queue.put(AudioBlock(samples=np.ones(10, dtype=np.float32) * 0.5, captured_at=1.2))
                if callable(should_abort) and should_abort():
                    aborted_flag.append(True)
                    return PolishResult("", "aborted", "speculative_aborted", 25.0)
                return PolishResult("Translated text.", "translate_English", "ok", 400.0)

            def unload(self) -> None:
                pass

        class _StubSession:
            def decode(self, _blocks, _cfg, *, is_final=False, mutate_session=True):
                return StreamingStepResult("这是一段还在继续说的句子。", 0, 8, 0, 1, 30.0)

            def reset(self) -> None:
                pass

        engine._polisher = _InterruptiblePolisher()  # type: ignore[assignment]
        blocks = [AudioBlock(samples=np.ones(10, dtype=np.float32) * 0.5, captured_at=i * 0.1) for i in range(6)]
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

        self.assertEqual(aborted_flag, [True])
        self.assertIsNone(utterance.speculative_final)
        self.assertEqual(utterance.spec_aborted_count, 1)
        self.assertAlmostEqual(utterance.last_voice_at, 1.2)
        self.assertEqual(utterance.silence_run_seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
