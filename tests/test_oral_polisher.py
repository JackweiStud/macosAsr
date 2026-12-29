from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from asr.asr_core import AudioBlock
from asr.config import AsrConfig
from asr.oral_polisher import (
    OralPolisher,
    PolishResult,
    clean_oral_rules,
    validate_polished_output,
)
from asr.partial_engine import PartialEngine, _UtteranceState


class _FakeTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        return messages[-1]["content"]


class OralPolisherRuleAndGuardrailTests(unittest.TestCase):
    def test_clean_oral_rules_strips_standalone_fillers_and_punctuated_stutters(self) -> None:
        raw = "啊，默认关闭。第二个A选项热词的话，嗯，你可以。呃，当然支持用户进行修改、增删、增删。"
        self.assertEqual(
            clean_oral_rules(raw),
            "默认关闭。第二个A选项热词的话，你可以。当然支持用户进行修改、增删。",
        )

    def test_clean_oral_rules_preserves_normal_reduplication_and_clean_text(self) -> None:
        clean = "我们好好看看 FastAPI 和 PostgreSQL，谢谢。"
        self.assertEqual(clean_oral_rules(clean), clean)

    def test_validate_polished_output_blocks_truncation_expansion_and_lost_terms(self) -> None:
        orig = "你是怎么能？解决的，首先是识别到这些问题的，然后再一一解决。最关键是怎么把这些问题识别出来的？"
        ok, reason = validate_polished_output(orig, "你是怎么解决的？我怎么解决的？")
        self.assertFalse(ok)
        self.assertEqual(reason, "truncated")

        ok_exp, reason_exp = validate_polished_output(
            "这个问题是不是已经彻底解决了？",
            "这个问题已经通过四项核心突破彻底解决了，你可以直接开始测试验证体验效果如何。",
        )
        self.assertFalse(ok_exp)
        self.assertEqual(reason_exp, "expanded")

        ok_term, reason_term = validate_polished_output(
            "启动 FastAPI 服务连接 PostgreSQL 数据库，端口 5432。",
            "启动接口服务连接数据库，端口 5432。",
        )
        self.assertFalse(ok_term)
        self.assertEqual(reason_term, "lost_protected_token")

        ok_meta, reason_meta = validate_polished_output(
            "帮我把这个分支合并到 main。",
            "好的，帮我把这个分支合并到 main。",
        )
        self.assertFalse(ok_meta)
        self.assertEqual(reason_meta, "meta_prefix")

    def test_validate_polished_output_accepts_good_self_repair_and_punctuation_polish(self) -> None:
        orig = "这两项表达，这两项修改，达到了如此好的效果吗？"
        cand = "这两项修改达到了如此好的效果吗？"
        ok, reason = validate_polished_output(orig, cand)
        self.assertTrue(ok, reason)

    def test_validate_polished_output_handles_mei_meiyou_cjk_arabic_numbers_and_core_acronyms(self) -> None:
        # 1. `没` <-> `没有` equivalence passes, while dropping `没` is strictly blocked.
        for orig, cand in [
            ("我就没重启，现在直接在说话。", "我就没有重启，现在直接在说话。"),
            ("我没有看到这个弹窗或者重连。", "我没看到这个弹窗或者重连。"),
            ("没，没有发现任何报错。", "没有发现任何报错。"),
            ("这个不能呃直接改，先查一下。", "这个不能直接改，先查一下。"),
            # 2. Natural CJK <-> Arabic integer and spoken range equivalents pass.
            ("等十秒再试一下吧。", "等 10 秒再试一下吧。"),
            ("等 20 秒再拿起来试试。", "等二十秒再拿起来试试。"),
            ("我们刚才试了三个地方。", "我们刚才试了 3 个地方。"),
            ("项目在本地运行了一两天。", "项目在本地运行了 1-2 天。"),
            ("频率范围为 10-20 MHz。", "频率范围为 10 到 20 MHz。"),
            # 3. Core technical abbreviations casing normalization passes.
            ("你把 app 重启过了是吧，顺便查一下 api 和 llm 日志。", "你把 App 重启过了是吧，顺便查一下 API 和 LLM 日志。"),
        ]:
            with self.subTest(allow=(orig, cand)):
                ok, reason = validate_polished_output(orig, cand)
                self.assertTrue(ok, f"unexpectedly rejected ({reason}): {orig} -> {cand}")

        # Negative guardrails: real negation drops, number edits, and non-brand identifier case edits stay blocked.
        for orig, bad, expected_reason in [
            ("我就没重启，现在直接在说话。", "我就重启了，现在直接在说话。", "changed_negation"),
            ("项目在本地运行了一两天。", "项目在本地运行了 1-3 天。", "changed_number"),
            ("等十秒再试一下吧。", "等 20 秒再试一下吧。", "changed_number"),
            ("等 20 秒再拿起来试试。", "等三十秒再拿起来试试。", "changed_number"),
            ("请把增益改为-20 dB。", "请把增益改为20 dB。", "changed_number"),
            ("请把端口设置为8080。", "请把端口设置为80801。", "changed_number"),
            ("请保留端口8080和Foo。", "请保留端口8080和foo。", "changed_identifier"),
            ("带宽 10、100。", "带宽 100。", "changed_number"),
            ("今天把问题修好了。", "今天把 2 个问题修好了。", "changed_number"),
        ]:
            with self.subTest(reject=(orig, bad)):
                ok, reason = validate_polished_output(orig, bad)
                self.assertFalse(ok, f"unexpectedly accepted: {orig} -> {bad}")
                self.assertEqual(reason, expected_reason)

    def test_chinese_polish_honors_should_abort_for_live_speech_preemption(self) -> None:
        calls = 0

        def fake_gen(_m, _t, **_kw):
            nonlocal calls
            calls += 1
            return "不会执行到这里。"

        polisher = OralPolisher(
            loader=lambda _mid: (object(), _FakeTokenizer()),
            generator=fake_gen,
        )
        cfg = AsrConfig(oral_polish_enabled=True, oral_polish_min_chars=10)
        res = polisher.process_final(
            "这是一段超过十个字的长口语测试句子，在预取期间用户立刻开口续说了。",
            cfg,
            should_abort=lambda: True,
        )
        self.assertEqual(res.mode, "aborted")
        self.assertEqual(res.reason, "aborted")
        self.assertEqual(res.text, "")
        self.assertEqual(calls, 0)

    def test_text_injector_unifies_web_editor_detection_in_capture_focused_target(self) -> None:
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        src = (root / "MacApp/macosAsrApp/TextInjector.swift").read_text()
        self.assertIn("static func isWebEditorElement(", src)
        self.assertIn("AXDOMClassList", src)
        self.assertIn("for _ in 0..<64", src)
        self.assertIn("!InjectionTargetToken.isWebEditorElement(axElement, role: role)", src)

    def test_polisher_disabled_and_short_utterance_never_load_llm(self) -> None:
        loads = 0

        def fake_loader(_model_id: str):
            nonlocal loads
            loads += 1
            return object(), _FakeTokenizer()

        polisher = OralPolisher(loader=fake_loader)
        disabled = polisher.polish("啊，默认关闭。", AsrConfig(oral_polish_enabled=False))
        self.assertEqual(disabled.mode, "disabled")
        self.assertEqual(disabled.text, "啊，默认关闭。")
        self.assertEqual(loads, 0)

        short = polisher.polish("啊，好的，没问题。", AsrConfig(oral_polish_enabled=True, oral_polish_min_chars=10))
        self.assertEqual(short.mode, "rules_only")
        self.assertEqual(short.text, "好的，没问题。")
        self.assertEqual(loads, 0)

    def test_polisher_applies_llm_and_falls_back_to_rules_on_guardrail_rejection(self) -> None:
        responses = iter([
            "这两项修改达到了如此好的效果吗？",
            "你是怎么解决的？",
        ])
        polisher = OralPolisher(
            loader=lambda _mid: (object(), _FakeTokenizer()),
            generator=lambda _m, _t, **_kw: next(responses),
        )
        cfg = AsrConfig(oral_polish_enabled=True, oral_polish_min_chars=10)

        res1 = polisher.polish("这两项表达，这两项修改，达到了如此好的效果吗？", cfg)
        self.assertEqual(res1.mode, "llm")
        self.assertEqual(res1.text, "这两项修改达到了如此好的效果吗？")
        self.assertTrue(polisher.is_loaded)

        res2 = polisher.polish(
            "嗯，你是怎么能解决的，首先是识别到这些问题的，然后再一一解决，最关键是怎么把这些问题识别出来的？",
            cfg,
        )
        self.assertEqual(res2.mode, "fallback_rules")
        self.assertEqual(res2.reason, "rejected:truncated")
        self.assertIn("最关键是怎么把这些问题识别出来的", res2.text)

        polisher.unload()
        self.assertFalse(polisher.is_loaded)


class PartialEngineOralPolishIntegrationTests(unittest.TestCase):
    def test_finalize_invokes_polisher_only_when_enabled_and_unload_runs_on_toggle_off(self) -> None:
        events: list[tuple[str, str]] = []

        class _CB:
            def on_partial(self, _u, _t, _s): pass
            def on_final(self, _u, t, _s): events.append(("final", t))
            def on_filtered(self, _u, _t, r, _s): events.append(("filtered", r))
            def on_warning(self, _m, _c): pass
            def on_error(self, m): raise AssertionError(m)

        cfg = AsrConfig(
            sample_rate=10,
            vad_min_utterance_seconds=0.1,
            final_audio_trim_enabled=False,
            filter_fillers=False,
            min_final_chars=1,
            oral_polish_enabled=True,
        )
        engine = PartialEngine(cfg, _CB())
        engine._model = object()

        unloaded = []
        preloaded = []

        class _StubPolisher:
            def polish(self, text: str, _cfg: AsrConfig) -> PolishResult:
                return PolishResult(text="这两项修改达到了如此好的效果吗？", mode="llm", reason="ok", elapsed_ms=120.0)

            def preload_if_cached(self, model_id: str) -> bool:
                preloaded.append(model_id)
                return True

            def unload(self) -> None:
                unloaded.append(True)

        engine._polisher = _StubPolisher()  # type: ignore[assignment]
        utterance = _UtteranceState(
            utterance_id=1,
            blocks=[AudioBlock(samples=np.ones(2, dtype=np.float32), captured_at=0.0)],
            started_at=0.0,
            last_voice_at=0.0,
            speech_started_at=0.0,
            silence_run_seconds=0.1,
        )

        with (
            self.assertLogs("asr.partial_engine", level="INFO") as logs,
            patch("asr.partial_engine.generate_utterance_text", return_value="这两项表达，这两项修改，达到了如此好的效果吗？"),
        ):
            engine._finalize_utterance(utterance, reason="silence")

        self.assertEqual(events, [("final", "这两项修改达到了如此好的效果吗？")])
        self.assertIn("polish=llm(ok,120ms)", "\n".join(logs.output))

        engine.set_oral_polish_enabled(False)
        engine._drain_control_queue()
        self.assertFalse(cfg.oral_polish_enabled)
        self.assertEqual(unloaded, [True])

        engine.set_oral_polish_enabled(True)
        engine._drain_control_queue()
        self.assertTrue(cfg.oral_polish_enabled)
        self.assertEqual(preloaded, [cfg.oral_polish_model])


if __name__ == "__main__":
    unittest.main()
