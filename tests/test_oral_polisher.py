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
        for preserve in (
            "上线前请确保保留所有本地配置，千万别误删。",
            "他毕业后早就就业了，现在一直在做前端开发。",
            "这个问题我们回头讨论讨论，再测试测试接口延迟，你先考虑考虑。",
            "平时主要用 Docker、Nginx、Redis 什么什么的，也没怎么怎么样。",
            "把日志里的报错一个一个核对清楚，一步一步修掉。",
            "不要那个那个有用，我们只删掉旧的临时文件。",
            "给你这个这个更好用一点。",
            "就是就是，我也觉得这个方案最稳妥。",
            "这次另外另外两个人也要参加。",
            "请输出“然后然后”。",
        ):
            with self.subTest(preserve=preserve):
                self.assertEqual(clean_oral_rules(preserve), preserve)

    def test_clean_oral_rules_strips_zero_fp_closed_class_adjacent_stutters(self) -> None:
        self.assertEqual(
            clean_oral_rules("如果如果明天没事，然后然后把这个这个接口和这这个配置查一下。"),
            "如果明天没事，然后把这个接口和这个配置查一下。",
        )
        self.assertEqual(
            clean_oral_rules("但是但是那那个分支要先合并，或者或者先回退。"),
            "但是那个分支要先合并，或者先回退。",
        )

    def test_validate_polished_output_allows_unpunctuated_negation_stutter_and_opening_comma(self) -> None:
        for orig, cand in [
            ("如果明天上线前没没有发现问题，我们就按原计划发布。", "如果明天上线前没发现问题，我们就按原计划发布。"),
            ("你可以帮我保保留配置，不不要直接覆盖。", "你可以帮我保留配置，不要直接覆盖。"),
            ("今天没有没有收到报错弹窗。", "今天没有收到报错弹窗。"),
            ("当然你也可以从你的角度看这种顺稿是不是合理？", "当然，你也可以从你的角度看这种顺稿是不是合理？"),
            ("好的我们现在开始测试第二个场景。", "好的，我们现在开始测试第二个场景。"),
            ("这个版本现在还不能。发布到线上。", "这个版本现在还不能发布到线上。"),
            ("这件事情我觉得还不。够清楚。", "这件事情我觉得还不够清楚。"),
            (
                "这个方案，这个方案先保保留原来的配置，不不要直接覆盖。如果没如果没没没有如果没有报错，我们就就按照原来的计划发布。",
                "这个方案，先保留原来的配置，不要直接覆盖。如果没报错，我们就按照原来的计划发布。",
            ),
            ("好像它没有做做修改，你看一下日志。", "好像它没有做修改，你看一下日志。"),
            (
                "好像它没有做做我对我的这个这个内内容做什么什么相关的认认色的啊，你看一下日志。",
                "好像它没有做对我的这个内容做什么相关的认色的啊，你看一下日志。",
            ),
            ("没有把那个临时文件删掉。", "没有把临时文件删掉。"),
            ("那我们我们增加的这些规则和防护哈，有没有是把它破坏掉了？", "那我们增加的这些规则和防护，有没有把它破坏掉了？"),
            ("我没，我没看到这个弹窗。", "我没看到这个弹窗。"),
            ("千万别，千万别把本地配置删掉。", "千万别把本地配置删掉。"),
            ("延迟控制在五十毫秒以内。", "延迟控制在 50 毫秒以内。"),
            ("请等待三分钟再检查状态。", "请等待 3 分钟再检查状态。"),
            ("室外温度降到了零下五度。", "室外温度降到了 -5 度。"),
            ("这次成功率达到了百分之五十。", "这次成功率达到了 50%。"),
        ]:
            with self.subTest(allow=(orig, cand)):
                ok, reason = validate_polished_output(orig, cand)
                self.assertTrue(ok, f"unexpectedly rejected ({reason}): {orig} -> {cand}")

        for orig, bad, expected_reason in [
            ("不不要直接覆盖配置。", "直接覆盖配置。", "changed_negation"),
            ("今天没没有收到报错。", "今天收到了报错。", "changed_negation"),
            ("今天没收到告警通知。", "今天收到告警通知。", "changed_negation"),
            ("如果没如果没没没有如果没有报错，我们就按照原来的计划正式发布上线。", "如果报错，我们就按照原来的计划正式发布上线。", "changed_negation"),
            ("我不吃，我不喝，今天先休息。", "我不喝，今天先休息。", "changed_negation"),
            ("不要这个方案，请再核对一下。", "不要这里，请再核对一下。", "changed_negation"),
            ("不要删，改一下配置。", "删，不要改一下配置。", "changed_negation"),
            ("不要忘记删除测试账号。", "不要删除测试账号。", "changed_negation"),
            ("千万不要取消订阅服务。", "千万不要订阅服务。", "changed_negation"),
            ("不要停止监控告警。", "不要监控告警。", "changed_negation"),
            ("不开启自动删除功能。", "开启不自动删除功能。", "changed_negation"),
            ("我们不让管理员删除数据。", "我们让管理员不删除数据。", "changed_negation"),
            ("这个地方不得不改一下。", "这个地方得改一下。", "changed_negation"),
            ("延迟控制在五十毫秒以内。", "延迟控制在 50 秒以内。", "changed_number"),
            ("请等待三分钟再检查状态。", "请等待 3 小时再检查状态。", "changed_number"),
            ("室外温度降到了零下五度。", "室外温度降到了 5 度。", "changed_number"),
            ("这次成功率达到了百分之五十。", "这次成功率达到了 50 倍。", "changed_number"),
            ("现场大概来了十几个人。", "现场大概来了 10 个人。", "changed_number"),
            ("这台机器有 16GB 统一内存。", "这台机器有 18GB 统一内存。", "changed_number"),
            ("帮我查一下今天的日志。", "当然，帮我查一下今天的日志。", "meta_prefix"),
        ]:
            with self.subTest(reject=(orig, bad)):
                ok, reason = validate_polished_output(orig, bad)
                self.assertFalse(ok, f"unexpectedly accepted: {orig} -> {bad}")
                self.assertEqual(reason, expected_reason)

    def test_long_monologue_chunks_safely_with_fault_isolation_and_literal_protection(self) -> None:
        from asr.oral_polisher import _split_polish_segments

        # 1. Long quoted literal with internal sentence/comma punctuation is never split mid-literal.
        quoted = (
            "请原样输出“第一句包含句号。第二句包含逗号，第三句也是完整引用内容不要拆开”，"
            "然后把后面的配置文件和日志也一起检查一遍看看有没有异常报错。"
        )
        segs_quoted = _split_polish_segments(quoted)
        for seg in segs_quoted:
            self.assertEqual(seg.count("“"), seg.count("”"))

        # 2. Multi-sentence monologue: one rejected segment falls back locally without discarding sibling edits.
        long_text = (
            "你帮我看一下这个顺稿规则在查一下A P A或者是L M日志的时候是不是合理？"
            "他主要说是在顺什么东西，会有哪些规则去保保留或者是保持一种克制，不要把信息顺丢了。"
            "当然你也可以从你的角度告诉我怎么改进，或者就就严格按照顺稿规则来执行。"
        )
        prompts_seen: list[str] = []

        def fake_gen(_m, _t, *, prompt: str, **_kw):
            prompts_seen.append(prompt)
            self.assertTrue(prompt.startswith("<text>") and prompt.endswith("</text>"))
            inner = prompt[len("<text>"):-len("</text>")]
            if "A P A" in inner:
                return inner.replace("A P A", "A PA")  # triggers changed_identifier on seg 1 only
            return inner.replace("保保留", "保留").replace("就就", "就").replace("当然你", "当然，你")

        polisher = OralPolisher(
            loader=lambda _mid: (object(), _FakeTokenizer()),
            generator=fake_gen,
        )
        cfg = AsrConfig(oral_polish_enabled=True, oral_polish_min_chars=10)
        res = polisher.polish(long_text, cfg)
        self.assertEqual(len(prompts_seen), 3)
        self.assertEqual(res.mode, "llm")
        # Seg 1 safely fell back (A P A preserved), while Seg 2 & Seg 3 kept their cleanups!
        self.assertIn("A P A", res.text)
        self.assertIn("去保留", res.text)
        self.assertIn("当然，你也可以", res.text)
        self.assertIn("或者就严格", res.text)

        # 3. Preemption between segments aborts promptly before running remaining segments.
        calls = 0

        def abort_on_second() -> bool:
            return calls >= 1

        def count_gen(_m, _t, *, prompt: str, **_kw):
            nonlocal calls
            calls += 1
            return prompt[len("<text>"):-len("</text>")]

        polisher2 = OralPolisher(
            loader=lambda _mid: (object(), _FakeTokenizer()),
            generator=count_gen,
        )
        res_aborted = polisher2.polish(long_text, cfg, should_abort=abort_on_second)
        self.assertEqual(res_aborted.mode, "aborted")
        self.assertEqual(calls, 1)

        # 4. Segment starting with real user content like "输出：" must never be stripped as an LLM wrapper.
        with_output_prefix = (
            "我们今天先把整个服务的调用链路从头到尾梳理一遍，重点看网关和鉴权这两层的处理逻辑。"
            "输出：服务端返回的内容需要完整保留下来，后面排查问题的时候还要拿来逐条对照着看。"
        )
        polisher3 = OralPolisher(
            loader=lambda _mid: (object(), _FakeTokenizer()),
            generator=lambda _m, _t, *, prompt, **_kw: prompt[len("<text>"):-len("</text>")],
        )
        res_prefix = polisher3.polish(with_output_prefix, cfg)
        self.assertEqual(res_prefix.mode, "llm")
        self.assertEqual(res_prefix.text, with_output_prefix)
        self.assertIn("输出：服务端返回的内容", res_prefix.text)

    def test_guard_allows_disfluency_cleanup_and_punctuation_next_to_numbers(self) -> None:
        for orig, cand in [
            ("服务监听在端口8080然后再重启网关。", "服务监听在端口8080，然后再重启网关。"),
            ("这个版本号是3啊我们先灰度试试。", "这个版本号是3，我们先灰度试试。"),
            ("内存占用大概是200。左右还能接受。", "内存占用大概是200左右，还能接受。"),
            ("这个接口大概能到500呃还需要再压测一下。", "这个接口大概能到500，还需要再压测一下。"),
            ("超时时间设为五十，五十毫秒，然后重试三次。", "超时时间设为五十毫秒，重试三次。"),
            ("预算大概是三万元左右。", "预算大概是3万元左右。"),
            ("这个单价是三点五元一个。", "这个单价是3.5元一个。"),
            ("会议大概开了二十多分钟吧。", "会议大概开了20多分钟。"),
            ("这个功能不要那个默认开启。", "这个功能不要默认开启。"),
            ("我们我们不让，不让那个管理员去删除数据。", "我们不让那个管理员去删除数据。"),
            ("上线期间不要停止，停止那个监控告警。", "上线期间不要停止那个监控告警。"),
        ]:
            with self.subTest(allow=(orig, cand)):
                self.assertEqual(validate_polished_output(orig, cand), (True, "ok"))

    def test_guard_blocks_dropped_content_and_changed_quantities(self) -> None:
        for orig, bad in [
            ("他行不行不行就换人来做。", "他行不行就换人来做。"),
            ("能不能不删这个配置文件。", "能不删这个配置文件。"),
            ("能不能帮我看一下日志。", "不能帮我看一下日志。"),
            ("这个方案目前还没落实到位。", "这个方案目前还落实到位。"),
            ("这个月我们还没收费给客户。", "这个月我们还收费给客户。"),
            ("请不要先删除再备份数据。", "请不要先备份数据。"),
            ("接口超时时间设为五十毫秒就行。", "接口超时时间设为五十秒就行。"),
            ("这个单价是三点五元一个。", "这个单价是5元一个。"),
            ("这次一共转账三千元给供应商。", "这次一共转账五千元给供应商。"),
            ("第一步备份然后第二步删除。", "第二步备份然后第一步删除。"),
            ("先把前100条数据导出来嗯然后发给我。", "先把前100条数据导出来。"),
        ]:
            with self.subTest(reject=(orig, bad)):
                ok, reason = validate_polished_output(orig, bad)
                self.assertFalse(ok, f"unexpectedly accepted: {orig} -> {bad}")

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
