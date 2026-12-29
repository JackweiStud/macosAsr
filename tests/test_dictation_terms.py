"""Production dictation safety. Assert the route, model input and result separately."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock

from asr.config import AsrConfig
from asr.oral_polisher import OralPolisher, clean_oral_rules
from asr_daemon.session import SessionController


class PolishSafetyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AsrConfig(oral_polish_enabled=True, system_prompt="当前窗口：Codex - macosAsr")
        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = lambda messages, **kw: messages[-1]["content"]
        self.loader = Mock(return_value=(object(), tokenizer))
        self.generate = Mock()
        self.polisher = OralPolisher(loader=self.loader, generator=self.generate)

    def test_no_phonetic_import_even_after_using_polisher(self):
        code = """
import sys
from asr_daemon.session import SessionController
from asr.oral_polisher import OralPolisher
from asr.config import AsrConfig
assert 'pypinyin' not in sys.modules
for enabled in (False, True):
    OralPolisher(resolve_model=lambda _: None).process_final(
        '请在分支里保留变量记者Hub。', AsrConfig(oral_polish_enabled=enabled))
assert 'pypinyin' not in sys.modules
"""
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_short_gate_precedes_any_expansion(self):
        self.cfg.system_prompt = "常用术语：Redis, GitHub, 端到端时延"
        for raw in ("推到远端基特Hub", "推送到远端吉特哈不", "容器里装了锐迪思", "请跑一下端到端实验。"):
            with self.subTest(raw=raw):
                r = self.polisher.process_final(raw, self.cfg)
                self.assertEqual((r.text, r.mode, r.reason), (raw, "rules_only", "short_utterance"))
        self.loader.assert_not_called()
        self.generate.assert_not_called()

    def test_clean_source_is_sent_once_and_used_on_failure(self):
        raw = "嗯，请在分支里保留变量记者Hub。"
        source = raw[2:]
        self.generate.return_value = source
        r = self.polisher.process_final(raw, self.cfg)
        self.generate.assert_called_once()
        self.assertEqual(self.generate.call_args.kwargs["prompt"], f"<text>{source}</text>")
        self.assertEqual((r.text, r.mode, r.reason), (source, "llm", "ok"))
        self.generate.side_effect = RuntimeError("simulated")
        with self.assertLogs('asr.oral_polisher', level='ERROR'):
            r = self.polisher.process_final(raw, self.cfg)
        self.assertEqual((r.text, r.reason), (source, "generate_error"))
        self.generate.side_effect = None
        self.generate.return_value = "嗯。"
        with self.assertLogs('asr.oral_polisher', level='WARNING'):
            r = self.polisher.process_final(raw, self.cfg)
        self.assertEqual((r.text, r.reason), (source, "rejected:truncated"))

    def test_review_preservation_cases_with_model_unavailable(self):
        p = OralPolisher(resolve_model=lambda _: None)
        path = Path(__file__).with_name("fixtures") / "term_cases.jsonl"
        for line in path.read_text().splitlines():
            case = json.loads(line)
            if case["split"] != "regression":
                continue
            raw = case["text"]
            with self.subTest(raw=raw):
                self.cfg.system_prompt = "常用术语：" + ", ".join(case["terms"])
                r = p.process_final(raw, self.cfg)
                self.assertEqual(r.text, raw)
                self.assertIn(r.reason, ("model_unavailable", "short_utterance"))

    def test_rejects_unsupported_changes_even_without_topic(self):
        self.cfg.oral_polish_min_chars = 1
        for raw, changed in [
            ("不要执行 Foo 的命令。", "执行 Foo 的命令。"),
            ("不要启动服务，关闭监控。", "启动服务，不要关闭监控。"),
            ("请保留端口8080和Foo。", "请保留端口8080和foo。"),
            ("请把端口设置为8080。", "请把端口设置为80801。"),
            ("请把增益改为-20 dB。", "请把增益改为20 dB。"),
            ("请确认变量foo_基特Hub。", "请确认变量foo_GitHub。"),
            ("请在分支里保留变量记者Hub。", "请在分支里保留变量GitHub。"),
            ("请输出“后台认知”这个词。", "请输出“后台日志”这个词。"),
            ("运行 pytest -k 记者Hub", "运行 pytest -k GitHub"),
            ("用 python3 -m test --count 2", "用 python3 -m test --count 3"),
            ("输入 `docker run -it demo`。", "输入 `docker run it demo`。"),
            ("检查 /tmp/aa/b 的权限。", "检查 /tmp/aa-b 的权限。"),
            ("你在终端里跑一下 git status 看看改动。", "你在终端里跑一下 git push 看看改动。"),
            ("字段名为事物隔离，请不要改。", "字段名为事务隔离，请不要改。"),
            ("不要那个方案，要这个方案。", "不要这个方案，要这个方案。"),
            ("今天我们先用 Git，再看 Redis 的配置。", "今天我们先用 Redis 的配置。"),
            ("请先测试一下这个接口。", "请先测试一下这个接口。主干"),
        ]:
            for prompt in ("", "当前窗口：Codex"):
                with self.subTest(text=raw, prompt=prompt):
                    self.cfg.system_prompt = prompt
                    self.generate.return_value = changed
                    r = self.polisher.process_final(raw, self.cfg)
                    self.assertEqual((r.text, r.mode), (raw, "fallback_rules"))
                    self.assertTrue(r.reason.startswith("rejected:"))

    def test_allow_self_repairs_and_repeated_names(self):
        self.cfg.system_prompt = "常用术语：FastAPI, PostgreSQL, Qwen, WebSocket\n当前窗口：Codex - macosAsr"
        for raw, revised in [
            ("这个报错，不对，这个日志我们再看一下。", "这个日志我们再看一下。"),
            ("不，不要把代码推送到远端。", "不要把代码推送到远端。"),
            ("不要，那个，不要改那个配置。", "不要改那个配置。"),
            ("别人，那个，别人已经修好了。", "别人已经修好了。"),
            ("这个方案能把延迟降下来，对不对。", "这个方案能把延迟降下来，对不对？"),
            ("你看这个方法到底行不行。", "你看这个方法到底行不行？"),
            ("你们今天把这个问题查出来没有。", "你们今天把这个问题查出来没有？"),
            ("你们当时是不是。查不出来原因？", "你们当时是不是查不出来原因？"),
            ("你帮我看看这个报错属于什么级别。", "你帮我看看这个报错属于什么级别？"),
            ("端口 8080 不要，那个，冲突了。", "端口 8080 不要冲突了。"),
            ("这个接口不能，那个，直接对外暴露。", "这个接口不能直接对外暴露。"),
            ("这个变量名那个太长了，我们改短一点吧。", "这个变量名太长了，我们改短一点吧。"),
            ("这个文件名。怎么这么奇怪啊？", "这个文件名怎么这么奇怪啊？"),
            ("你在终端里跑一下 git status 那个看看有没有改动。", "你在终端里跑一下 git status 看看有没有改动。"),
            ("先用 Git，先用 GitHub 托管代码仓库。", "先用 GitHub 托管代码仓库。"),
            ("今天我们先用 Git，先用 GitHub 托管代码仓库。", "今天我们先用 GitHub 托管代码仓库。"),
            ("你可以先用 Git。你可以先用 GitHub 来托管。", "你可以先用 GitHub 来托管。"),
            ("看下 Codex 的，看下 Codex 的后台报错。", "看下 Codex 的后台报错。"),
            ("今天看下 Codex 的，看下 Codex 的后台报错。", "今天看下 Codex 的后台报错。"),
            ("把代码推送到远端的 github 仓库。", "把代码推送到远端的 GitHub 仓库。"),
            ("我们今天把 fastapi 和 postgresql 的配置核对一遍。", "我们今天把 FastAPI 和 PostgreSQL 的配置核对一遍。"),
            ("先测试一下 qwen 模型的推理延迟。", "先测试一下 Qwen 模型的推理延迟。"),
        ]:
            with self.subTest(text=raw):
                self.generate.return_value = revised
                r = self.polisher.process_final(raw, self.cfg)
                self.assertEqual((r.text, r.mode, r.reason), (revised, "llm", "ok"))

    def test_literal_survives_rule_cleaning(self):
        for text in ('请输出“哈哈，哈哈”。', '请保留 `printf "A  B"`。', '记下字符串"嗯，啊，行"。'):
            self.assertEqual(clean_oral_rules(text), text)


class DynamicContextTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AsrConfig(oral_polish_enabled=True, system_prompt="常用术语：FastAPI")
        self.session = SessionController(Mock(), self.cfg, Mock())

    def test_history_is_bounded_and_scoped_to_session(self):
        self.session.start_session(session_context="当前窗口：macosAsr")
        self.assertIn("Silero", self.cfg.system_prompt)
        self.session.on_final(1, "下行波束赋形", 1.0)
        for uid in (2, 3):
            self.session.on_final(uid, "继续看一下。", 1.0)
        self.assertIn("ISAC", self.cfg.system_prompt)
        self.assertNotIn("下行波束赋形", self.cfg.system_prompt)
        self.assertNotIn("Silero", self.cfg.system_prompt)
        self.session.on_final(4, "再试一下。", 1.0)
        self.assertNotIn("ISAC", self.cfg.system_prompt)
        self.session.stop_session()
        self.assertEqual(self.cfg.system_prompt, "常用术语：FastAPI")

    def test_disabled_history_and_discard(self):
        sid = self.session.start_session()
        self.session.on_final(1, "这是信道估计。", 1.0)
        self.assertIn("ISAC", self.cfg.system_prompt)
        self.session.discard_utterance(sid, 1.5)
        self.assertEqual(self.cfg.system_prompt, "常用术语：FastAPI")
        self.cfg.previous_final_context_enabled = False
        self.session.on_final(2, "测试信道估计", 2.0)
        self.assertEqual(self.cfg.system_prompt, "常用术语：FastAPI")

    def test_topics_require_evidence_and_are_bounded(self):
        from asr.dictation_terms import topic_terms
        for text in ("16GB 内存", "容量256G的", "加5g就够了", "演出后台", "经济下行",
                     "上行电梯", "空口无凭", "通过 WebSocket 推送异步消息。", "mycodexword"):
            with self.subTest(text=text):
                self.assertFalse(topic_terms(text))
        for text in ("测试 5G/6G", "信道估计", "T-MIMO"):
            self.assertIn("ISAC", topic_terms(text))
        mixed = topic_terms("请把 macosAsr 代码推送到 GitHub 分支。")
        self.assertIn("GitHub", mixed)
        self.assertIn("macosAsr", mixed)
        self.assertLessEqual(len(mixed), 8)

    def test_cursor_not_used_as_window_topic(self):
        self.session.start_session(session_context="当前窗口：Mail；光标前文：GitHub 仓库 macosAsr")
        self.assertIn("光标前文：GitHub", self.cfg.system_prompt)
        self.assertNotIn("Silero", self.cfg.system_prompt)
        self.assertNotIn("GitLab", self.cfg.system_prompt)

    def test_mixed_separators_single_line_and_echo(self):
        from asr.asr_core import is_prompt_echo_hallucination
        self.session.update_base_context("常用术语：FastAPI，GitHub、日志；gitHub\n场景：研发")
        self.session.start_session(session_context="当前窗口：macosAsr")
        prompt = self.cfg.system_prompt
        self.assertEqual(prompt.count("常用术语："), 1)
        self.assertEqual(prompt.lower().count("github"), 1)
        self.assertEqual(prompt.count("日志"), 1)
        self.assertIn("场景：研发", prompt)
        self.assertTrue(is_prompt_echo_hallucination("常用术语：macosAsr, Silero", prompt, 5.0))
        self.assertTrue(is_prompt_echo_hallucination("常用术语：macosAsr。", prompt, 5.0))
        self.assertTrue(is_prompt_echo_hallucination("常用术语：Silero CoreAudio", prompt, 5.0))
        self.assertTrue(
            is_prompt_echo_hallucination("常用术语：REST API。", "常用术语：FastAPI, REST API", 5.0)
        )
        self.assertFalse(is_prompt_echo_hallucination("我们检查一下 Silero", prompt, 5.0))

    def test_incremental_and_full_settings_updates(self):
        from asr_daemon.server import DaemonServer
        server = DaemonServer(Path("unused.sock"), self.cfg, skip_model=True)
        server._session = self.session
        self.session.start_session(session_context="当前窗口：macosAsr")
        self.session.on_final(1, "测试信道估计", 1.0)
        for extra in ({}, {"custom_hotwords": "FastAPI"}):
            server._apply_config_update(dict(output_language="English", **extra))
            self.assertNotIn("ISAC", self.cfg.system_prompt)
            self.assertNotIn("Silero", self.cfg.system_prompt)
            server._apply_config_update(dict(language="English", **extra))
            self.assertNotIn("前文：测试信道估计", self.cfg.system_prompt)
            self.assertNotIn("Silero", self.cfg.system_prompt)
            self.session.on_final(2, "English history", 2.0)
            server._apply_config_update(dict(language="Chinese", output_language="Chinese", **extra))
            self.assertNotIn("English history", self.cfg.system_prompt)
            self.assertIn("Silero", self.cfg.system_prompt)
            self.assertEqual(self.cfg.system_prompt.count("常用术语："), 1)


class FinalPathTests(unittest.TestCase):
    def make_engine(self):
        from asr.asr_core import AudioBlock
        from asr.partial_engine import PartialEngine, _UtteranceState
        import numpy as np

        cfg = AsrConfig(oral_polish_enabled=True, final_audio_trim_enabled=False,
                        output_language="Chinese", vad_rms_threshold=0.01)
        engine = PartialEngine(cfg, Mock())
        engine._model = object()
        engine._polisher = OralPolisher(loader=Mock(side_effect=AssertionError("unexpected model load")))
        audio = AudioBlock(np.ones(16000, dtype=np.float32), 0.0)
        u = _UtteranceState(1, [audio], 0., 0., 0., silence_run_seconds=0.6, streaming_session=Mock())
        engine._utterance = u
        return engine, u

    def test_short_utterance_live_and_prefetch_do_not_trigger_model_or_hud(self):
        from asr.streaming_decoder import StreamingStepResult
        from unittest.mock import patch

        for prefetch in (False, True):
            with self.subTest(prefetch=prefetch):
                engine, u = self.make_engine()
                source = "嗯，推到远端基特Hub。"
                u.streaming_session.decode.return_value = StreamingStepResult(source, 0, 0, 0, 0, 0)
                with patch.object(engine, "_use_native_streaming", return_value=True):
                    if prefetch:
                        engine._prefetch_speculative_final(u)
                        self.assertEqual(u.speculative_final.polish_result.reason, "short_utterance")
                    engine._finalize_utterance(u)
                self.assertEqual(engine._callback.on_final.call_args.args[1], "推到远端基特Hub。")
                engine._callback.on_polishing.assert_not_called()
                engine._polisher._loader.assert_not_called()
                u.streaming_session.decode.assert_called_once()

    def test_switch_during_prefetch_does_not_reuse_previous_input_language(self):
        from asr.streaming_decoder import StreamingStepResult
        from unittest.mock import patch

        engine, u = self.make_engine()
        engine._config.oral_polish_enabled = False

        def switch(*args, **kw):
            engine._config.language = "English"
            return StreamingStepResult("旧的中文", 0, 0, 0, 0, 0)

        u.streaming_session.decode.side_effect = switch
        engine._prefetch_speculative_final(u)
        self.assertIsNone(u.speculative_final)
        engine._callback.on_partial.assert_not_called()
        engine._polisher = Mock()
        from asr.oral_polisher import PolishResult
        engine._polisher.process_final.return_value = PolishResult("新的中文", "translate_Chinese", "ok", 1)
        with (patch.object(engine, "_use_native_streaming", return_value=False),
              patch("asr.partial_engine.generate_utterance_text", return_value="English source") as decode):
            engine._finalize_utterance(u)
        decode.assert_called_once()
        self.assertEqual(engine._polisher.process_final.call_args.args[0], "English source")
        self.assertEqual(engine._callback.on_final.call_args.args[1], "新的中文")
