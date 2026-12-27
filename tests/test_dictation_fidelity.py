"""Regression coverage for short audio, protected dictation and sealed windows."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from asr.asr_core import AudioBlock
from asr.config import AsrConfig
from asr.oral_polisher import OralPolisher, PolishResult, clean_oral_rules, validate_translated_output
from asr.partial_engine import PartialEngine, _SpeculativeFinal, _UtteranceState
from asr.streaming_decoder import Qwen3StreamingSession, StreamingStepResult, _IncrementalWhisperMel
from asr.transcript import RollingTranscript


class ShortAudioTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.filters = rng.random((201, 128), dtype=np.float32)
        self.blocks = [AudioBlock(rng.random(320, dtype=np.float32), i * .02) for i in range(80)]

    def test_padded_growth_trim_and_resume_match_full_recomputation(self):
        live = _IncrementalWhisperMel(self.filters)
        for count in (30, 31, 45, 50, 55, 65, 41, 42, 70):
            with self.subTest(blocks=count):
                samples = self.blocks[:count]
                ref = _IncrementalWhisperMel(self.filters)
                actual = live.compute_slice_and_total(samples, 16000)
                expected = ref.compute_slice_and_total(samples, 16000)
                np.testing.assert_allclose(actual[0], expected[0], atol=1e-4)
                self.assertEqual(actual[2], expected[2])

    def test_tail_cache_requires_same_real_audio_for_final_and_prefetch(self):
        try:
            import mlx.core as mx
        except (ImportError, RuntimeError) as exc:
            self.skipTest(str(exc))

        class StopBeforeTextDecode(Exception):
            pass

        encoder = Mock(return_value=mx.zeros((4, 8)))
        model = SimpleNamespace(
            _feature_extractor=SimpleNamespace(mel_filters=self.filters, n_fft=400, hop_length=160),
            _tokenizer=object(), config=SimpleNamespace(audio_config=SimpleNamespace(n_window_infer=800)),
            get_audio_features=encoder, _build_prompt=Mock(side_effect=StopBeforeTextDecode),
        )
        for mutate in (False, True):
            for count in (30, 45, 50, 55):
                with self.subTest(mutate=mutate, count=count):
                    encoder.reset_mock()
                    session = Qwen3StreamingSession(model)
                    with self.assertRaises(StopBeforeTextDecode):
                        session.decode(self.blocks[:30], AsrConfig())
                    with self.assertRaises(StopBeforeTextDecode):
                        session.decode(self.blocks[:count], AsrConfig(), is_final=True, mutate_session=mutate)
                    self.assertEqual(encoder.call_count, 1 if count == 30 else 2)
                    received = np.asarray(encoder.call_args.args[0])
                    with self.assertRaises(StopBeforeTextDecode):
                        Qwen3StreamingSession(model).decode(self.blocks[:count], AsrConfig(), is_final=True)
                    np.testing.assert_allclose(received, np.asarray(encoder.call_args.args[0]), atol=1e-4)


class ProtectedTextTests(unittest.TestCase):
    def test_lists_survive_both_rules_and_unavailable_model(self):
        p = OralPolisher(resolve_model=lambda _: None)
        for text in ("带宽 10、100。", "三档带宽分别为 10、100、1000 MHz。", "两次为 30、30。",
                     "同时支持 5G、5G-A 和 6G。", "API、APIv2。", "北京、北京东站。", "十次、十次。"):
            with self.subTest(text=text):
                self.assertEqual(clean_oral_rules(text), text)
                for limit in (1, 100):
                    cfg = AsrConfig(oral_polish_enabled=True, oral_polish_min_chars=limit)
                    self.assertEqual(p.process_final(text, cfg).text, text)
        self.assertEqual(clean_oral_rules("嗯，支持增删、增删。"), "支持增删。")
        self.assertEqual(clean_oral_rules("please, please send it"), "please send it")
        self.assertEqual(clean_oral_rules("API APIv2"), "API APIv2")

    def test_negation_distinguishes_idioms_from_prohibitions(self):
        for source, candidate in [
            ("这个不要紧。", "That's fine."),
            ("这可不得了。", "This is serious."),
            ("这个必不可少。", "This is essential."),
            ("你是不是不能来？", "Are you unable to come?"),
            ("不要紧，但不要删除。", "It's fine, but don't delete it."),
        ]:
            with self.subTest(source=source):
                self.assertEqual(validate_translated_output(source, candidate, "English"), (True, "ok"))
        for source, candidate in [
            ("不要紧，但不要删除。", "It's fine, delete it."),
            ("不要紧张。", "Be nervous."),
            ("不得了解机密。", "Find out the secret."),
            ("备份必不可少，不能删。", "Backups are essential, delete them."),
        ]:
            with self.subTest(source=source):
                self.assertEqual(validate_translated_output(source, candidate, "English"), (False, "lost_negation"))

    def test_translation_preserves_numbers_terms_units_and_prohibitions(self):
        for source, bad in [
            ("带宽 10 MHz。", "Bandwidth 100 MHz."), ("带宽 10 MHz。", "Bandwidth 10 kHz."),
            ("设置为 1.5。", "Set it to 15."), ("增益 -20 dB。", "Gain 20 dB."),
            ("误差 5%。", "Error 5."), ("两次为 30、30。", "The two readings are 30."),
            ("上行 30，下行 60。", "Uplink 60, downlink 30."), ("支持 5G、5G-A。", "Supports 5G-A."),
            ("API、APIv2。", "Only APIv2."), ("请不要删除旧配置。", "Please delete the old configuration."),
            ("此项不能关闭。", "You can turn this off."),
            ("上行 2，下行 30。", "Uplink 30, downlink two."),
            ("传输 10 MB 数据。", "Transfer 10 Mb of data."),
            ("容差 10±0.5 dB。", "Tolerance 10 0.5 dB."),
            ("容差 ±5%。", "Tolerance 5%."),
            ("速度 ≥ 10 Mbps。", "Speed < 10 Mbps."),
            ("频率范围为 10-20 MHz。", "Frequency range 10 and 20 MHz."),
        ]:
            with self.subTest(bad=bad):
                self.assertFalse(validate_translated_output(source, bad, "English")[0])
        src = "Please send the report tomorrow."
        self.assertFalse(validate_translated_output(src, src, "French", source_language="English")[0])
        self.assertFalse(validate_translated_output(
            "Ne supprimez pas l’ancien profil.", "Delete the old profile.", "English", source_language="French"
        )[0])
        for source, good, lang in [
            ("带宽 10 MHz。", "Bandwidth 10MHz.", "English"),
            ("增益 -20 dB。", "Gain −20 dB.", "English"),
            ("误差 1.5%。", "Erreur de 1,5 %.", "French"),
            ("请不要删除旧配置。", "Please don't delete the old configuration.", "English"),
            ("支持 5G、5G-A 和 6G。", "Supports 5G, 5G-A and 6G.", "English"),
            ("需要 2 个接口，使用 30 毫秒延迟。", "Use two interfaces with 30 ms latency.", "English"),
            ("要不要打开窗口？", "Should I open the window?", "English"),
            ("这件事不得不做。", "We have to do it.", "English"),
            ("频率范围为 10-20 MHz。", "The frequency range is 10 to 20 MHz.", "English"),
            ("容差 10±0.5 dB。", "Tolerance 10 ± 0.5 dB.", "English"),
        ]:
            with self.subTest(good=good):
                self.assertTrue(validate_translated_output(source, good, lang)[0])

    def test_translation_repair_uses_unabridged_list(self):
        p = OralPolisher(loader=lambda _: (object(), object()))
        cfg = AsrConfig(output_language="English")
        with (patch.object(p, "_generate_translation", return_value="Bandwidth 100 MHz.") as first,
              patch.object(p, "_generate_translation_repair", return_value="Bandwidth 10 and 100 MHz.") as retry):
            r = p.process_final("嗯，带宽 10、100 MHz。", cfg)
        self.assertEqual(first.call_args.args[0], "带宽 10、100 MHz。")
        self.assertIn("10", retry.call_args.kwargs["missing_tokens"])
        self.assertEqual((r.text, r.reason), ("Bandwidth 10 and 100 MHz.", "ok_retry"))


class LongWindowTests(unittest.TestCase):
    echo = "常用术语：FastAPI"

    def setUp(self):
        self.cfg = AsrConfig(sample_rate=100, input_block_seconds=.1, system_prompt=self.echo,
                             final_audio_trim_enabled=False)
        self.cb = Mock()
        self.engine = PartialEngine(self.cfg, self.cb)
        self.engine._model = object()
        self.session = Mock()
        self.u = _UtteranceState(9, [AudioBlock(np.ones(10), i / 10) for i in range(480)],
                                  0., 47.9, 0., streaming_session=self.session)
        self.engine._utterance = self.u
        native = patch.object(self.engine, "_use_native_streaming", return_value=True)
        native.start()
        self.addCleanup(native.stop)

    @staticmethod
    def step(text):
        return StreamingStepResult(text, 0, 1, 0, 1, 2.)

    def test_seal_recovers_once_then_flush_keeps_confirmed_words(self):
        self.session.decode.side_effect = [self.step(self.echo), self.step("完整正文。")]
        self.engine._process_active_utterance(1.5)
        self.assertEqual(self.u.transcript.committed, "完整正文。")
        self.assertFalse(self.u.blocks)
        self.assertEqual(self.session.decode.call_args.args[1].system_prompt, "")
        self.engine._finalize_utterance(self.u, force_short=True, reason="flush")
        self.assertEqual(self.cb.on_final.call_args.args[1], "完整正文。")
        self.assertEqual(self.session.decode.call_count, 2)

    def test_seal_rejected_echo_does_not_replace_prior_windows_or_confirm_draft(self):
        self.u.transcript.seal_window("前段。")
        self.u.transcript.update("错误尾稿")
        self.session.decode.return_value = self.step(self.echo)
        self.engine._process_active_utterance(1.5)
        self.assertEqual(self.u.transcript.text, "前段。")
        self.assertEqual(self.cb.on_warning.call_args.args[1], "unconfirmed_segment")
        self.u.blocks = [AudioBlock(np.ones(100), 49.)]
        self.u.window_has_voice = True
        self.session.decode.return_value = self.step("继续。")
        self.engine._finalize_utterance(self.u, force_short=True, reason="flush")
        self.assertEqual(self.cb.on_final.call_args.args[1], "前段。继续。")

    def test_echo_on_final_drops_only_rejected_tail_with_or_without_prefetch(self):
        for prefetched in (False, True):
            self.u.transcript.reset()
            self.u.transcript.seal_window("已确认。")
            self.u.transcript.update("未确认草稿")
            self.session.decode.return_value = self.step(self.echo)
            if prefetched:
                self.engine._prefetch_speculative_final(self.u)
                self.assertTrue(self.u.speculative_final.is_prompt_echo)
            self.engine._finalize_utterance(self.u)
            self.assertEqual(self.cb.on_final.call_args.args[1], "已确认。")

    def test_ordinary_blank_stop_preserves_draft_but_rejected_window_does_not(self):
        t = RollingTranscript()
        t.seal_window("第一段。")
        t.update("末句")
        self.assertEqual(t.preview_finish(""), "第一段。末句")
        self.assertEqual(t.finish(""), "第一段。末句")

    def test_mismatched_prefetch_source_reprocesses_full_utterance(self):
        self.cfg.oral_polish_enabled = True
        self.u.transcript.seal_window("前段。")
        self.u.speculative_final = _SpeculativeFinal(
            self.u.last_voice_at, len(self.u.blocks), self.echo, True, "后段。", False,
            PolishResult("错误缓存", "llm", "ok", 1), 1, 0, polish_source="后段。")
        self.cfg.previous_final_context_enabled = False
        with patch.object(self.engine._polisher, "process_final",
                          return_value=PolishResult("前段。后段。", "llm", "ok", 1)) as polish:
            self.engine._finalize_utterance(self.u)
        self.assertEqual(polish.call_args.args[0], "前段。后段。")
        self.assertEqual(self.cb.on_final.call_args.args[1], "前段。后段。")
        self.session.decode.assert_not_called()
