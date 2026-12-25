"""Acceptance cases for final-only Chinese technical dictation."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from asr.asr_core import AudioBlock
from asr.config import AsrConfig
from asr.oral_polisher import PolishResult, validate_polished_output, validate_translated_output
from asr.partial_engine import PartialEngine, _UtteranceState
from asr.streaming_decoder import StreamingStepResult
from asr.unit_normalizer import normalize_units


class UnitTests(unittest.TestCase):
    def check_cases(self, cases):
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(normalize_units(source), expected)
                self.assertEqual(normalize_units(expected), expected)

    def test_technical_dictation(self):
        self.check_cases({
            "带宽设置成一百兆赫兹。": "带宽设置成 100 MHz。",
            "这个文件大概两个G。": "这个文件大概 2 GB。",
            "速率是一百兆比特每秒。": "速率是 100 Mbps。",
            "单位是比特每秒。": "单位是 bps。",
            "延迟在十到二十毫秒之间。": "延迟在 10-20 ms 之间。",
            "增益负二十分贝。": "增益 -20 dB。",
            "十六G内存，显存 32 G。": "16 GB 内存，显存 32 GB。",
            "三点五吉赫兹，100 兆赫兹，-85分贝毫瓦": "3.5 GHz，100 MHz，-85 dBm",
            "两百零五毫秒和零点零五微秒": "205 ms 和 0.05 μs",
            "10到20毫秒，正三点五分贝": "10-20 ms，+3.5 dB",
            "一千到两千赫兹，两千到三千兆赫兹": "1-2 kHz，2-3 GHz",
            "一万二千赫兹": "12000 Hz",
            "20毫秒时延，负二十到负十分贝": "20 ms 时延，-20至-10 dB",
            "原样保留“一百兆赫兹”后改成二十毫秒。": "原样保留“一百兆赫兹”后改成 20 ms。",
            "一万两千三百四十五赫兹": "12345 Hz",
            "一千赫兹，一千兆赫兹，七千兆字节每秒": "1 kHz，1 GHz，7000 MB/s",
            "两个吉比特每秒，十个吉字节": "2 Gbps，10 GB",
            "频率单位是兆赫兹，延迟以毫秒为单位": "频率单位是 MHz，延迟以 ms 为单位",
            "比特每秒。": "bps。",
            "每秒一百兆字节，每秒五百兆比特，每秒 60 帧。": "100 MB/s，500 Mbps，60 fps。",
            "参数20毫秒，单位为每秒比特。": "参数 20 ms，单位为 bps。",
            "把“十毫秒”改为二十毫秒": "把“十毫秒”改为 20 ms",
            "请原样保留一百兆赫兹，设为五十兆赫兹。": "请原样保留一百兆赫兹，设为 50 MHz。",
            "5G/6G延迟二十毫秒": "5G/6G延迟 20 ms",
            "读取 100 MB/s和延迟20毫秒": "读取 100 MB/s和延迟 20 ms",
            "同时支持5G、5G-A和6G，延迟20毫秒": "同时支持5G、5G-A和6G，延迟 20 ms",
        })

    def test_families(self):
        for pair in (
            "赫兹 Hz", "千赫 kHz", "兆赫 MHz", "吉赫 GHz", "太赫兹 THz",
            "比特每秒 bps", "千比特每秒 kbps", "兆比特每秒 Mbps", "吉比特每秒 Gbps",
            "字节每秒 B/s", "千字节每秒 KB/s", "兆字节每秒 MB/s", "吉字节每秒 GB/s",
            "帧每秒 fps", "分贝 dB", "分贝毫瓦 dBm", "毫瓦 mW", "千瓦 kW",
            "毫伏 mV", "微伏 μV", "毫安 mA", "微安 μA", "毫秒 ms", "微秒 μs",
            "纳秒 ns", "千字节 KB", "兆字节 MB", "吉字节 GB", "太字节 TB",
        ):
            unit, symbol = pair.split()
            self.check_cases({"12" + unit: "12 " + symbol})

    def test_protected_or_ambiguous(self):
        for s in (
            "等我三秒，这事有好兆头。", "一米八，三心二意，500兆宽带。",
            "5G流量，2G/3G/4G/5G/6G，5G-A基站，六G通信", "两个GPU，两个GHz，两个G频段",
            "两个G网络，两个G基站，一个G的频段", "型号X20毫秒，API_20毫秒",
            "太赫兹通信技术，毫秒级响应，毫米波，纳米材料", "这是分贝计",
            "已有 100MHz、1 mHz、20 ms、1 MB/s、2 Gb。", "三千瓦时，五毫安时",
            "三四十毫秒，几十毫秒，一百二毫秒，三分之一毫秒，1,000毫秒",
            "请原样保留 一百 兆赫兹。", "原样保留一百兆赫兹。",
            "“一百兆赫兹” ‘二十毫秒’ 「二十毫秒」 `一百兆赫兹`", "保留“二十毫秒",
            "python run.py --delay 二十毫秒", "echo 二十毫秒", "值 --timeout=二十毫秒",
            "/tmp/二十毫秒.txt", "读取 ./二十毫秒.txt", "https://example.org/二十毫秒",
            '保留"二十毫秒', "保留`二十毫秒", "两个G的宽带", "速率为两个G",
            "数十毫秒，千到两千赫兹", "修正二十毫秒", "两个G的带宽", "一百兆赫兹.txt", "变量名为二十毫秒。", "16G", "两个GHz频段", "1.2.3毫秒",
        ):
            self.check_cases({s: s})

    def test_units_survive_model_validation(self):
        for original, bad in (("10 MB/s", "10 MB"), ("10 mW", "10 MW"), ("20 ns", "20 s"),
                              ("30 μV", "30 V"), ("μs", "s"), ("bps", "fps"), ("10 MHz", "10 mHz"),
                              ("20 μs", "20 s"), ("10 Mbps", "10 MBps"), ("10 dBm", "10 dB")):
            with self.subTest(original=original):
                src = f"当前设置为 {original}。"
                self.assertFalse(validate_translated_output(src, f"Set to {bad}.", "English")[0])
                self.assertFalse(validate_polished_output(src, f"当前设置为 {bad}。")[0])
                self.assertTrue(validate_translated_output(src, f"Set to {original}.", "English")[0])
                self.assertTrue(validate_translated_output(src, f"Réglé à {original}.", "French")[0])


class UnitRouteTests(unittest.TestCase):
    def test_default_off_english_and_backlog(self):
        cfg = AsrConfig()
        engine = PartialEngine(cfg, Mock())
        raw = "延迟二十毫秒。"
        def final():
            return engine._post_process_final_for_route(1, raw, cfg.language, cfg)[0]
        self.assertEqual(final(), "延迟 20 ms。")
        cfg.unit_normalization_enabled = False
        self.assertEqual(final(), raw)
        cfg.unit_normalization_enabled = True
        cfg.language = "English"
        self.assertEqual(final(), raw)
        cfg.language = "Chinese"
        cfg.oral_polish_enabled = True
        engine._catching_up = True
        self.assertEqual(final(), "延迟 20 ms。")

    def test_rejected_polish_keeps_format_and_bad_translation_is_filtered(self):
        cfg = AsrConfig(oral_polish_enabled=True, oral_polish_min_chars=1)
        engine = PartialEngine(cfg, Mock())
        polisher = engine._polisher
        raw = "带宽设置为一百兆赫兹。"
        formatted = "带宽设置为 100 MHz。"
        with (patch.object(polisher, "_ensure_loaded", return_value=True),
              patch.object(polisher, "_generate", return_value="带宽设置为 100 kHz。") as polish,
              patch.object(polisher, "_generate_translation", return_value="Set bandwidth to 100 kHz.") as translate,
              patch.object(polisher, "_generate_translation_repair", return_value="Set bandwidth to 100 kHz.")):
            result = engine._post_process_final_for_route(1, raw, "Chinese", cfg)
            self.assertEqual(polish.call_args.args[0], formatted)
            self.assertEqual(result[:2], (formatted, False))
            cfg.output_language = "English"
            result = engine._post_process_final_for_route(2, raw, "Chinese", cfg)
            self.assertEqual(translate.call_args.args[0], formatted)
            self.assertEqual(result[:2], ("", True))

    def test_preview_and_prefetch_then_toggle(self):
        for toggle in (False, True):
            with self.subTest(toggle=toggle):
                cfg = AsrConfig(sample_rate=100, input_block_seconds=.1, output_language="English",
                                vad_min_utterance_seconds=.2, vad_end_silence_seconds=1.)
                cb = Mock()
                engine = PartialEngine(cfg, cb)
                engine._model = object()
                raw = "带宽一百兆赫兹。"
                session = Mock()
                session.decode.return_value = StreamingStepResult("赫兹。", 0, 10, 0, 1, 35.)
                engine._polisher = Mock()
                process = engine._polisher.process_final
                process.return_value = PolishResult("Bandwidth 100 MHz.", "translate_English", "ok", 10.)
                blocks = [AudioBlock(np.ones(10, dtype=np.float32), i * .1) for i in range(10)]
                u = _UtteranceState(1, blocks, 0., .5, 0., audio_seconds=1., streaming_session=session)
                u.transcript.seal_window("带宽一百兆")
                engine._utterance = u
                with patch.object(engine, "_use_native_streaming", return_value=True):
                    engine._process_active_utterance(1.)
                    self.assertEqual(cb.on_partial.call_args.args[1], raw)
                    u.silence_run_seconds = .40
                    engine._process_active_utterance(1.)
                    self.assertEqual(process.call_args.args[0], "带宽 100 MHz。")
                    cfg.unit_normalization_enabled = not toggle
                    u.silence_run_seconds = 1.1
                    engine._finalize_utterance(u, force_short=True, reason="flush")
                self.assertEqual(process.call_count, 2 if toggle else 1)
                self.assertEqual(process.call_args.args[0], raw if toggle else "带宽 100 MHz。")
                cb.on_source_final.assert_called_once_with(1, raw)
                self.assertEqual(cb.on_final.call_args.args[1], "Bandwidth 100 MHz.")
