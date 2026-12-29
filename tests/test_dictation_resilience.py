"""Exercise the real capture callback, worker boundaries and session IPC without opening a mic."""

import json
from pathlib import Path
import queue
import socket
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from asr.config import AsrConfig
from asr.oral_polisher import OralPolisher, PolishResult
from asr.partial_engine import PartialEngine, _SpeculativeFinal
from asr_daemon.server import DaemonServer
from asr_daemon.session import SessionController
from test_partial_engine_mic_lifecycle_guardrails import _FakeSoundDevice, _FailingSoundDevice


class ResilienceTests(unittest.TestCase):
    def setUp(self):
        self.sd = _FakeSoundDevice()
        for p in (patch("asr.partial_engine.sd", self.sd), patch("asr.partial_engine.require_runtime_dependencies")):
            p.start()
            self.addCleanup(p.stop)
        self.cfg = AsrConfig(
            vad_start_speech_seconds=0.04, vad_min_utterance_seconds=0.1,
            native_streaming_enabled=False, session_warmup_enabled=False,
            vad_end_silence_seconds=8, filter_fillers=False, final_audio_trim_enabled=False,
        )
        self.events = []
        self.e = PartialEngine(self.cfg, Mock())
        self.e._model = object()
        self.e._configure_pre_roll()
        self.e._active_threshold = 0.01
        self.e._mic_open_retry_seconds = 0
        self.s = SessionController(self.e, self.cfg, self.events.append)
        self.e._callback = self.s
        self.server = DaemonServer(Path("unused.sock"), self.cfg, skip_model=True)
        self.server._engine, self.server._session = self.e, self.s
        self.addCleanup(self.e._close_mic_stream)

    def feed(self, count, level=0.04, *, stream=-1, overflow=False):
        args = self.sd.streams[stream].kwargs
        frames = args["blocksize"]
        samples = np.full((frames, 1), level, dtype=np.float32)
        for _ in range(count):
            args["callback"](samples, frames, None, SimpleNamespace(input_overflow=overflow))

    def events_of(self, event_type):
        return [e for e in self.events if e["type"] == event_type]

    def flush(self):
        stop = threading.Thread(target=self.s.stop_session)
        stop.start()
        cmd = self.e._control_queue.get(timeout=2)
        self.assertFalse(self.e.recording_active, "capture must stop before waiting for final")
        self.e._control_queue.put(cmd)
        self.e._drain_control_queue()
        stop.join(2)
        self.assertFalse(stop.is_alive())

    def test_original_22_second_overflow_reproducer_keeps_every_frame(self):
        self.s.start_session()
        self.feed(1100)
        self.assertEqual(self.e._audio_queue.qsize(), 1100)
        self.assertEqual(self.e._dropped_blocks, 0)
        self.assertEqual(self.e._audio_queue.maxsize, 3000)
        self.cfg.rolling_max_audio_seconds = self.cfg.partial_max_audio_seconds = 48
        with patch("asr.partial_engine.generate_utterance_text", return_value="整句完成") as decode:
            self.flush()
        self.assertEqual(len(decode.call_args.args[1]), 1100)
        self.assertEqual([e["type"] for e in self.events[-2:]], ["final", "session_stopped"])

    def test_pressure_sheds_only_optional_work_and_recovers(self):
        self.cfg.oral_polish_enabled = True
        self.s.start_session()
        self.feed(120)
        self.e._drain_audio_blocks()
        with patch("asr.partial_engine.stream_utterance_text", return_value="实时草稿") as preview:
            self.e._process_active_utterance(8)
            preview.assert_not_called()
            self.assertTrue(self.e._catching_up)
            self.feed(35)
            self.e._drain_audio_blocks()
            self.assertTrue(self.e._catching_up)
            self.e._drain_audio_blocks()
            self.e._process_active_utterance(8)
            preview.assert_called_once()
        self.assertFalse(self.e._catching_up)
        self.feed(110)
        with (patch("asr.partial_engine.generate_utterance_text", return_value="保留这句话。"),
              patch.object(self.e._polisher, "process_final") as polish):
            self.flush()
            polish.assert_not_called()
        self.assertEqual(self.events_of("final")[0]["text"], "保留这句话。")

    def test_tail_queue_loss_survives_stop_without_a_subsequent_callback(self):
        self.s.start_session()
        self.e._audio_queue = queue.Queue(maxsize=12)
        self.feed(16)
        self.assertEqual(self.e._dropped_blocks, 4)
        self.assertFalse(self.events_of("warning"), "avoid IPC in callback")
        self.flush()
        self.assertEqual([e["code"] for e in self.events_of("warning")], ["audio_loss"])
        self.assertEqual(self.events_of("filtered")[0]["reason"], "audio_loss")
        self.assertFalse(self.events_of("final"))

    def test_driver_gap_blocks_damaged_sentence_then_allows_next_one(self):
        self.cfg.vad_end_silence_seconds = 0.12
        self.s.start_session()
        self.feed(12)
        self.feed(1, overflow=True)
        self.feed(6, 0)
        self.feed(12)
        with patch("asr.partial_engine.generate_utterance_text", return_value="下一句正常") as decode:
            self.flush()
            decode.assert_called_once()
        self.assertEqual(self.events_of("filtered")[0]["utterance_id"], 1)
        self.assertEqual(self.events_of("final")[0]["utterance_id"], 2)

    def test_timeout_is_not_success_and_late_final_cannot_reach_new_session(self):
        self.s.start_session()
        self.feed(12)
        self.e._flush_timeout_seconds = 0.001
        self.s.stop_session()
        self.assertIsNone(self.s.session_id)
        self.assertFalse(self.e.recording_active)
        self.assertFalse(self.events_of("session_stopped"))
        self.assertEqual(self.events_of("error")[0]["code"], "flush_timeout")
        with self.assertRaises(RuntimeError):
            self.s.start_session()
        with patch("asr.partial_engine.generate_utterance_text", return_value="迟到的旧句"):
            self.e._drain_control_queue()
        self.s.start_session()
        self.assertFalse(self.events_of("final"))
        self.assertTrue(self.e.recording_active)

    def test_live_route_switch_keeps_buffer_and_rejects_old_stream(self):
        self.s.start_session()
        self.feed(12)
        for _ in range(2):
            self.server._dispatch({"protocol": 1, "cmd": "config_update", "input_device_changed": True})
        self.e._maybe_warn_silent_mic()
        self.assertEqual(len(self.sd.streams), 2)
        self.assertTrue(self.sd.streams[0].closed)
        self.feed(2, stream=0)
        self.feed(3)
        self.assertEqual(self.e._audio_queue.qsize(), 15)
        self.e._drain_audio_blocks()
        self.e._maybe_warn_silent_mic()
        self.assertEqual([e["code"] for e in self.events_of("warning")], ["mic_switching", "mic_recovered"])
        self.assertEqual(len(self.e._utterance.blocks), 15)

    def test_idle_route_change_does_not_open_mic_and_explicit_device_stays_pinned(self):
        self.e.input_device_changed()
        self.e._maybe_warn_silent_mic()
        self.assertFalse(self.sd.streams)
        with patch.object(self.e, "_refresh_audio_devices") as refresh:
            self.s.start_session()
            refresh.assert_called_once()
        self.cfg.device = 7
        self.e.input_device_changed()
        self.e._maybe_warn_silent_mic()
        self.assertEqual(len(self.sd.streams), 1)

    @patch("asr.partial_engine.default_input_muted", return_value=False)
    def test_exact_zero_after_speech_treats_healthy_stream_as_digital_silence_gate(self, probe):
        self.cfg.vad_end_silence_seconds = 0.12
        self.s.start_session()
        self.feed(10)
        self.feed(210, 0.00001)
        with patch("asr.partial_engine.generate_utterance_text", return_value="声音正常"):
            self.e._drain_audio_blocks()
            self.e._process_active_utterance(self.cfg.vad_end_silence_seconds)
        self.assertEqual(len(self.events_of("final")), 1)
        self.e._drain_audio_blocks()
        self.e._maybe_warn_silent_mic()
        self.assertEqual(len(self.sd.streams), 1)
        # Healthy callbacks delivering exact zeros after live speech indicate a hardware
        # noise gate / Voice Isolation / Bluetooth DTX, NOT a dead stream: zero reconnects!
        for _ in range(4):
            self.feed(210, 0)
            self.e._drain_audio_blocks()
            self.e._maybe_warn_silent_mic()
        self.assertEqual(len(self.sd.streams), 1)
        self.assertEqual(self.events_of("warning"), [])
        self.assertTrue(self.e._digital_silence_device)

        # Real callback stall STILL triggers immediate reconnect even on a digital-silence device!
        self.e._last_audio_at = self.e._listen_started_at = time.perf_counter() - 5
        self.e._maybe_warn_silent_mic()
        self.assertEqual(len(self.sd.streams), 2)
        self.assertEqual([e["code"] for e in self.events_of("warning")], ["mic_silent"])

        # A brand-new session resets _digital_silence_device so a dead/wedged mic delivering
        # startup exact zeros still triggers ONE defensive reopen + mic_silent warning (never loops).
        self.flush()
        self.s.start_session()
        self.assertFalse(self.e._digital_silence_device)
        self.assertEqual(len(self.sd.streams), 3)
        for _ in range(2):
            self.feed(200, 0)
            self.e._drain_audio_blocks()
            self.e._maybe_warn_silent_mic()
        self.assertEqual(len(self.sd.streams), 4)
        self.assertEqual([e["code"] for e in self.events_of("warning")], ["mic_silent", "mic_silent"])
        # Continued exact zeros after that one defensive reopen mark digital silence for this
        # session and do NOT loop-reconnect.
        for _ in range(3):
            self.feed(210, 0)
            self.e._drain_audio_blocks()
            self.e._maybe_warn_silent_mic()
        self.assertEqual(len(self.sd.streams), 4)
        self.assertTrue(self.e._digital_silence_device)

        # Route switch clears the digital-silence observation mid-session as well.
        self.flush()
        self.e.input_device_changed()
        self.assertFalse(self.e._digital_silence_device)
        self.s.start_session()
        self.assertEqual(len(self.sd.streams), 5)
        for _ in range(2):
            self.feed(200, 0)
            self.e._drain_audio_blocks()
            self.e._maybe_warn_silent_mic()
        self.assertEqual(len(self.sd.streams), 6)

    @patch("asr.partial_engine.default_input_muted", return_value=None)
    def test_startup_zeros_reopen_after_grace_then_wait_for_signal(self, probe):
        self.s.start_session()

        def deliver(count, level):
            for _ in range(count):
                self.feed(1, level)
                self.e._drain_audio_blocks()
                self.e._maybe_warn_silent_mic()

        deliver(199, 0)
        self.assertEqual(len(self.sd.streams), 1)
        deliver(200, 0)
        self.assertEqual(len(self.sd.streams), 1)
        self.assertFalse(self.events_of("warning"))
        deliver(1, 0)
        self.assertEqual(len(self.sd.streams), 2)
        self.assertTrue(self.sd.streams[0].closed)
        deliver(500, 0)
        self.assertEqual(len(self.sd.streams), 2)
        self.assertTrue(self.e._digital_silence_device)
        self.assertEqual([e["code"] for e in self.events_of("warning")], ["mic_silent"])
        deliver(2, 0.00001)
        self.assertEqual([e["code"] for e in self.events_of("warning")], ["mic_silent", "mic_recovered"])
        self.assertIsNone(self.e._utterance)
        # Once speech ends and digital silence resumes on this same stream, do not reconnect again!
        deliver(450, 0)
        self.assertEqual(len(self.sd.streams), 2)
        self.assertEqual([e["code"] for e in self.events_of("warning")], ["mic_silent", "mic_recovered"])

    @patch("asr.partial_engine.default_input_muted", return_value=True)
    def test_muted_input_defers_reopen_but_not_callback_failure(self, probe):
        self.s.start_session()
        for _ in range(3):
            self.feed(200, 0)
            self.e._drain_audio_blocks()
            self.e._maybe_warn_silent_mic()
        self.assertEqual(len(self.sd.streams), 1)
        self.assertEqual(probe.call_count, 3)
        self.e._last_audio_at = self.e._listen_started_at = time.perf_counter() - 5
        self.e._maybe_warn_silent_mic()
        self.assertEqual(len(self.sd.streams), 2)

    @patch("asr.partial_engine.default_input_muted", side_effect=[True, True, False])
    def test_unmute_with_persistent_zeros_reenables_recovery(self, probe):
        self.s.start_session()
        for expected in (1, 1, 2):
            self.feed(200, 0)
            self.e._drain_audio_blocks()
            self.e._maybe_warn_silent_mic()
            self.assertEqual(len(self.sd.streams), expected)

    @patch("asr.partial_engine.default_input_muted", return_value=True)
    def test_pinned_device_ignores_default_input_mute(self, probe):
        self.cfg.device = 7
        self.s.start_session()
        for expected in (1, 2):
            self.feed(200, 0)
            self.e._drain_audio_blocks()
            self.e._maybe_warn_silent_mic()
            self.assertEqual(len(self.sd.streams), expected)
        probe.assert_not_called()

    @patch("asr.partial_engine.default_input_muted", return_value=False)
    def test_quiet_frame_interrupts_consecutive_startup_zeros(self, probe):
        self.s.start_session()
        for count, level in [(200, 0), (1, 0.00001), (200, 0)]:
            self.feed(count, level)
            self.e._drain_audio_blocks()
            self.e._maybe_warn_silent_mic()
        self.assertTrue(self.e._audio_queue.empty())
        self.assertEqual(len(self.sd.streams), 1)
        self.assertFalse(self.events_of("warning"))

    def test_stalled_callback_recovers_and_reopen_failure_is_bounded(self):
        self.s.start_session()
        self.e._last_audio_at = self.e._listen_started_at = time.perf_counter() - 5
        self.e._maybe_warn_silent_mic()
        self.assertTrue(self.sd.streams[0].closed)
        self.feed(1)
        self.e._drain_audio_blocks()
        self.e._maybe_warn_silent_mic()
        self.assertEqual(self.events_of("warning")[-1]["code"], "mic_recovered")
        failing = _FailingSoundDevice()
        self.e.input_device_changed()
        with patch("asr.partial_engine.sd", failing), self.assertRaises(RuntimeError):
            self.e._maybe_warn_silent_mic()
        self.assertEqual(failing.calls, 3)
        self.assertFalse(self.e.recording_active)

    def test_owner_disconnect_releases_capture_even_with_an_observer(self):
        self.server._running = True
        self.s._emit = self.server._broadcast
        observer = Mock()
        self.server._clients.append(observer)
        client, peer = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(peer.close)
        thread = threading.Thread(target=self.server._handle_client, args=(peer,), daemon=True)
        thread.start()
        client.settimeout(2)
        client.sendall(b'{"protocol":1,"cmd":"session_start"}\n')
        self.assertEqual(json.loads(client.recv(2048))["type"], "session_started")
        self.assertTrue(self.e.recording_active)
        blocked = self.server._dispatch_client(observer, {"protocol": 1, "cmd": "session_stop"})
        self.assertEqual(blocked[0]["code"], "session_busy")
        self.s.on_partial(1, "private", time.time())
        observer.sendall.assert_not_called()
        client.close()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertFalse(self.e.recording_active)
        self.assertFalse(self.e.is_listening())
        self.assertIsNone(self.s.session_id)

    def test_abandon_during_inference_closes_now_and_resets_on_the_worker(self):
        self.cfg.vad_backend = "rms"
        self.cfg.warmup_enabled = False
        self.cfg.noise_calibration_seconds = 0
        ready, decoding, resume = threading.Event(), threading.Event(), threading.Event()
        set_status = self.e._set_load_status

        def status(stage, *args):
            set_status(stage, *args)
            if stage == "ready":
                ready.set()

        def slow_partial(*args):
            decoding.set()
            resume.wait(3)
            return "旧会话的结果"

        with (patch.object(self.e, "_set_load_status", side_effect=status),
              patch("asr.partial_engine.load_model", return_value=object()),
              patch("asr.partial_engine.stream_utterance_text", side_effect=slow_partial),
              patch("asr.partial_engine.generate_utterance_text", return_value="新会话")):
            self.e.start_background_mic()
            try:
                self.assertTrue(ready.wait(2))
                self.s.start_session()
                self.feed(36)
                self.assertTrue(decoding.wait(2))
                self.s.stop_session(abandon=True)
                self.assertFalse(self.e.recording_active)
                self.assertIsNone(self.s.session_id)
                self.assertTrue(self.e._flush_in_progress())
                resume.set()
                self.assertTrue(self.e._flush_pending.wait(2))
                self.assertFalse(self.events_of("partial"))
                sid = self.s.start_session()
                self.feed(12)
                self.s.stop_session()
                self.assertEqual([e["session_id"] for e in self.events_of("final")], [sid])
                self.assertEqual(self.events_of("final")[0]["text"], "新会话")
                self.assertFalse(self.events_of("error"))
            finally:
                resume.set()
                self.e.stop()

    def test_rejected_translation_never_injects_source_from_prefetch_or_live_final(self):
        self.cfg.output_language = "English"
        self.s.start_session()
        source = "不要把中文写到英文输入框"
        rejected = PolishResult(source, "fallback_rules", "translate_rejected:answered_question", 1)
        for cached in (False, True):
            self.feed(110)
            self.e._drain_audio_blocks()
            u = self.e._utterance
            if cached:
                u.speculative_final = _SpeculativeFinal(
                    u.last_voice_at, len(u.blocks), self.cfg.system_prompt, False, source, False, rejected, 1, 0,
                    output_language="English",
                )
            with (patch("asr.partial_engine.generate_utterance_text", return_value=source),
                  patch.object(self.e._polisher, "process_final", return_value=rejected) as translate):
                self.e._finalize_utterance(u)
                self.assertEqual(translate.call_count, int(not cached))
            self.e._release_utterance()
        self.assertFalse(self.events_of("final"))
        self.assertEqual([e["reason"] for e in self.events_of("filtered")], ["translation_failed"] * 2)
        self.assertNotIn(source, str(self.events))

    def test_concise_final_retry_is_private_and_emits_once_or_not_at_all(self):
        self.cfg.output_language = "English"
        self.cfg.previous_final_context_enabled = False
        self.s.start_session()
        source = "我想问一下，就是说，你明天上午有没有时间，我们能不能找个时间见个面，聊一聊这个事情？"
        good = "Are you free tomorrow morning to meet and discuss this?"  # compact=45 >= soft=36 -> Pass 1 ok
        concise = "Can we meet tomorrow morning to chat?"  # compact=31 in [floor=23, soft=36) -> soft retry then concise_ok
        cut_off = "Are you free tomorrow morning to meet and"  # dangling tail -> unfinished -> rejected
        self.e._polisher = OralPolisher(loader=lambda _: (object(), object()))
        for cached in (False, True):
            for first, retry, expected in [
                (good, None, [good]),
                (concise, concise, [concise]),
                (concise, cut_off, [concise]),
                (cut_off, good, [good]),
                (cut_off, cut_off, []),
            ]:
                self.feed(110)
                self.e._drain_audio_blocks()
                u = self.e._utterance
                count = len(self.events)
                with (patch("asr.partial_engine.generate_utterance_text", return_value=source),
                      patch.object(self.e._polisher, "_generate_translation", return_value=first) as generate,
                      patch.object(self.e._polisher, "_generate_translation_repair", return_value=retry) as repair,
                      self.assertLogs("asr", level="INFO") as logs):
                    if cached:
                        result = self.e._polisher.process_final(source, self.cfg)
                        u.speculative_final = _SpeculativeFinal(
                            u.last_voice_at, len(u.blocks), self.cfg.system_prompt, False, source,
                            False, result, 1, 0, output_language="English",
                        )
                    self.e._finalize_utterance(u)
                self.e._release_utterance()
                self.assertEqual(generate.call_count, 1, (cached, first, retry, logs.output))
                self.assertEqual(repair.call_count, int(retry is not None))
                emitted = self.events[count:]
                finals = [e["text"] for e in emitted if e["type"] == "final"]
                self.assertEqual(finals, expected)
                filtered = [e for e in emitted if e["type"] == "filtered"]
                self.assertEqual(len(filtered), int(not expected))
                metrics = [line for line in logs.output if "final_metrics " in line]
                self.assertEqual(len(metrics), 1)
                self.assertIn("tr_src=37", metrics[0])
                self.assertIn("tr_floor=23 tr_soft=36", metrics[0])
                self.assertEqual("tr_retry_src=" in metrics[0], retry is not None)
                if retry == concise:
                    self.assertIn("tr_tier=soft_short", metrics[0])
                    self.assertIn("tr_retry_tier=concise_ok tr_retry_result=ok", metrics[0])
                elif retry == cut_off:
                    if first == concise:
                        self.assertIn("tr_tier=soft_short", metrics[0])
                        self.assertIn("ok_concise", metrics[0])
                    else:
                        self.assertIn("tr_tier=unfinished", metrics[0])
                    self.assertIn("tr_retry_tier=unfinished tr_retry_result=truncated", metrics[0])
                for fragment in ("明天上午", "这个事情", "tomorrow", "meeting"):
                    self.assertNotIn(fragment, "\n".join(logs.output))
                self.assertNotIn(source, str(emitted))
                self.assertNotIn(cut_off, finals)

    def test_cold_model_download_is_coalesced_and_does_not_hold_worker(self):
        started, release = threading.Event(), threading.Event()

        def fetch(_):
            started.set()
            release.wait(2)
            return str(Path(__file__).parent)

        with (patch.object(OralPolisher, "_resolve_local_cache", return_value=None),
              patch("asr.model_download.resolve_or_download_model", side_effect=fetch) as download):
            self.assertIsNone(self.e._resolve_polisher_model("stub/model"))
            self.assertTrue(started.wait(1))
            thread = self.e._download_thread
            self.assertIsNone(self.e._resolve_polisher_model("stub/model"))
            release.set()
            thread.join(2)
            download.assert_called_once()
            self.assertEqual(self.e._resolve_polisher_model("stub/model"), str(Path(__file__).parent))
        self.assertTrue(self.e._control_queue.empty(), "a disabled model should never be loaded on completion")
