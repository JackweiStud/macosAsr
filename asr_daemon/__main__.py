"""Entry: python -m asr_daemon"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path

from asr.asr_core import format_hotwords_prompt
from asr.config import AsrConfig, normalize_hf_endpoint_mode
from asr.oral_polisher import normalize_output_language
from asr.run_utils import DEFAULT_DAEMON_LOG, PROJECT_ROOT, setup_tee
from asr_daemon.server import DaemonServer


def _env_flag_enabled(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def apply_env_overrides(config: AsrConfig, environ: dict[str, str]) -> None:
    context_env = environ.get("MACOSASR_CONTEXT")
    if context_env is not None:
        config.system_prompt = format_hotwords_prompt(context_env)

    previous_final_context_env = environ.get("MACOSASR_PREVIOUS_FINAL_CONTEXT")
    if previous_final_context_env is not None:
        config.previous_final_context_enabled = _env_flag_enabled(previous_final_context_env)

    previous_final_context_chars_env = environ.get("MACOSASR_PREVIOUS_FINAL_CONTEXT_CHARS")
    if previous_final_context_chars_env:
        config.previous_final_context_chars = max(0, int(previous_final_context_chars_env))

    final_audio_trim_env = environ.get("MACOSASR_FINAL_AUDIO_TRIM")
    if final_audio_trim_env is not None:
        config.final_audio_trim_enabled = _env_flag_enabled(final_audio_trim_env)

    final_trailing_silence_keep_env = environ.get("MACOSASR_FINAL_TRAILING_SILENCE_KEEP")
    if final_trailing_silence_keep_env:
        config.final_trailing_silence_keep_seconds = max(0.0, float(final_trailing_silence_keep_env))

    partial_env = environ.get("MACOSASR_PARTIAL_INTERVAL")
    if partial_env:
        config.partial_interval_seconds = float(partial_env)

    partial_max_env = environ.get("MACOSASR_PARTIAL_MAX_AUDIO")
    if partial_max_env:
        config.partial_max_audio_seconds = max(0.0, float(partial_max_env))

    partial_roll_min_env = environ.get("MACOSASR_PARTIAL_ROLL_MIN")
    if partial_roll_min_env:
        config.partial_roll_min_seconds = max(0.0, float(partial_roll_min_env))

    partial_roll_silence_env = environ.get("MACOSASR_PARTIAL_ROLL_SILENCE")
    if partial_roll_silence_env:
        config.partial_roll_silence_seconds = max(0.0, float(partial_roll_silence_env))

    native_streaming_env = environ.get("MACOSASR_NATIVE_STREAMING")
    if native_streaming_env is not None:
        config.native_streaming_enabled = _env_flag_enabled(native_streaming_env)

    streaming_unfixed_tokens_env = environ.get("MACOSASR_STREAMING_UNFIXED_TOKENS")
    if streaming_unfixed_tokens_env:
        config.streaming_unfixed_tokens = max(0, int(streaming_unfixed_tokens_env))

    streaming_max_audio_env = environ.get("MACOSASR_STREAMING_MAX_AUDIO")
    if streaming_max_audio_env:
        config.streaming_max_audio_seconds = max(8.0, float(streaming_max_audio_env))

    vad_end_env = environ.get("MACOSASR_VAD_END_SILENCE")
    if vad_end_env:
        config.vad_end_silence_seconds = float(vad_end_env)

    # 1B：允许开发者通过环境变量切换 VAD 后端或微调 Silero 迟滞阈值 / 本地权重路径。
    vad_backend_env = environ.get("MACOSASR_VAD_BACKEND")
    if vad_backend_env:
        normalized_backend = vad_backend_env.strip().lower()
        if normalized_backend in {"silero", "rms", "auto"}:
            config.vad_backend = normalized_backend

    vad_speech_thr_env = environ.get("MACOSASR_VAD_SPEECH_THRESHOLD")
    if vad_speech_thr_env:
        config.vad_speech_threshold = max(0.05, min(0.95, float(vad_speech_thr_env)))

    vad_release_thr_env = environ.get("MACOSASR_VAD_RELEASE_THRESHOLD")
    if vad_release_thr_env:
        config.vad_release_threshold = max(0.01, min(0.95, float(vad_release_thr_env)))

    vad_silero_model_env = environ.get("MACOSASR_VAD_SILERO_MODEL")
    if vad_silero_model_env:
        config.vad_silero_model_path = vad_silero_model_env.strip()

    session_warmup_env = environ.get("MACOSASR_SESSION_WARMUP")
    if session_warmup_env is not None:
        config.session_warmup_enabled = _env_flag_enabled(session_warmup_env)

    session_warmup_idle_env = environ.get("MACOSASR_SESSION_WARMUP_IDLE_SECONDS")
    if session_warmup_idle_env:
        config.session_warmup_idle_seconds = max(0.0, float(session_warmup_idle_env))

    vad_soft_max_env = environ.get("MACOSASR_VAD_SOFT_MAX_UTTERANCE")
    if vad_soft_max_env:
        config.vad_soft_max_utterance_seconds = max(0.0, float(vad_soft_max_env))

    vad_soft_break_env = environ.get("MACOSASR_VAD_SOFT_BREAK_SILENCE")
    if vad_soft_break_env:
        config.vad_soft_break_silence_seconds = max(0.0, float(vad_soft_break_env))

    semantic_ep_env = environ.get("MACOSASR_SEMANTIC_ENDPOINTING")
    if semantic_ep_env is not None:
        config.semantic_endpointing_enabled = _env_flag_enabled(semantic_ep_env)

    semantic_fast_min_env = environ.get("MACOSASR_SEMANTIC_FAST_MIN_SILENCE")
    if semantic_fast_min_env:
        config.semantic_fast_min_silence_seconds = max(0.2, float(semantic_fast_min_env))

    oral_polish_env = environ.get("MACOSASR_ORAL_POLISH")
    if oral_polish_env is not None:
        config.oral_polish_enabled = _env_flag_enabled(oral_polish_env)

    oral_polish_model_env = environ.get("MACOSASR_ORAL_POLISH_MODEL")
    if oral_polish_model_env:
        config.oral_polish_model = oral_polish_model_env.strip()

    output_lang_env = environ.get("MACOSASR_OUTPUT_LANGUAGE")
    if output_lang_env is not None:
        normalized_out = normalize_output_language(output_lang_env)
        if normalized_out is not None:
            config.output_language = normalized_out

    hf_mode_env = environ.get("MACOSASR_HF_ENDPOINT_MODE")
    if hf_mode_env is not None:
        normalized_hf = normalize_hf_endpoint_mode(hf_mode_env)
        if normalized_hf is not None:
            config.hf_endpoint_mode = normalized_hf


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="asr_daemon",
        description="macosAsr ASR daemon — Unix socket JSON-lines IPC",
    )
    parser.add_argument(
        "--socket",
        type=Path,
        default=PROJECT_ROOT / "run" / "macosasr.sock",
        help="Unix socket path (default: run/macosasr.sock)",
    )
    parser.add_argument("--model", default=None, help="Override MLX model name")
    parser.add_argument("--language", default=None, help="Default language hint")
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_DAEMON_LOG,
        help="Tee stdout/stderr to this log file",
    )
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Start socket only without loading MLX (debug)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    def _log_filter(line: str) -> bool:
        """跳过模型下载进度条等 stdout 噪音，仍写入 log 文件。"""
        noisy = (
            "Fetching ",
            "Download complete",
            "Downloading (",
            "Loading model:",
            "|########",
            "\r",
        )
        return not any(token in line for token in noisy)

    setup_tee(args.log_file, console_filter=_log_filter)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # 减少 daemon.log 噪音：不记录 HTTP 请求与模型下载进度条
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
    logging.getLogger("filelock").setLevel(logging.WARNING)

    import os
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")

    config = AsrConfig()
    if args.model:
        config.model = args.model
    if args.language:
        config.language = args.language
    apply_env_overrides(config, os.environ)

    logging.info("ASR config %s", config.log_summary())

    server = DaemonServer(args.socket, config, skip_model=args.skip_model)

    def _shutdown(*_sig):  # pragma: no cover
        logging.info("shutdown signal received")
        server.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        server.start()
    except KeyboardInterrupt:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
