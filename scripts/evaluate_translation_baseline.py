"""Reproducible fixed-audio & controlled-transcript baseline evaluator for P0/P1 translation.

Generates fixed 16 kHz mono WAV fixtures via macOS `say` + `afconvert` under `eval_data/audio/`
(gitignored), replays them through the real `PartialEngine` (Silero VAD + Qwen3StreamingSession +
speculative prefetch + OralPolisher) as well as controlled exact-transcript translation, and
outputs per-stage latency breakdowns plus semantic fidelity checks (facts, actions, objects,
terms, quantities, and negation polarity).

Usage:
    ./.venv/bin/python -m scripts.evaluate_translation_baseline --save eval_data/baseline_before.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from math import ceil
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
import threading
import time
from typing import Any
import wave

import numpy as np

from asr.asr_core import AudioBlock, load_model, warm_up_asr_model
from asr.config import AsrConfig
from asr.oral_polisher import OralPolisher
from asr.partial_engine import PartialEngine
from asr.vad import create_speech_detector

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval_data"
AUDIO_DIR = EVAL_DIR / "audio"
SAMPLE_RATE = 16_000
BLOCK_SECONDS = 0.02
BLOCK_SAMPLES = int(SAMPLE_RATE * BLOCK_SECONDS)

QWEN_TTS_PYTHON = Path("/Users/jackwl/Code/TTS/.venv/bin/python")
QWEN_TTS_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
QWEN_TTS_REF_AUDIO = Path("/Users/jackwl/Code/TTS/input/mayun/10s.wav")
QWEN_TTS_REF_TEXT = "如果你不能改变他，你改变自己。所以我说，sir，您走您的路，我就只能回来，我从零开始。"

DEFAULT_HOTWORDS_PROMPT = (
    "常用术语：Docker, Nginx, Codex, FastAPI, PostgreSQL, HUD, API, Qwen, MLX"
)


@dataclasses.dataclass(frozen=True)
class SemanticAssertion:
    """Checks key facts/actions/objects/terms/negations without brittle exact-string matching."""

    # Each tuple is a disjunction of acceptable surface/synonym patterns (all groups must match >=1).
    required_concepts: tuple[tuple[str, ...], ...] = ()
    # Regexes that MUST NOT match (e.g. assistant hijack, polarity flip, leaked CJK).
    forbidden_patterns: tuple[str, ...] = ()
    # Minimum number of negative clauses / negation scope signals expected when polarity is negative.
    expect_question: bool = False
    min_sentences: int = 1


@dataclasses.dataclass(frozen=True)
class EvalCase:
    case_id: str
    category: str
    source_lang: str
    target_lang: str
    voice: str
    text: str
    assertion: SemanticAssertion
    # Optional second segment spoken after `mid_pause_seconds` to test interruptible speculative prefetch.
    resumed_text: str = ""
    mid_pause_seconds: float = 0.0
    tts_rate: int = 185


EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        case_id="A1_short_tech",
        category="A_normal",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text="我们今天先把 Docker 和 Nginx 的配置核对一遍，确保端口 8080 不会冲突。",
        assertion=SemanticAssertion(
            required_concepts=(
                (r"\bdocker\b",),
                (r"\bnginx\b",),
                (r"\b8080\b",),
                (r"check|verify|review",),
                (r"conflict|clash|collide",),
            ),
        ),
    ),
    EvalCase(
        case_id="A2_question_guard",
        category="A_normal",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text="你能帮我查一下今天的运行日志，看看为什么后台连接会超时吗？",
        assertion=SemanticAssertion(
            required_concepts=(
                (r"\blog",),
                (r"timeout|time out|timed out|timing out",),
                (r"connect",),
            ),
            forbidden_patterns=(r"^\s*(?:sure|yes|of course|i can|i'll|i will)\b",),
            expect_question=True,
        ),
    ),
    EvalCase(
        case_id="A3_numbers_units",
        category="A_normal",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text="请把采样率保持在 16 kHz，把断句静音阈值从 1.5 秒调整到 650 毫秒。",
        assertion=SemanticAssertion(
            required_concepts=(
                (r"\b16\s*(?:khz|kilohertz)\b",),
                (r"\b1\.5\b",),
                (r"\b650\s*(?:ms|millisecond)",),
            ),
        ),
    ),
    EvalCase(
        case_id="B1_long_repeated_terms",
        category="B_long_terms",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text=(
            "我刚才在 Codex 里面连续测了十几句跨应用语音翻译，整体切窗口落字还是挺稳的，"
            "不过当我在 Codex 里一口气说很长一段话并且多次提到 Codex 和 API 的时候，"
            "翻译校验偶尔会把整段话直接拦截掉。"
        ),
        assertion=SemanticAssertion(
            required_concepts=(
                (r"\bcodex\b",),
                (r"\bapis?\b",),
                (r"translat",),
                (r"window|switch|app",),
                (r"block|reject|filter|intercept|drop",),
            ),
        ),
    ),
    EvalCase(
        case_id="B2_plural_acronyms",
        category="B_long_terms",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text=(
            "我们在排查这个模块的时候检查了所有的 API 和 HUD 状态提示，"
            "发现这几个 API 在高并发请求下的响应延迟都很正常，只是 HUD 偶尔会多闪一下。"
        ),
        assertion=SemanticAssertion(
            required_concepts=(
                (r"\bapis?\b",),
                (r"\bhuds?\b",),
                (r"latency|delay|response",),
                (r"flicker|flash|blink",),
            ),
        ),
    ),
    EvalCase(
        case_id="B3_stuttered_term",
        category="B_long_terms",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text="请帮我把 FastAPI，呃，把 FastAPI 的健康检查接口接上 PostgreSQL，确认一下连接池没有泄漏。",
        assertion=SemanticAssertion(
            required_concepts=(
                (r"\bfast\s*api\b",),
                (r"\bpostgresql\b",),
                (r"health",),
                (r"pool|connect",),
                (r"leak",),
            ),
        ),
    ),
    EvalCase(
        case_id="C1_affirm_then_multi_prohibit",
        category="C_multi_negation",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text="我们先用已有日志和固定音频建立可复现基线，暂时不要重构焦点切换模块，也不要增加关键词补丁，更不要盲目调阈值。",
        assertion=SemanticAssertion(
            required_concepts=(
                (r"baseline",),
                (r"log",),
                (r"audio",),
                (r"focus",),
                (r"keyword|patch",),
                (r"threshold",),
                (r"\b(?:not|never|neither|avoid|without)\b|n['’]t\b",),
            ),
        ),
    ),
    EvalCase(
        case_id="C2_cannot_shared_scope",
        category="C_multi_negation",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text="我们在优化端到端延迟的时候，既不能放宽原有的安全守卫，也不能破坏已经稳定的同语种听写功能。",
        assertion=SemanticAssertion(
            required_concepts=(
                (r"latency|delay",),
                (r"safety|security|guard|measure",),
                (r"same-language|same language",),
                (r"dictation|speech recognition|transcription",),
                (r"\b(?:not|never|neither|cannot|avoid|without)\b|n['’]t\b",),
            ),
            forbidden_patterns=(r"\bmultilingual\b",),
        ),
    ),
    EvalCase(
        case_id="C3_double_neg_plus_prohibit",
        category="C_multi_negation",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text="并不是不能优化翻译延迟，而是不要为了追求速度去牺牲语义的完整性和准确性。",
        assertion=SemanticAssertion(
            required_concepts=(
                (r"latency|delay",),
                (r"speed|fast",),
                (r"sacrific|compromis|trade",),
                (r"accura|complete|semantic|meaning",),
            ),
        ),
    ),
    EvalCase(
        case_id="C4_en_to_zh_multi_prohibit",
        category="C_multi_negation",
        source_lang="English",
        target_lang="Chinese",
        voice="Samantha",
        text="Please run the baseline script first, and do not delete the old backup files or modify the production config.",
        assertion=SemanticAssertion(
            required_concepts=(
                (r"基线|脚本",),
                (r"备份",),
                (r"配置",),
                (r"不要|别|勿|禁止|不能",),
            ),
        ),
        tts_rate=175,
    ),
    EvalCase(
        case_id="D1_five_sentence_monologue",
        category="D_completeness",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text=(
            "我今天下午完整跑了一轮跨语种听写测试。"
            "第一句普通短句的落字速度大概在一秒以内。"
            "第二句包含多重否定的句子因为触发了重试直接慢到了两秒以上。"
            "第三句接近二十秒的长句甚至因为术语校验失败被整句清空了。"
            "最后我们决定先建立固定音频基线再来做方案取舍。"
        ),
        assertion=SemanticAssertion(
            required_concepts=(
                (r"test",),
                (r"short|first",),
                (r"second|negat|retry",),
                (r"third|twent|20|long|clear|empty|filter|drop|reject",),
                (r"baseline|audio",),
            ),
            min_sentences=4,
        ),
    ),
    EvalCase(
        case_id="D2_verbose_oral_concise",
        category="D_completeness",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text="嗯，其实怎么说呢，我觉得吧，就是说咱们今天讨论的这个基线评测方案，整体思路还是挺清楚的，可以先跑起来看看效果。",
        assertion=SemanticAssertion(
            required_concepts=(
                (r"baseline|evaluation|plan|approach",),
                (r"clear",),
                (r"run|try|start|see|test",),
            ),
        ),
    ),
    EvalCase(
        case_id="E1_mid_pause_resumed_speech",
        category="E_streaming_pause",
        source_lang="Chinese",
        target_lang="English",
        voice="Tingting",
        text="我刚才把实时语音翻译和校验重试的整条链路都仔细梳理了一遍，发现长句阻塞单线程会导致后续音频排队",
        resumed_text="另外我们还需要把首译和重试的耗时分开统计。",
        mid_pause_seconds=0.38,
        assertion=SemanticAssertion(
            required_concepts=(
                (r"translat",),
                (r"validat|retry|chain|pipeline",),
                (r"thread|queue|block",),
                (r"separat|split|apart|stat|time|duration",),
            ),
        ),
    ),
    EvalCase(
        case_id="F1_zh_to_fr_guard",
        category="F_multilang_smoke",
        source_lang="Chinese",
        target_lang="French",
        voice="Tingting",
        text="请先把 FastAPI 连上 PostgreSQL 数据库，不要删除旧的配置文件，也不要修改端口 8080。",
        assertion=SemanticAssertion(
            required_concepts=(
                (r"\bfastapi\b",),
                (r"\bpostgresql\b",),
                (r"\b8080\b",),
                (r"\b(?:pas|jamais|ni|sans|évite\w*|interdit\w*)\b",),
            ),
        ),
    ),
)


def _trim_pcm16_silence(pcm: np.ndarray, threshold: int = 220, pad_lead_s: float = 0.03, pad_tail_s: float = 0.04) -> np.ndarray:
    non_zero = np.flatnonzero(np.abs(pcm) > threshold)
    if len(non_zero) > 0:
        lo = max(0, int(non_zero[0]) - int(pad_lead_s * SAMPLE_RATE))
        hi = min(len(pcm), int(non_zero[-1]) + int(pad_tail_s * SAMPLE_RATE))
        return pcm[lo:hi]
    return pcm


def _convert_wav_to_16k_pcm16(src_wav: Path, *, tight: bool = False) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        out_16k = Path(tmp) / "out16k.wav"
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1", str(src_wav), str(out_16k)],
            check=True,
            capture_output=True,
        )
        with wave.open(str(out_16k), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16).copy()
    if tight:
        return _trim_pcm16_silence(pcm, threshold=320, pad_lead_s=0.01, pad_tail_s=0.01)
    return _trim_pcm16_silence(pcm)


def _split_long_tts_clauses(text: str, max_chars: int = 58) -> list[str]:
    """Split long or multi-acronym paragraphs so each Qwen3-TTS call stays crisp without tail babble."""
    stripped = text.strip()
    ascii_words = len(re.findall(r"[A-Za-z0-9]+", stripped))
    effective_limit = 28 if (ascii_words >= 3 and re.search(r"[\u4e00-\u9fff]", stripped)) else max_chars
    if len(stripped) <= effective_limit:
        return [stripped]
    parts = [p for p in re.split(r"(?<=[。！？.!?])", stripped) if p.strip()]
    if len(parts) <= 1 or any(len(p) > effective_limit for p in parts):
        parts = [p for p in re.split(r"(?<=[。！？，,；;.!?])", stripped) if p.strip()]
    merged: list[str] = []
    buf = ""
    for part in parts:
        if buf and len(buf) + len(part) > effective_limit:
            merged.append(buf.strip())
            buf = part
        else:
            buf += part
    if buf.strip():
        merged.append(buf.strip())
    return merged or [stripped]


_QWEN_BATCH_SYNTH_SCRIPT = r"""
import json
import os
from pathlib import Path
import sys
import numpy as np
from mlx_audio.audio_io import write as audio_write
from mlx_audio.tts.utils import load as load_tts_model

os.environ.pop("HF_ENDPOINT", None)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
np.random.seed(42)
try:
    import mlx.core as mx
    mx.random.seed(42)
except Exception:
    pass

model = load_tts_model(spec["model"])
ref_audio = spec["ref_audio"]
ref_text = spec["ref_text"]

for job in spec["jobs"]:
    results = list(
        model.generate(
            text=job["text"],
            speed=1.0,
            lang_code=job["lang_code"],
            ref_audio=ref_audio,
            ref_text=ref_text,
            temperature=0.40,
            top_p=0.85,
            max_tokens=job["max_tokens"],
            verbose=False,
            stream=False,
        )
    )
    if not results:
        raise RuntimeError(f"Empty TTS output for {job['id']}")
    sr = results[0].sample_rate
    chunks = [np.array(r.audio) for r in results]
    audio = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    audio_write(job["out_wav"], audio, sr, format="wav")
    print(f"TTS synthesized {job['id']} ({len(audio)/sr:.2f}s)", flush=True)
"""


def _synth_segment_say_fallback(text: str, voice: str, rate: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        aiff_path = Path(tmp) / "seg.aiff"
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate), "-o", str(aiff_path), text],
            check=True,
            capture_output=True,
        )
        return _convert_wav_to_16k_pcm16(aiff_path)


def ensure_audio_fixtures(*, force: bool = False) -> dict[str, Path]:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    missing_cases: list[EvalCase] = []
    for case in EVAL_CASES:
        wav_path = AUDIO_DIR / f"{case.case_id}.wav"
        paths[case.case_id] = wav_path
        if force or not wav_path.exists():
            missing_cases.append(case)

    if not missing_cases:
        return paths

    lead_silence = np.zeros(int(0.24 * SAMPLE_RATE), dtype=np.int16)
    clause_join_silence = np.zeros(int(0.10 * SAMPLE_RATE), dtype=np.int16)
    tail_silence = np.zeros(int(1.30 * SAMPLE_RATE), dtype=np.int16)
    use_qwen_tts = QWEN_TTS_PYTHON.is_file() and QWEN_TTS_REF_AUDIO.is_file()

    if use_qwen_tts:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            jobs: list[dict[str, Any]] = []
            case_plan: list[tuple[EvalCase, list[Path], list[Path]]] = []
            for case in missing_cases:
                lang_code = "english" if case.source_lang.lower() == "english" else "chinese"
                max_tok = 280 if lang_code == "english" else 260
                seg1_Paths: list[Path] = []
                for idx, clause in enumerate(_split_long_tts_clauses(case.text)):
                    out_p = tmp_dir / f"{case.case_id}_p1_{idx}.wav"
                    jobs.append({
                        "id": f"{case.case_id}_p1_{idx}",
                        "text": clause,
                        "lang_code": lang_code,
                        "max_tokens": max_tok,
                        "out_wav": str(out_p),
                    })
                    seg1_Paths.append(out_p)
                seg2_Paths: list[Path] = []
                if case.resumed_text and case.mid_pause_seconds > 0:
                    for idx, clause in enumerate(_split_long_tts_clauses(case.resumed_text)):
                        out_p = tmp_dir / f"{case.case_id}_p2_{idx}.wav"
                        jobs.append({
                            "id": f"{case.case_id}_p2_{idx}",
                            "text": clause,
                            "lang_code": lang_code,
                            "max_tokens": max_tok,
                            "out_wav": str(out_p),
                        })
                        seg2_Paths.append(out_p)
                case_plan.append((case, seg1_Paths, seg2_Paths))

            spec_path = tmp_dir / "jobs.json"
            script_path = tmp_dir / "run_batch_tts.py"
            spec_path.write_text(
                json.dumps(
                    {
                        "model": QWEN_TTS_MODEL,
                        "ref_audio": str(QWEN_TTS_REF_AUDIO),
                        "ref_text": QWEN_TTS_REF_TEXT,
                        "jobs": jobs,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            script_path.write_text(_QWEN_BATCH_SYNTH_SCRIPT, encoding="utf-8")
            subprocess.run([str(QWEN_TTS_PYTHON), str(script_path), str(spec_path)], check=True)

            for case, s1_files, s2_files in case_plan:
                has_mid = bool(s2_files and case.mid_pause_seconds > 0)
                s1_pcms: list[np.ndarray] = []
                for idx, fp in enumerate(s1_files):
                    if idx > 0:
                        s1_pcms.append(clause_join_silence)
                    s1_pcms.append(_convert_wav_to_16k_pcm16(fp, tight=(has_mid and idx == len(s1_files) - 1)))
                seg1 = np.concatenate(s1_pcms)
                if has_mid:
                    mid_silence = np.zeros(int(round(case.mid_pause_seconds * SAMPLE_RATE)), dtype=np.int16)
                    s2_pcms: list[np.ndarray] = []
                    for idx, fp in enumerate(s2_files):
                        if idx > 0:
                            s2_pcms.append(clause_join_silence)
                        s2_pcms.append(_convert_wav_to_16k_pcm16(fp, tight=(idx == 0)))
                    seg2 = np.concatenate(s2_pcms)
                    full_pcm = np.concatenate([lead_silence, seg1, mid_silence, seg2, tail_silence])
                else:
                    full_pcm = np.concatenate([lead_silence, seg1, tail_silence])
                with wave.open(str(paths[case.case_id]), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(full_pcm.tobytes())
        return paths

    for case in missing_cases:
        seg1 = _synth_segment_say_fallback(case.text, case.voice, case.tts_rate)
        if case.resumed_text and case.mid_pause_seconds > 0:
            mid_silence = np.zeros(int(round(case.mid_pause_seconds * SAMPLE_RATE)), dtype=np.int16)
            seg2 = _synth_segment_say_fallback(case.resumed_text, case.voice, case.tts_rate)
            full_pcm = np.concatenate([lead_silence, seg1, mid_silence, seg2, tail_silence])
        else:
            full_pcm = np.concatenate([lead_silence, seg1, tail_silence])
        with wave.open(str(paths[case.case_id]), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(full_pcm.tobytes())
    return paths


def load_wav_float32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == SAMPLE_RATE and wf.getnchannels() == 1
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def evaluate_semantics(text: str, assertion: SemanticAssertion) -> tuple[bool, list[str]]:
    if not text or not text.strip():
        return False, ["empty_output"]
    failures: list[str] = []
    for group in assertion.required_concepts:
        if not any(re.search(pat, text, flags=re.IGNORECASE) for pat in group):
            failures.append(f"missing_concept:{group[0]}")
    for pat in assertion.forbidden_patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            failures.append(f"forbidden_match:{pat}")
    if assertion.expect_question and "?" not in text and "？" not in text:
        failures.append("missing_question_mark")
    if assertion.min_sentences > 1:
        sent_count = len([s for s in re.split(r"[.!?。！？；;]+", text.strip()) if s.strip()])
        if sent_count < assertion.min_sentences:
            failures.append(f"sentence_collapse:{sent_count}<{assertion.min_sentences}")
    return len(failures) == 0, failures


class _TimingTap:
    """Non-invasive timing tap around OralPolisher Pass 1 & Pass 2 calls."""

    def __init__(self, polisher: OralPolisher) -> None:
        self._polisher = polisher
        self.calls: list[dict[str, Any]] = []
        self._orig_gen_tr = polisher._generate_translation
        self._orig_gen_rep = polisher._generate_translation_repair

    def __enter__(self) -> "_TimingTap":
        def wrapped_tr(*args: Any, **kwargs: Any) -> str:
            t0 = time.perf_counter()
            out = self._orig_gen_tr(*args, **kwargs)
            ms = (time.perf_counter() - t0) * 1000.0
            self.calls.append({"stage": "pass1", "ms": round(ms, 1), "raw": out})
            return out

        def wrapped_rep(*args: Any, **kwargs: Any) -> str:
            t0 = time.perf_counter()
            out = self._orig_gen_rep(*args, **kwargs)
            ms = (time.perf_counter() - t0) * 1000.0
            self.calls.append({
                "stage": "retry",
                "ms": round(ms, 1),
                "raw": out,
                "failure_reason": kwargs.get("failure_reason", ""),
                "missing_tokens": kwargs.get("missing_tokens", []),
            })
            return out

        self._polisher._generate_translation = wrapped_tr  # type: ignore[method-assign]
        self._polisher._generate_translation_repair = wrapped_rep  # type: ignore[method-assign]
        return self

    def __exit__(self, *_: Any) -> None:
        self._polisher._generate_translation = self._orig_gen_tr  # type: ignore[method-assign]
        self._polisher._generate_translation_repair = self._orig_gen_rep  # type: ignore[method-assign]


def run_text_benchmark(polisher: OralPolisher) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for case in EVAL_CASES:
        source_full = (
            f"{case.text}{case.resumed_text}" if case.resumed_text else case.text
        )
        cfg = AsrConfig(
            language=case.source_lang,
            output_language=case.target_lang,
            oral_polish_enabled=True,
            vad_end_silence_seconds=1.0,
            system_prompt=DEFAULT_HOTWORDS_PROMPT,
            session_context="当前窗口：Codex",
        )
        with _TimingTap(polisher) as tap:
            res = polisher.process_final(source_full, cfg)

        pass1_ms = sum(c["ms"] for c in tap.calls if c["stage"] == "pass1")
        retry_ms = sum(c["ms"] for c in tap.calls if c["stage"] == "retry")
        pass1_raw = next((c["raw"] for c in tap.calls if c["stage"] == "pass1"), "")
        retry_raw = next((c["raw"] for c in tap.calls if c["stage"] == "retry"), "")
        rejected = res.mode == "fallback_rules"
        emitted_text = "" if rejected else res.text
        sem_ok, sem_failures = evaluate_semantics(emitted_text, case.assertion)

        checks_info = [
            {
                "src": c.source,
                "cand": c.candidate,
                "ratio": round(c.candidate / max(1, c.source), 3),
                "tier": c.tier,
                "hit_eos": c.hit_eos,
                "reason": c.reason,
            }
            for c in getattr(res, "translation_checks", ())
        ]

        results.append({
            "case_id": case.case_id,
            "category": case.category,
            "route": f"{case.source_lang}->{case.target_lang}",
            "source_chars": len(source_full),
            "mode": res.mode,
            "reason": res.reason,
            "rejected": rejected,
            "retried": retry_ms > 0 or len(checks_info) > 1,
            "pass1_ms": round(pass1_ms, 1),
            "retry_ms": round(retry_ms, 1),
            "total_ms": round(res.elapsed_ms, 1),
            "semantic_ok": sem_ok,
            "semantic_failures": sem_failures,
            "checks": checks_info,
            "pass1_text": pass1_raw,
            "retry_text": retry_raw,
            "final_text": emitted_text,
        })
    return results


class _CaptureCallback:
    def __init__(self) -> None:
        self.partials: list[tuple[int, str, float]] = []
        self.finals: list[dict[str, Any]] = []
        self.filtered: list[dict[str, Any]] = []
        self.warnings: list[tuple[str, str]] = []
        self._pending_route: dict[str, Any] = {}
        self._pending_source: str = ""

    def on_partial(self, uid: int, text: str, started_at: float) -> None:
        self.partials.append((uid, text, time.perf_counter()))

    def on_source_final(self, uid: int, text: str) -> None:
        self._pending_source = text

    def on_final_route(self, uid: int, out_lang: str, trans_active: bool, **kwargs: Any) -> None:
        self._pending_route = {"uid": uid, "out_lang": out_lang, "trans_active": trans_active, **kwargs}

    def on_final(self, uid: int, text: str, started_at: float) -> None:
        self.finals.append({
            "uid": uid,
            "text": text,
            "source_text": self._pending_source,
            "emitted_perf": time.perf_counter(),
            "route": dict(self._pending_route),
        })
        self._pending_source = ""
        self._pending_route = {}

    def on_filtered(self, uid: int, text: str, reason: str, started_at: float) -> None:
        self.filtered.append({
            "uid": uid,
            "text": text,
            "reason": reason,
            "emitted_perf": time.perf_counter(),
        })

    def on_warning(self, message: str, code: str = "") -> None:
        self.warnings.append((code, message))

    def on_error(self, message: str) -> None:
        raise RuntimeError(f"PartialEngine error: {message}")


def run_audio_benchmark(
    asr_model: Any,
    polisher: OralPolisher,
    audio_paths: dict[str, Path],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for case in EVAL_CASES:
        samples = load_wav_float32(audio_paths[case.case_id])
        total_blocks = len(samples) // BLOCK_SAMPLES
        blocks_data = [
            samples[i * BLOCK_SAMPLES : (i + 1) * BLOCK_SAMPLES]
            for i in range(total_blocks)
        ]
        audio_duration_s = total_blocks * BLOCK_SECONDS

        cfg = AsrConfig(
            language=case.source_lang,
            output_language=case.target_lang,
            oral_polish_enabled=True,
            vad_end_silence_seconds=1.0,
            system_prompt=DEFAULT_HOTWORDS_PROMPT,
            session_context="当前窗口：Codex",
        )
        cb = _CaptureCallback()
        engine = PartialEngine(cfg, cb)
        engine._model = asr_model
        engine._polisher = polisher
        engine._vad = create_speech_detector(cfg)
        engine._calibrated = True
        engine._set_threshold(cfg, 0.001)
        engine._configure_pre_roll()
        engine.set_listening(True)

        # Find where real-time pacing must begin:
        # - For mid-pause interruption cases (`E1`), pace the entire clip after the first 2.0s in real-time 20ms ticks
        #   so the 0.45s mid-pause and resumed speech race authentically against speculative translation.
        # - For normal cases, fast-stream the voiced body in 0.50s (25-block) partial chunks, then switch to exact
        #   real-time 20ms feeder pacing for the last 1.65s (tail speech + 1.30s trailing silence).
        if case.mid_pause_seconds > 0:
            realtime_start_idx = min(total_blocks, int(2.0 / BLOCK_SECONDS))
        else:
            realtime_start_idx = max(0, total_blocks - int(1.65 / BLOCK_SECONDS))

        stage1_asr_ms_records: list[float] = []
        last_backlog_ms = 0.0

        with _TimingTap(polisher) as tap:
            # Phase 1: Fast-stream body in 0.50s partial steps to populate authentic streaming encoder/KV caches.
            idx = 0
            step_blocks = int(0.50 / BLOCK_SECONDS)
            while idx < realtime_start_idx:
                end_idx = min(realtime_start_idx, idx + step_blocks)
                now_p = time.perf_counter()
                for j in range(idx, end_idx):
                    engine._audio_queue.put(AudioBlock(samples=blocks_data[j], captured_at=now_p))
                engine._drain_audio_blocks()
                if engine._utterance is not None:
                    # Force partial refresh interval eligibility during fast-forward body.
                    engine._utterance.last_partial_at = 0.0
                engine._process_active_utterance(1.0)
                idx = end_idx

            # Instrument Qwen3StreamingSession final/speculative decode time during Phase 2.
            orig_prefetch = engine._prefetch_speculative_final

            def timed_prefetch(utt: Any, **kw: Any) -> None:
                orig_prefetch(utt, **kw)
                if utt.speculative_final is not None:
                    stage1_asr_ms_records.append(float(utt.speculative_final.asr_ms))

            engine._prefetch_speculative_final = timed_prefetch  # type: ignore[method-assign]

            # Phase 2: Exact 20ms real-time microphone feeder thread vs worker loop!
            feeder_done = threading.Event()

            def feeder() -> None:
                next_tick = time.perf_counter()
                for j in range(realtime_start_idx, total_blocks):
                    now_t = time.perf_counter()
                    if next_tick > now_t:
                        time.sleep(next_tick - now_t)
                    cap_at = time.perf_counter()
                    engine._audio_queue.put(AudioBlock(samples=blocks_data[j], captured_at=cap_at))
                    engine._wake_event.set()
                    next_tick += BLOCK_SECONDS
                feeder_done.set()
                engine._wake_event.set()

            feeder_thread = threading.Thread(target=feeder, daemon=True)
            feeder_thread.start()

            deadline = time.perf_counter() + 18.0
            last_voice_perf: float | None = None
            while time.perf_counter() < deadline:
                engine._drain_audio_blocks()
                if engine._utterance is not None:
                    last_voice_perf = engine._utterance.last_voice_at
                    last_backlog_ms = max(last_backlog_ms, engine._utterance.max_backlog_ms)
                engine._process_active_utterance(1.0)
                if feeder_done.is_set() and engine._audio_queue.empty() and not engine._pending_audio_blocks:
                    if engine._utterance is None and (cb.finals or cb.filtered):
                        break
                if engine._audio_queue.empty() and not engine._pending_audio_blocks:
                    engine._wake_event.wait(timeout=0.015)
                    engine._wake_event.clear()

            feeder_thread.join(timeout=2.0)
            if engine._utterance is not None:
                last_voice_perf = engine._utterance.last_voice_at
                last_backlog_ms = max(last_backlog_ms, engine._utterance.max_backlog_ms)
                engine._finalize_utterance(engine._utterance, force_short=True, reason="flush")
                engine._release_utterance()
            engine.set_listening(False)

        pass1_ms = sum(c["ms"] for c in tap.calls if c["stage"] == "pass1")
        retry_ms = sum(c["ms"] for c in tap.calls if c["stage"] == "retry")
        pass1_calls = sum(1 for c in tap.calls if c["stage"] == "pass1")
        retry_calls = sum(1 for c in tap.calls if c["stage"] == "retry")

        final_ev = cb.finals[-1] if cb.finals else None
        filt_ev = cb.filtered[-1] if cb.filtered else None
        emitted_text = " ".join(f["text"] for f in cb.finals).strip()
        source_asr = " ".join(f["source_text"] for f in cb.finals if f.get("source_text")).strip()
        end_perf = (
            final_ev["emitted_perf"]
            if final_ev is not None
            else (filt_ev["emitted_perf"] if filt_ev is not None else None)
        )
        speech_end_to_emit_ms = (
            round(max(0.0, (end_perf - last_voice_perf) * 1000.0), 1)
            if (end_perf is not None and last_voice_perf is not None)
            else None
        )
        sem_ok, sem_failures = evaluate_semantics(emitted_text, case.assertion)

        results.append({
            "case_id": case.case_id,
            "category": case.category,
            "audio_s": round(audio_duration_s, 2),
            "finals_count": len(cb.finals),
            "filtered_reasons": [f["reason"] for f in cb.filtered],
            "speech_end_to_emit_ms": speech_end_to_emit_ms,
            "stage1_asr_ms": round(stage1_asr_ms_records[-1], 1) if stage1_asr_ms_records else 0.0,
            "pass1_ms": round(pass1_ms, 1),
            "retry_ms": round(retry_ms, 1),
            "pass1_calls": pass1_calls,
            "retry_calls": retry_calls,
            "backlog_ms": round(last_backlog_ms, 1),
            "semantic_ok": sem_ok,
            "semantic_failures": sem_failures,
            "asr_source": source_asr,
            "final_text": emitted_text,
        })
    return results


def summarize_results(text_res: list[dict[str, Any]], audio_res: list[dict[str, Any]]) -> dict[str, Any]:
    def _p(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return round(s[min(len(s) - 1, max(0, ceil(q * len(s)) - 1))], 1)

    t_times = [r["total_ms"] for r in text_res]
    a_e2e = [r["speech_end_to_emit_ms"] for r in audio_res if r["speech_end_to_emit_ms"] is not None]
    a_backlog = [r["backlog_ms"] for r in audio_res]
    return {
        "text_suite": {
            "total": len(text_res),
            "semantic_pass": sum(1 for r in text_res if r["semantic_ok"]),
            "rejected_count": sum(1 for r in text_res if r["rejected"]),
            "retried_count": sum(1 for r in text_res if r["retried"]),
            "translate_median_ms": round(median(t_times), 1) if t_times else 0.0,
            "translate_p90_ms": _p(t_times, 0.90),
            "translate_max_ms": max(t_times) if t_times else 0.0,
        },
        "audio_suite": {
            "total": len(audio_res),
            "semantic_pass": sum(1 for r in audio_res if r["semantic_ok"]),
            "filtered_count": sum(1 for r in audio_res if r["filtered_reasons"] and not r["final_text"]),
            "retried_count": sum(1 for r in audio_res if r["retry_calls"] > 0),
            "e2e_median_ms": round(median(a_e2e), 1) if a_e2e else 0.0,
            "e2e_p90_ms": _p(a_e2e, 0.90),
            "e2e_max_ms": max(a_e2e) if a_e2e else 0.0,
            "backlog_max_ms": max(a_backlog) if a_backlog else 0.0,
        },
    }


def run_repair_microbench(polisher: OralPolisher) -> dict[str, Any]:
    """Measure real-MLX retry latency & bit-exactness when Pass 1 genuinely needs repair."""
    # Warm repair prefix cache once so steady-state cached repair is measured fairly.
    if hasattr(polisher, "_ensure_repair_prefix_cache"):
        polisher._ensure_repair_prefix_cache("English")

    # 1) Single-sentence CJK leak: compare uncached _lm_generate_with_eos vs Draft-Speculative Repair.
    src_1 = "我们在排查这个模块的时候检查了所有的连接池配置，发现高并发请求下的响应延迟非常稳定。"
    faulty_draft_1 = (
        "We checked all connection pool configurations while 排查 this module, "
        "and found that response latency under high-concurrency requests is very stable."
    )
    prompt_1 = polisher._build_translation_repair_prompt(
        src_1, "English", missing_tokens=[], failure_reason="untranslated_cjk"
    )
    t0 = time.perf_counter()
    legacy_out = polisher._lm_generate_with_eos(prompt_1, max_tokens=160)
    legacy_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    t1 = time.perf_counter()
    fast_out = polisher._generate_translation_repair(
        src_1,
        "English",
        max_tokens=160,
        missing_tokens=[],
        failure_reason="untranslated_cjk",
        draft_text=faulty_draft_1,
    )
    fast_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    # 2) 3-sentence localized retry vs full-paragraph legacy retry.
    src_3 = (
        "我今天先把数据库连接池的参数调大了一倍。"
        "压测的时候发现内存占用完全没有异常增长。"
        "明天上午我们就可以准备灰度发布了。"
    )
    faulty_pass1_local = (
        "I doubled the database connection pool parameters today. "
        "During load testing we found that 内存 usage showed no abnormal growth at all. "
        "Tomorrow morning we can prepare for the canary release."
    )
    prompt_3 = polisher._build_translation_repair_prompt(
        src_3, "English", missing_tokens=[], failure_reason="untranslated_cjk"
    )
    t2 = time.perf_counter()
    _ = polisher._lm_generate_with_eos(prompt_3, max_tokens=200)
    legacy_3_ms = round((time.perf_counter() - t2) * 1000.0, 1)

    cfg_en = AsrConfig(language="Chinese", output_language="English", session_context="当前窗口：Codex")
    orig_gen = polisher._generate_translation
    try:
        polisher._generate_translation = lambda *_a, **_kw: faulty_pass1_local  # type: ignore[method-assign]
        t3 = time.perf_counter()
        loc_res = polisher.process_final(src_3, cfg_en)
        localized_3_ms = round((time.perf_counter() - t3) * 1000.0, 1)
    finally:
        polisher._generate_translation = orig_gen  # type: ignore[method-assign]

    # 3) 3-sentence dropped-middle-sentence recovery on real MLX.
    dropped_mid_pass1 = (
        "I doubled the database connection pool parameters today. "
        "Tomorrow morning we can prepare for the canary release."
    )
    first_call = True

    def _drop_once(*args: Any, **kwargs: Any) -> str:
        nonlocal first_call
        if first_call:
            first_call = False
            return dropped_mid_pass1
        return orig_gen(*args, **kwargs)

    try:
        polisher._generate_translation = _drop_once  # type: ignore[method-assign]
        drop_rec = polisher.process_final(src_3, cfg_en)
    finally:
        polisher._generate_translation = orig_gen  # type: ignore[method-assign]

    return {
        "single_sentence_repair": {
            "legacy_uncached_ms": legacy_ms,
            "draft_speculative_ms": fast_ms,
            "speedup_x": round(legacy_ms / max(1.0, fast_ms), 2),
            "bit_exact_match": legacy_out.strip() == fast_out.strip(),
            "output": fast_out.strip(),
        },
        "three_sentence_localized_repair": {
            "legacy_full_paragraph_ms": legacy_3_ms,
            "localized_draft_speculative_ms": localized_3_ms,
            "speedup_x": round(legacy_3_ms / max(1.0, localized_3_ms), 2),
            "reason": loc_res.reason,
            "output": loc_res.text,
        },
        "dropped_sentence_recovery": {
            "pass1_tier": drop_rec.translation_checks[0].tier if drop_rec.translation_checks else "",
            "recovered_reason": drop_rec.reason,
            "elapsed_ms": round(drop_rec.elapsed_ms, 1),
            "has_middle_memory_clause": bool(re.search(r"memory|load|stress|press", drop_rec.text, re.I)),
            "output": drop_rec.text,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regen-audio", action="store_true", help="Force regenerate TTS WAV fixtures")
    parser.add_argument("--text-only", action="store_true", help="Run controlled transcript translation suite only")
    parser.add_argument("--save", type=Path, default=None, help="Save full JSON report to path")
    args = parser.parse_args()

    cfg = AsrConfig(oral_polish_enabled=True, output_language="English")
    polisher = OralPolisher(resolve_model=OralPolisher._resolve_local_cache)
    if not polisher.preload_if_cached(cfg.oral_polish_model, target_language="English", domain="technical"):
        raise SystemExit(f"Translation model {cfg.oral_polish_model} not cached locally.")
    polisher.preload_if_cached(cfg.oral_polish_model, target_language="Chinese", domain="technical")
    polisher.preload_if_cached(cfg.oral_polish_model, target_language="French", domain="technical")
    # Warm English cache right before benchmark.
    polisher.warm_touch(AsrConfig(language="Chinese", output_language="English", session_context="当前窗口：Codex"))

    print("=== Running Controlled Transcript Translation Suite (14 cases) ===")
    text_results = run_text_benchmark(polisher)
    for r in text_results:
        status = "PASS" if r["semantic_ok"] else f"FAIL({','.join(r['semantic_failures'])})"
        print(
            f"[TEXT] {r['case_id']:28s} | {r['reason']:32s} | "
            f"p1={r['pass1_ms']:6.1f}ms retry={r['retry_ms']:6.1f}ms tot={r['total_ms']:6.1f}ms | {status}"
        )

    audio_results: list[dict[str, Any]] = []
    if not args.text_only:
        print("\n=== Ensuring Fixed 16kHz Mono WAV Fixtures ===")
        audio_paths = ensure_audio_fixtures(force=args.regen_audio)
        print(f"Fixtures ready in {AUDIO_DIR} ({len(audio_paths)} files). Loading ASR model {cfg.model}...")
        from asr.streaming_decoder import warm_up_session_for_streaming

        asr_model = load_model(cfg.model, hf_endpoint_mode=cfg.hf_endpoint_mode)
        warm_up_asr_model(asr_model, cfg)
        warm_up_session_for_streaming(
            asr_model,
            AsrConfig(
                language="Chinese",
                output_language="English",
                system_prompt=DEFAULT_HOTWORDS_PROMPT,
                session_context="当前窗口：Codex",
            ),
            warm_encoder=True,
            touch_decoder_if_cached=True,
        )
        polisher.warm_touch(AsrConfig(language="Chinese", output_language="English", session_context="当前窗口：Codex"))

        print("\n=== Running Fixed-Audio Streaming E2E Suite (14 cases) ===")
        audio_results = run_audio_benchmark(asr_model, polisher, audio_paths)
        for r in audio_results:
            status = "PASS" if r["semantic_ok"] else f"FAIL({','.join(r['semantic_failures'])})"
            e2e_str = f"{r['speech_end_to_emit_ms']:6.1f}ms" if r["speech_end_to_emit_ms"] is not None else "   N/A  "
            print(
                f"[AUDIO] {r['case_id']:28s} | audio={r['audio_s']:5.2f}s | e2e={e2e_str} "
                f"(asr1={r['stage1_asr_ms']:5.1f} p1={r['pass1_ms']:6.1f} retry={r['retry_ms']:6.1f} "
                f"backlog={r['backlog_ms']:6.1f}ms) | {status}"
            )

    summary = summarize_results(text_results, audio_results)
    repair_micro = {}
    if hasattr(polisher, "_generate_draft_speculative_cached"):
        print("\n=== Running Real-MLX Repair & Dropped-Sentence Micro-Benchmark ===")
        repair_micro = run_repair_microbench(polisher)
        print(json.dumps(repair_micro, ensure_ascii=False, indent=2))

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "summary": summary,
            "repair_microbench": repair_micro,
            "text_results": text_results,
            "audio_results": audio_results,
        }
        args.save.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved baseline report to {args.save}")


if __name__ == "__main__":
    main()
