"""Bounded ASR vocabulary hints. Never rewrite the transcript here."""
from itertools import zip_longest
import re

from asr.asr_core import HOTWORDS_PREFIX_MARKER


def _name(pattern: str) -> str:
    # ASCII boundaries allow "检查GitHub仓库" without matching "mygithubtest".
    return rf"(?<![A-Za-z0-9_])(?i:{pattern})(?![A-Za-z0-9_])"


_TOPICS = (
    (re.compile(_name("macosasr|silero|coreaudio|asr|vad") + r"|语音识别|语音活动检测"),
     ("macosAsr", "Silero", "CoreAudio", "ASR", "VAD", "Qwen", "麦克风", "日志")),
    (re.compile(_name("github|gitlab|git") + r"|推送到远端|提交代码|代码分支|远端分支|代码仓库|主干分支"),
     ("GitHub", "GitLab", "Git", "commit", "分支", "主干", "远端", "仓库")),
    (re.compile(_name("mimo|isac") + r"|(?<![A-Za-z0-9_])[56]G(?![A-Za-z0-9_])"
                r"|波束赋形|信道估计|通信系统|基站|数字孪生|空口协议"),
     ("6G", "T-MIMO", "ISAC", "波束赋形", "信道估计", "数字孪生", "空口", "基站")),
    (re.compile(_name("mlx|qwen|transformer|embedding") + r"|大模型|推理引擎"),
     ("MLX", "Qwen", "Transformer", "Token", "Embedding")),
)


def topic_terms(source: str) -> tuple[str, ...]:
    """Share the eight-term budget across domains in one sentence or window."""
    groups = [terms for pattern, terms in _TOPICS if pattern.search(source)]
    ordered = (word for row in zip_longest(*groups) for word in row if word)
    return tuple(dict.fromkeys(ordered))[:8]


def merge_terms(base: str, extra: tuple[str, ...]) -> str:
    """Preserve user entries and non-vocabulary lines. Cap automatic additions."""
    if not extra:
        return base
    lines = []
    insert_at = None
    words = {}
    for line in base.splitlines():
        if not line.startswith(HOTWORDS_PREFIX_MARKER):
            lines.append(line)
            continue
        if insert_at is None:
            insert_at = len(lines)
        for word in re.split(r"[,，、;；]", line[len(HOTWORDS_PREFIX_MARKER):]):
            word = word.strip()
            if word:
                words.setdefault(word.casefold(), word)
    size = len(HOTWORDS_PREFIX_MARKER) + len(", ".join(words.values()))
    for word in extra:
        cost = len(word) + (2 if words else 0)
        if word.casefold() not in words and len(words) < 80 and size + cost <= 600:
            words[word.casefold()] = word
            size += cost
    lines.insert(insert_at if insert_at is not None else len(lines),
                 HOTWORDS_PREFIX_MARKER + ", ".join(words.values()))
    return "\n".join(lines)
