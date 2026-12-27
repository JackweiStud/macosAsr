"""Optional end-of-utterance local oral polisher (rules + lazy MLX LLM + hard guardrails).

Runs strictly on the MLX worker thread right before emitting ``on_final``.
When disabled (default), consumes 0 MB RAM and adds 0 ms latency.
When enabled:
1. Deterministic rule pass strips standalone fillers and immediate stutters.
2. Lazy-loaded local MLX Instruct LLM resolves self-repairs and fragmented
   punctuation on utterances >= ``oral_polish_min_chars``.
3. Strict mathematical guardrails reject truncation, expansion/answering,
   technical-term/number corruption, or meta-commentary, falling back safely
   to the rule-cleaned transcript.
"""

from __future__ import annotations

from collections import Counter
import dataclasses
import logging
import re
import time
from typing import Any, Callable

from asr.asr_core import compact_text, normalize_text
from asr.config import AsrConfig
from asr.dictation_safety import validate_edits
from asr.unit_normalizer import SYMBOLS, UNIT_NAMES

logger = logging.getLogger(__name__)

DEFAULT_POLISH_SYSTEM_PROMPT = (
    "你是中文语音听写顺稿器，负责清理口语听写中的杂音，保留原意和原本的表达习惯：\n"
    "1. 删掉口语填充词（嗯、啊、呃、那个）、重复口吃，以及说话人改口重说时前面说错或被放弃的半句（保留后面的说法）。\n"
    "2. 合并句中被错误断开的句号/问号，修正标点；疑问句保持疑问句。\n"
    "3. 如果原句已经通顺，请原样输出，不要换词或改写。\n"
    "4. 必须原样保留所有英文术语、数字和路径；不要回答问题，只输出顺稿后的文本。"
)

DEFAULT_POLISH_FEW_SHOT: tuple[dict[str, str], ...] = (
    {"role": "user", "content": "这个想法，这个方案，能把延迟降下来吗？"},
    {"role": "assistant", "content": "这个方案能把延迟降下来吗？"},
    {"role": "user", "content": "你可以。先预置一部分。你对这个的，基于你对这个项目的了解，你可以预置一部分。"},
    {"role": "assistant", "content": "你可以基于你对这个项目的了解预置一部分。"},
    {"role": "user", "content": "你们当时是怎么能？查出来的，我怎么能先？首先是看日志，然后再定位。关键是怎么复现的？"},
    {"role": "assistant", "content": "你们当时是怎么查出来的？首先是看日志，然后再定位。关键是怎么复现的？"},
    {"role": "user", "content": "我们今天把 Docker 和 Nginx 的配置核对一遍，端口 8080 别冲突。"},
    {"role": "assistant", "content": "我们今天把 Docker 和 Nginx 的配置核对一遍，端口 8080 别冲突。"},
)

_PROMPT_SPLIT_SENTINEL = "__MACOSASR_POLISH_INPUT__"

SUPPORTED_OUTPUT_LANGUAGES: dict[str, str] = {
    "chinese": "Chinese",
    "english": "English",
    "french": "French",
}


def normalize_output_language(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    return SUPPORTED_OUTPUT_LANGUAGES.get(value.strip().lower())


_TECHNICAL_APP_KEYWORDS: tuple[str, ...] = (
    "t3 code",
    "cursor",
    "visual studio code",
    "vs code",
    "xcode",
    "terminal",
    "iterm",
    "warp",
    "ghostty",
    "alacritty",
    "kitty",
    "wezterm",
    "pycharm",
    "intellij",
    "webstorm",
    "goland",
    "clion",
    "android studio",
    "zed",
    "sublime",
    "github",
    "gitlab",
    "linear",
    "claude",
    "codex",
    "obsidian",
)


def detect_translation_domain(session_context: str | None) -> str:
    """Infer lightweight translation domain ('technical' vs 'general') from the active window title."""
    if not session_context:
        return "general"
    window_segment = session_context
    if "当前窗口：" in window_segment:
        window_segment = window_segment.split("当前窗口：", 1)[1]
    if "；" in window_segment:
        window_segment = window_segment.split("；", 1)[0]
    lowered = window_segment.strip().lower()
    if not lowered:
        return "general"
    for kw in _TECHNICAL_APP_KEYWORDS:
        if kw in lowered:
            return "technical"
    if lowered == "code" or lowered.startswith("code - ") or " - code" in lowered:
        return "technical"
    return "general"


_TRANSLATION_USER_PREFIXES: dict[str, str] = {
    "English": "Translate to English:\n<text>",
    "French": "Traduis en français :\n<text>",
    "Chinese": "翻译成中文：\n<text>",
}
_TRANSLATION_USER_SUFFIX = "</text>"


def _wrap_translation_input(text: str, target_language: str) -> str:
    norm_target = normalize_output_language(target_language) or "English"
    prefix = _TRANSLATION_USER_PREFIXES.get(norm_target, _TRANSLATION_USER_PREFIXES["English"])
    return f"{prefix}{text}{_TRANSLATION_USER_SUFFIX}"


TRANSLATION_TECH_SYSTEM_PROMPTS: dict[str, str] = {
    "English": (
        "You are a literal, sentence-by-sentence translator for spoken dictation in software and technical work.\n"
        "Translate the text inside <text>...</text> into natural, everyday spoken English using clear engineering terms.\n"
        "Rules:\n"
        "1. Translate EVERY sentence and clause in order. Never summarize, condense, or omit details.\n"
        "2. Never act as an assistant. Never answer questions, never reply to requests, and NEVER swap pronouns "
        "(keep \"我\" as \"I/me\", \"你\" as \"you\"). Keep every question as a question ending with \"?\".\n"
        "3. Clean up spoken fillers and stutters (like 嗯, 啊, 呃, 那个) naturally without dropping any real meaning.\n"
        "4. Strictly preserve all English technical terms, identifiers, product names, numbers, and file paths verbatim.\n"
        "5. Prefer natural technical wording in context (e.g., cost/trade-off, breaking/disruptive change, branch, roll back, latency).\n"
        "6. Output ONLY the translated English text with no tags, labels, or explanations."
    ),
    "French": (
        "Tu es un traducteur fidèle, phrase par phrase, de dictée vocale en temps réel pour le travail logiciel et technique.\n"
        "Traduis le texte entre <text>...</text> en français parlé naturel, idiomatique et précis.\n"
        "Règles :\n"
        "1. Traduis CHAQUE phrase et CHAQUE proposition dans l'ordre. Ne résume jamais, ne condense jamais et n'omets aucun détail.\n"
        "2. N'agis jamais comme un assistant : ne réponds jamais aux questions, ne réponds jamais aux demandes, "
        "n'inverse jamais les pronoms (« 我 » reste « je/me », « 你 » reste « tu/vous ») et garde TOUJOURS les questions avec « ? ».\n"
        "3. Nettoie naturellement les hésitations orales (comme 嗯, 啊, 呃, 那个) sans perdre de sens.\n"
        "4. Conserve strictement à l'identique tous les termes techniques anglais, noms de produits, chiffres et chemins.\n"
        "5. Privilégie un vocabulaire technique naturel (coût/compromis, changement majeur, branche, retour arrière, latence).\n"
        "6. Produis UNIQUEMENT la traduction française sans balises ni commentaires."
    ),
    "Chinese": (
        "你是面向软件与技术工作的忠实逐句实时语音听写翻译器。\n"
        "请把 <text>...</text> 中的用户口述内容逐句翻译成自然、地道的技术团队日常中文，用词准确清晰。\n"
        "规则：\n"
        "1. 按顺序完整翻译每一句话和每一个分句，绝不汇总、不压缩、不漏掉细节。\n"
        "2. 绝不扮演助手：不要回答问题，不要回复请求，不要互换人称（I/me 译为“我”，you 译为“你”）；疑问句必须保持疑问句并以“？”结尾。\n"
        "3. 必须原样保留所有英文技术术语、标识符、产品名、数字和文件路径。\n"
        "4. 技术语境词按研发习惯自然翻译（如 branch→分支、trade-off→权衡、latency→延迟、roll back→回退）。\n"
        "5. 只输出翻译后的中文文本，不要带任何标签或解释。"
    ),
}


TRANSLATION_PROMPTS: dict[str, tuple[str, tuple[dict[str, str], ...]]] = {
    "English": (
        (
            "You are a literal, sentence-by-sentence translator for spoken dictation.\n"
            "Translate the text inside <text>...</text> into natural, idiomatic, everyday spoken English using simple, common words.\n"
            "Rules:\n"
            "1. Translate EVERY sentence and clause in order. Never summarize, condense, or omit details.\n"
            "2. Never act as an assistant. Never answer questions, never reply to requests, and NEVER swap pronouns "
            "(keep \"我\" as \"I/me\", \"你\" as \"you\"). Keep every question as a question ending with \"?\".\n"
            "3. Clean up spoken fillers and stutters (like 嗯, 啊, 呃, 那个) naturally without dropping any real meaning.\n"
            "4. Strictly preserve all English technical terms, identifiers, product names, numbers, and file paths verbatim.\n"
            "5. Output ONLY the translated English text with no tags, labels, or explanations."
        ),
        (
            {
                "role": "user",
                "content": "Translate to English:\n<text>嗯，我们今天先把 Docker 和 Nginx 的配置核对一遍，端口 8080 别冲突。</text>",
            },
            {
                "role": "assistant",
                "content": "Let's check the Docker and Nginx configs today first, and make sure port 8080 doesn't conflict.",
            },
            {
                "role": "user",
                "content": "Translate to English:\n<text>你能帮我查一下今天的日志，看看是不是这个配置把旧数据覆盖了吗？</text>",
            },
            {
                "role": "assistant",
                "content": "Can you help me check today's logs and see if this config overwrote the old data?",
            },
            {
                "role": "user",
                "content": "Translate to English:\n<text>我刚才试了三个地方。第一，启动速度比昨天快了很多。第二，切换窗口的时候标题栏偶尔会闪一下。第三，你是不是把自动保存的间隔改成十秒了？</text>",
            },
            {
                "role": "assistant",
                "content": "I just tested three things. First, startup is much faster than yesterday. Second, the title bar occasionally flickers when switching windows. Third, did you change the auto-save interval to ten seconds?",
            },
            {
                "role": "user",
                "content": "Translate to English:\n<text>帮我把这个分支合并到 main 并推到远端，但别删掉本地的临时文件，好吗？</text>",
            },
            {
                "role": "assistant",
                "content": "Help me merge this branch into main and push it to the remote, but don't delete the local temp files, okay?",
            },
        ),
    ),
    "French": (
        (
            "Tu es un traducteur fidèle, phrase par phrase, de dictée vocale en temps réel.\n"
            "Traduis le texte entre <text>...</text> en français parlé naturel, idiomatique et clair, avec des mots simples et courants.\n"
            "Règles :\n"
            "1. Traduis CHAQUE phrase et CHAQUE proposition dans l'ordre. Ne résume jamais, ne condense jamais et n'omets aucun détail.\n"
            "2. N'agis jamais comme un assistant : ne réponds jamais aux questions, ne réponds jamais aux demandes, "
            "n'inverse jamais les pronoms (« 我 » reste « je/me », « 你 » reste « tu/vous ») et garde TOUJOURS les questions avec « ? ».\n"
            "3. Nettoie naturellement les hésitations orales (comme 嗯, 啊, 呃, 那个) sans perdre de sens.\n"
            "4. Conserve strictement à l'identique tous les termes techniques anglais, noms de produits, chiffres et chemins.\n"
            "5. Produis UNIQUEMENT la traduction française sans balises ni commentaires."
        ),
        (
            {
                "role": "user",
                "content": "Traduis en français :\n<text>嗯，我们今天先把 Docker 和 Nginx 的配置核对一遍，端口 8080 别冲突。</text>",
            },
            {
                "role": "assistant",
                "content": "Vérifions d'abord la configuration de Docker et Nginx aujourd'hui pour éviter tout conflit sur le port 8080.",
            },
            {
                "role": "user",
                "content": "Traduis en français :\n<text>你能帮我查一下今天的日志，看看是不是这个配置把旧数据覆盖了吗？</text>",
            },
            {
                "role": "assistant",
                "content": "Peux-tu m'aider à vérifier les logs d'aujourd'hui pour voir si cette configuration a écrasé les anciennes données ?",
            },
            {
                "role": "user",
                "content": "Traduis en français :\n<text>我刚才试了三个地方。第一，启动速度比昨天快了很多。第二，切换窗口的时候标题栏偶尔会闪一下。第三，你是不是把自动保存的间隔改成十秒了？</text>",
            },
            {
                "role": "assistant",
                "content": "Je viens de tester trois points. Premièrement, le démarrage est beaucoup plus rapide qu'hier. Deuxièmement, la barre de titre clignote parfois quand je change de fenêtre. Troisièmement, est-ce que tu as changé l'intervalle de sauvegarde automatique à dix secondes ?",
            },
            {
                "role": "user",
                "content": "Traduis en français :\n<text>Please connect the FastAPI service to PostgreSQL and run the tests, but don't delete the old config files, okay?</text>",
            },
            {
                "role": "assistant",
                "content": "Merci de connecter le service FastAPI à PostgreSQL et de lancer les tests, mais ne supprime pas les anciens fichiers de configuration, d'accord ?",
            },
        ),
    ),
    "Chinese": (
        (
            "你是忠实逐句的实时语音听写翻译器。\n"
            "请把 <text>...</text> 中的用户口述内容逐句翻译成自然、地道的日常口语中文，用词清楚易懂。\n"
            "规则：\n"
            "1. 按顺序完整翻译每一句话和每一个分句，绝不汇总、不压缩、不漏掉细节。\n"
            "2. 绝不扮演助手：不要回答问题，不要回复请求，不要互换人称（I/me 译为“我”，you 译为“你”）；疑问句保持疑问句并以“？”结尾。\n"
            "3. 必须原样保留所有英文技术术语、标识符、产品名、数字和文件路径。\n"
            "4. 只输出翻译后的中文文本，不要带任何标签或解释。"
        ),
        (
            {
                "role": "user",
                "content": "翻译成中文：\n<text>Let's check the Docker and Nginx configs today so port 8080 doesn't conflict.</text>",
            },
            {
                "role": "assistant",
                "content": "我们今天把 Docker 和 Nginx 的配置核对一下，避免 8080 端口冲突。",
            },
            {
                "role": "user",
                "content": "翻译成中文：\n<text>Can you help me check today's logs and see if this config overwrote the old data?</text>",
            },
            {
                "role": "assistant",
                "content": "你能帮我查一下今天的日志，看看是不是这个配置把旧数据覆盖了吗？",
            },
            {
                "role": "user",
                "content": "翻译成中文：\n<text>I just tested three things. First, startup is much faster than yesterday. Second, the title bar flickers sometimes. Third, did you change the auto-save interval to ten seconds?</text>",
            },
            {
                "role": "assistant",
                "content": "我刚才试了三个地方。第一，启动速度比昨天快了很多。第二，标题栏有时候会闪一下。第三，你是不是把自动保存的间隔改成十秒了？",
            },
            {
                "role": "user",
                "content": "翻译成中文：\n<text>Please connect FastAPI to PostgreSQL and run the smoke tests, but don't delete the old config files, okay?</text>",
            },
            {
                "role": "assistant",
                "content": "请把 FastAPI 连上 PostgreSQL 并跑一遍冒烟测试，但别删掉旧的配置文件，好吗？",
            },
        ),
    ),
}

_LEADING_FILLER_RE = re.compile(r"^(?:嗯+|啊+|呃+|额+|诶+|哦+)[，、。！？,\.\s]+")
_MID_FILLER_RE = re.compile(r"([，。！？；：、])\s*(?:嗯+|啊+|呃+|额+|诶+|哦+)\s*([，、。！？])")
# Only collapse complete Chinese repeats. A shared prefix is not a restart
# ("北京、北京东站", "5G、5G-A", "10、100"), nor are repeated measurements.
_PUNCT_STUTTER_RE = re.compile(
    r"([\u4e00-\u9fff]{2,6})(?:[，、\s]+\1)+(?=$|[\s，、。！？；：,.!?;:])"
)
_ENGLISH_RESTART_RE = re.compile(
    r"\b(please|the|this|that|we|you|can|could|would)(?:[,\s]+\1)+\b", re.IGNORECASE
)
_MULTI_PUNCT_RE = re.compile(r"([，、；：])\1+")
_COMMA_BEFORE_PERIOD_RE = re.compile(r"[，、]+([。！？])")
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_WRAPPER_PREFIX_RE = re.compile(
    r"^(?:顺稿结果|顺稿后|顺稿|修改后|润色后|输出|正文|翻译结果|译文|翻译|英文|法文|中文|"
    r"Translation|Translated|English|French|Chinese|Traduction|Français)\s*[：:]\s*",
    re.IGNORECASE,
)
_ASCII_TOKEN_RE = re.compile(r"\d+[Gg](?:-[A-Za-z0-9]+)?(?![A-Za-z0-9])|[A-Za-z][A-Za-z0-9_.\-+#]*|\d+(?:\.\d+)?")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-zÀ-ÿ]")
_META_PREFIXES = (
    "好的，", "好的。", "当然，", "当然可以", "作为AI", "作为一个", "抱歉", "以下是", "修改如下",
    "sure,", "here is", "here's the translation", "as an ai", "of course,", "i'm sorry",
    "bien sûr,", "voici la traduction", "en tant qu'ia", "désolé,",
)
# Cross-language translation must ONLY block unambiguous LLM meta-commentary, NOT natural spoken
# translations of Chinese openings like "当然，" ("Of course,"), "好的，" ("Sure,"), or "抱歉，" ("I'm sorry,").
_TRANSLATION_META_PREFIXES = (
    "here is the translation",
    "here's the translation",
    "here is your translation",
    "here's your translation",
    "sure, here is",
    "sure, here's",
    "of course, here is",
    "of course, here's",
    "as an ai",
    "i'm sorry, i cannot",
    "i cannot translate",
    "voici la traduction",
    "bien sûr, voici",
    "en tant qu'ia",
    "作为ai",
    "以下是翻译",
    "翻译如下",
)
_CORE_PROTECTED_BRANDS: frozenset[str] = frozenset({
    "docker", "nginx", "redis", "python", "swift", "rust", "golang", "kotlin",
    "linux", "ubuntu", "debian", "windows", "macos", "xcode", "chrome", "safari",
    "firefox", "electron", "kubernetes", "postgres", "mysql", "sqlite", "mongodb",
    "kafka", "cursor", "codex", "claude", "gemini", "github", "gitlab", "linear",
    "obsidian", "notion", "slack", "vercel", "cloudflare", "stripe", "figma", "git",
})
_GENERIC_TRANSLATABLE_WORDS: frozenset[str] = frozenset({
    "ok", "okay", "pc", "tv",
    "hello", "hi", "hey", "bye", "yes", "no", "sorry", "thanks", "thank", "please", "welcome", "sure",
    "english", "french", "chinese", "japanese", "korean", "german", "spanish",
    "app", "apps", "bug", "bugs", "log", "logs", "test", "tests", "demo", "file", "files", "code",
    "main", "check", "copy", "save", "merge", "push", "pull", "commit", "branch", "cache",
    "use", "run", "build", "fix", "sync", "reset", "clean", "start", "stop", "open", "close",
    "edit", "delete", "update", "create", "send", "read", "write", "load", "search", "query",
    "config", "setting", "settings", "system", "server", "client", "model", "prompt", "token",
    "voice", "audio", "input", "output", "text", "data", "info", "debug", "error", "warning",
    "status", "mode", "menu", "window", "screen", "button", "link", "tab", "page", "note", "notes",
    "task", "plan", "chat", "mail", "email", "step", "item", "case", "issue", "help", "wait",
    "done", "ready", "fast", "good", "nice", "great", "cool", "fine", "new", "old", "all", "auto",
    "local", "cloud",
})
_SMALL_NUMBER_WORDS: dict[str, tuple[str, ...]] = {
    "0": ("zero", "zéro", "零", "〇"),
    "1": (
        "one", "first", "once", "single", "a", "an",
        "un", "une", "premier", "première", "premiere",
        "一", "第一", "一次",
    ),
    "2": (
        "two", "second", "twice", "double", "couple", "both",
        "deux", "deuxième", "deuxieme", "seconde",
        "二", "两", "第二", "两次",
    ),
    "3": ("three", "third", "thrice", "triple", "trois", "troisième", "troisieme", "三", "第三"),
    "4": ("four", "fourth", "quatre", "quatrième", "quatrieme", "四", "第四"),
    "5": ("five", "fifth", "cinq", "cinquième", "cinquieme", "五", "第五"),
    "6": ("six", "sixth", "sixième", "sixieme", "六", "第六"),
    "7": ("seven", "seventh", "sept", "septième", "septieme", "七", "第七"),
    "8": ("eight", "eighth", "huit", "huitième", "huitieme", "八", "第八"),
    "9": ("nine", "ninth", "neuf", "neuvième", "neuvieme", "九", "第九"),
    "10": ("ten", "tenth", "dix", "dixième", "dixieme", "十", "第十"),
    "11": ("eleven", "eleventh", "onze", "onzième", "onzieme", "十一"),
    "12": ("twelve", "twelfth", "dozen", "douze", "douzième", "douzieme", "十二"),
    "13": ("thirteen", "thirteenth", "treize", "十三"),
    "14": ("fourteen", "fourteenth", "quatorze", "十四"),
    "15": ("fifteen", "fifteenth", "quinze", "十五"),
    "16": ("sixteen", "sixteenth", "seize", "十六"),
    "17": ("seventeen", "seventeenth", "dix-sept", "十七"),
    "18": ("eighteen", "eighteenth", "dix-huit", "十八"),
    "19": ("nineteen", "nineteenth", "dix-neuf", "十九"),
    "20": ("twenty", "twentieth", "vingt", "vingtième", "vingtieme", "二十"),
    "30": ("thirty", "thirtieth", "trente", "三十"),
    "40": ("forty", "fortieth", "quarante", "四十"),
    "50": ("fifty", "fiftieth", "cinquante", "五十"),
    "60": ("sixty", "sixtieth", "soixante", "六十"),
    "70": ("seventy", "seventieth", "soixante-dix", "septante", "七十"),
    "80": ("eighty", "eightieth", "quatre-vingts", "quatre-vingt", "huitante", "八十"),
    "90": ("ninety", "ninetieth", "quatre-vingt-dix", "nonante", "九十"),
    "100": ("hundred", "cent", "百"),
}
_SMALL_NUMBER_PATTERNS: dict[str, tuple[tuple[re.Pattern[str], ...], tuple[str, ...]]] = {
    digit: (
        tuple(
            re.compile(rf"(?<![A-Za-zÀ-ÿ]){re.escape(w)}(?![A-Za-zÀ-ÿ])")
            for w in words
            if _LATIN_CHAR_RE.search(w)
        ),
        tuple(w for w in words if not _LATIN_CHAR_RE.search(w)),
    )
    for digit, words in _SMALL_NUMBER_WORDS.items()
}


@dataclasses.dataclass(frozen=True)
class _TranslationLength:
    """Counts only. Safe to carry through speculative caches and final_metrics."""
    source: int
    candidate: int
    floor: int
    soft: int
    tier: str
    hit_eos: bool = True
    reason: str = ""

    def log_fields(self, prefix: str) -> str:
        ratio = self.candidate / max(1, self.source)
        eos_part = "" if self.hit_eos else f" {prefix}eos=0"
        return (
            f" {prefix}src={self.source} {prefix}cand={self.candidate} {prefix}ratio={ratio:.3f}"
            f" {prefix}floor={self.floor} {prefix}soft={self.soft} {prefix}tier={self.tier}"
            f"{eos_part} {prefix}result={self.reason}"
        )


@dataclasses.dataclass(frozen=True)
class PolishResult:
    text: str
    mode: str  # "disabled" | "rules_only" | "llm" | "fallback_rules"
    reason: str
    elapsed_ms: float
    translation_checks: tuple[_TranslationLength, ...] = ()


def clean_oral_rules(text: str) -> str:
    """Fast, zero-hallucination cleanup for standalone fillers and punctuated stutters."""
    cleaned = normalize_text(text)
    if not cleaned:
        return ""

    # Strip leading standalone filler ("啊，默认关闭。" -> "默认关闭。").
    while True:
        updated = _LEADING_FILLER_RE.sub("", cleaned)
        if updated == cleaned or not updated:
            break
        cleaned = updated

    # Collapse mid-sentence standalone fillers ("热词的话，嗯，你可以" -> "热词的话，你可以").
    while True:
        updated = _MID_FILLER_RE.sub(lambda m: m.group(1), cleaned)
        if updated == cleaned:
            break
        cleaned = updated

    # Deduplicate punctuated immediate stutters ("增删、增删" -> "增删").
    cleaned = _PUNCT_STUTTER_RE.sub(
        lambda m: m[0] if re.search(r"[零〇一二三四五六七八九十百千万亿两]", m[1]) else m[1],
        cleaned,
    )
    cleaned = _ENGLISH_RESTART_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _COMMA_BEFORE_PERIOD_RE.sub(r"\1", cleaned)
    cleaned = normalize_text(cleaned)
    if cleaned != text and validate_edits(text, cleaned, _CORE_PROTECTED_BRANDS):
        return text
    return cleaned


def needs_polish_model(cleaned: str, config: AsrConfig) -> bool:
    """Use the same pre-model source for the HUD and the finalization gate."""
    return config.oral_polish_enabled and len(compact_text(cleaned)) >= max(1, config.oral_polish_min_chars)


_TEXT_TAG_RE = re.compile(r"</?(?:text|source)>", re.IGNORECASE)


def _strip_llm_wrappers(original: str, raw_output: str) -> str:
    cleaned = _THINK_TAG_RE.sub("", raw_output).strip()
    cleaned = _TEXT_TAG_RE.sub("", cleaned).strip()
    cleaned = _WRAPPER_PREFIX_RE.sub("", cleaned).strip()
    # Strip outer quotes only if the original text was not quoted.
    if len(cleaned) >= 2:
        for left, right in (('"', '"'), ("“", "”"), ("'", "'")):
            if cleaned.startswith(left) and cleaned.endswith(right):
                if not (original.startswith(left) and original.endswith(right)):
                    cleaned = cleaned[1:-1].strip()
    return normalize_text(cleaned)


def _extract_protected_tokens(text: str) -> set[str]:
    """Return lowercased technical identifiers & numbers that must survive polishing."""
    tokens: set[str] = set()
    for match in _ASCII_TOKEN_RE.findall(text):
        if match[0].isdigit() or len(match) >= 2 or match.isupper():
            tokens.add(match.lower())
    return tokens


def verify_speculative_step(
    draft_tokens: list[int],
    predicted_tokens: list[int],
    eos_ids: set[int],
) -> tuple[list[int], bool, int]:
    """Verify greedy draft tokens against model argmax predictions.

    ``predicted_tokens`` has length ``len(draft_tokens) + 1`` where index ``i``
    predicts ``draft_tokens[i]`` and index ``len(draft_tokens)`` is the bonus
    token after a full draft match.

    Returns ``(accepted_tokens, hit_eos, kv_cache_trim)``.
    """
    accepted: list[int] = []
    for idx, draft_tok in enumerate(draft_tokens):
        pred_tok = int(predicted_tokens[idx])
        if pred_tok == draft_tok:
            if pred_tok in eos_ids:
                return accepted, True, len(draft_tokens) - idx
            accepted.append(pred_tok)
        else:
            if pred_tok in eos_ids:
                return accepted, True, len(draft_tokens) - idx
            accepted.append(pred_tok)
            return accepted, False, len(draft_tokens) - idx

    bonus = int(predicted_tokens[len(draft_tokens)])
    if bonus in eos_ids:
        return accepted, True, 0
    accepted.append(bonus)
    return accepted, False, 0


def _project_tail_logits(model: Any, hidden: Any) -> Any:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None:
        return lm_head(hidden)
    return model.model.embed_tokens.as_linear(hidden)


def validate_polished_output(
    original: str,
    candidate: str,
    *,
    extra_brands: frozenset[str] | None = None,
) -> tuple[bool, str]:
    """Hard invariant check preventing truncation, expansion, or term corruption."""
    orig_compact = compact_text(original)
    cand_compact = compact_text(candidate)
    if not cand_compact:
        return False, "empty"

    orig_len = len(orig_compact)
    cand_len = len(cand_compact)
    if cand_len < max(4, int(orig_len * 0.55)):
        return False, "truncated"
    if cand_len > int(orig_len * 1.12) + 4:
        return False, "expanded"

    cand_lower = candidate.lower()
    orig_lower = original.lower()
    for meta in _META_PREFIXES:
        if cand_lower.startswith(meta) and not orig_lower.startswith(meta):
            return False, "meta_prefix"

    cand_compact_lower = cand_compact.lower()
    for token in _extract_protected_tokens(original):
        token_compact = compact_text(token).lower()
        if token not in cand_lower and (not token_compact or token_compact not in cand_compact_lower):
            return False, "lost_protected_token"

    brands = _CORE_PROTECTED_BRANDS | extra_brands if extra_brands else _CORE_PROTECTED_BRANDS
    reason = validate_edits(original, candidate, brands)
    if reason:
        return False, reason
    if _missing_unit_labels(original, candidate) or not _quantities_preserved(original, candidate, "", ""):
        return False, "changed_quantity"
    if cand_compact.startswith(orig_compact) and cand_len > orig_len:
        return False, "appended_text"

    orig_counts = Counter(orig_compact.lower())
    cand_counts = Counter(cand_compact.lower())
    shared = sum(min(count, orig_counts[ch]) for ch, count in cand_counts.items())
    if shared / float(cand_len) < 0.65:
        return False, "low_overlap"

    return True, "ok"


def _extract_hotword_terms(system_prompt: str | None) -> frozenset[str]:
    """Extract lowercased ASCII terms declared in the user's custom hotwords prompt lines."""
    if not system_prompt:
        return frozenset()
    terms: set[str] = set()
    for line in system_prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("常用术语："):
            payload = stripped[len("常用术语："):]
            terms.update(
                match.rstrip(".-").lower()
                for match in _ASCII_TOKEN_RE.findall(payload)
                if len(match.rstrip(".-")) >= 2
            )
    return frozenset(terms)


def _extract_translation_protected_tokens(
    text: str,
    source_language: str,
    *,
    extra_protected_terms: frozenset[str] | None = None,
) -> set[str]:
    """Preserve structural technical identifiers, numbers, and declared hotword/brand terms during translation."""
    is_english_source = source_language.strip().lower() == "english"
    tokens: set[str] = set()
    for raw_match in _ASCII_TOKEN_RE.findall(text):
        # Strip trailing sentence punctuation (e.g. "fast.", "ready.") so normal words aren't misread as paths.
        match = raw_match.rstrip(".-")
        if not match:
            continue
        lower = match.lower()
        has_digit = any(ch.isdigit() for ch in match)
        has_symbol = any(ch in "_.-+#/" for ch in match)
        is_acronym = len(match) >= 2 and match.isupper() and lower not in _GENERIC_TRANSLATABLE_WORDS
        is_camel = any(ch.isupper() for ch in match[1:]) and any(ch.islower() for ch in match)
        is_known_brand_term = (
            not is_english_source
            and len(match) >= 3
            and match[0].isupper()
            and lower not in _GENERIC_TRANSLATABLE_WORDS
            and (
                lower in _CORE_PROTECTED_BRANDS
                or (extra_protected_terms is not None and lower in extra_protected_terms)
            )
        )
        if has_digit or has_symbol or is_acronym or is_camel or is_known_brand_term:
            tokens.add(lower)
    return tokens


_UNIT_NAMES = {
    **UNIT_NAMES,
    "hertz": "Hz", "kilohertz": "kHz", "megahertz": "MHz", "gigahertz": "GHz",
    "millisecond": "ms", "milliseconds": "ms", "milliseconde": "ms", "millisecondes": "ms",
    "microsecond": "μs", "microseconds": "μs", "decibel": "dB", "decibels": "dB",
    "percent": "%", "pour cent": "%", "％": "%", "µs": "μs", "us": "μs",
}
_SYMBOL_PATTERN = "|".join(sorted(SYMBOLS, key=len, reverse=True))
_STANDALONE_UNIT = re.compile(r"(?<![a-zA-Z0-9_/])(?:" + _SYMBOL_PATTERN + r")(?![a-zA-Z0-9_/])")
_UNIT = re.compile(
    r"\s*(" + "|".join(sorted(_UNIT_NAMES, key=len, reverse=True))
    + "|" + _SYMBOL_PATTERN + r"|%|[kmgt]?hz|dbm?|[kmgt]?bps|ms|μs|[kmgt]?b)(?![a-z/])",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?:[<>]=?|[+\-−±~×÷])?\d+(?:\.\d+)?")


def _numeric_text(text: str, language: str) -> str:
    # A dash between two values is a range, not a negative sign.
    text = re.sub(r"(?<=\d)\s*(?:[-–—~～至到]|to|à)\s*(?=\d)", "~", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<=\d)\s*[xX*]\s*(?=\d)", "×", text)
    text = text.replace("−", "-").replace("≤", "<=").replace("≥", ">=")
    text = re.sub(r"([<>]=?|[±×÷])\s*(?=\d)", r"\1", text)
    if language == "French":
        text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    return text


def _unit_at(text: str, start: int) -> str:
    match = _UNIT.match(text, start)
    if not match:
        return ""
    unit = match[1]
    # Byte vs bit (MB/Mb) and milli vs mega (mHz/MHz) are significant.
    return _UNIT_NAMES.get(unit, _UNIT_NAMES.get(unit.lower(), unit))


def _quantities_preserved(source: str, candidate: str, source_lang: str, target: str) -> bool:
    """Keep signed values, units, order and multiplicity. Never compare punctuation-stripped digits."""
    source = _numeric_text(source, source_lang)
    candidate = _numeric_text(candidate, target)
    expected = list(_NUMBER.finditer(source))
    if not expected:
        return True
    actual = list(_NUMBER.finditer(candidate))
    if len(actual) > len(expected):
        return False
    # Allow natural small-number translations ("twice", "trois", "五").
    # A word can replace only one missing bare number, never an altered digit.
    lower = candidate.lower()
    pos = 0
    cursor = 0
    for item in expected:
        number = item[0]
        unit = _unit_at(source, item.end())
        digit = actual[pos] if pos < len(actual) else None
        if digit and digit[0] == number and _unit_at(candidate, digit.end()) == unit:
            cursor = digit.end()
            pos += 1
            continue
        if len(actual) == len(expected) or number not in _SMALL_NUMBER_PATTERNS:
            return False
        remaining = lower[cursor:digit.start() if digit else len(lower)]
        latin, cjk = _SMALL_NUMBER_PATTERNS[number]
        matches = [m for pat in latin for m in pat.finditer(remaining)]
        matches.extend(m for word in cjk if (m := re.search(
            rf"(?<![零〇一二三四五六七八九十百千万亿]){word}(?![零〇一二三四五六七八九十百千万亿])", remaining
        )))
        ends = [cursor + m.end() for m in matches
                if _unit_at(candidate, cursor + m.end()) == unit]
        if not ends:
            return False
        cursor = min(ends)
    return pos == len(actual)


def _missing_unit_labels(source: str, candidate: str) -> list[str]:
    """Guard standalone symbols separately from numbered quantities."""
    def labels(text: str) -> Counter[str]:
        return Counter(m[0] for m in _STANDALONE_UNIT.finditer(text)
                       if not text[:m.start()].rstrip()[-1:].isdigit())

    expected = labels(source)
    return list((expected - labels(candidate)).elements()) if expected else []


def _missing_translation_tokens(
    source: str, candidate: str, source_lang: str, target: str, extra_terms: frozenset[str] | None,
) -> list[str]:
    protected = _extract_translation_protected_tokens(source, source_lang, extra_protected_terms=extra_terms)
    received = Counter(t.rstrip(".-").lower() for t in _ASCII_TOKEN_RE.findall(candidate))
    missing = _missing_unit_labels(source, candidate)
    for match in _ASCII_TOKEN_RE.finditer(source):
        term = match[0].rstrip(".-")
        key = term.lower()
        if key not in protected or re.fullmatch(r"\d+(?:\.\d+)?", key):
            continue
        # Units attached to a number are checked together with that value,
        # including in translations such as "30 MHz" -> "30 兆赫兹".
        if _UNIT.fullmatch(term) and source[:match.start()].rstrip()[-1:].isdigit():
            continue
        if received[key] <= 0:
            missing.append(term)
        received[key] -= 1
    if not _quantities_preserved(source, candidate, source_lang, target):
        missing.extend(m[0] + _unit_at(source, m.end()) for m in _NUMBER.finditer(source))
    return missing


def _classify_protected_token_kind(token: str) -> str:
    if token.replace(".", "", 1).isdigit():
        return "number"
    if any(ch in "_.-+#/" for ch in token) or any(ch.isdigit() for ch in token):
        return "identifier"
    return "term"


_UNPROMPTED_ANSWER_PREFIXES = (
    "yes,",
    "yes.",
    "yes i ",
    "yes, i ",
    "no, i ",
    "no, we ",
    "no, it ",
    "no, the ",
    "sure, i ",
    "of course, i ",
    "oui,",
    "oui.",
    "non, je ",
    "non, nous ",
    "是的，",
    "是的。",
    "不是，",
    "不是。",
)
_SOURCE_AFFIRM_NEG_PREFIXES = (
    "是的",
    "对，",
    "对。",
    "没错",
    "好的",
    "当然",
    "不，",
    "不是",
    "没有",
    "yes",
    "no",
    "sure",
    "of course",
    "oui",
    "non",
)
_DIRECT_2ND_PERSON_QUESTION_CUES = (
    "你能",
    "你可以",
    "你能不能",
    "你可不可以",
    "你是不是",
    "你有没有",
    "你对我",
    "can you",
    "could you",
    "did you",
    "do you",
    "are you",
    "peux-tu",
    "pouvez-vous",
)
_FIRST_PERSON_ANSWER_PREFIXES = (
    "i can ",
    "i will ",
    "i'll ",
    "i do ",
    "i did ",
    "i have ",
    "i'm ",
    "i am ",
    "i summarize",
    "i summarized",
    "i translate",
    "i translated",
    "je peux ",
    "je vais ",
    "j'ai ",
    "je suis ",
    "我可以",
    "我能",
    "我会",
    "我有",
)
_SOURCE_FIRST_PERSON_PREFIXES = ("我", "i ", "i'", "je ", "j'")


def _looks_like_answered_question(original: str, candidate: str) -> bool:
    """Detect when a small Instruct LLM replies to a dictated question instead of translating it."""
    orig_stripped = original.strip()
    if not orig_stripped.endswith(("？", "?")):
        return False
    if "?" in candidate or "？" in candidate:
        return False
    orig_lower = orig_stripped.lower()
    cand_lower = candidate.strip().lower()
    if any(cand_lower.startswith(prefix) for prefix in _UNPROMPTED_ANSWER_PREFIXES):
        if not any(orig_lower.startswith(cue) for cue in _SOURCE_AFFIRM_NEG_PREFIXES):
            return True
    if (
        any(cue in orig_lower for cue in _DIRECT_2ND_PERSON_QUESTION_CUES)
        and not any(orig_lower.startswith(fp) for fp in _SOURCE_FIRST_PERSON_PREFIXES)
        and any(cand_lower.startswith(ans) for ans in _FIRST_PERSON_ANSWER_PREFIXES)
    ):
        return True
    return False


def _lost_prohibition(source: str, candidate: str, target: str) -> bool:
    """Conservative check for explicit prohibitions, not general sentiment."""
    # Mask only the idiom, never the rest of the sentence ("不要紧，但不要删除").
    # A prefix match would also hide genuine prohibitions like 不要紧张 / 不得了解.
    source = re.sub(
        r"必不可少|(?:不要紧|不得了)(?=$|[\s，。！？、,.!?；;]|[啊呀吧呢啦嘛的了])",
        " ", source,
    )
    required = len(re.findall(
        r"(?<!要)不要|不得(?!不)|(?<!能)不能(?!不)|(?<!可)不可(?:以)?(?!能|不)|不应|不准|不允许|禁止|严禁|请勿|请别"
        r"|(?:^|[，。！；、,;])(?:也|更)?别(?!人)|\b(?:do not|don't|must not|never|cannot|can't)\b"
        r"|\b(?:ne |n')[^.!?]{1,64}?\b(?:pas|jamais)\b",
        source.replace("’", "'"), re.IGNORECASE,
    ))
    if not required:
        return False
    markers = {
        "English": r"\b(?:not|never|neither|no|cannot|unable|avoid|without|forbid\w*|prohibit\w*|disallow\w*)\b|n['’]t\b",
        "French": r"\b(?:pas|jamais|aucun\w*|sans|interdit\w*|évite\w*)\b",
        "Chinese": r"不|禁止|严禁|勿|别|避免|杜绝",
    }
    if target not in markers:
        return False
    if required == 1:
        return not re.search(markers[target], candidate, re.I)

    # Count independently negated clauses, not marker words: "do not change
    # it without approval" covers one instruction, not two.
    separators = {
        "English": r"[,;.!?\n]|\b(?:but|and|yet)\b",
        "French": r"[,;.!?\n]|\b(?:mais|et)\b",
        "Chinese": r"[，。！；、,;!? \n]|(?:也|并且|但是)",
    }
    clauses = re.split(separators[target], candidate, flags=re.I)
    covered = sum(bool(re.search(markers[target], part, re.I)) for part in clauses)

    # One leading prohibition (optionally after a temporal/locative framing phrase)
    # can govern a coordinated list. Never let an "or" after an affirmative clause compensate.
    norm_cand = candidate.replace("’", "'")
    lead = re.match(
        r"^\s*(?:(?:when|while|before|after|during|if|in|on|for|upon)\b[^,;.!?\n]*,\s*)?"
        r"(?:please\s+)?(?:do not|don't|never|neither|(?:you|we)\s+must not)\b",
        norm_cand, re.I,
    )
    if target == "English" and covered == 1 and lead:
        neg_clause = next((p for p in clauses if re.search(markers[target], p, re.I)), "")
        covered += len(re.findall(r"\b(?:or|nor)\s+(?=\w)", neg_clause, re.I))
    return covered < required


_OPEN_PAIRS = {"(": ")", "[": "]", "{": "}", "“": "”", "「": "」", "『": "』",
               "（": "）", "【": "】", "《": "》", "«": "»"}


def _unclosed_delimiter(text: str) -> bool:
    stack: list[str] = []
    for char in text:
        if char in _OPEN_PAIRS:
            stack.append(_OPEN_PAIRS[char])
        elif stack and char == stack[-1]:
            stack.pop()
    return bool(stack) or text.count('"') % 2 != 0


_UNFINISHED_PUNCT_RE = re.compile(r"[,;:\-–—/(\[“‘「『（【《，、；：]\s*$")
_ELLIPSIS_END_RE = re.compile(r"(?:\.{2,}|…)\s*$")
_EN_DANGLING_TAIL_RE = re.compile(
    r"(?:(?i:\b(?:and|or|but|nor|because|although|unless|the|an|my|your|our|their))|(?<!-)\ba)\s*$"
)
_FR_DANGLING_TAIL_RE = re.compile(
    r"(?<!-)\b(?:et|ou|mais|donc|ni|que|mon)\s*$",
    re.IGNORECASE,
)
_ZH_DANGLING_TAIL_RE = re.compile(r"(?:以及|并且|而且|或者|但是|如果|因为|所以)\s*$")


def _has_unfinished_tail(original: str, candidate: str, target_norm: str) -> bool:
    """Detect mechanical mid-sentence cut-offs without guessing phrasing semantics."""
    stripped = candidate.strip()
    if not stripped:
        return True
    orig_stripped = original.strip()
    if _unclosed_delimiter(stripped) and not _unclosed_delimiter(orig_stripped):
        return True
    if _ELLIPSIS_END_RE.search(stripped) and not _ELLIPSIS_END_RE.search(orig_stripped):
        return True
    if _UNFINISHED_PUNCT_RE.search(stripped):
        if not orig_stripped or stripped[-1] != orig_stripped[-1]:
            return True
    # A generated period does not complete a trailing conjunction or article.
    tail = stripped.rstrip(".!?。！？").rstrip()
    if target_norm == "English" and _EN_DANGLING_TAIL_RE.search(tail):
        return True
    if target_norm == "French" and _FR_DANGLING_TAIL_RE.search(tail):
        return True
    if target_norm == "Chinese" and _ZH_DANGLING_TAIL_RE.search(tail):
        return True
    return False


def _evaluate_translation_length(
    original: str,
    cleaned: str,
    candidate: str,
    target_norm: str,
    *,
    hit_eos: bool = True,
    allow_concise: bool = False,
) -> _TranslationLength:
    raw = compact_text(original)
    effective = compact_text(cleaned) or raw
    size = len(effective)
    cand_len = len(compact_text(candidate))
    raw_cjk = len(_CJK_CHAR_RE.findall(raw))
    cjk = len(_CJK_CHAR_RE.findall(effective))
    other = size - cjk

    if target_norm == "Chinese":
        floor = soft = max(1, int(size * 0.12))
        short_branch = True
    elif raw_cjk < max(1, len(raw) // 2):
        floor = soft = max(2, int(size * 0.45))
        short_branch = True
    elif raw_cjk < 20 and cjk < 16:
        floor = soft = max(2, int(size * 0.55))
        short_branch = True
    else:
        # Catastrophic collapse floor (0.60x) vs soft-retry threshold (0.95x).
        # Minimum integer counts must round up, including fractional mixed-text weights.
        floor = max(2, (60 * size + 99) // 100)
        soft = max(floor, (95 * cjk + 65 * other + 99) // 100)
        short_branch = False

    if not cand_len:
        tier = "empty"
    elif not hit_eos:
        tier = "no_eos"
    elif _has_unfinished_tail(original, candidate, target_norm):
        tier = "unfinished"
    elif cand_len < floor:
        tier = "below_floor"
    elif short_branch:
        tier = "short"
    elif cand_len >= soft:
        tier = "normal"
    elif allow_concise:
        tier = "concise_ok"
    else:
        tier = "soft_short"
    return _TranslationLength(size, cand_len, floor, soft, tier, hit_eos=hit_eos)


def validate_translated_output(
    original: str,
    candidate: str,
    target_language: str,
    *,
    source_language: str = "Chinese",
    extra_protected_terms: frozenset[str] | None = None,
    hit_eos: bool = True,
    allow_concise: bool = False,
) -> tuple[bool, str]:
    """Validate hard safety invariants plus mechanical truncation / catastrophic collapse."""
    target = normalize_output_language(target_language) or target_language
    cleaned = clean_oral_rules(original)
    ok, reason, _ = _validate_candidate(
        original,
        cleaned,
        candidate,
        target,
        source_language,
        extra_protected_terms,
        hit_eos=hit_eos,
        allow_concise=allow_concise,
    )
    return ok, reason


def _validate_candidate(
    original: str,
    cleaned: str,
    candidate: str,
    target_norm: str,
    source_language: str,
    extra_protected_terms: frozenset[str] | None,
    *,
    hit_eos: bool = True,
    allow_concise: bool = False,
) -> tuple[bool, str, _TranslationLength]:
    length = _evaluate_translation_length(
        original,
        cleaned,
        candidate,
        target_norm,
        hit_eos=hit_eos,
        allow_concise=allow_concise,
    )

    def finish(ok: bool, reason: str) -> tuple[bool, str, _TranslationLength]:
        return ok, reason, dataclasses.replace(length, reason=reason)

    orig_compact = compact_text(original)
    cand_compact = compact_text(candidate)
    if not cand_compact:
        return finish(False, "empty")

    cand_lower = candidate.lower()
    orig_lower = original.lower()
    for meta in _TRANSLATION_META_PREFIXES:
        if cand_lower.startswith(meta) and not orig_lower.startswith(meta):
            return finish(False, "meta_prefix")

    if _looks_like_answered_question(original, candidate):
        return finish(False, "answered_question")

    if _missing_translation_tokens(original, candidate, source_language, target_norm, extra_protected_terms):
        return finish(False, "lost_protected_token")
    # A full English sentence copied verbatim is not a French translation.
    # Keep names and short, shared expressions eligible.
    if (target_norm == "French" and source_language.lower() == "english"
            and cand_compact.lower() == orig_compact.lower()
            and len(re.findall(r"[A-Za-z]+", original)) >= 4):
        return finish(False, "untranslated_source")
    if _lost_prohibition(original, candidate, target_norm):
        return finish(False, "lost_negation")

    orig_len = len(orig_compact)
    cand_len = len(cand_compact)
    orig_cjk = len(_CJK_CHAR_RE.findall(orig_compact))
    cand_cjk = len(_CJK_CHAR_RE.findall(cand_compact))
    cand_latin = len(_LATIN_CHAR_RE.findall(cand_compact))
    if target_norm in ("English", "French"):
        if orig_cjk > 0 or len(_LATIN_CHAR_RE.findall(orig_compact)) > 0:
            if cand_latin == 0:
                return finish(False, "wrong_script")
            if cand_cjk > 0:
                return finish(False, "untranslated_cjk")
        expansion = 7.5 if orig_cjk >= max(1, orig_len // 2) else 2.4
        if cand_len > max(48, int(orig_len * expansion) + 28):
            return finish(False, "expanded")
        if length.tier not in ("short", "normal", "concise_ok"):
            return finish(False, "truncated")
    elif target_norm == "Chinese":
        if len(_LATIN_CHAR_RE.findall(orig_compact)) > 0 and cand_cjk == 0:
            return finish(False, "wrong_script")
        if cand_len > max(24, int(orig_len * 1.4) + 16):
            return finish(False, "expanded")
        if length.tier not in ("short", "normal", "concise_ok"):
            return finish(False, "truncated")

    return finish(True, "ok")


class OralPolisher:
    """Worker-thread local MLX LLM oral polisher with lazy load and explicit unload."""

    _MAX_MODE_PREFIX_CACHES = 2

    def __init__(
        self,
        *,
        loader: Callable[[str], tuple[Any, Any]] | None = None,
        generator: Callable[..., str] | None = None,
        resolve_model: Callable[[str], str | None] | None = None,
    ) -> None:
        self._loader = loader
        self._generator = generator
        self._resolve_model = resolve_model
        self._model_id: str | None = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._load_failed_for: str | None = None
        self._prefix_cache_states: list[tuple[Any, Any]] | None = None
        self._prompt_suffix: str | None = None
        self._mode_prefix_caches: dict[str, tuple[list[tuple[Any, Any]], str]] = {}
        self._last_activity_at: float | None = None
        self._last_hit_eos: bool = True

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def idle_seconds(self) -> float | None:
        if self._last_activity_at is None:
            return None
        return max(0.0, time.perf_counter() - self._last_activity_at)

    def has_active_prefix_cache(self, config: AsrConfig) -> bool:
        """Return True when the Prefix KV for the active polish/translation domain is already hot."""
        if not self.is_loaded or not config.requires_post_processor_llm:
            return True
        if self._loader is not None or self._generator is not None:
            return True
        if config.translation_active:
            target = config.effective_output_language()
            domain = detect_translation_domain(config.session_context)
            mode_key = self._translation_mode_key(target, domain)
            return mode_key in self._mode_prefix_caches
        return self._prefix_cache_states is not None

    def warm_touch(self, config: AsrConfig) -> dict[str, Any]:
        """Minimal 1-token forward pass to fault paged-out polisher/translator weights back into hot RAM."""
        if not self.is_loaded or not config.requires_post_processor_llm:
            return {"touched": False, "elapsed_ms": 0.0, "mode": "skipped"}
        if self._loader is not None or self._generator is not None:
            self._last_activity_at = time.perf_counter()
            return {"touched": True, "elapsed_ms": 0.0, "mode": "stub"}

        t0 = time.perf_counter()
        try:
            import mlx.core as mx

            if config.translation_active:
                target = config.effective_output_language()
                domain = detect_translation_domain(config.session_context)
                mode_key = self._translation_mode_key(target, domain)
                entry = self._ensure_mode_prefix_cache(mode_key, target_language=target, domain=domain)
            else:
                mode_key = "polish"
                entry = self._ensure_mode_prefix_cache("polish")

            inner_backbone = getattr(self._model, "model", None)
            if entry is not None and inner_backbone is not None:
                prefix_states, _ = entry
                cache = self._clone_prefix_cache(prefix_states)
                tok_id = next(iter(self._eos_token_ids()), 1)
                hidden = inner_backbone(mx.array([[tok_id]]), cache=cache)
                mx.eval(hidden)
            self._last_activity_at = time.perf_counter()
            return {
                "touched": True,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                "mode": mode_key,
            }
        except Exception:
            logger.debug("oral_polisher warm_touch skipped", exc_info=True)
            return {"touched": False, "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "mode": "error"}

    def unload(self) -> None:
        had_model = self._model is not None
        self._model = None
        self._tokenizer = None
        self._model_id = None
        self._load_failed_for = None
        self._prefix_cache_states = None
        self._prompt_suffix = None
        self._mode_prefix_caches.clear()
        self._last_activity_at = None
        if had_model:
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                pass
            logger.info("oral_polisher unloaded")

    def preload_if_cached(
        self,
        model_id: str,
        *,
        target_language: str | None = None,
        domain: str = "general",
    ) -> bool:
        """Warm up local cached polisher/translator on the worker thread without triggering network downloads."""
        model_id = model_id.strip()
        if not model_id:
            return False
        mode_key = (
            self._translation_mode_key(target_language, domain)
            if target_language
            else None
        )
        if self._model is not None and self._model_id == model_id:
            if target_language and mode_key and self._loader is None and self._generator is None:
                self._ensure_mode_prefix_cache(mode_key, target_language=target_language, domain=domain)
            return True
        if self._loader is None and self._resolve_local_cache(model_id) is None:
            return False
        loaded = self._ensure_loaded(model_id, warm_polish=(target_language is None))
        if loaded and target_language and mode_key and self._loader is None and self._generator is None:
            self._ensure_mode_prefix_cache(mode_key, target_language=target_language, domain=domain)
        return loaded

    def preload_or_download(
        self,
        model_id: str,
        *,
        target_language: str | None = None,
        domain: str = "general",
    ) -> bool:
        """Load local cached model or download with mirror fallback, then warm prefix cache."""
        model_id = model_id.strip()
        if not model_id:
            return False
        mode_key = (
            self._translation_mode_key(target_language, domain)
            if target_language
            else None
        )
        loaded = self._ensure_loaded(model_id, warm_polish=(target_language is None))
        if loaded and target_language and mode_key and self._loader is None and self._generator is None:
            self._ensure_mode_prefix_cache(mode_key, target_language=target_language, domain=domain)
        return loaded

    def _ensure_loaded(
        self,
        model_id: str,
        *,
        warm_polish: bool = True,
        hf_endpoint_mode: str | None = None,
    ) -> bool:
        if self._model is not None and self._model_id == model_id:
            if warm_polish and self._prefix_cache_states is None and self._loader is None and self._generator is None:
                self._prepare_prefix_cache_and_warmup()
            return True
        if self._load_failed_for == model_id:
            return False
        if self._model is not None and self._model_id != model_id:
            self.unload()

        start = time.perf_counter()
        try:
            if self._loader is not None:
                model, tokenizer = self._loader(model_id)
            else:
                if self._resolve_model is not None:
                    resolved = self._resolve_model(model_id)
                    if not resolved:
                        # Deferred I/O is not a permanent MLX load failure.
                        return False
                else:
                    from asr.model_download import resolve_or_download_model

                    resolved = self._resolve_local_cache(model_id) or resolve_or_download_model(
                        model_id,
                        hf_endpoint_mode=hf_endpoint_mode,
                    )
                from mlx_lm import load as load_lm

                model, tokenizer = load_lm(resolved)
        except Exception:
            self._load_failed_for = model_id
            logger.exception("oral_polisher load failed model=%s", model_id)
            return False

        self._model = model
        self._tokenizer = tokenizer
        self._model_id = model_id
        self._load_failed_for = None
        self._prefix_cache_states = None
        self._prompt_suffix = None
        self._mode_prefix_caches.clear()
        self._last_activity_at = None
        if warm_polish and self._loader is None and self._generator is None:
            self._prepare_prefix_cache_and_warmup()
        self._last_activity_at = time.perf_counter()
        logger.info(
            "oral_polisher loaded model=%s prefix_cached=%s load_ms=%.1f",
            model_id,
            self._prefix_cache_states is not None,
            (time.perf_counter() - start) * 1000.0,
        )
        return True

    def _prepare_prefix_cache_and_warmup(self) -> None:
        """Pre-evaluate system + few-shot KV states once and compile Metal kernels."""
        try:
            entry = self._ensure_mode_prefix_cache("polish")
            if entry is None:
                return
            self._prefix_cache_states, self._prompt_suffix = entry
            # Warm up the 1-pass copy-speculative path so Metal shaders are compiled before utterance #1.
            self._generate_copy_speculative("测试预热句子。", max_tokens=16)
        except Exception:
            self._prefix_cache_states = None
            self._prompt_suffix = None
            logger.debug("oral_polisher prefix cache setup skipped; using full prompt", exc_info=True)

    @staticmethod
    def _translation_mode_key(target_language: str, domain: str = "general") -> str:
        norm_target = normalize_output_language(target_language) or target_language
        if domain == "technical":
            return f"translate:{norm_target}:technical"
        return f"translate:{norm_target}"

    def _ensure_mode_prefix_cache(
        self,
        mode_key: str,
        *,
        target_language: str | None = None,
        domain: str = "general",
    ) -> tuple[list[tuple[Any, Any]], str] | None:
        cached = self._mode_prefix_caches.get(mode_key)
        if cached is not None:
            # Refresh LRU recency order.
            self._mode_prefix_caches[mode_key] = self._mode_prefix_caches.pop(mode_key)
            if mode_key == "polish":
                self._prefix_cache_states, self._prompt_suffix = cached
            return cached
        if self._model is None or self._tokenizer is None:
            return None
        try:
            import mlx.core as mx
            from mlx_lm.models.cache import make_prompt_cache

            template = (
                self._build_translation_prompt(_PROMPT_SPLIT_SENTINEL, target_language, domain=domain)
                if target_language is not None
                else self._build_prompt(_PROMPT_SPLIT_SENTINEL)
            )
            if _PROMPT_SPLIT_SENTINEL not in template:
                return None
            prefix_part, suffix_part = template.split(_PROMPT_SPLIT_SENTINEL, 1)
            prefix_tokens = self._tokenizer.encode(prefix_part)
            if not prefix_tokens:
                return None
            base_cache = make_prompt_cache(self._model)
            self._model(mx.array([prefix_tokens]), cache=base_cache)
            frozen_states = [
                (mx.array(k), mx.array(v))
                for k, v in (layer_cache.state for layer_cache in base_cache)
            ]
            mx.eval([arr for pair in frozen_states for arr in pair])
            entry = (frozen_states, suffix_part)
            while len(self._mode_prefix_caches) >= self._MAX_MODE_PREFIX_CACHES:
                evicted_key = next(iter(self._mode_prefix_caches))
                self._mode_prefix_caches.pop(evicted_key, None)
                if evicted_key == "polish":
                    self._prefix_cache_states = None
                    self._prompt_suffix = None
            self._mode_prefix_caches[mode_key] = entry
            if mode_key == "polish":
                self._prefix_cache_states, self._prompt_suffix = entry
            return entry
        except Exception:
            logger.debug("oral_polisher prefix cache build failed mode=%s", mode_key, exc_info=True)
            return None

    def _clone_prefix_cache(self, states: list[tuple[Any, Any]] | None = None) -> Any:
        src_states = states if states is not None else self._prefix_cache_states
        assert src_states is not None
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        cloned = make_prompt_cache(self._model)
        for dst, (k, v) in zip(cloned, src_states):
            dst.state = (mx.array(k), mx.array(v))
        return cloned

    @staticmethod
    def _resolve_local_cache(model_id: str) -> str | None:
        try:
            from huggingface_hub import snapshot_download
            return snapshot_download(model_id, local_files_only=True)
        except Exception:
            return None

    def _build_chat_prompt(self, system_prompt: str, few_shot: tuple[dict[str, str], ...], text: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            *few_shot,
            {"role": "user", "content": text},
        ]
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _build_prompt(self, text: str) -> str:
        return self._build_chat_prompt(DEFAULT_POLISH_SYSTEM_PROMPT, DEFAULT_POLISH_FEW_SHOT, text)

    def _build_translation_prompt(self, text: str, target_language: str, *, domain: str = "general") -> str:
        norm_target = normalize_output_language(target_language) or "English"
        sys_prompt, few_shot = TRANSLATION_PROMPTS.get(norm_target, TRANSLATION_PROMPTS["English"])
        if domain == "technical" and norm_target in TRANSLATION_TECH_SYSTEM_PROMPTS:
            sys_prompt = TRANSLATION_TECH_SYSTEM_PROMPTS[norm_target]
        return self._build_chat_prompt(sys_prompt, few_shot, _wrap_translation_input(text, norm_target))

    def _build_translation_repair_prompt(
        self,
        text: str,
        target_language: str,
        *,
        missing_tokens: list[str],
        failure_reason: str = "",
    ) -> str:
        norm_target = normalize_output_language(target_language) or "English"
        if norm_target == "French":
            sys_prompt = (
                "Traduis phrase par phrase le texte entre <text>...</text> en français parlé naturel, sans résumer ni omettre aucun détail. "
                "Ne réponds jamais aux questions et n'inverse jamais les pronoms. "
                "Produis UNIQUEMENT du français pur, sans aucun caractère chinois ni balise ni explication."
            )
            if failure_reason == "answered_question":
                sys_prompt += " Le texte source est une question : traduis la question fidèlement avec « ? » sans y répondre."
            elif failure_reason == "lost_negation":
                sys_prompt += " Répète explicitement la négation pour chaque action interdite."
            elif failure_reason == "truncated":
                sys_prompt += " Traduis absolument CHAQUE phrase et chaque proposition intégralement."
            if missing_tokens:
                sys_prompt += f" Conserve exactement ces termes/chiffres : {', '.join(missing_tokens)}."
        elif norm_target == "Chinese":
            sys_prompt = (
                "请将 <text>...</text> 中的内容逐句完整翻译成自然口语中文，不要汇总或遗漏任何细节，"
                "不要回答问题，不要互换人称。只输出纯中文译文，不要加任何标签或解释。"
            )
            if failure_reason == "answered_question":
                sys_prompt += " 原文是疑问句，请原样译成疑问句并以“？”结尾，绝不要回答它。"
            elif failure_reason == "lost_negation":
                sys_prompt += " 每一项禁止的动作都要明确保留否定词。"
            elif failure_reason == "truncated":
                sys_prompt += " 必须完整翻译每一句和每一个分句。"
            if missing_tokens:
                sys_prompt += f" 必须原样保留以下术语或数字：{', '.join(missing_tokens)}。"
        else:
            sys_prompt = (
                "Translate the text inside <text>...</text> sentence by sentence completely into natural everyday English. "
                "NEVER summarize, NEVER omit clauses, NEVER answer questions, and NEVER swap pronouns (keep '我' as 'I/me', '你' as 'you'). "
                "Output ONLY pure English with ZERO Chinese characters, NO tags, NO explanations, and NO commentary."
            )
            if failure_reason == "answered_question":
                sys_prompt += " The source text is a question addressed to 'you': translate it faithfully as a question ending with '?' instead of answering it."
            elif failure_reason == "lost_negation":
                sys_prompt += " Preserve each prohibition or inability explicitly. Repeat 'do not', 'must not' or 'cannot' for each prohibited action. Keep questions as questions."
            elif failure_reason == "truncated":
                sys_prompt += " Translate EVERY single sentence and clause in full without condensing or dropping details."
            if missing_tokens:
                sys_prompt += f" Keep these exact terms/numbers verbatim: {', '.join(missing_tokens)}."
        return self._build_chat_prompt(sys_prompt, (), _wrap_translation_input(text, norm_target))

    def _lm_generate_with_eos(
        self,
        prompt: Any,
        *,
        max_tokens: int,
        prompt_cache: Any = None,
    ) -> str:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "sampler": make_sampler(temp=0.0),
        }
        if prompt_cache is not None:
            kwargs["prompt_cache"] = prompt_cache
        pieces: list[str] = []
        finish_reason: str | None = None
        for response in stream_generate(self._model, self._tokenizer, prompt, **kwargs):
            if response.text:
                pieces.append(response.text)
            finish_reason = getattr(response, "finish_reason", None)
        # MLX reports "stop" only for EOS. Unknown or incomplete streams
        # must not inherit success from an earlier decode.
        self._last_hit_eos = finish_reason == "stop"
        return "".join(pieces)

    def _generate_translation_repair(
        self,
        text: str,
        target_language: str,
        *,
        max_tokens: int,
        missing_tokens: list[str],
        failure_reason: str = "",
    ) -> str:
        prompt = self._build_translation_repair_prompt(
            text,
            target_language,
            missing_tokens=missing_tokens,
            failure_reason=failure_reason,
        )
        if self._generator is not None:
            return self._generator(self._model, self._tokenizer, prompt=prompt, max_tokens=max_tokens)
        return self._lm_generate_with_eos(prompt, max_tokens=max_tokens)

    def _eos_token_ids(self) -> set[int]:
        tok = self._tokenizer
        raw_eos = getattr(tok, "eos_token_ids", None)
        if raw_eos:
            return {int(t) for t in raw_eos}
        eos_tok = getattr(tok, "eos_token_id", None)
        return {int(eos_tok)} if eos_tok is not None else set()

    def _generate_greedy_cached(
        self,
        text: str,
        max_tokens: int,
        prefix_states: list[tuple[Any, Any]],
        prompt_suffix: str,
    ) -> str:
        """Fast greedy generation directly on a cached system+few-shot KV prefix."""
        import mlx.core as mx

        tok = self._tokenizer
        model = self._model
        inner_backbone = getattr(model, "model", None)
        if inner_backbone is None:
            raise AttributeError("model does not expose .model backbone for cached tail projection")

        user_tokens = [int(t) for t in tok.encode(text + prompt_suffix, add_special_tokens=False)]
        if not user_tokens or max_tokens <= 0:
            return ""

        eos_ids = self._eos_token_ids()
        cache = self._clone_prefix_cache(prefix_states)

        hidden = inner_backbone(mx.array([user_tokens]), cache=cache)
        logits = _project_tail_logits(model, hidden[:, -1:, :])
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        generated: list[int] = []
        while next_tok not in eos_ids and len(generated) < max_tokens:
            generated.append(next_tok)
            if len(generated) >= max_tokens:
                break
            step_hidden = inner_backbone(mx.array([[next_tok]]), cache=cache)
            step_logits = _project_tail_logits(model, step_hidden)
            next_tok = int(mx.argmax(step_logits[0, -1, :]).item())

        self._last_hit_eos = next_tok in eos_ids
        self._last_activity_at = time.perf_counter()
        return tok.decode(generated, skip_special_tokens=True)

    def _generate_copy_speculative(self, text: str, max_tokens: int, *, draft_k: int = 48) -> str:
        """Bit-exact greedy Prompt-Lookup Copy-Speculative Decoding on the cached prefix.

        Fuses user prompt prefill + head draft verification into Pass 1 and projects
        ``lm_head`` only on candidate verification positions, giving 3x-7x lossless speedup.
        """
        import mlx.core as mx

        assert self._prefix_cache_states is not None and self._prompt_suffix is not None
        tok = self._tokenizer
        model = self._model
        inner_backbone = getattr(model, "model", None)
        if inner_backbone is None:
            raise AttributeError("model does not expose .model backbone for speculative tail projection")

        eos_ids = self._eos_token_ids()

        src_tokens = [int(t) for t in tok.encode(text, add_special_tokens=False)]
        user_tokens = [int(t) for t in tok.encode(text + self._prompt_suffix, add_special_tokens=False)]
        if not user_tokens or max_tokens <= 0:
            return ""

        cache = self._clone_prefix_cache()
        head_len = min(len(src_tokens), draft_k, max(0, max_tokens - 1))
        head_draft = src_tokens[:head_len]
        first_input = user_tokens + head_draft

        hidden = inner_backbone(mx.array([first_input]), cache=cache)
        tail_logits = _project_tail_logits(model, hidden[:, len(user_tokens) - 1 :, :])
        preds = [int(x) for x in mx.argmax(tail_logits[0], axis=-1).tolist()]

        accepted, hit_eos, trim = verify_speculative_step(head_draft, preds, eos_ids)
        if trim > 0:
            for layer_cache in cache:
                layer_cache.offset -= trim
        generated = list(accepted)
        if hit_eos or not generated or len(generated) >= max_tokens:
            self._last_activity_at = time.perf_counter()
            return tok.decode(generated[:max_tokens], skip_special_tokens=True)

        bi_index: dict[tuple[int, int], list[int]] = {}
        uni_index: dict[int, list[int]] = {}
        for idx, token_id in enumerate(src_tokens):
            uni_index.setdefault(token_id, []).append(idx)
            if idx + 1 < len(src_tokens):
                bi_index.setdefault((token_id, src_tokens[idx + 1]), []).append(idx)

        src_cursor = min(len(src_tokens), len(generated))
        while len(generated) < max_tokens:
            draft: list[int] = []
            if len(generated) >= 2:
                positions = bi_index.get((generated[-2], generated[-1]))
                if positions:
                    pos = next((q for q in positions if q >= max(0, src_cursor - 2)), positions[0])
                    start = pos + 2
                    if start < len(src_tokens):
                        draft = src_tokens[start : min(len(src_tokens), start + draft_k)]
                        src_cursor = start
            if not draft:
                positions = uni_index.get(generated[-1])
                if positions:
                    pos = next((q for q in positions if q >= max(0, src_cursor - 1)), positions[0])
                    start = pos + 1
                    if start < len(src_tokens):
                        draft = src_tokens[start : min(len(src_tokens), start + draft_k)]
                        src_cursor = start

            remaining = max_tokens - len(generated)
            if len(draft) >= remaining:
                draft = draft[: max(0, remaining - 1)]
            step_tokens = [generated[-1]] + draft

            hidden = inner_backbone(mx.array([step_tokens]), cache=cache)
            logits = _project_tail_logits(model, hidden)
            preds = [int(x) for x in mx.argmax(logits[0], axis=-1).tolist()]

            step_accepted, hit_eos, trim = verify_speculative_step(draft, preds, eos_ids)
            if trim > 0:
                for layer_cache in cache:
                    layer_cache.offset -= trim
            generated.extend(step_accepted)
            if len(step_accepted) > len(draft):
                src_cursor = min(len(src_tokens), src_cursor + len(draft))
            else:
                src_cursor = min(len(src_tokens), src_cursor + max(0, len(step_accepted) - 1))
            if hit_eos:
                break

        self._last_activity_at = time.perf_counter()
        return tok.decode(generated[:max_tokens], skip_special_tokens=True)

    def _generate(self, text: str, max_tokens: int) -> str:
        if self._generator is not None:
            prompt = self._build_prompt(text)
            return self._generator(self._model, self._tokenizer, prompt=prompt, max_tokens=max_tokens)
        from mlx_lm import generate as lm_generate
        from mlx_lm.sample_utils import make_sampler

        if self._prefix_cache_states is None or self._prompt_suffix is None:
            self._ensure_mode_prefix_cache("polish")
        if self._prefix_cache_states is not None and self._prompt_suffix is not None:
            try:
                return self._generate_copy_speculative(text, max_tokens=max_tokens)
            except Exception:
                logger.debug("copy-speculative polish fell back to standard generate", exc_info=True)
            user_tokens = self._tokenizer.encode(text + self._prompt_suffix, add_special_tokens=False)
            return lm_generate(
                self._model,
                self._tokenizer,
                prompt=user_tokens,
                max_tokens=max_tokens,
                sampler=make_sampler(temp=0.0),
                prompt_cache=self._clone_prefix_cache(),
                verbose=False,
            )

        prompt = self._build_prompt(text)
        return lm_generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=0.0),
            verbose=False,
        )

    def _generate_translation(
        self,
        text: str,
        target_language: str,
        max_tokens: int,
        *,
        domain: str = "general",
    ) -> str:
        if self._generator is not None:
            prompt = self._build_translation_prompt(text, target_language, domain=domain)
            return self._generator(self._model, self._tokenizer, prompt=prompt, max_tokens=max_tokens)

        mode_key = self._translation_mode_key(target_language, domain)
        cached = self._ensure_mode_prefix_cache(mode_key, target_language=target_language, domain=domain)
        if cached is not None:
            prefix_states, prompt_suffix = cached
            try:
                return self._generate_greedy_cached(
                    text,
                    max_tokens=max_tokens,
                    prefix_states=prefix_states,
                    prompt_suffix=prompt_suffix,
                )
            except Exception:
                logger.debug("cached greedy translation fell back to stream_generate", exc_info=True)
            user_tokens = self._tokenizer.encode(text + prompt_suffix, add_special_tokens=False)
            return self._lm_generate_with_eos(
                user_tokens,
                max_tokens=max_tokens,
                prompt_cache=self._clone_prefix_cache(prefix_states),
            )

        prompt = self._build_translation_prompt(text, target_language, domain=domain)
        return self._lm_generate_with_eos(prompt, max_tokens=max_tokens)

    def translate(
        self,
        text: str,
        config: AsrConfig,
        *,
        target_language: str,
        domain: str | None = None,
    ) -> PolishResult:
        """Translate finalized dictation text into ``target_language`` using the local LLM + hard guardrails."""
        norm_target = normalize_output_language(target_language)
        if norm_target is None or not text.strip():
            return PolishResult(text=text, mode="disabled", reason="invalid_target", elapsed_ms=0.0)

        resolved_domain = domain if domain in ("general", "technical") else detect_translation_domain(
            getattr(config, "session_context", "")
        )
        start = time.perf_counter()
        rule_cleaned = clean_oral_rules(text)
        if not rule_cleaned:
            return PolishResult(
                text=text,
                mode="fallback_rules",
                reason="empty_after_rules",
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        model_id = config.oral_polish_model.strip()
        if not model_id or not self._ensure_loaded(
            model_id,
            warm_polish=False,
            hf_endpoint_mode=config.hf_endpoint_mode,
        ):
            return PolishResult(
                text=rule_cleaned,
                mode="fallback_rules",
                reason="model_unavailable",
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        try:
            # English/French translations expand ~1.8-2.5x in tokens relative to Chinese characters.
            scale = 2.6 if norm_target in ("English", "French") else 1.5
            max_tokens = min(768, max(64, int(len(rule_cleaned) * scale) + 24))
            self._last_hit_eos = True
            raw_out = self._generate_translation(
                rule_cleaned,
                norm_target,
                max_tokens=max_tokens,
                domain=resolved_domain,
            )
            first_hit_eos = self._last_hit_eos
        except Exception:
            logger.exception("oral_polisher translation failed target=%s; falling back to rules", norm_target)
            return PolishResult(
                text=rule_cleaned,
                mode="fallback_rules",
                reason="translate_error",
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        extra_terms = _extract_hotword_terms(getattr(config, "system_prompt", ""))
        checks: list[_TranslationLength] = []

        def validate(output: str, *, hit_eos: bool, allow_concise: bool) -> tuple[bool, str, _TranslationLength]:
            ok_val, reason_val, check = _validate_candidate(
                text,
                rule_cleaned,
                output,
                norm_target,
                config.language,
                extra_terms,
                hit_eos=hit_eos,
                allow_concise=allow_concise,
            )
            checks.append(check)
            return ok_val, reason_val, check

        candidate = _strip_llm_wrappers(rule_cleaned, raw_out)
        ok, reason, first_check = validate(candidate, hit_eos=first_hit_eos, allow_concise=False)
        mode_label = f"translate_{norm_target}_tech" if resolved_domain == "technical" else f"translate_{norm_target}"
        if not ok:
            first_reason = reason
            first_concise_safe = first_reason == "truncated" and first_check.tier == "soft_short"
            missing_surface: list[str] = []
            if reason == "lost_protected_token":
                missing_surface = _missing_translation_tokens(
                    text, candidate, config.language, norm_target, extra_terms
                )
            repair_max_tokens = (
                min(1024, max(max_tokens + 64, int(max_tokens * 1.4)))
                if not first_hit_eos
                else max_tokens
            )
            try:
                self._last_hit_eos = True
                repair_raw = self._generate_translation_repair(
                    rule_cleaned,
                    norm_target,
                    max_tokens=repair_max_tokens,
                    missing_tokens=missing_surface,
                    failure_reason=first_reason,
                )
                repair_hit_eos = self._last_hit_eos
                repair_candidate = _strip_llm_wrappers(rule_cleaned, repair_raw)
                repair_ok, repair_reason, _ = validate(
                    repair_candidate,
                    hit_eos=repair_hit_eos,
                    allow_concise=True,
                )
            except Exception:
                repair_ok, repair_reason, repair_candidate = False, reason, candidate

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if repair_ok:
                logger.info(
                    "oral_polisher translation recovered_on_retry target=%s first_reason=%s elapsed_ms=%.1f",
                    norm_target,
                    first_reason,
                    elapsed_ms,
                )
                return PolishResult(
                    text=repair_candidate,
                    mode=mode_label,
                    reason="ok_retry",
                    elapsed_ms=elapsed_ms,
                    translation_checks=tuple(checks),
                )
            if first_concise_safe:
                logger.info(
                    "oral_polisher translation kept_concise_pass1 target=%s retry_reason=%s elapsed_ms=%.1f",
                    norm_target,
                    repair_reason,
                    elapsed_ms,
                )
                return PolishResult(
                    text=candidate,
                    mode=mode_label,
                    reason="ok_concise",
                    elapsed_ms=elapsed_ms,
                    translation_checks=tuple(checks),
                )

            final_reason = repair_reason
            final_cand = repair_candidate
            detail = final_reason
            if final_reason == "lost_protected_token":
                missing_kinds = sorted({
                    _classify_protected_token_kind(tok)
                    for tok in _missing_translation_tokens(
                        text, final_cand, config.language, norm_target, extra_terms
                    )
                })
                if missing_kinds:
                    detail = f"{final_reason}({','.join(missing_kinds)})"
            logger.warning(
                "oral_polisher translation rejected target=%s reason=%s first_reason=%s elapsed_ms=%.1f",
                norm_target,
                detail,
                first_reason,
                elapsed_ms,
            )
            return PolishResult(
                text=rule_cleaned,
                mode="fallback_rules",
                reason=f"translate_rejected:{final_reason}",
                elapsed_ms=elapsed_ms,
                translation_checks=tuple(checks),
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return PolishResult(candidate, mode_label, "ok", elapsed_ms, translation_checks=tuple(checks))

    def process_final(self, text: str, config: AsrConfig) -> PolishResult:
        """Dispatch end-of-utterance post-processing: cross-language translation OR same-language oral polish."""
        if config.translation_active:
            return self.translate(text, config, target_language=config.effective_output_language())
        return self.polish(text, config)

    def polish(self, text: str, config: AsrConfig) -> PolishResult:
        if not config.oral_polish_enabled or not text.strip():
            return PolishResult(text=text, mode="disabled", reason="disabled", elapsed_ms=0.0)

        start = time.perf_counter()
        rule_cleaned = clean_oral_rules(text)
        if not rule_cleaned:
            return PolishResult(
                text=text,
                mode="fallback_rules",
                reason="empty_after_rules",
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        if not needs_polish_model(rule_cleaned, config):
            return PolishResult(
                text=rule_cleaned,
                mode="rules_only",
                reason="short_utterance",
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        model_id = config.oral_polish_model.strip()
        if not model_id or not self._ensure_loaded(
            model_id,
            warm_polish=True,
            hf_endpoint_mode=config.hf_endpoint_mode,
        ):
            return PolishResult(
                text=rule_cleaned,
                mode="fallback_rules",
                reason="model_unavailable",
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        try:
            max_tokens = min(384, max(48, int(len(rule_cleaned) * 1.4)))
            raw_out = self._generate(rule_cleaned, max_tokens=max_tokens)
        except Exception:
            logger.exception("oral_polisher generation failed; falling back to rules")
            return PolishResult(
                text=rule_cleaned,
                mode="fallback_rules",
                reason="generate_error",
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
            )

        candidate = _strip_llm_wrappers(rule_cleaned, raw_out)
        extra_brands = _extract_hotword_terms(getattr(config, "system_prompt", ""))
        ok, reason = validate_polished_output(rule_cleaned, candidate, extra_brands=extra_brands)
        if ok and text != rule_cleaned:
            raw_violation = validate_edits(text, candidate, _CORE_PROTECTED_BRANDS | extra_brands)
            if raw_violation:
                ok, reason = False, raw_violation
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if not ok:
            logger.warning("oral_polisher rejected reason=%s elapsed_ms=%.1f", reason, elapsed_ms)
            return PolishResult(
                text=rule_cleaned,
                mode="fallback_rules",
                reason=f"rejected:{reason}",
                elapsed_ms=elapsed_ms,
            )

        return PolishResult(text=candidate, mode="llm", reason="ok", elapsed_ms=elapsed_ms)
