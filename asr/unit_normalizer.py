"""Conservative, deterministic formatting of technical quantities in Chinese finals."""
import re

from asr.dictation_safety import literal_spans

UNIT_NAMES = {
    "赫兹": "Hz", "千赫兹": "kHz", "千赫": "kHz", "兆赫兹": "MHz", "兆赫": "MHz",
    "吉赫兹": "GHz", "千兆赫兹": "GHz", "吉赫": "GHz", "太赫兹": "THz",
    "比特每秒": "bps", "每秒比特": "bps", "千比特每秒": "kbps",
    "兆比特每秒": "Mbps", "吉比特每秒": "Gbps", "帧每秒": "fps",
    "字节每秒": "B/s", "千字节每秒": "KB/s", "兆字节每秒": "MB/s", "吉字节每秒": "GB/s",
    "千字节": "KB", "兆字节": "MB", "吉字节": "GB", "太字节": "TB",
    "分贝": "dB", "分贝毫瓦": "dBm", "毫瓦": "mW", "千瓦": "kW",
    "毫伏": "mV", "微伏": "μV", "毫安": "mA", "微安": "μA",
    "毫秒": "ms", "微秒": "μs", "纳秒": "ns",
}
SYMBOLS = frozenset(UNIT_NAMES.values())
_NAMES = "|".join(sorted(UNIT_NAMES, key=len, reverse=True))
_DIGITS = "零〇一二两三四五六七八九"
_TRANSLATE = str.maketrans(_DIGITS + "正负−点", "001223456789+--.")
_NUMERIC = _DIGITS + "十百千万亿"
# Prefer explicit unit names (一千赫兹 -> 1 kHz). Never match the tail of an
# unsupported number, version, identifier or fraction.
_VALUE = rf"[正负+−-]?[0-9{_NUMERIC}点.]{{1,24}}?"
_AMOUNT = (
    rf"(?P<first>{_VALUE})"
    rf"(?:[ \t]*(?:到|至|[-~～–—])[ \t]*(?P<last>{_VALUE}))?"
    r"[ \t]*(?P<count>个[ \t]*)?"
)
_MEASURE = re.compile(
    rf"(?<![a-zA-Z_0-9{_NUMERIC}点.几第正负+−-]){_AMOUNT}(?P<unit>{_NAMES}|G)(?![A-Za-z0-9_])"
)
_RATE_NAMES = "|".join(name[:-2] for name in UNIT_NAMES if name.endswith("每秒"))
_RATE = re.compile(rf"每秒[ \t]*{_AMOUNT}(?P<unit>{_RATE_NAMES})(?![A-Za-z0-9_])")
_LABEL = re.compile(rf"(?P<label>单位(?:是|为|叫|[:：])|以|^)[ \t]*(?P<unit>{_NAMES})")
_HAN = re.compile(r"[一-鿿]")
_STORAGE = r"(?:内存|显存|硬盘|存储|空间|容量|流量|文件)"
_STORAGE_BEFORE = re.compile(_STORAGE + r"(?:大小|容量)?(?:是|为|有|剩余)?[ \t]*$")
_STORAGE_AFTER = re.compile(r"[ \t]*的?" + _STORAGE)
_RADIO = re.compile(r"[ \t]*(?:的)?(?:频|通信|网络|基站|制式|信号|技术|载波|波段|天线|标准|时代|手机|用户|带宽|宽带|速率|网速|赫兹|[-+/])")
_RADIO_BEFORE = re.compile(r"(?:带宽|宽带|网速|频率|频段|载波|速率)(?:是|为|有|达到)?[ \t]*$")
# Additional boundaries for unquoted arguments and multi-token dictation.
_EXTRA_LITERAL = re.compile(
    r"""(?:原样(?:保留|输出|输入)(?![ \t]*["'“‘「『`])|文件名|变量名|字段名|参数名|命令行?[:：]|"""
    r"(?<![A-Za-z0-9_])(?:echo|printf|cat|cp|mv|rm|ls|cd|sh|bash|zsh|curl|git|python3?|pip3?|npm|docker|sudo|brew|pytest|cargo|kubectl)(?=\s)|"
    r"(?<!\S)--?[a-zA-Z])[^，。！？；、\n]*"
    r"|(?<![2-6][Gg])(?<!B(?=/s))[/\\][^\s，。！？；、]+"
    r"|[“「『‘][^”」』’]*\Z"
    r"|(?<![一-鿿0-9])[一-鿿0-9]+\.[a-zA-Z][a-zA-Z0-9]*"
)
# Chinese positional numerals are checked before evaluating. Avoid guessing
# abbreviated hundreds (一百二), estimates (三四十) or digit strings (一二三).
_SECTION = re.compile(r"(?:(?:[1-9]千)(?:[1-9]百(?:[1-9]十[1-9]?|0[1-9])?|0(?:[1-9]十[1-9]?|[1-9]))?"
                      r"|[1-9]百(?:[1-9]十[1-9]?|0[1-9])?|[1-9]?十[1-9]?|[1-9])")
_FACTORS = {"千": 1000, "百": 100, "十": 10}


def _integer(value: str) -> int | None:
    if value.isascii() and value.isdigit():
        return int(value)
    for marker, scale in (("亿", 100_000_000), ("万", 10_000)):
        if marker in value:
            high, low = value.split(marker, 1)
            if not high or marker in low or low == "0":
                return None
            head = _integer(high)
            tail = _integer(low.removeprefix("0")) if low else 0
            if not head or tail is None or tail >= scale or (low and not low.startswith("0") and tail < scale // 10):
                return None
            return head * scale + tail
    if not _SECTION.fullmatch(value):
        return None
    result = digit = 0
    for char in value:
        if char in _FACTORS:
            result += (digit or 1) * _FACTORS[char]
            digit = 0
        else:
            digit = int(char)
    return result + digit


def _number(raw: str) -> str | None:
    if not raw:
        return None
    value = raw.translate(_TRANSLATE)
    sign = value[0] if value[0] in "+-" else ""
    whole, dot, decimal = value[len(sign):].partition(".")
    if not whole or (dot and not decimal.isdigit()):
        return None
    if whole.isdigit() and len(whole) > 1 and not raw[len(sign):len(sign) + len(whole)].isascii():
        return None
    integer = _integer(whole)
    if integer is None:
        return None
    return sign + (whole if whole.isdigit() else str(integer)) + dot + decimal


def _format_measure(match: re.Match[str], unit: str) -> str | None:
    before = match.string[:match.start()]
    after = match.string[match.end():]
    if re.search(r"(?:分之|[0-9][,/]|[0-9一二两三四五六七八九十百千万亿] +)$", before):
        return None
    if after.startswith(("每", "秒", "赫", "字节", "比特", "级", "计", "波", "瓦", "伏", "安", "/", "·")):
        return None
    if after.startswith("时") and unit.endswith(("安", "瓦")):
        return None
    raw = match["first"]
    if raw[0] in "十百千万亿" and before.endswith("数"):
        return None
    if raw.startswith("正") and before.endswith(("修", "纠", "校", "更", "调", "改", "矫")):
        return None
    # The same 千 must not count as both a multiplier and a unit prefix.
    # 一千到两千赫兹 -> 1-2 kHz. Keep ambiguous mixed scales untouched.
    if unit.startswith("千") and match["last"] and "千" in raw:
        if not raw.endswith("千") or _number(raw[:-1]) is None:
            return None
        raw = raw[:-1]
    first = _number(raw)
    if first is None and not match["last"] and unit.startswith("千") and unit[1:] in UNIT_NAMES:
        first = _number(raw + "千")  # 一万二千赫兹 -> 12000 Hz
        unit = unit[1:]
    if first is None:
        return None
    if unit == "G":
        if _RADIO.match(after) or _RADIO_BEFORE.search(before) or match["last"]:
            return None
        if not match["count"]:
            if first in {"2", "3", "4", "5", "6"}:
                return None
            if not (_STORAGE_BEFORE.search(before) or _STORAGE_AFTER.match(after)):
                return None
        symbol = "GB"
    else:
        symbol = UNIT_NAMES[unit]
    if match["last"]:
        last = _number(match["last"])
        if last is None:
            return None
        signed = first.startswith(("-", "+")) or last.startswith(("-", "+"))
        first += ("至" if signed else "-") + last
    return first + " " + symbol


def normalize_units(text: str) -> str:
    """Replace only recognized spans. Leave all surrounding formatting intact."""
    edits = []
    for pattern, suffix in ((_RATE, "每秒"), (_MEASURE, "")):
        for match in pattern.finditer(text):
            value = _format_measure(match, match["unit"] + suffix)
            if value:
                edits.append((*match.span(), value))
    for match in _LABEL.finditer(text):
        start, end = match.span("unit")
        tail = text[end:].lstrip()
        if match["label"] == "以":
            if not tail.startswith("为单位"):
                continue
        elif tail and tail[0] not in "，。！？；、,.!?;":
            continue
        edits.append((start, end, UNIT_NAMES[match["unit"]]))
    if not edits:
        return text
    spans = literal_spans(text)
    spans.extend(m.span() for m in _EXTRA_LITERAL.finditer(text))
    # A rolling final can end inside a quote or inline code block.
    for quote in ('"', "'", "`"):
        if text.count(quote) % 2:
            spans.append((text.rfind(quote), len(text)))
    parts = []
    cursor = 0
    for start, end, value in sorted(edits):
        if start < cursor or any(a < end and start < b for a, b in spans):
            continue
        parts.append(text[cursor:start])
        if start and _HAN.match(text[start - 1]):
            parts.append(" ")
        parts.append(value)
        if end < len(text) and _HAN.match(text[end]):
            parts.append(" ")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)
