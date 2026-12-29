"""Source-based checks shared by Chinese oral polish and offline term evaluation."""
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
import re

# Keep quoted text, code, explicit identifiers, and CLI tokens intact without
# greedily swallowing surrounding Chinese prose or normal "5G/6G" slashes.
_LITERAL = re.compile(
    r'''`[^`]*`|"[^"]*"|“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|(?<![A-Za-z])'[^']*'(?![A-Za-z])'''
    r"|(?:https?://|(?<![A-Za-z0-9_])/(?=[A-Za-z0-9._~-])|(?<![A-Za-z0-9一-鿿])(?:[A-Za-z]:|~|\.\.?)?[/\\\\])[^\s，。！？；、]+"
    r"|(?:原样保留|原样输出|原样输入)\s*[^\s，。！？；、\n\"'“‘「『`]+"
    r"|(?:变量名?|字段名|字符串|标识符|参数名|文件名)(?:(?:叫作?|为|[：:])\s*[^\s，。！？；、\n\"'“‘「『`]+|\s*(?:[\u4e00-\u9fff]{1,6}[A-Za-z][A-Za-z0-9_.+#-]*|[A-Za-z_][A-Za-z0-9_.\u4e00-\u9fff+#/-]*))"
    r"|(?<![A-Za-z0-9_.])(?:[A-Za-z][\w.+-]*(?=\s+--?[A-Za-z])|(?:git|pytest|python3?|docker|sudo|pip3?|npm|brew|kubectl|cargo)(?=\s+[-A-Za-z0-9_./]))"
    r"(?:\s+(?:[-A-Za-z0-9_./:=+@~#%]+|[\u4e00-\u9fff]{1,6}[A-Za-z][A-Za-z0-9_./+-]*))+"
    r"|[A-Za-z0-9_]+_[A-Za-z0-9_\u4e00-\u9fff]+"
)
_BIE_NEGATION = (
    r"(?<![区特分识个差性告级类辨鉴判离派组国科诀永道辞送阔甄之无有])别"
    r"(?![人的处家名称致扭样墅针])"
)
_NEGATION = re.compile(rf"不要|不得|不能|不准|不允许|禁止|没|不|{_BIE_NEGATION}|勿|严禁")
_MID_FILLER = re.compile(r"([，、,\s]+)(?:嗯+|啊+|呃+|额+|诶+|哦+|那个)(?=[，、,\s]+)")
# A restarted phrase that carries a negation and is immediately said again
# ("不让，不让", "千万别，千万别", "如果没如果没"): one surviving copy means the same.
_NEG_REPEAT = re.compile(
    r"([\u4e00-\u9fff]{0,3}[不没别][\u4e00-\u9fff]{0,3}?)[，、,\s]*(?=\1)"
)
# A-not-A questions ("能不能", "行不行", "有没有") must never collapse into a statement.
_A_NOT_A = re.compile(r"(?=([^不没我你他她它咱这那就个])[不没]\1)")
# Immediately repeated negation phrases ("不要不要", "没有没有").
_NEG_STUTTER = re.compile(r"((?:不要|不能|不得|不准|没有|不|没)[^不没]?)\1+")
# "不要那个。" refers to a thing; "那个" is only a filler when content follows it.
_NEGATED_OBJECT = re.compile(r"(?:不要|不|没|别)[这那][个些种](?=[，。！？；,.!?;]|$)")
_FILLER = re.compile(r"嗯|啊|呃|额|诶|哦|哈|那个|这个|就是|然后")
_TAIL_PARTICLES = "啊呀吧呢哈嘛呗啦哦喔诶嗯呃了的"
_NON_CONTENT = re.compile(r"[\s，。！？；：、,.!?;:'\"“”‘’（）()【】\[\]《》`]+")
_CLAUSE_SEP = re.compile(r"[，,、。！？]")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.+#-]*")

_CJK_DIGIT_MAP = str.maketrans("零〇一二两三四五六七八九", "001223456789")
_CN_NUMERAL = "零〇一二两三四五六七八九十百千万亿"
_QUANTITY = re.compile(
    r"(?P<prefix>(?:百分之)+|零下|负)?"
    r"(?:(?P<arabic>(?<![A-Za-z0-9_.])[+-]?\d+(?:\.\d+)?|(?<=\d)-\d+(?:\.\d+)?)"
    r"(?P<magnitude>[万亿])?(?P<percent>[%％])?"
    rf"|(?P<cjk>[{_CN_NUMERAL}]+)(?:点(?P<fraction>[零〇一二两三四五六七八九]+))?)"
)
# Closed unit table. Any other character after a number is ordinary text, never a unit.
_UNITS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), canon)
    for pattern, canon in (
        (r"毫秒|(?i:ms)(?![A-Za-z])", "ms"),
        (r"微秒|(?:μs|µs|us)(?![A-Za-z])", "μs"),
        (r"纳秒|ns(?![A-Za-z])", "ns"),
        (r"秒钟|秒|(?:seconds?|secs?|s)(?![A-Za-z])", "s"),
        (r"分钟|(?:minutes?|mins?)(?![A-Za-z])", "min"),
        (r"分(?!之)", "分"),
        (r"小时|(?:hours?|hrs?|h)(?![A-Za-z])", "h"),
        (r"天", "天"),
        (r"周", "周"),
        (r"个月", "月"),
        (r"年", "年"),
        (r"美元|美金", "美元"),
        (r"欧元", "欧元"),
        (r"英镑", "英镑"),
        (r"日元", "日元"),
        (r"块钱|元", "元"),
        (r"倍", "倍"),
        (r"摄氏度|℃|°C|度", "度"),
        (r"华氏度|℉|°F", "°F"),
        (r"公里|千米|km(?![A-Za-z])", "km"),
        (r"厘米|cm(?![A-Za-z])", "cm"),
        (r"毫米|mm(?![A-Za-z])", "mm"),
        (r"米", "m"),
        (r"公斤|千克|kg(?![A-Za-z])", "kg"),
        (r"吨", "t"),
        (r"吉赫兹|吉赫|GHz(?![A-Za-z])", "GHz"),
        (r"兆赫兹|兆赫|MHz(?![A-Za-z])", "MHz"),
        (r"千赫兹|千赫|(?:kHz|khz)(?![A-Za-z])", "kHz"),
        (r"毫赫兹|毫赫|mHz(?![A-Za-z])", "mHz"),
        (r"赫兹|(?:Hz|hz)(?![A-Za-z])", "Hz"),
        (r"分贝毫瓦|(?i:dbm)(?![A-Za-z])", "dBm"),
        (r"分贝|(?i:db)(?![A-Za-z])", "dB"),
        (r"(?:TB|tb)(?![A-Za-z])", "TB"),
        (r"(?:GB|gb)(?![A-Za-z])", "GB"),
        (r"(?:MB|mb)(?![A-Za-z])", "MB"),
        (r"(?:KB|kb)(?![A-Za-z])", "KB"),
        (r"(?:Tb|Gb|Mb|Kb)(?![A-Za-z])", "bit"),
    )
)
_RANGE_GAP = re.compile(r"\s*[-–—~～到至]\s*")
_CORRECTION = re.compile(r"不对|错了|应该是")
_CJK_SECTION = re.compile(
    r"(?:(?:[1-9]千)(?:[1-9]百(?:[1-9]十[1-9]?|0[1-9])?|0(?:[1-9]十[1-9]?|[1-9]))?"
    r"|[1-9]百(?:[1-9]十[1-9]?|0[1-9])?|[1-9]?十[1-9]?|[0-9])"
)
_CJK_FACTORS = {"千": 1000, "百": 100, "十": 10}


def literal_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _LITERAL.finditer(text)]


def literals(text: str) -> list[str]:
    return [text[start:end] for start, end in literal_spans(text)]


def _strip_markers(text: str) -> str:
    """Drop standalone "不对" correction markers and punctuated fillers."""
    text = re.sub(r"(^|[，,。！？])\s*不对[，,。！]\s*", r"\1", text)
    return _MID_FILLER.sub(r"\1", text)


def _negations(text: str) -> list[str]:
    """Ordered negation words after folding restarts; "没有" is equivalent to "没"."""
    text = _strip_markers(text).replace("没有", "没")
    while (folded := _NEG_REPEAT.sub("", text)) != text:
        text = folded
    return _NEGATION.findall(text)


def _constructs(text: str) -> tuple[int, int]:
    """Count A-not-A questions and negated demonstrative objects."""
    compact = _NON_CONTENT.sub("", _strip_markers(text))
    compact = re.sub(r"(([^不没])[不没]\2)\1+", r"\1", compact)
    # "行不行不行" is a question followed by a condition, not a stutter: keep it.
    compact = _NEG_STUTTER.sub(
        lambda m: m[0] if m.start() and compact[m.start() - 1] == m[1][-1] else m[1], compact
    )
    return len(_A_NOT_A.findall(compact)), len(_NEGATED_OBJECT.findall(text))


def _skeleton(text: str) -> str:
    """Content characters only; numbers are masked because they are checked separately."""
    text = _NON_CONTENT.sub("", _strip_markers(text)).lower().replace("没有", "没")
    text = re.sub(rf"(?:百分之|零下|负)*[-+]?[0-9{_CN_NUMERAL}]+[%％]?", "#", text)
    return text.rstrip(_TAIL_PARTICLES)


def _is_disfluency(text: str, start: int, end: int) -> bool:
    """True when text[start:end] holds only fillers and repeats whose copy survives nearby."""

    @lru_cache(maxsize=None)
    def covered(pos: int) -> bool:
        if pos == end:
            return True
        filler = _FILLER.match(text, pos, end)
        if filler and (end < len(text) or filler[0] not in ("那个", "这个")) and covered(filler.end()):
            return True
        for size in range(1, min(6, end - pos) + 1):
            piece = text[pos:pos + size]
            repeated = text[:start].endswith(piece) or piece in text[end:end + size + 4]
            if repeated and covered(pos + size):
                return True
        return False

    # "有没有是把它" -> "有没有把它": a redundant copula after a complete "没有".
    return (text[start:end] == "是" and text[:start].endswith("没")) or covered(start)


def _edit_violation(source: str, candidate: str) -> str | None:
    """Near a negation, and at the end of the sentence, only disfluencies may be removed."""
    old, new = _skeleton(source), _skeleton(candidate)
    scopes = [m.span() for m in _NEGATION.finditer(old)]
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag != "delete" and _NEGATION.search(new[j1:j2]):
            return "changed_negation"
        for start, end in scopes:
            near = start < i1 <= end + 2 if tag == "insert" else i1 < end + 3 and i2 > start
            if near and not (tag == "delete" and _is_disfluency(old, i1, i2)):
                return "changed_negation"
        if i2 == len(old) and (i2 - i1) - (j2 - j1) >= 2 and not (
            tag == "delete" and _is_disfluency(old, i1, i2)
        ):
            return "truncated"
    return None


def _parse_cjk_integer(raw: str) -> int | None:
    value = raw.translate(_CJK_DIGIT_MAP)
    for marker, scale in (("亿", 100_000_000), ("万", 10_000)):
        if marker in value:
            high, low = value.split(marker, 1)
            if not high or marker in low or low == "0":
                return None
            head = _parse_cjk_integer(high)
            tail = _parse_cjk_integer(low.removeprefix("0")) if low else 0
            if not head or tail is None or tail >= scale or (low and not low.startswith("0") and tail < scale // 10):
                return None
            return head * scale + tail
    if not _CJK_SECTION.fullmatch(value):
        return None
    result = digit = 0
    for ch in value:
        if ch in _CJK_FACTORS:
            result += (digit or 1) * _CJK_FACTORS[ch]
            digit = 0
        else:
            digit = int(ch)
    return result + digit


def _extract_cjk_number_values(span_text: str) -> list[str]:
    """Parse a Chinese numeral span into canonical unsigned integer string(s), including spoken ranges like '一两'/'两三'."""
    parsed = _parse_cjk_integer(span_text)
    if parsed is not None:
        return [str(parsed)]
    # Adjacent spoken range pairs such as "一两" (1-2), "两三" (2-3), "三四" (3-4), "一二十" (10-20).
    if len(span_text) == 2:
        a = _parse_cjk_integer(span_text[0])
        b = _parse_cjk_integer(span_text[1])
        if a is not None and b is not None and b == a + 1:
            return [str(a), str(b)]
    if len(span_text) == 3 and span_text.endswith("十"):
        a = _parse_cjk_integer(span_text[0])
        b = _parse_cjk_integer(span_text[1])
        if a is not None and b is not None and b == a + 1:
            return [str(a * 10), str(b * 10)]
    return []


@dataclass(frozen=True)
class _Quantity:
    value: str
    unit: str
    spoken: bool  # written with Chinese numerals
    required: bool  # False for idiomatic single numerals such as "一下" / "两边"
    start: int
    end: int


def _unit_at(text: str, pos: int) -> str:
    rest = text[pos:].lstrip(" \t")
    return next((canon for pattern, canon in _UNITS if pattern.match(rest)), "")


def _quantities(text: str) -> list[_Quantity]:
    result: list[_Quantity] = []
    for m in _QUANTITY.finditer(text):
        prefix = m["prefix"] or ""
        after = m.end()
        approx_after = "~" if text[after:after + 1] in ("几", "多", "余") else ""
        unit = _unit_at(text, after + len(approx_after))
        sign = "-" if prefix in ("零下", "负") else ""
        percent = "%" if "百分之" in prefix or m["percent"] else ""
        approx_before = ""
        begin = m.start()
        if m["arabic"]:
            raw = m["arabic"]
            if raw.startswith("-") and m.start("arabic") > 0 and text[m.start("arabic") - 1].isdigit():
                raw = raw[1:]  # range hyphen, not a sign
                begin += 1
            raw = raw.lstrip("+")
            if m["magnitude"]:
                scaled = float(raw) * (10_000 if m["magnitude"] == "万" else 100_000_000)
                raw = f"{scaled:.0f}"
            values, spoken, required = [raw], False, True
        else:
            cjk = m["cjk"]
            values = ["100"] if cjk == "百" and percent else _extract_cjk_number_values(cjk)
            if not values:
                continue
            spoken = True
            approx_before = "~" if text[:m.start()].endswith("几") else ""
            fraction = m["fraction"]
            if fraction:
                digits = fraction.translate(_CJK_DIGIT_MAP)
                if percent or (unit and unit != "分"):
                    values = [f"{values[0]}.{digits}"]
                else:  # clock time such as "三点五分": two separate numbers
                    values = [values[0], str(int(digits))]
            required = bool(
                len(cjk) > 1 or unit or prefix or fraction or approx_before or approx_after
                or text[:m.start()].endswith("第")
            )
        for value in values:
            result.append(_Quantity(
                f"{approx_before}{sign}{value}{percent}{approx_after}", unit, spoken, required, begin, m.end()
            ))
    # "10 到 20 MHz": the low endpoint shares the unit of the high endpoint.
    for i in range(len(result) - 2, -1, -1):
        low, high = result[i], result[i + 1]
        if not low.unit and _RANGE_GAP.fullmatch(text[low.end:high.start]):
            result[i] = _Quantity(low.value, high.unit, low.spoken, low.required, low.start, low.end)
    return result


def _numbers_preserved(source: str, candidate: str) -> bool:
    """Same values, signs, order and units; Chinese and Arabic spellings are interchangeable."""
    old, new = _quantities(source), _quantities(candidate)

    def same(a: _Quantity, b: _Quantity) -> bool:
        if a.value != b.value:
            return False
        if a.spoken or b.spoken:
            return a.unit == b.unit
        return not a.unit or not b.unit or a.unit == b.unit

    def droppable(i: int) -> bool:
        if not old[i].required:
            return True
        if i + 1 == len(old):
            return False
        # A restarted or explicitly corrected number.
        return old[i + 1].value == old[i].value or bool(_CORRECTION.search(source[old[i].end:old[i + 1].start]))

    @lru_cache(maxsize=None)
    def align(i: int, j: int) -> bool:
        if i == len(old) and j == len(new):
            return True
        if i < len(old) and j < len(new) and same(old[i], new[j]) and align(i + 1, j + 1):
            return True
        if i < len(old) and droppable(i) and align(i + 1, j):
            return True
        # Only an idiomatic "一" may appear out of nowhere ("看" -> "看一下").
        return j < len(new) and not new[j].required and new[j].value == "1" and align(i, j + 1)

    return align(0, 0)


def _identifiers(text: str, brands: frozenset[str]) -> list[str]:
    result = []
    for token in _IDENTIFIER.findall(text):
        token = token.rstrip(".")
        if token.lower() in brands:
            token = token.lower()
        result.append(token)
    return result


def _is_allowed_restart_identifier_drop(
    source: str,
    candidate: str,
    proposed: list[str],
    brands: frozenset[str],
) -> bool:
    """Permit dropping an abandoned phrase whose repeated opening survives after punctuation."""
    for sep in _CLAUSE_SEP.finditer(source):
        left = source[:sep.start()]
        right = source[sep.end():].lstrip()
        if len(right) < 2:
            continue
        head = right[:2]
        pos = left.find(head)
        while pos != -1:
            prefix = left[:pos]
            dropped = left[pos:]
            rebuilt = prefix + right
            if candidate.startswith(prefix + head) and _identifiers(rebuilt, brands) == proposed:
                dropped_ids = _identifiers(dropped, brands)
                right_ids = _identifiers(right, brands)
                if dropped_ids and not any(
                    t[0].isdigit() or t[0] in "+-" or not any(p.startswith(t) for p in right_ids)
                    for t in dropped_ids
                ):
                    return True
            pos = left.find(head, pos + 1)
    return False


def validate_edits(source: str, candidate: str, brands: frozenset[str]) -> str | None:
    if candidate == source:
        return None
    if literals(source) != literals(candidate):
        return "changed_literal"
    if _negations(source) != _negations(candidate) or _constructs(source) != _constructs(candidate):
        return "changed_negation"
    if not _numbers_preserved(source, candidate):
        return "changed_number"
    violation = _edit_violation(source, candidate)
    if violation:
        return violation
    if re.search(r"[\u4e00-\u9fff]", source):
        # Permit a restarted phrase ("先用 Git，先用 GitHub ...", including mid-sentence
        # or across broken punctuation) only when the repeated opening survives.
        original = _identifiers(source, brands)
        proposed = _identifiers(candidate, brands)
        if original != proposed and not _is_allowed_restart_identifier_drop(source, candidate, proposed, brands):
            return "changed_identifier"
    return None
