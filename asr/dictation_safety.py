"""Source-based checks shared by Chinese oral polish and offline term evaluation."""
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
# Match spoken single-char "没" as equivalent to "没有" while excluding literary "mò" words
# (淹没, 沉没, 没收, 没落, etc.).
_MEI_NEGATION = r"(?<![淹沉出埋吞隐覆泯湮漂寂])没(?![收落])"
_NEGATION = re.compile(rf"不要|不得|不能|不准|不允许|禁止|没有|{_MEI_NEGATION}|不|{_BIE_NEGATION}|勿|严禁")
_MID_FILLER = re.compile(r"([，、,\s]+)(?:嗯+|啊+|呃+|额+|诶+|哦+|那个)(?=[，、,\s]+)")
_NEG_STUTTER = re.compile(rf"(不要|不得|不能|不准|不允许|禁止|没有|{_MEI_NEGATION}|不|{_BIE_NEGATION})[，、,\s]*(?=\1)")
# Aborted clause-opening restarts containing a negation with ZERO intervening content words
# (e.g. "如果没如果没没没有如果没有报错", "我不我不要", "这个不这个不能改").
_NEG_PHRASE_RESTART_BU = re.compile(r"([\u4e00-\u9fff]{1,4})(?:不要|不得|不能|不准|不允许|不)[，、,\s]*(?=\1不)")
_NEG_PHRASE_RESTART_MEI = re.compile(
    rf"([\u4e00-\u9fff]{{1,4}})(?:没有|{_MEI_NEGATION})[，、,\s]*(?=\1(?:没有|{_MEI_NEGATION}))"
)
_NEG_PHRASE_RESTART_SAME = re.compile(
    rf"([\u4e00-\u9fff]{{1,4}}(?:不要|不得|不能|不准|不允许|禁止|{_BIE_NEGATION}|勿|严禁))[，、,\s]*(?=\1)"
)
_NON_CONTENT = re.compile(r"[\s，。！？；：、,.!?;:'\"“”‘’（）()【】\[\]《》`]+")
_CLAUSE_SEP = re.compile(r"[，,、。！？]")
_NEG_CLAUSE_END = re.compile(r"[，,。！？；;!?]")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.+#-]*")
# Treat '-' as a sign only when not immediately preceded by a digit (so "10-20" yields ["10", "20"]
# while "-20 dB" yields ["-20"]).
_ARABIC_NUM = re.compile(r"(?<![A-Za-z0-9_])[+-]?\d+(?:\.\d+)?%?(?![A-Za-z_])|(?<=\d)-\d+(?:\.\d+)?%?(?![A-Za-z_])")
_CJK_DIGIT_MAP = str.maketrans("零〇一二两三四五六七八九", "001223456789")
_CJK_NUM_SPAN = re.compile(r"[零〇一二两三四五六七八九十百千万亿]+")
_CJK_SECTION = re.compile(
    r"(?:(?:[1-9]千)(?:[1-9]百(?:[1-9]十[1-9]?|0[1-9])?|0(?:[1-9]十[1-9]?|[1-9]))?"
    r"|[1-9]百(?:[1-9]十[1-9]?|0[1-9])?|[1-9]?十[1-9]?|[0-9])"
)
_CJK_FACTORS = {"千": 1000, "百": 100, "十": 10}


def literal_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _LITERAL.finditer(text)]


def literals(text: str) -> list[str]:
    return [text[start:end] for start, end in literal_spans(text)]


def _is_ordered_subsequence(needle: str, haystack: str) -> bool:
    pos = 0
    for ch in needle:
        idx = haystack.find(ch, pos)
        if idx == -1:
            return False
        pos = idx + 1
    return True


def _negations(text: str) -> list[tuple[str, str]]:
    # Normalize standalone correction markers, punctuated fillers, and empty-predicate
    # negation restarts (0 content words between repeated negation openings).
    text = re.sub(r"(^|[，,。！？])\s*不对[，,。！]\s*", r"\1", text)
    text = _MID_FILLER.sub(r"\1", text)
    while True:
        updated = re.sub(r"不[，、,\s]*(?=不)", "", text)
        updated = re.sub(rf"(?:没有|{_MEI_NEGATION})[，、,\s]*(?={_MEI_NEGATION})", "", updated)
        updated = _NEG_STUTTER.sub("", updated)
        updated = _NEG_PHRASE_RESTART_BU.sub("", updated)
        updated = _NEG_PHRASE_RESTART_MEI.sub("", updated)
        updated = _NEG_PHRASE_RESTART_SAME.sub("", updated)
        if updated == text:
            break
        text = updated
    result: list[tuple[str, str, str]] = []
    for m in _NEGATION.finditer(text):
        rest = text[m.end():].lstrip("，、, \t\n\r")
        clause = _NEG_CLAUSE_END.split(rest, 1)[0]
        clause_content = _NON_CONTENT.sub("", clause)[:6]
        full_window = _NON_CONTENT.sub("", rest)[:6]
        result.append(("没" if m[0] == "没有" else m[0], clause_content, full_window))
    return result


def _negations_preserved(source: str, candidate: str) -> bool:
    """First-principles negation scope check: same polarity/order, and candidate's target head
    must appear in-order within the same source clause window (allowing filler/stutter deletion
    and broken-punctuation merges while blocking dropped negations, clause shifts, and target swaps)."""
    src_negs = _negations(source)
    cand_negs = _negations(candidate)
    if len(src_negs) != len(cand_negs):
        return False
    for (s_neg, s_clause, s_full), (c_neg, c_clause, _c_full) in zip(src_negs, cand_negs):
        if s_neg != c_neg:
            return False
        c_head = c_clause[:2]
        if not c_head:
            if s_clause:
                return False
            continue
        if len(s_clause) >= 2:
            if not _is_ordered_subsequence(c_head, s_clause):
                return False
        elif len(s_clause) == 1:
            # 1-char clause before punctuation (e.g. "是不是。查不出来" -> "是不是查不出来"):
            # keep the original target char first so "不要删，改一下" -> "删，不要改一下" stays blocked.
            if not (c_head.startswith(s_clause) and _is_ordered_subsequence(c_head, s_full)):
                return False
        else:
            return False
    return True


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


def _extract_number_slots(text: str) -> list[tuple[str, str]]:
    """Return ordered list of ('req'|'opt', canonical_value) slots for Arabic and CJK numerals."""
    slots: list[tuple[int, str, str]] = []
    arabic_spans: list[tuple[int, int]] = []
    for m in _ARABIC_NUM.finditer(text):
        raw = m[0]
        # Range hyphen after a digit (e.g. "-20" in "10-20") represents endpoint "20", not negative 20.
        if raw.startswith("-") and m.start() > 0 and text[m.start() - 1].isdigit():
            raw = raw[1:]
        arabic_spans.append((m.start(), m.end()))
        slots.append((m.start(), "req", raw))
    for m in _CJK_NUM_SPAN.finditer(text):
        if any(a < m.end() and m.start() < b for a, b in arabic_spans):
            continue
        vals = _extract_cjk_number_values(m[0])
        for idx, val in enumerate(vals):
            slots.append((m.start() + idx, "opt", val))
    slots.sort(key=lambda item: item[0])
    return [(kind, val) for _, kind, val in slots]


def _numbers_preserved(source: str, candidate: str) -> bool:
    """Verify numbers stay identical in value, sign, order, and multiplicity, allowing CJK<->Arabic integer equivalents."""
    src_arabic = [
        (m[0][1:] if m[0].startswith("-") and m.start() > 0 and source[m.start() - 1].isdigit() else m[0])
        for m in _ARABIC_NUM.finditer(source)
    ]
    cand_arabic = [
        (m[0][1:] if m[0].startswith("-") and m.start() > 0 and candidate[m.start() - 1].isdigit() else m[0])
        for m in _ARABIC_NUM.finditer(candidate)
    ]
    if src_arabic == cand_arabic:
        return True

    src_slots = _extract_number_slots(source)
    cand_slots = _extract_number_slots(candidate)
    memo: dict[tuple[int, int], bool] = {}

    def align(i: int, j: int) -> bool:
        key = (i, j)
        if key in memo:
            return memo[key]
        if i == len(src_slots) and j == len(cand_slots):
            return True
        res = False
        if i < len(src_slots) and j < len(cand_slots) and src_slots[i][1] == cand_slots[j][1]:
            if align(i + 1, j + 1):
                res = True
        if not res and i < len(src_slots) and src_slots[i][0] == "opt":
            if align(i + 1, j):
                res = True
        if not res and j < len(cand_slots) and cand_slots[j][0] == "opt":
            if align(i, j + 1):
                res = True
        memo[key] = res
        return res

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
    if not _negations_preserved(source, candidate):
        return "changed_negation"
    if not _numbers_preserved(source, candidate):
        return "changed_number"
    if re.search(r"[\u4e00-\u9fff]", source):
        # Permit a restarted phrase ("先用 Git，先用 GitHub ...", including mid-sentence
        # or across broken punctuation) only when the repeated opening survives.
        original = _identifiers(source, brands)
        proposed = _identifiers(candidate, brands)
        if original != proposed and not _is_allowed_restart_identifier_drop(source, candidate, proposed, brands):
            return "changed_identifier"
    return None
