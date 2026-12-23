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
_NEGATION = re.compile(rf"不要|不得|不能|不准|不允许|禁止|没有|不|{_BIE_NEGATION}|勿|严禁")
_MID_FILLER = re.compile(r"([，、,\s]+)(?:嗯+|啊+|呃+|额+|诶+|哦+|那个)(?=[，、,\s]+)")
_NEG_STUTTER = re.compile(rf"(不要|不得|不能|不准|不允许|禁止|没有|不|{_BIE_NEGATION})[，、,\s]+(?=\1)")
_NON_CONTENT = re.compile(r"[\s，。！？；：、,.!?;:'\"“”‘’（）()【】\[\]《》`]+")
_CLAUSE_SEP = re.compile(r"[，,、。！？]")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.+#-]*|[+-]?\d+(?:\.\d+)?%?")


def literal_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _LITERAL.finditer(text)]


def literals(text: str) -> list[str]:
    return [text[start:end] for start, end in literal_spans(text)]


def _negations(text: str) -> list[tuple[str, str]]:
    # Standalone correction markers, punctuated fillers, immediate negation
    # stutters, and adjacent punctuation changes should not trigger rejection.
    text = re.sub(r"(^|[，,。！？])\s*不对[，,。！]\s*", r"\1", text)
    text = _MID_FILLER.sub(r"\1", text)
    text = re.sub(r"不[，、,\s]+(?=不)", "", text)
    text = _NEG_STUTTER.sub("", text)
    return [(m[0], _NON_CONTENT.sub("", text[m.end():])[:2]) for m in _NEGATION.finditer(text)]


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
    if _negations(source) != _negations(candidate):
        return "changed_negation"
    if re.findall(r"[+-]?\d+(?:\.\d+)?%?", source) != re.findall(r"[+-]?\d+(?:\.\d+)?%?", candidate):
        return "changed_number"
    if re.search(r"[\u4e00-\u9fff]", source):
        # Permit a restarted phrase ("先用 Git，先用 GitHub ...", including mid-sentence
        # or across broken punctuation) only when the repeated opening survives.
        original = _identifiers(source, brands)
        proposed = _identifiers(candidate, brands)
        if original != proposed and not _is_allowed_restart_identifier_drop(source, candidate, proposed, brands):
            return "changed_identifier"
    return None
