"""Offline experiment only. Propose original-text spans, never rewrite a transcript."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

from asr.dictation_safety import literal_spans


@dataclass(frozen=True)
class Suggestion:
    start: int
    end: int
    term: str
    cost: int


# Canonical readings only. No topic detection or implicit hotwords here.
_BRANDS = {
    "github": ("GitHub", ("ji", "te", "ha", "bu"), "Hub"),
    "gitlab": ("GitLab", ("ji", "te", "la", "bu"), "Lab"),
    "redis": ("Redis", ("rui", "di", "si"), ""),
    "linux": ("Linux", ("li", "na", "ke", "si"), ""),
}
_HAN = re.compile(r"[一-鿿]+")
_TECH_CONTEXT = re.compile(r"推送|提交|克隆|托管|部署|安装|仓库|远端|数据库|操作系统")
_INITIAL = re.compile(r"^(?:zh?|ch?|sh?)(?=[aeiou])")


@lru_cache(maxsize=1024)
def _phones(word: str) -> tuple[str, ...]:
    # The daemon never imports the pronunciation dictionary. Prefer whole
    # phrase readings to taking the first dictionary entry of every character.
    from pypinyin import lazy_pinyin
    return tuple(lazy_pinyin(word))


def _distance(a: str, b: str) -> int | None:
    if a == b:
        return 0
    # Only allow confusion between retroflex/dental initials, or a final
    # nasal distinction. An unknown onset is not a weaker form of evidence.
    if _INITIAL.match(a) and _INITIAL.match(b) and a[0] == b[0] and a[1:].removeprefix("h") == b[1:].removeprefix("h"):
        return 1
    if (a.endswith(("an", "en", "in")) and a + "g" == b) or (
        b.endswith(("an", "en", "in")) and b + "g" == a
    ):
        return 1
    return None


def _resolve(matches: set[Suggestion]) -> list[Suggestion]:
    """Resolve overlapping intervals by score, abstaining on equal evidence."""
    result = []
    cluster = []
    boundary = 0

    def finish():
        if cluster:
            best = min(m.cost for m in cluster)
            winners = [m for m in cluster if m.cost == best]
            if len(winners) == 1:
                result.append(winners[0])

    for match in sorted(matches, key=lambda m: m.start):
        if match.start >= boundary:
            finish()
            cluster = []
        cluster.append(match)
        boundary = max(boundary, match.end)
    finish()
    return result


def suggest_terms(text: str, terms: tuple[str, ...]) -> list[Suggestion]:
    """Generate candidates for evaluation. Equal sound alone cannot verify intent."""
    if len(text) > 512 or not terms:
        return []
    protected = literal_spans(text)
    words = {term.strip().casefold() for term in terms[:80] if term.strip()}
    matches = set()
    for term in words:
        if not (4 <= len(term) <= 12 and _HAN.fullmatch(term)) and term not in _BRANDS:
            continue
        if term in text.casefold():
            protected.extend(m.span() for m in re.finditer(re.escape(term), text, re.I))

    def available(start, end):
        return not any(start < right and end > left for left, right in protected)

    for term in words:
        if term in _BRANDS:
            canonical, target, suffix = _BRANDS[term]
            forms = [(target, "")]
            if suffix:
                forms.append((target[:2], suffix))
            for phones, tail in forms:
                pattern = rf"(?<![A-Za-z0-9_])(?=([一-鿿]{{{len(phones)}}}){tail}(?![A-Za-z0-9_.+#-]))"
                for m in re.finditer(pattern, text, re.I):
                    start, end = m.start(), m.end(1) + len(tail)
                    if not available(start, end) or not _TECH_CONTEXT.search(text[max(0, start-12):start]):
                        continue
                    if _phones(m[1]) == phones:
                        matches.add(Suggestion(start, end, canonical, 0))
            continue

        n = len(term)
        if not (4 <= n <= 12 and _HAN.fullmatch(term)):
            continue
        # A single differing character leaves one entire half unchanged.
        starts = set()
        for offset, anchor in ((0, term[:n//2]), (n//2, term[n//2:])):
            pos = text.find(anchor)
            while pos != -1:
                starts.add(pos - offset)
                pos = text.find(anchor, pos + 1)
        for start in starts:
            end = start + n
            if start < 0 or end > len(text) or not available(start, end):
                continue
            piece = text[start:end]
            if not _HAN.fullmatch(piece) or sum(a != b for a, b in zip(piece, term)) != 1:
                continue
            spoken, target = _phones(piece), _phones(term)
            if len(spoken) != n or len(target) != n:
                continue
            costs = [_distance(a, b) for a, b in zip(spoken, target)]
            if None not in costs and sum(costs) <= 1:
                matches.add(Suggestion(start, end, term, sum(costs)))
    return _resolve(matches)
