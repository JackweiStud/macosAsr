"""Offline text evaluation. Run from the repository root with python -m scripts.evaluate_dictation_terms."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

DEFAULT_CASES = Path(__file__).resolve().parents[1] / "tests/fixtures/term_cases.jsonl"


def read_cases(path: Path) -> list[dict]:
    cases = []
    families = {}
    seen = set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        case = json.loads(line)
        split, family, text = case["split"], case["family"], case["text"]
        if split not in ("regression", "holdout") or not family or not text or text in seen:
            raise ValueError(f"case {n}: invalid or duplicate sample")
        if families.setdefault(family, split) != split:
            raise ValueError(f"case {n}: family present in both splits")
        if not isinstance(case["terms"], list) or not all(isinstance(t, str) for t in case["terms"]):
            raise ValueError(f"case {n}: terms must be a list of strings")
        if case["expected"] is not None and not isinstance(case["expected"], str):
            raise ValueError(f"case {n}: invalid expectation")
        seen.add(text)
        cases.append(case)
    if not cases:
        raise ValueError("empty evaluation set")
    return cases


def classify(text: str, expected: str | None, output: str) -> str:
    if expected is None:
        return "unknown_changed" if output != text else "unknown_unchanged"
    if expected in ("=", text):
        return "preserved" if output == text else "review_change"
    if output == text:
        return "missed"
    return "corrected" if output == expected else "other_edit"


def build_runner(mode):
    if mode == "suggest":
        if importlib.util.find_spec("pypinyin") is None:
            raise SystemExit("Install requirements-eval.txt for the offline pronunciation experiment.")
        from asr.phonetics import suggest_terms

        def simulate(text, terms):
            # Applying a suggestion is a counterfactual only. Nothing from
            # this evaluator is sent to the daemon, clipboard or input field.
            matches = suggest_terms(text, tuple(terms))
            for m in reversed(matches):
                text = text[:m.start] + m.term + text[m.end:]
            return text, "suggested" if matches else "abstained"

        return simulate

    from asr.config import AsrConfig
    from asr.oral_polisher import OralPolisher

    cfg = AsrConfig(oral_polish_enabled=True)
    polisher = OralPolisher(resolve_model=OralPolisher._resolve_local_cache)
    if not polisher.preload_if_cached(cfg.oral_polish_model):
        raise SystemExit("Local polish model unavailable. No download attempted.")

    def polish(text, terms):
        cfg.system_prompt = "常用术语：" + ", ".join(terms) if terms else ""
        result = polisher.process_final(text, cfg)
        return result.text, result.reason

    return polish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--mode", choices=["suggest", "polish"], default="suggest")
    parser.add_argument("--details", action="store_true", help="Print line numbers and decisions only")
    args = parser.parse_args()
    cases = read_cases(args.cases)
    run = build_runner(args.mode)
    run("预热中文听写的语音识别模型。", ["语音识别"])
    stats, reasons, times = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    for i, case in enumerate(cases, 1):
        split = case["split"]
        start = perf_counter()
        output, reason = run(case["text"], case["terms"])
        times[split].append((perf_counter() - start) * 1000)
        decision = classify(case["text"], case["expected"], output)
        stats[split][decision] += 1
        reasons[split][reason] += 1
        if args.details:
            print(i, split, decision, reason)
    for split, counts in stats.items():
        elapsed = sorted(times[split])
        print(json.dumps(dict(mode=args.mode, split=split, samples=len(elapsed), exact_text=counts,
                              reasons=reasons[split], median_ms=round(median(elapsed), 3),
                              p95_ms=round(elapsed[ceil(.95 * len(elapsed))-1], 3)), ensure_ascii=False))


if __name__ == "__main__":
    main()
