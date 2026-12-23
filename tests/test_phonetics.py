import importlib.util
import unittest

from asr.phonetics import Suggestion, _resolve, suggest_terms


class OverlapTests(unittest.TestCase):
    def test_scores_beat_position_and_ties_abstain(self):
        best = Suggestion(0, 4, "数据传输", 0)
        other = Suggestion(2, 6, "传苏测试", 1)
        sibling = Suggestion(2, 6, "传书测试", 0)
        separate = Suggestion(6, 10, "信道估计", 0)
        self.assertEqual(_resolve({best, other, separate}), [best, separate])
        self.assertEqual(_resolve({best, sibling, separate}), [separate])
        self.assertEqual(_resolve({best, Suggestion(0, 4, "数据传书", 0)}), [])


@unittest.skipUnless(importlib.util.find_spec("pypinyin"), "optional offline evaluation")
class PhoneticTests(unittest.TestCase):
    def test_only_declared_brands_with_exact_reading_and_local_context(self):
        for heard, brand in [("基特Hub", "GitHub"), ("几特哈不", "GitHub"), ("吉特拉布", "GitLab"),
                             ("瑞迪斯", "Redis"), ("利纳克斯", "Linux")]:
            with self.subTest(heard=heard):
                text = "请安装" + heard
                self.assertEqual(suggest_terms(text, (brand.lower(),)), [Suggestion(3, len(text), brand, 0)])
                self.assertFalse(suggest_terms(text, ()))
                self.assertFalse(suggest_terms("看一下" + heard, (brand,)))

    def test_protected_spans_and_alternatives_in_one_sentence(self):
        text = '保留“信到估计”，上行/下行无线信到估计，5G/6G 的波束付形。'
        matches = suggest_terms(text, ("信道估计", "波束赋形"))
        self.assertEqual([(m.start, m.term) for m in matches],
                         [(text.rindex("信到估计"), "信道估计"), (text.index("波束付形"), "波束赋形")])

    def test_no_forced_replacements_for_ambiguous_or_literal_brands(self):
        for text in ["远端有几个Hub", "推送到其他Hub", "分支里其他拉不上来。",
                     "部署集群的几个Hub节点", "代码仓库托管在极客Hub。", "请在远端保留变量基特Hub。",
                     "安装 foo_基特Hub", "安装基特Hub_1", "远端执行 pytest -k 基特Hub",
                     "远端的'基特Hub'", "在远端执行 `python3 基特Hub`", "远端的/opt/基特Hub",
                     "远端的基特Hubert", "请检查一下后台人质是否安全。", "请分析一下信道国际是否准确。"]:
            with self.subTest(text=text):
                self.assertFalse(suggest_terms(text, ("GitHub", "GitLab", "后台日志", "信道估计")))

    def test_no_forced_terms_or_zero_context_guesses(self):
        self.assertFalse(suggest_terms("基站的信到估计", ()))
        self.assertFalse(suggest_terms("请检查一下后台认知是否有报错。", ("日志",)))
        self.assertFalse(suggest_terms("数据传舒", ("数据传输", "数据传书")))
        self.assertFalse(suggest_terms("数据传书", ("数据传输", "数据传书")))
        self.assertEqual(suggest_terms("无线信道估技", ("信道估计",)), [Suggestion(2, 6, "信道估计", 0)])


class EvaluationTests(unittest.TestCase):
    def test_raw_and_unknown_cases_are_reported_separately(self):
        from scripts.evaluate_dictation_terms import classify
        self.assertEqual(classify("原话", None, "修改"), "unknown_changed")
        self.assertEqual(classify("原话", "=", "修改"), "review_change")
        self.assertEqual(classify("原话", "目标", "原话"), "missed")
        self.assertEqual(classify("原话", "目标", "别的"), "other_edit")
        self.assertEqual(classify("原话", "目标", "目标"), "corrected")

    def test_no_family_leakage_or_duplicate_samples(self):
        from scripts.evaluate_dictation_terms import DEFAULT_CASES, read_cases
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        rows = read_cases(DEFAULT_CASES)
        self.assertEqual({row["split"] for row in rows}, {"regression", "holdout"})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.jsonl"
            for row in (rows[0], dict(rows[0], split="holdout", text="另一句")):
                path.write_text(json.dumps(rows[0]) + "\n" + json.dumps(row))
                with self.assertRaises(ValueError):
                    read_cases(path)
