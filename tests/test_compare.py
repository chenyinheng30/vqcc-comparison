import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from vqcc_multi_agent import compare

SAMPLE = Path(__file__).resolve().parents[1] / "docs/sample_submission"


def passed(score, **fields):
    return {"status": "PASS", "score": score, **fields}


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(compare, "km"))
        self.invsqrt = self.enterContext(patch.object(compare.invsqrt, "verify"))
        self.dqi = self.enterContext(patch.object(compare.dqi, "verify"))
        self.chemistry = self.enterContext(patch.object(compare.dfthcsos, "verify"))
        self.baseline = {
            "invsqrt": passed(6, rotation_eps=None, worst_x=42),
            "dqi": passed(8, shot_operation_counts={"CCX": 40}),
            "dfthcsos": passed(7, metrics={"error_1": 0.01}, resources={"qubits": 80}),
        }
        self.submission = {
            "invsqrt": passed(3, rotation_eps=0.01, extra=[1, None]),
            "dqi": passed(2, shot_operation_counts={"CCX": 10}),
            "dfthcsos": passed(7, metrics={"error_1": 0.02}, resources={"qubits": 70}),
        }
        for task, verifier in (
            ("invsqrt", self.invsqrt),
            ("dqi", self.dqi),
            ("dfthcsos", self.chemistry),
        ):
            verifier.side_effect = [self.baseline[task], self.submission[task]]

    def test_complete_reports(self):
        expected = deepcopy((self.baseline, self.submission))
        result = compare.compare(SAMPLE, SAMPLE)
        self.assertEqual((result["baseline"], result["submission"]), expected)
        self.assertEqual(result["ratios"], {"invsqrt": 2, "dqi": 4, "dfthcsos": 1})
        self.assertAlmostEqual(result["score"], 2)

    def test_exception_preserves_message_and_other_tasks(self):
        message = "invalid phase\nx=42: tolerance exceeded"
        self.invsqrt.side_effect = [AssertionError(message), self.submission["invsqrt"]]
        with self.assertRaises(compare.ComparisonError) as caught:
            compare.compare(SAMPLE, SAMPLE)
        result = caught.exception.report
        self.assertEqual(
            result["baseline"]["invsqrt"],
            {"status": "FAIL", "error_type": "AssertionError", "error": message},
        )
        self.assertEqual(result["submission"], self.submission)
        self.assertEqual(result["ratios"], {"dqi": 4, "dfthcsos": 1})
        self.assertIsNone(result["score"])

    def test_replays_original_exceptions_after_both_sides(self):
        first = ValueError("bad input")
        second = AssertionError("bad phase")
        self.invsqrt.side_effect = [first, self.submission["invsqrt"]]
        self.dqi.side_effect = [self.baseline["dqi"], second]
        with self.assertRaises(compare.ComparisonError) as caught:
            compare.compare(SAMPLE, SAMPLE)
        group = caught.exception
        self.assertEqual(group.exceptions, (first, second))
        self.assertIn("baseline.invsqrt", first.__notes__)
        self.assertIn("submission.dqi", second.__notes__)
        for error in group.exceptions:
            self.assertIsNotNone(error.__traceback__)
        self.assertEqual(group.report["ratios"], {"dfthcsos": 1})
        self.assertEqual(self.chemistry.call_count, 2)

    def test_failed_reports_with_and_without_cost(self):
        rejected = {"status": "FAIL", "score": 2, "details": {"errors": [42]}}
        missing = {"status": "FAIL", "error": "bad tree"}
        self.dqi.side_effect = [rejected, self.submission["dqi"]]
        self.chemistry.side_effect = [self.baseline["dfthcsos"], missing]
        result = compare.compare(SAMPLE, SAMPLE)
        self.assertEqual(result["baseline"]["dqi"], rejected)
        self.assertEqual(result["submission"]["dfthcsos"], missing)
        self.assertEqual(result["ratios"], {"invsqrt": 2})
        self.assertIsNone(result["score"])

    def test_missing_submission_does_not_discard_baseline(self):
        with self.assertRaises(compare.ComparisonError) as caught:
            compare.compare(SAMPLE, SAMPLE / "missing")
        self.assertEqual(len(caught.exception.exceptions), 3)
        result = caught.exception.report
        self.assertEqual(result["baseline"], self.baseline)
        self.assertEqual(result["submission"].keys(), self.submission.keys())
        for report in result["submission"].values():
            self.assertEqual(report["status"], "FAIL")
            self.assertIn("missing", report["error"])
        self.assertEqual(result["ratios"], {})
        self.assertIsNone(result["score"])

    def test_cli_prints_complete_json(self):
        output = StringIO()
        with (
            patch("sys.argv", ["compare", str(SAMPLE), str(SAMPLE)]),
            redirect_stdout(output),
        ):
            compare.main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["baseline"], self.baseline)
        self.assertEqual(result["submission"], self.submission)
        self.assertAlmostEqual(result["score"], 2)


class ScoreTests(unittest.TestCase):
    def test_equal_costs(self):
        reports = {"invsqrt": passed(6), "dqi": passed(8), "dfthcsos": passed(7)}
        ratios, score = compare._score(reports, reports)
        self.assertEqual(ratios, {"invsqrt": 1, "dqi": 1, "dfthcsos": 1})
        self.assertEqual(score, 1)

    def test_invalid_reports_are_not_scored(self):
        baseline = {"invsqrt": passed(6), "dqi": passed(8), "dfthcsos": passed(7)}
        for report in (
            {"score": 1},
            {"status": "PASS"},
            passed(None),
            passed("invalid"),
            passed(0),
            passed(-1),
            passed(float("inf")),
            passed(float("nan")),
            passed(1e-320),
        ):
            with self.subTest(report=report):
                submission = {**baseline, "dqi": report}
                ratios, score = compare._score(baseline, submission)
                self.assertEqual(ratios, {"invsqrt": 1, "dfthcsos": 1})
                self.assertIsNone(score)
