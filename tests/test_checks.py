"""Check report semantics: fail closed, record evidence, truncate output."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools.run_checks import Check, announce_failures, run_checks


class CheckReportTests(unittest.TestCase):
    def test_report_is_ok_only_when_every_check_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            checks = [
                Check("passing", [sys.executable, "-c", "print('fine')"]),
                Check("failing", [sys.executable, "-c", "print('bad output'); raise SystemExit(3)"]),
            ]
            report = run_checks(Path(directory), checks=checks, timeout=30)
            self.assertEqual(report["schema"], "neurovision.check-report")
            self.assertFalse(report["ok"])
            by_name = {entry["name"]: entry for entry in report["checks"]}
            self.assertTrue(by_name["passing"]["ok"])
            self.assertEqual(by_name["passing"]["exit_code"], 0)
            self.assertIn("fine", by_name["passing"]["output_tail"])
            self.assertFalse(by_name["failing"]["ok"])
            self.assertEqual(by_name["failing"]["exit_code"], 3)
            self.assertIn("bad output", by_name["failing"]["output_tail"])

    def test_output_tail_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            script = "print('x' * 2000)"
            report = run_checks(
                Path(directory),
                checks=[Check("noisy", [sys.executable, "-c", script])],
                timeout=30,
                output_limit=200,
            )
            entry = report["checks"][0]
            self.assertLessEqual(len(entry["output_tail"]), 200)
            self.assertTrue(entry["truncated"])

    def test_failures_become_escaped_github_annotations(self):
        report = {
            "checks": [
                {"name": "passing", "ok": True, "detail": "", "output_tail": ""},
                {"name": "failing", "ok": False, "detail": "bad % line",
                 "output_tail": "line one\nline two"},
            ]
        }
        stream = io.StringIO()
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}), redirect_stdout(stream):
            announce_failures(report)
        output = stream.getvalue()
        self.assertIn("::error title=failing::bad %25 line%0Aline one%0Aline two", output)
        self.assertNotIn("title=passing", output)

    def test_validator_failure_turns_a_passing_command_into_a_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            def reject(_root):
                raise ValueError("missing artifact")

            report = run_checks(
                Path(directory),
                checks=[Check("validated", [sys.executable, "-c", "print('ok')"], reject)],
                timeout=30,
            )
            entry = report["checks"][0]
            self.assertFalse(entry["ok"])
            self.assertIn("missing artifact", entry["detail"])


if __name__ == "__main__":
    unittest.main()
