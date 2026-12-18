import os
import unittest
from unittest.mock import patch

from benchmarks.code_validation import extract_source, same_json_value, validate_code
from benchmarks.sandbox import SandboxError, SandboxImage, SandboxResult, resolve_local_image


IMAGE = SandboxImage("sha256:" + "a" * 64, "npipe:////./pipe/dockerDesktopLinuxEngine")


class CodeValidationTests(unittest.TestCase):
    def setUp(self):
        self.case = {
            "entry_point": "double",
            "checks": [
                {"id": "normal", "args": [2], "expected": 4},
                {"id": "invalid", "args": [-1], "expected_exception": "ValueError"},
            ],
            "validation_timeout_seconds": 5,
            "disallow_import_statements": True,
        }

    def test_extracts_plain_and_fenced_code(self):
        self.assertEqual(extract_source("def f():\n    return 1"), "def f():\n    return 1")
        self.assertEqual(
            extract_source("Here is the code:\n```python\ndef f():\n    return 1\n```"),
            "def f():\n    return 1",
        )
        self.assertFalse(same_json_value(True, 1))
        self.assertTrue(same_json_value({"a": [1, False]}, {"a": [1, False]}))

    def test_invalid_or_missing_code_is_failed_without_execution(self):
        with patch("benchmarks.code_validation.execute_check") as execute:
            invalid = validate_code("def double(:", self.case, IMAGE)
            missing = validate_code("def other(x): return x", self.case, IMAGE)
        execute.assert_not_called()
        self.assertFalse(invalid["task_success"])
        self.assertFalse(missing["task_success"])
        self.assertEqual(invalid["accuracy_percent"], 0)
        self.assertIsNone(invalid["validation"]["requirement_compliance_percent"])
        self.assertEqual(invalid["validation"]["sandbox_image_id"], IMAGE.image_id)
        self.assertAlmostEqual(missing["validation"]["requirement_compliance_percent"], 200 / 3)

    def test_function_and_compliance_results_are_independent(self):
        results = [
            SandboxResult("completed", result={"kind": "return", "value": 4}),
            SandboxResult("completed", result={"kind": "exception", "type": "MyValueError", "mro": ["MyValueError", "ValueError"]}),
        ]
        with patch("benchmarks.code_validation.execute_check", side_effect=results):
            report = validate_code("import math\ndef double(x): return x * 2", self.case, IMAGE)
        self.assertEqual(report["accuracy_percent"], 100)
        self.assertFalse(report["task_success"])
        self.assertFalse(report["validation"]["requirement_checks"][-1]["passed"])

    def test_timeout_counts_as_failed_check_but_infrastructure_error_does_not(self):
        with patch("benchmarks.code_validation.execute_check", return_value=SandboxResult("timeout", error="timeout")):
            report = validate_code("def double(x): return x", self.case, IMAGE)
        self.assertEqual(report["accuracy_percent"], 0)
        self.assertFalse(report["task_success"])
        with patch("benchmarks.code_validation.execute_check", side_effect=SandboxError("engine unavailable")):
            report = validate_code("def double(x): return x", self.case, IMAGE)
        self.assertEqual(report["status"], "validation_error")
        self.assertIsNone(report["accuracy_percent"])
        self.assertIsNone(report["task_success"])
        self.assertIsNone(report["validation"]["functional_accuracy_percent"])
        self.assertEqual(report["validation"]["sandbox_image_id"], IMAGE.image_id)

    def test_remote_docker_host_is_rejected(self):
        with patch.dict(os.environ, {"DOCKER_HOST": "tcp://example.com:2375", "DOCKER_CONTEXT": ""}), \
                patch("benchmarks.sandbox._docker_command") as docker, \
                self.assertRaisesRegex(SandboxError, "remote Docker"):
            resolve_local_image("python:3.12-slim")
        docker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
