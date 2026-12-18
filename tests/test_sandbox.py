import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.benchmark import main
from benchmarks.sandbox import execute_check, resolve_local_image
from runtime import ModelConfig, TurnMetrics, TurnResult


@unittest.skipUnless(os.environ.get("SEMANTIC_DOCKER_TESTS") == "1", "Docker integration tests are opt-in")
class SandboxIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = resolve_local_image("python:3.12-slim")

    def check(self, source, check=None, timeout=5):
        return execute_check(self.image, source, "run", check or {"args": []}, timeout)

    def test_results_exceptions_and_hidden_expected(self):
        result = self.check("def run(x): return x * 2", {"args": [3], "expected": 6})
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.result, {"kind": "return", "value": 6})
        result = self.check("def run(): raise ValueError('bad')")
        self.assertEqual(result.result["type"], "ValueError")
        source = (
            "def run():\n"
            " import sys\n"
            " frame = sys._getframe()\n"
            " while frame:\n"
            "  if 'request' in frame.f_globals: return sorted(frame.f_globals['request'])\n"
            "  frame = frame.f_back\n"
        )
        result = self.check(source, {"args": [], "expected": "hidden"})
        self.assertNotIn("expected", result.result["value"])

    def test_network_filesystem_identity_and_environment_are_restricted(self):
        source = (
            "def run():\n"
            " import os, socket\n"
            " sock = socket.socket(); sock.settimeout(1)\n"
            " network = sock.connect_ex(('1.1.1.1', 80))\n"
            " try:\n"
            "  open('/etc/semantic-benchmark-check', 'w').write('x')\n"
            "  writable = True\n"
            " except OSError:\n"
            "  writable = False\n"
            " return [os.getuid(), network, writable, os.environ.get('SEMANTIC_BENCH_TEST_SECRET')]\n"
        )
        with patch.dict(os.environ, {"SEMANTIC_BENCH_TEST_SECRET": "not-a-secret"}):
            result = self.check(source)
        self.assertEqual(result.status, "completed")
        uid, network, writable, secret = result.result["value"]
        self.assertEqual(uid, 65534)
        self.assertNotEqual(network, 0)
        self.assertFalse(writable)
        self.assertIsNone(secret)

    def test_hard_timeout_and_output_limit(self):
        result = self.check("def run():\n while True: pass", timeout=2)
        self.assertEqual(result.status, "timeout")
        result = self.check("def run():\n import os\n os.write(1, b'x' * 1000000)")
        self.assertEqual(result.status, "output_limit")

    def test_memory_limit_blocks_large_allocations(self):
        result = self.check("def run(): return len(bytearray(512 * 1024 * 1024))", timeout=10)
        if result.status == "completed":
            self.assertEqual(result.result["type"], "MemoryError")
        else:
            self.assertEqual(result.status, "runtime_error")
            self.assertIn("OOM killed: True", result.error)

    def test_code_benchmark_runs_and_keeps_checks_out_of_model_prompt(self):
        class FakeRuntime:
            load_seconds = 0.1

            def __init__(self, config: ModelConfig):
                self.config = config
                self.calls = []

            def generate(self, messages, cancel_event=None):
                self.calls.append(messages)
                return TurnResult(
                    "```python\ndef remove_duplicates(values):\n return list(dict.fromkeys(values))\n```",
                    TurnMetrics(20, 10, 0.5, 0.4, 0.2),
                )

        runtimes = []

        def create_runtime(config):
            runtime = FakeRuntime(config)
            runtimes.append(runtime)
            return runtime

        with tempfile.TemporaryDirectory() as directory, \
                patch("benchmarks.benchmark.ModelRuntime", side_effect=create_runtime), \
                patch("benchmarks.benchmark.sha256", return_value="hash"), \
                patch("benchmarks.benchmark.git_commit", return_value="commit"):
            main([
                "--category", "code_generation", "--case", "dev-code-deduplicate",
                "--runs", "1", "--max-new-tokens", "64", "--output-dir", directory,
            ])
            run = next(Path(directory).iterdir())
            record = json.loads((run / "case-00001.json").read_text(encoding="utf-8"))
            self.assertTrue(record["task_success"])
            self.assertEqual(record["accuracy_percent"], 100)
            self.assertEqual(len(record["validation"]["functional_checks"]), 3)
            self.assertEqual(record["sandbox"]["network"], "none")
            model_messages = json.dumps(runtimes[0].calls[1])
            self.assertNotIn("[1, 2, 2, 3]", model_messages)
            self.assertNotIn("expected", model_messages)


if __name__ == "__main__":
    unittest.main()
