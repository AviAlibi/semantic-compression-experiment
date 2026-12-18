import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.baseline import BaselineRunner, normalize_answer
from benchmarks.benchmark import ROOT, load_dataset, main, summarize
from benchmarks.longitudinal import run_longitudinal_case
from benchmarks.sandbox import SandboxError
from benchmarks.scaling import build_scaled_case
from runtime import GenerationCancelled, ModelConfig, TurnMetrics, TurnResult


class FakeRuntime:
    load_seconds = 0.1

    def __init__(self, config=None, response="green"):
        self.config = config or ModelConfig()
        self.response = response
        self.calls = []

    def generate(self, messages, cancel_event=None):
        self.calls.append(messages)
        return TurnResult(
            self.response,
            TurnMetrics(20, 2, 0.5, 0.4, 0.2),
        )


class BenchmarkFrameworkTests(unittest.TestCase):
    def setUp(self):
        self.version, cases = load_dataset(ROOT / "datasets" / "development.json")
        self.cases = [case for case in cases if case["category"] in ("context_recall", "context_mutation")]

    def test_dataset_rejects_duplicate_ids_and_invalid_timeout(self):
        self.assertEqual(self.version, "development-5")
        for cases in (
            [self.cases[0], self.cases[0]],
            [{**self.cases[0], "timeout_seconds": 0}],
        ):
            with self.subTest(cases=cases), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "dataset.json"
                path.write_text(json.dumps({"version": "test", "cases": cases}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_dataset(path)

    def test_recall_validation_and_token_metrics(self):
        runtime = FakeRuntime(response=" GREEN. ")
        result = BaselineRunner(runtime).run_case(self.cases[0])
        self.assertTrue(result["task_success"])
        self.assertEqual(result["accuracy_percent"], 100)
        self.assertEqual(result["metrics"]["total_tokens"], 22)
        self.assertIsNone(result["metrics"]["time_to_first_token_seconds"])
        self.assertEqual(result["metrics"]["runtime_first_token_seconds"], 0.2)
        self.assertFalse(result["metrics"]["hit_token_limit"])
        self.assertGreater(result["metrics"]["peak_process_rss_bytes"], 0)
        self.assertEqual(runtime.calls[0][-1]["content"], self.cases[0]["question"])
        self.assertEqual(normalize_answer("  Forests! "), "forests")
        failed = BaselineRunner(FakeRuntime(response="blue")).run_case(self.cases[0])
        self.assertFalse(failed["task_success"])
        self.assertEqual(failed["accuracy_percent"], 0)

    def test_timeout_is_not_reported_as_a_wrong_answer(self):
        runtime = FakeRuntime()

        def cancel(messages, cancel_event=None):
            cancel_event.set()
            raise GenerationCancelled()

        runtime.generate = cancel
        result = BaselineRunner(runtime).run_case(self.cases[0])
        self.assertEqual(result["status"], "timeout")
        self.assertIsNone(result["task_success"])
        self.assertIsNone(result["metrics"]["input_tokens"])

    def test_summary_excludes_errors_and_uses_actual_timings(self):
        records = [
            {"case_id": "x", "category": "context_recall", "difficulty": "simple",
             "status": "completed", "task_success": True, "accuracy_percent": 100,
             "metrics": {"total_response_seconds": 1.0}},
            {"case_id": "x", "category": "context_recall", "difficulty": "simple",
             "status": "completed", "task_success": False, "accuracy_percent": 0,
             "metrics": {"total_response_seconds": 3.0}},
            {"case_id": "x", "category": "context_recall", "difficulty": "simple",
             "status": "timeout", "task_success": None, "metrics": {"total_response_seconds": 4.0}},
        ]
        result = summarize(records)[0]
        self.assertEqual(result["task_success_percent_completed_only"], 50)
        self.assertEqual(result["mean_check_accuracy_percent_completed_only"], 50)
        self.assertEqual(result["latency_mean_seconds"], 2)
        self.assertAlmostEqual(result["latency_p95_seconds"], 2.9)
        self.assertEqual(result["errors_or_timeouts"], 1)
        self.assertIsNone(result["latency_mean_95ci_low_seconds"])

    def test_results_are_unique_and_contain_raw_cases_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("benchmarks.benchmark.ModelRuntime", side_effect=lambda config: FakeRuntime(config)), \
                patch("benchmarks.benchmark.sha256", return_value="hash"), \
                patch("benchmarks.benchmark.git_commit", return_value="commit"):
            arguments = ["--runs", "1", "--category", "context_recall", "--output-dir", directory]
            main(arguments)
            main(arguments)
            runs = list(Path(directory).iterdir())
            self.assertEqual(len(runs), 2)
            for run in runs:
                metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
                record = json.loads((run / "case-00001.json").read_text(encoding="utf-8"))
                self.assertEqual(record["dataset_version"], "development-5")
                self.assertEqual(record["raw_response"], "green")
                self.assertEqual(record["model_config"]["max_new_tokens"], 16)
                self.assertEqual(record["case"]["id"], record["case_id"])
                self.assertEqual(metadata["run_id"], record["run_id"])
                self.assertTrue((run / "summary.csv").is_file())
                self.assertTrue((run / "summary.json").is_file())

    def test_cold_execution_reloads_model_without_warmup_and_records_load_time(self):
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
                "--case", "dev-favorite-color", "--runs", "2",
                "--execution", "cold", "--output-dir", directory,
            ])
            run = next(Path(directory).iterdir())
            metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
            records = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(run.glob("case-*.json"))
            ]
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(runtimes), 2)
            self.assertEqual([len(runtime.calls) for runtime in runtimes], [1, 1])
            self.assertIn("cold model reload", metadata["execution"])
            for record in records:
                metrics = record["metrics"]
                self.assertEqual(metrics["model_load_seconds"], 0.1)
                self.assertAlmostEqual(
                    metrics["model_load_plus_response_seconds"],
                    0.1 + metrics["total_response_seconds"],
                )
                self.assertGreater(metrics["idle_process_rss_bytes"], 0)
            self.assertIsNotNone(summary["cases"][0]["model_load_plus_response_mean_seconds"])

    def test_unsupported_mode_is_rejected_without_loading_model(self):
        with patch("benchmarks.benchmark.ModelRuntime") as model, \
                self.assertRaises(SystemExit) as exc:
            main(["--mode", "experimental"])
        self.assertEqual(exc.exception.code, 2)
        model.assert_not_called()

    def test_code_sandbox_failure_is_rejected_before_loading_model(self):
        for error in ("engine unavailable", "image not found"):
            with self.subTest(error=error), \
                    patch("benchmarks.benchmark.resolve_local_image", side_effect=SandboxError(error)), \
                    patch("benchmarks.benchmark.ModelRuntime") as model, \
                    self.assertRaises(SystemExit) as exc:
                main(["--category", "code_generation", "--runs", "1"])
            self.assertEqual(exc.exception.code, 2)
            model.assert_not_called()

    def test_dataset_rejects_invalid_code_checks(self):
        _, cases = load_dataset(ROOT / "datasets" / "development.json")
        case = next(case for case in cases if case["category"] == "code_generation")
        for checks in (
            [],
            [{"id": "bad", "expected": 1, "expected_exception": "ValueError"}],
            [{"id": "bad", "args": "not a list", "expected": 1}],
        ):
            with self.subTest(checks=checks), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "dataset.json"
                path.write_text(json.dumps({
                    "version": "test", "cases": [{**case, "checks": checks}],
                }), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_dataset(path)

    def test_scaling_uses_tokenizer_and_reserves_output_capacity(self):
        class FakeTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return " ".join(message["content"] for message in messages)

            def __call__(self, prompt, **kwargs):
                return SimpleNamespace(input_ids=SimpleNamespace(shape=(1, len(prompt.split()))))

        runtime = FakeRuntime(config=ModelConfig(max_new_tokens=16))
        runtime.tokenizer = FakeTokenizer()
        runtime.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=512))
        _, cases = load_dataset(ROOT / "datasets" / "development.json")
        case = next(case for case in cases if case["category"] == "context_scaling")
        for position in ("beginning", "middle", "end", "multiple"):
            scaled, count = build_scaled_case(runtime, case, 256, position)
            self.assertLessEqual(count, 256)
            self.assertGreaterEqual(count, 240)
            occurrences = sum("codename is cedar" in message["content"] for message in scaled["messages"])
            self.assertEqual(occurrences, 2 if position == "multiple" else 1)
        with self.assertRaisesRegex(ValueError, "context window"):
            build_scaled_case(runtime, case, 512, "beginning")

    def test_over_window_scaling_is_recorded_as_skipped(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("benchmarks.benchmark.ModelRuntime", side_effect=lambda config: FakeRuntime(config)), \
                patch("benchmarks.benchmark.build_scaled_case", side_effect=ValueError("context window exceeded")), \
                patch("benchmarks.benchmark.sha256", return_value="hash"), \
                patch("benchmarks.benchmark.git_commit", return_value="commit"):
            main(["--runs", "1", "--category", "context_scaling", "--output-dir", directory])
            run = next(Path(directory).iterdir())
            record = json.loads((run / "case-00001.json").read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "skipped_context")
            self.assertIn("context window", record["error"])
            self.assertIsNone(record["task_success"])

    def test_longitudinal_context_accumulates_and_metrics_are_cumulative(self):
        _, cases = load_dataset(ROOT / "datasets" / "development.json")
        case = next(case for case in cases if case["category"] == "longitudinal")
        runtime = FakeRuntime()
        result = run_longitudinal_case(BaselineRunner(runtime), case, 3)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["accuracy_percent"], 100)
        self.assertTrue(result["task_success"])
        self.assertEqual(result["metrics"]["input_tokens"], 60)
        self.assertEqual(result["metrics"]["output_tokens"], 6)
        self.assertAlmostEqual(result["metrics"]["tokens_per_second"], 5)
        self.assertEqual(len(result["turns"]), 3)
        self.assertEqual(len(runtime.calls[0]), 4)
        self.assertEqual(len(runtime.calls[1]), 6)
        self.assertEqual(runtime.calls[1][-2]["content"], "green")

    def test_longitudinal_failure_is_not_counted_as_a_success(self):
        _, cases = load_dataset(ROOT / "datasets" / "development.json")
        case = next(case for case in cases if case["category"] == "longitudinal")
        runner = BaselineRunner(FakeRuntime())
        first = runner.run_case(case)
        failure = {**first, "status": "timeout", "error": "timeout", "task_success": None}
        with patch.object(runner, "run_case", side_effect=[first, failure]):
            result = run_longitudinal_case(runner, case, 3)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["completed_interactions"], 1)
        self.assertIsNone(result["task_success"])
        self.assertIsNone(result["metrics"]["input_tokens"])


if __name__ == "__main__":
    unittest.main()
