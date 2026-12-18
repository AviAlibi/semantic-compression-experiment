import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import psutil
import torch
from transformers import BatchEncoding

from benchmark import LONG_PROBLEM, LONG_SECTIONS, main as launch_benchmark, run_long_benchmark, score
from chat import main as launch_terminal
from main import main as launch, stop_old_browser_instances
from runtime import Conversation, Message, ModelConfig, ModelRuntime, TurnMetrics, TurnResult, reached_token_limit, resolve_output_limit, split_model_output
from web import ChatApplication, LocalServer, main as launch_web, render_markdown


class FakeRuntime:
    config = ModelConfig()
    load_seconds = 0.1

    def __init__(self):
        self.calls = []

    def generate(
        self, messages: list[Message], cancel_event: threading.Event | None = None, *,
        max_new_tokens: int | None = None, enable_thinking: bool = False, on_text=None,
        no_output_limit: bool = False,
    ) -> TurnResult:
        self.calls.append(messages)
        if messages[-1]["content"] == "fail":
            raise RuntimeError("test failure")
        n = len(self.calls)
        return TurnResult(
            response=f"**Answer {n}**",
            metrics=TurnMetrics(
                input_tokens=10 * n, output_tokens=n, total_seconds=2.0,
                generation_seconds=1.0, time_to_first_token_seconds=0.25,
            ),
        )


class ConversationTests(unittest.TestCase):
    def test_history_and_cumulative_token_counts(self):
        runtime = FakeRuntime()
        conversation = Conversation(runtime)
        conversation.send("First")
        conversation.send("Second")
        self.assertEqual(
            [message["role"] for message in runtime.calls[1]],
            ["system", "user", "assistant", "user"],
        )
        rows = conversation.statistics()
        self.assertEqual(rows[1]["input_tokens"], 20)
        self.assertEqual(rows[1]["cumulative_input_tokens"], 30)
        self.assertEqual(rows[1]["cumulative_output_tokens"], 3)
        self.assertEqual(rows[1]["tokens_per_second"], 2.0)

    def test_errors_do_not_modify_history(self):
        conversation = Conversation(FakeRuntime())
        with self.assertRaises(ValueError):
            conversation.send("  ")
        with self.assertRaises(RuntimeError):
            conversation.send("fail")
        self.assertEqual(len(conversation.messages), 1)
        self.assertEqual(conversation.statistics(), [])

    def test_zero_throughput_is_unavailable(self):
        metrics = TurnMetrics(1, 0, 0.0, 0.0, None)
        self.assertIsNone(metrics.tokens_per_second)

    def test_limit_detection_distinguishes_end_token_from_truncation(self):
        self.assertTrue(reached_token_limit(torch.tensor([1, 2, 3]), 3, [0, 4]))
        self.assertFalse(reached_token_limit(torch.tensor([1, 2, 4]), 3, [0, 4]))
        self.assertFalse(reached_token_limit(torch.tensor([1, 2]), 3, 0))
        self.assertTrue(reached_token_limit(torch.tensor([1, 2, 3]), 3, None))

    def test_thinking_tags_are_split_even_when_incomplete(self):
        self.assertEqual(split_model_output("<thi", True), ("", ""))
        self.assertEqual(split_model_output("<think>Plan", True), ("Plan", ""))
        self.assertEqual(split_model_output("<think>Plan</think>\nAnswer", True), ("Plan", "Answer"))
        self.assertEqual(split_model_output("Answer", True), ("", "Answer"))
        self.assertEqual(split_model_output("Answer", False), ("", "Answer"))

    def test_no_output_cap_uses_remaining_context_and_rejects_unknown_or_full_window(self):
        self.assertEqual(resolve_output_limit(10, 100, 40960, True), 40860)
        self.assertEqual(resolve_output_limit(10, 100, 40960, False), 10)
        for context, used in ((None, 100), (100, 100), (100, 101)):
            with self.assertRaises(ValueError):
                resolve_output_limit(10, used, context, True)
        with self.assertRaises(ValueError):
            resolve_output_limit(10, 95, 100, False)

    def test_no_output_cap_passes_remaining_context_to_generation(self):
        runtime = ModelRuntime.__new__(ModelRuntime)
        runtime.config = ModelConfig()
        runtime._lock = threading.Lock()
        runtime.tokenizer = MagicMock()
        runtime.tokenizer.apply_chat_template.return_value = "prompt"
        runtime.tokenizer.return_value = BatchEncoding({"input_ids": torch.tensor([[1, 2, 3]])})
        runtime.tokenizer.decode.return_value = "answer"
        runtime.model = MagicMock()
        runtime.model.config.max_position_embeddings = 8
        runtime.model.generation_config.eos_token_id = 0
        runtime.model.device = torch.device("cpu")
        runtime.model.generate.return_value = torch.tensor([[1, 2, 3, 7, 7, 7, 7, 7]])
        result = runtime.generate([{"role": "user", "content": "hi"}], no_output_limit=True)
        self.assertEqual(runtime.model.generate.call_args.kwargs["max_new_tokens"], 5)
        self.assertTrue(result.metrics.hit_context_limit)
        self.assertTrue(result.metrics.hit_token_limit)

    def test_benchmark_score_checks_whole_words_and_contradictions(self):
        self.assertTrue(score("It is blue.", "blue", ["red"]))
        self.assertFalse(score("It is reddish.", "red", []))
        self.assertFalse(score("Blue, not red.", "blue", ["red"]))


class BenchmarkTests(unittest.TestCase):
    def test_long_workload_runs_until_target_and_repeats_sections(self):
        runtime = FakeRuntime()
        with patch("benchmark.perf_counter", side_effect=[0, 60, 120, 180, 240, 300, 360, 420, 480, 601]):
            report = run_long_benchmark(runtime, 600)
        self.assertEqual(report["target_seconds"], 600)
        self.assertEqual(report["elapsed_seconds"], 601)
        self.assertEqual(len(report["runs"]), 9)
        self.assertEqual(report["total_input_tokens"], 450)
        self.assertEqual(report["total_output_tokens"], 45)
        self.assertEqual(report["tokens_per_second"], 5)
        self.assertEqual(report["runs"][0]["section"], report["runs"][8]["section"])
        self.assertEqual(runtime.calls[0][-1]["content"], f"{LONG_PROBLEM}\n\n{LONG_SECTIONS[0]}")
        self.assertTrue(all(len(messages) == 2 for messages in runtime.calls))

    def test_long_and_quick_reports_keep_separate_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            for long_mode, expected_tokens in ((False, 16), (True, 64)):
                output = Path(directory) / f"{long_mode}.json"
                args = ["benchmark.py", "--output", str(output)]
                if long_mode:
                    args += ["--long", "--duration-seconds", "600"]
                runtime = FakeRuntime()
                with patch("sys.argv", args), \
                        patch("benchmark.ModelRuntime", return_value=runtime) as model, \
                        patch("benchmark.sha256", return_value="hash"), \
                        patch("benchmark.perf_counter", side_effect=[0, 601]):
                    launch_benchmark()
                report = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(model.call_args.args[0].max_new_tokens, expected_tokens)
                if long_mode:
                    self.assertEqual(report["target_seconds"], 600)
                    self.assertEqual(report["elapsed_seconds"], 601)
                    self.assertEqual(len(report["runs"]), 1)
                    self.assertNotIn("recall_total", report)
                else:
                    self.assertEqual(report["recall_total"], 4)
                    self.assertEqual(len(report["scenarios"]), 4)
                    self.assertNotIn("runs", report)

    def test_existing_benchmark_report_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "baseline.json"
            output.write_text("existing report", encoding="utf-8")
            with patch("sys.argv", ["benchmark.py", "--output", str(output)]), \
                    patch("benchmark.ModelRuntime") as model, \
                    self.assertRaises(SystemExit):
                launch_benchmark()
            model.assert_not_called()
            self.assertEqual(output.read_text(encoding="utf-8"), "existing report")


class LauncherTests(unittest.TestCase):
    def test_chat_interfaces_use_configured_default_token_limit(self):
        with patch("chat.ModelRuntime") as terminal_runtime, patch("chat.Console") as console:
            console.return_value.input.return_value = "exit"
            terminal_runtime.return_value.load_seconds = 0.1
            launch_terminal([])
        self.assertEqual(terminal_runtime.call_args.args[0].max_new_tokens, 4096)
        with patch("web.ModelRuntime") as web_runtime, patch("web.LocalServer"):
            launch_web([])
        self.assertEqual(web_runtime.call_args.args[0].max_new_tokens, 4096)

    def test_browser_is_default_and_options_are_forwarded(self):
        with patch("main.web_main") as web_main, patch("main.stop_old_browser_instances") as stop:
            launch(["--port", "8123", "--model", "custom", "--max-new-tokens", "8"])
        stop.assert_called_once_with()
        web_main.assert_called_once_with(
            ["--model", "custom", "--max-new-tokens", "8", "--port", "8123"],
            open_browser=True,
        )

    def test_terminal_and_no_browser_options(self):
        with patch("main.terminal_main") as terminal_main:
            launch(["--terminal", "--max-new-tokens", "8"])
        terminal_main.assert_called_once_with(["--max-new-tokens", "8"])
        with patch("main.web_main") as web_main, patch("main.stop_old_browser_instances"):
            launch(["--no-browser"])
        web_main.assert_called_once_with([], open_browser=False)

    def test_only_old_browser_processes_from_this_project_are_stopped(self):
        root = Path(__file__).resolve().parent.parent

        def process(pid, name, command, cwd):
            candidate = MagicMock()
            candidate.pid = pid
            candidate.info = {"pid": pid, "name": name}
            candidate.cmdline.return_value = command
            candidate.cwd.return_value = str(cwd)
            candidate.username.return_value = "current-user"
            return candidate

        current = process(100, "python.exe", ["python", "main.py"], root)
        parent = process(101, "python.exe", ["python", "main.py"], root)
        current.parents.return_value = [parent]
        old = process(102, "python.exe", ["python", "main.py", "--port", "8001"], root)
        old_web = process(103, "python.exe", ["python", str(root / "web.py")], root)
        terminal = process(104, "python.exe", ["python", "main.py", "--terminal"], root)
        other_project = process(105, "python.exe", ["python", "main.py"], root.parent)
        other_script = process(106, "python.exe", ["python", "other.py"], root)
        other_app = process(107, "other.exe", ["other", "main.py"], root)
        other_user = process(108, "python.exe", ["python", "main.py"], root)
        other_user.username.return_value = "another-user"
        processes = [current, parent, old, old_web, terminal, other_project, other_script, other_app, other_user]
        with patch("main.psutil.Process", return_value=current), \
                patch("main.psutil.process_iter", return_value=processes), \
                patch("main.psutil.wait_procs", return_value=([old, old_web], [])) as wait:
            stop_old_browser_instances()
        old.terminate.assert_called_once_with()
        old_web.terminate.assert_called_once_with()
        for candidate in (current, parent, terminal, other_project, other_script, other_app, other_user):
            candidate.terminate.assert_not_called()
        wait.assert_called_once_with([old, old_web], timeout=5)

    def test_failure_to_stop_an_old_browser_instance_is_reported(self):
        root = Path(__file__).resolve().parent.parent
        current = MagicMock(pid=100)
        current.parents.return_value = []
        current.username.return_value = "current-user"
        old = MagicMock(pid=102, info={"pid": 102, "name": "python.exe"})
        old.cmdline.return_value = ["python", "main.py"]
        old.cwd.return_value = str(root)
        old.username.return_value = "current-user"
        old.terminate.side_effect = psutil.AccessDenied(pid=102)
        with patch("main.psutil.Process", return_value=current), \
                patch("main.psutil.process_iter", return_value=[old]), \
                self.assertRaisesRegex(RuntimeError, "Cannot stop previous browser app"):
            stop_old_browser_instances()

    def test_old_browser_process_releases_its_port(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "main.py"
            script.write_text(
                "import socket, time\n"
                "server = socket.socket()\n"
                "server.bind(('127.0.0.1', 0))\n"
                "server.listen()\n"
                "print(server.getsockname()[1], flush=True)\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            child = subprocess.Popen(
                [sys.executable, str(script)], cwd=root, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True,
            )
            descendants = []
            try:
                self.assertIsNotNone(child.stdout)
                assert child.stdout is not None
                port = int(child.stdout.readline())
                descendants = psutil.Process(child.pid).children(recursive=True)
                with patch("main.ROOT", root):
                    stop_old_browser_instances()
                child.wait(timeout=5)
                with socket.socket() as probe:
                    self.assertNotEqual(probe.connect_ex(("127.0.0.1", port)), 0)
            finally:
                for process in descendants:
                    try:
                        process.kill()
                    except psutil.NoSuchProcess:
                        pass
                if child.poll() is None:
                    child.kill()
                child.communicate(timeout=5)

    def test_browser_open_failure_is_reported_and_server_runs(self):
        with patch("web.ModelRuntime"), patch("web.LocalServer") as server_class, \
                patch("web.webbrowser.open", return_value=False) as browser:
            server = server_class.return_value
            server.server_port = 8123
            with self.assertLogs("web", level="WARNING"):
                launch_web(["--port", "8123"], open_browser=True)
        browser.assert_called_once_with("http://127.0.0.1:8123")
        server.serve_forever.assert_called_once()
        server.server_close.assert_called_once()


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = LocalServer(("127.0.0.1", 0), ChatApplication(FakeRuntime()))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def test_markdown_is_rendered_without_html_or_unsafe_links(self):
        rendered = render_markdown("**bold** <script>alert(1)</script> [bad](javascript:alert(1))")
        self.assertIn("<strong>bold</strong>", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertNotIn('href="javascript:', rendered)

    def test_api_round_trip_reset_and_origin_rejection(self):
        headers = {"Content-Type": "application/json"}
        status, body = self.request("POST", "/api/message", json.dumps({"text": "**hello**", "request_id": "one"}), headers)
        self.assertEqual(status, 200)
        state = json.loads(body)
        self.assertIn("<strong>hello</strong>", state["messages"][0]["html"])
        self.assertEqual(state["statistics"][0]["input_tokens"], 10)
        status, _ = self.request("POST", "/api/message", "{}", {
            **headers, "Origin": "http://example.com",
        })
        self.assertEqual(status, 403)
        status, body = self.request("POST", "/api/reset", "{}", headers)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["messages"], [])

    def test_bad_message_does_not_change_state(self):
        headers = {"Content-Type": "application/json"}
        self.request("POST", "/api/reset", "{}", headers)
        status, _ = self.request("POST", "/api/message", json.dumps({"text": " ", "request_id": "one"}), headers)
        self.assertEqual(status, 400)
        status, body = self.request("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["messages"], [])

    def test_cancel_stops_generation_and_preserves_history(self):
        started = threading.Event()
        release = threading.Event()
        original = self.server.application.runtime.generate

        def wait_for_cancel(messages, cancel_event=None, **kwargs):
            started.set()
            if not release.wait(5):
                raise TimeoutError("test generation was not released")
            return original(messages, cancel_event)

        headers = {"Content-Type": "application/json"}
        self.request("POST", "/api/reset", "{}", headers)
        outcomes = []
        with patch.object(self.server.application.runtime, "generate", side_effect=wait_for_cancel):
            worker = threading.Thread(target=lambda: outcomes.append(self.request(
                "POST", "/api/message", json.dumps({"text": "first", "request_id": "first"}), headers
            )))
            worker.start()
            try:
                self.assertTrue(started.wait(5))
                status, _ = self.request("POST", "/api/message", json.dumps({"text": "second", "request_id": "second"}), headers)
                self.assertEqual(status, 409)
                status, _ = self.request("POST", "/api/reset", "{}", headers)
                self.assertEqual(status, 409)
                status, _ = self.request("POST", "/api/cancel", json.dumps({"request_id": "wrong"}), headers)
                self.assertEqual(status, 409)
                status, _ = self.request("POST", "/api/cancel", json.dumps({"request_id": "first"}), headers)
                self.assertEqual(status, 200)
            finally:
                release.set()
                worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(outcomes[0][0], 409)
        self.assertTrue(json.loads(outcomes[0][1])["cancelled"])
        status, body = self.request("GET", "/api/state")
        self.assertEqual(json.loads(body)["messages"], [])
        status, _ = self.request("POST", "/api/message", json.dumps({"text": "next", "request_id": "next"}), headers)
        self.assertEqual(status, 200)

    def test_stream_progress_and_per_message_settings(self):
        started = threading.Event()
        answer_started = threading.Event()
        finish = threading.Event()
        release = threading.Event()
        received = {}
        headers = {"Content-Type": "application/json"}
        self.request("POST", "/api/reset", "{}", headers)

        def generate(messages, cancel_event=None, **kwargs):
            received.update(kwargs)
            kwargs["on_text"]("<think>Working")
            started.set()
            if not release.wait(5):
                raise TimeoutError("test generation was not released")
            kwargs["on_text"]("</think>Done")
            answer_started.set()
            if not finish.wait(5):
                raise TimeoutError("test answer was not released")
            return TurnResult("Done", TurnMetrics(10, 4, 1, 1, 0.1), thinking="Working")

        outcomes = []
        with patch.object(self.server.application.runtime, "generate", side_effect=generate):
            worker = threading.Thread(target=lambda: outcomes.append(self.request(
                "POST", "/api/message", json.dumps({
                    "text": "first", "request_id": "stream",
                    "max_new_tokens": 64, "enable_thinking": True,
                }), headers,
            )))
            worker.start()
            try:
                self.assertTrue(started.wait(5))
                status, body = self.request("GET", "/api/progress?request_id=stream")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body), {"active": True, "thinking": "Working", "answer": ""})
                self.assertEqual(received["max_new_tokens"], 64)
                self.assertTrue(received["enable_thinking"])
                release.set()
                self.assertTrue(answer_started.wait(5))
                status, body = self.request("GET", "/api/progress?request_id=stream")
                self.assertEqual(json.loads(body), {"active": True, "thinking": "Working", "answer": "Done"})
            finally:
                release.set()
                finish.set()
                worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(outcomes[0][0], 200)
        state = json.loads(outcomes[0][1])
        self.assertIn("Working", state["messages"][1]["thinking_html"])
        self.assertEqual(state["messages"][1]["content"], "Done")
        status, body = self.request("GET", "/api/progress?request_id=stream")
        self.assertFalse(json.loads(body)["active"])

    def test_invalid_generation_settings_are_rejected(self):
        headers = {"Content-Type": "application/json"}
        for settings in ({"max_new_tokens": 0}, {"max_new_tokens": True},
                         {"max_new_tokens": 32769}, {"enable_thinking": "true"},
                         {"no_output_limit": "true"}):
            body = json.dumps({"text": "test", "request_id": "invalid", **settings})
            status, _ = self.request("POST", "/api/message", body, headers)
            self.assertEqual(status, 400)

    def test_no_output_cap_is_forwarded_without_changing_limited_default(self):
        headers = {"Content-Type": "application/json"}
        self.request("POST", "/api/reset", "{}", headers)
        with patch.object(self.server.application.runtime, "generate", wraps=self.server.application.runtime.generate) as generate:
            status, _ = self.request("POST", "/api/message", json.dumps({
                "text": "test", "request_id": "unlimited", "no_output_limit": True,
            }), headers)
            self.assertEqual(status, 200)
            self.assertTrue(generate.call_args.kwargs["no_output_limit"])
            status, _ = self.request("POST", "/api/message", json.dumps({
                "text": "test", "request_id": "limited", "max_new_tokens": 64,
            }), headers)
            self.assertEqual(status, 200)
            self.assertFalse(generate.call_args.kwargs["no_output_limit"])
            self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 64)


if __name__ == "__main__":
    unittest.main()
