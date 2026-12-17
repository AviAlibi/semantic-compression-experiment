import http.client
import json
import threading
import unittest
from unittest.mock import patch

import torch

from benchmark import score
from chat import main as launch_terminal
from main import main as launch
from runtime import Conversation, Message, ModelConfig, TurnMetrics, TurnResult, reached_token_limit
from web import ChatApplication, LocalServer, main as launch_web, render_markdown


class FakeRuntime:
    config = ModelConfig()
    load_seconds = 0.1

    def __init__(self):
        self.calls = []

    def generate(self, messages: list[Message], cancel_event: threading.Event | None = None) -> TurnResult:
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

    def test_benchmark_score_checks_whole_words_and_contradictions(self):
        self.assertTrue(score("It is blue.", "blue", ["red"]))
        self.assertFalse(score("It is reddish.", "red", []))
        self.assertFalse(score("Blue, not red.", "blue", ["red"]))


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
        with patch("main.web_main") as web_main:
            launch(["--port", "8123", "--model", "custom", "--max-new-tokens", "8"])
        web_main.assert_called_once_with(
            ["--model", "custom", "--max-new-tokens", "8", "--port", "8123"],
            open_browser=True,
        )

    def test_terminal_and_no_browser_options(self):
        with patch("main.terminal_main") as terminal_main:
            launch(["--terminal", "--max-new-tokens", "8"])
        terminal_main.assert_called_once_with(["--max-new-tokens", "8"])
        with patch("main.web_main") as web_main:
            launch(["--no-browser"])
        web_main.assert_called_once_with([], open_browser=False)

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

        def wait_for_cancel(messages, cancel_event=None):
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


if __name__ == "__main__":
    unittest.main()
