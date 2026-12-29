"""Smoke tests using a fake Llama; no GGUF model or inference needed."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.runBenchmark import (
    MeasuredModel, DEFAULT_DATASET, grade, load_dataset, load_replay, run_method,
)


class FakeLlama:
    def __init__(self, model_path="fake.gguf", n_ctx=500, verbose=False, **kwargs):
        self.limit = n_ctx
        self.closed = False
        self.requests = []

    def tokenize(self, text, add_bos=False):
        return list(range(len(text.decode("utf-8").split()) + int(add_bos)))

    def close(self):
        self.closed = True

    def create_chat_completion(self, messages, max_tokens=None, **kwargs):
        self.requests.append((messages, max_tokens, kwargs))
        prompt_tokens = sum(len(m["content"].split()) + 8 for m in messages)
        if prompt_tokens >= self.limit:
            raise ValueError("Requested tokens exceed context window.")
        if messages[0]["content"].startswith("Compress conversation history"):
            output = "User named Marcus. Project Atlas."
        elif messages[-1]["content"].startswith("What is the name"):
            if sum(m["content"].startswith("What is the name") for m in messages) > 1:
                raise AssertionError("Recall questions contaminated each other")
            output = "Marcus"
        else:
            output = " ".join(["response"] * 30)
        effective_limit = min(max_tokens or self.limit, self.limit - prompt_tokens)
        words = output.split()
        completion_tokens = min(len(words), effective_limit)
        return {
            "choices": [{
                "message": {"content": " ".join(words[:completion_tokens])},
                "finish_reason": "length" if len(words) > effective_limit else "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }


class BenchmarkTests(unittest.TestCase):
    def test_dataset_and_grading(self):
        dataset = load_dataset(DEFAULT_DATASET)
        self.assertEqual(len(dataset["turns"]), 64)
        self.assertEqual(len(dataset["questions"]), 45)
        self.assertTrue(grade("**Marcus**", {"kind": "text", "accepted": ["Marcus"]}))
        self.assertTrue(grade("$110,000", {"kind": "number", "expected": 110000}))
        self.assertTrue(grade("29.42%", {"kind": "number", "expected": 29.41, "tolerance": 0.011}))
        self.assertFalse(grade("85000", {"kind": "number", "expected": 110000}))
        self.assertFalse(grade("Marcus or Daniel", {"kind": "text", "accepted": ["Marcus"]}))

    def test_adapter_does_not_alter_compression(self):
        fake = FakeLlama()
        model = MeasuredModel(fake, reply_tokens=20, eval_tokens=10)
        messages = [{"role": "user", "content": "hello"}]
        model.phase = "compression"
        model.create_chat_completion(messages=messages, max_tokens=5)
        model.phase = "reply"
        model.create_chat_completion(messages=messages, max_tokens=None)
        model.phase = "probe"
        model.create_chat_completion(messages=messages, max_tokens=None)
        model.phase = "recall"
        model.create_chat_completion(messages=messages, max_tokens=None)
        self.assertEqual([r[1] for r in fake.requests], [5, 20, 1, 10])
        self.assertEqual([c["phase"] for c in model.calls], ["compression", "reply", "probe", "recall"])

    @patch("classes.chat.Llama", FakeLlama)
    def test_live_summary_and_fixed_replay(self):
        dataset = {
            "turns": [
                {"id": n, "prompt": "My name is Marcus. Discuss inventory." if n == 1 else f"Discuss topic {n}."}
                for n in range(1, 21)
            ],
            "questions": [
                {"id": "name1", "category": "recall", "after_turn": 1, "kind": "text",
                 "prompt": "What is the name of the user? Answer only the value.", "accepted": ["Marcus"]},
                {"id": "name2", "category": "recall", "after_turn": 1, "kind": "text",
                 "prompt": "What is the name again? Answer only the value.", "accepted": ["Marcus"]},
            ],
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(
                context=500, reply_tokens=30, eval_tokens=16, max_turns=None,
                model=root / "fake.gguf", dataset=DEFAULT_DATASET,
                replay=None, skip_accuracy=False, show_replies=False,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                report_path = run_method(args, "summary", dataset, None, root / "summary")
            report = json.loads(report_path.read_text())
            self.assertEqual(report["turns_completed"], 20)
            self.assertGreater(report["compression_events"], 0)
            self.assertGreater(report["compression_prompt_tokens_total"], 0)
            self.assertEqual(report["accuracy"]["passed"], 2)
            self.assertGreater(report["saved_history_tokens_estimated"], 0)
            self.assertEqual(len(list((root / "summary" / "summaries").glob("*.json"))), report["compression_events"])
            final = json.loads((root / "summary" / "final_context.json").read_text())
            self.assertTrue(any(m["sender"] == "summary" for m in final["messages"]))
            self.assertFalse(any(m["text"].startswith("What is the name") for m in final["messages"]))

            args.replay = root / "summary" / "conversation.json"
            replay = load_replay(args.replay, dataset)
            args.skip_accuracy = True
            with contextlib.redirect_stdout(io.StringIO()):
                baseline_path = run_method(args, "none", dataset, replay, root / "none")
            baseline = json.loads(baseline_path.read_text())
            saved = json.loads((root / "none" / "conversation.json").read_text())
            self.assertEqual(baseline["status"], "context_limit")
            self.assertLess(baseline["turns_completed"], 20)
            self.assertEqual(saved["turns"], replay[:baseline["turns_completed"]])
            self.assertEqual(baseline["active_history_tokens_estimated"], baseline["raw_history_tokens_estimated"])


if __name__ == "__main__":
    unittest.main()
