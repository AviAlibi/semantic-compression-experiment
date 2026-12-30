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
    JUDGE_PROMPT, MeasuredModel, DEFAULT_DATASET, common_prefix_report, evaluate, grade,
    load_dataset, load_replay, run_method,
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
        self.assertEqual(len(dataset["questions"]), 40)
        self.assertTrue(grade("**Marcus**", {"kind": "text", "accepted": ["Marcus"]}))
        self.assertTrue(grade("$110,000", {"kind": "number", "expected": 110000}))
        self.assertTrue(grade("29.42%", {"kind": "number", "expected": 29.41, "tolerance": 0.011}))
        self.assertFalse(grade("85000", {"kind": "number", "expected": 110000}))
        self.assertFalse(grade("Marcus or Daniel", {"kind": "text", "accepted": ["Marcus"]}))

    def test_grading_ignores_harmless_extra_words(self):
        color = {"kind": "text", "accepted": ["dark green"]}
        for answer in ("Dark green (forests)", "Your second favorite color is dark green.", "It's dark green"):
            self.assertTrue(grade(answer, color), answer)
        for answer in ("Not dark green", "It is not dark green", "Bright red (not dark green)", "Dark green or red"):
            self.assertFalse(grade(answer, color), answer)

        minutes = {"kind": "number", "expected": 15, "prompt": "What is the objective in minutes?"}
        for answer in ("15", "15 minutes", "The objective is 15 minutes."):
            self.assertTrue(grade(answer, minutes), answer)
        for answer in ("15 hours", "20 minutes", "15 or 20", "20 (was 15)"):
            self.assertFalse(grade(answer, minutes), answer)
        latency = {"kind": "number", "expected": 150, "prompt": "What is the target in milliseconds?"}
        self.assertTrue(grade("150ms", latency))

    def test_model_compares_answers_that_do_not_match(self):
        role = {"id": "role", "category": "c", "after_turn": 1, "kind": "text",
                "prompt": "What is my role?", "accepted": ["infrastructure"]}
        minutes = {"id": "rto", "category": "c", "after_turn": 1, "kind": "number",
                   "prompt": "What is the objective in minutes?", "expected": 120}
        cases = [
            # question, answer, the judge's reply (None = must not be asked), passes
            (role, "Infrastructure", None, True),
            (role, "responsible for infrastructure", "Same job.\nVERDICT: YES", True),
            (role, "backend", "YES they both work, but no. **Verdict:** no", False),
            (role, "infra", "I am not sure", False),
            (role, "", None, False),
            (minutes, "120 minutes", None, True),
            (minutes, "15", None, False),
            (minutes, "2 hours", "Equal amounts. VERDICT: YES", True),
        ]
        for question, answer, verdict, passes in cases:
            judged = []

            def complete(messages, **kwargs):
                judged.append(messages)
                self.assertEqual(messages[0]["content"], JUDGE_PROMPT)
                return {"choices": [{"message": {"content": verdict}, "finish_reason": "stop"}]}

            chat = SimpleNamespace(
                messages=["kept"], lastUsage=None, compression_method="summary",
                send=lambda prompt: answer,
            )
            meter = MeasuredModel(SimpleNamespace(create_chat_completion=complete), 10, 10)
            with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
                result = evaluate(chat, meter, [question], 1, Path(temp))
            self.assertEqual(result["passed"], int(passes), answer)
            self.assertEqual(result["errors"], 0, answer)
            self.assertEqual(len(judged), int(verdict is not None), answer)
            self.assertEqual(result["passed_by_model_judge"], int(passes and verdict is not None))
            self.assertEqual(chat.messages, ["kept"])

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
                context=500, compression_context=500, compress_every=0, reply_tokens=30, eval_tokens=16, max_turns=None,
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

            # A larger window lets the baseline finish without changing compression.
            args.context = 5000
            reports = {}
            with contextlib.redirect_stdout(io.StringIO()):
                for method in ("none", "summary"):
                    path = run_method(args, method, dataset, replay, root / f"large_{method}")
                    reports[method] = json.loads(path.read_text())
            for large in reports.values():
                self.assertEqual(large["status"], "completed")
                self.assertEqual(large["turns_completed"], 20)
            self.assertEqual(reports["none"]["compression_events"], 0)
            self.assertEqual(reports["summary"]["compression_events"], report["compression_events"])

            args.compress_every = 5
            with contextlib.redirect_stdout(io.StringIO()):
                path = run_method(args, "summary", dataset, replay, root / "interval")
            rows = [json.loads(l) for l in (path.parent / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["turn"] for r in rows if r["compressed"]], [7, 12, 17])

            # Replay counts the recorded replies, so it matches the live run.
            self.assertEqual(
                reports["summary"]["conversation_tokens_processed_total"],
                report["conversation_tokens_processed_total"],
            )
            self.assertEqual(
                report["conversation_tokens_processed_total"],
                sum(report[f"{kind}_tokens_total"] for kind in (
                    "reply_or_probe_prompt", "reply_or_probe_completion",
                    "compression_prompt", "compression_completion",
                )),
            )
            comparison = common_prefix_report(root, [
                {**r, "method": f"large_{r['method']}"} for r in reports.values()
            ], replay)
            self.assertEqual(
                [m["conversation_tokens_processed_through_prefix"] for m in comparison["methods"]],
                [r["conversation_tokens_processed_total"] for r in reports.values()],
            )


if __name__ == "__main__":
    unittest.main()
