"""Checks for reviewing one run in comparison.py; no model needed."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import comparison


def message(sender, text):
    return {"sender": sender, "text": text}


def event(number, notes, before, after):
    return {
        "event": number, "turn": number * 2, "before_estimated": 100, "after_estimated": 40,
        "summaries": [notes], "context_before": before, "context_after": after,
    }


FIRST = event(
    1, "name: Marcus\nbudget: 85",
    [message("user", "old question"), message("model", "old reply"), message("user", "new")],
    [message("summary", "name: Marcus\nbudget: 85"), message("user", "new")],
)
SECOND = event(
    2, "name: Marcus\nbudget: 95\ncity: Denver",
    [*FIRST["context_after"], message("model", "reply"), message("user", "newest")],
    [message("summary", "name: Marcus\nbudget: 95\ncity: Denver"), message("user", "newest")],
)
METRICS = [
    {"turn": turn, "compressed": turn in (2, 4), "compression_seconds": 1,
     "active_history_estimated": 40, "raw_history_estimated": 40 * turn}
    for turn in range(1, 5)
]


class ReviewTests(unittest.TestCase):
    def test_changes_between_compressions(self):
        self.assertEqual(comparison.noteChanges(SECOND, FIRST),
                         (["budget: 95", "city: Denver"], ["budget: 85"]))
        self.assertEqual([m["text"] for m in comparison.replacedMessages(SECOND)], ["new", "reply"])

    def test_chart_marks_compressions_and_fits(self):
        lines = comparison.chartLines(METRICS, 50, height=4)
        self.assertEqual(lines[0].split("|")[1], "   .")
        self.assertEqual(lines[3].split("|")[1], "####")
        self.assertEqual(lines[5][11:], " ^ ^")
        narrow = comparison.chartLines(METRICS, 2, height=4)
        self.assertEqual(narrow[3].split("|")[1], "##")
        self.assertEqual(comparison.chartLines([{"turn": 1, "status": "error"}], 50), [])

    def review(self, folder, answers):
        output = io.StringIO()
        run = {"folder": Path(folder), "name": "test_run", "method": "summary"}
        with (patch("builtins.input", side_effect=answers), patch("comparison.clearScreen"),
              contextlib.redirect_stdout(output)):
            comparison.reviewRun(run)
        return output.getvalue()

    def test_review_screens(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "summaries").mkdir()
            for item in (FIRST, SECOND):
                (root / "summaries" / f"summary_{item['event']:03}.json").write_text(json.dumps(item))
            (root / "metrics.jsonl").write_text("\n".join(map(json.dumps, METRICS)))
            (root / "final_context.json").write_text(json.dumps(
                {"messages": [message("user", "final words")], "active_tokens_estimated": 7}))
            text = self.review(folder, ["2", "full 1", "end", "9", "t", ""])
        for expected in ("+ city: Denver", "- budget: 85", "CONTEXT AFTER COMPRESSION 1",
                         "final words", "Please choose one of the options"):
            self.assertIn(expected, text)

    def test_review_with_nothing_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            text = self.review(folder, ["1", "end", ""])
        self.assertIn("No compressions were saved", text)
        self.assertIn("no saved final context", text)


if __name__ == "__main__":
    unittest.main()
