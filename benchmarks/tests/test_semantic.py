import unittest

from classes.message import Message, Sender
from functions.dictionaryCompression import dictionaryCompression
from functions.semanticCompression import (
    SEMANTIC_LEGEND, SEMANTIC_PROMPT, semanticCompression,
)
from functions.summaryCompression import SUMMARY_PROMPT, summaryCompression


class NoteModel:
    """Counts words as tokens and returns one new note per request."""

    def __init__(self, finish="stop", note=None):
        self.finish = finish
        self.note = note
        self.requests = []

    def tokenize(self, text, add_bos=False):
        return text.split()

    def create_chat_completion(self, messages, **kwargs):
        self.requests.append((messages, kwargs))
        note = self.note or f"fact {len(self.requests)}"
        if self.finish != "stop":
            note = ""
        return {"choices": [{"message": {"content": note}, "finish_reason": self.finish}]}


def conversation(turns):
    messages = []
    for number in range(turns):
        messages += [
            Message(f"Locker {number} is mine."),
            Message("word " * 100, Sender.MODEL),
        ]
    return messages


class SemanticTests(unittest.TestCase):
    def test_model_writes_notes_that_accumulate(self):
        model = NoteModel()
        messages = semanticCompression(conversation(20), model, 2000)
        self.assertEqual(messages[0].sender, Sender.SUMMARY)
        self.assertGreater(len(model.requests), 0)
        for request, _ in model.requests:
            self.assertEqual(request[0]["content"], SEMANTIC_PROMPT)

        first = messages[0].rawText
        messages = semanticCompression(messages + conversation(20), model, 2000)
        memory = messages[0].rawText
        self.assertTrue(memory.startswith(first))
        self.assertGreater(len(memory), len(first))
        self.assertEqual(memory.count(SEMANTIC_LEGEND), 1)
        # The legend is for reading the notes; it is not source text.
        self.assertFalse(any(SEMANTIC_LEGEND in r[1]["content"] for r, _ in model.requests))

    def test_short_or_failed_compression_changes_nothing(self):
        short = conversation(2)
        self.assertIs(semanticCompression(short, NoteModel(), 2000), short)
        long = conversation(20)
        self.assertIs(semanticCompression(long, NoteModel(finish="length"), 2000), long)

    def test_interval_compresses_every_few_messages(self):
        for compress in (summaryCompression, semanticCompression, dictionaryCompression):
            messages, compressed = [], []
            for number in range(1, 21):
                user, reply = conversation(1)
                context = compress(messages + [user], NoteModel(), 100000, everyMessages=4)
                if context != messages + [user]:
                    compressed.append(number)
                    # Notes, the latest exchange, and the new message.
                    self.assertEqual(len(context), 4)
                messages = context + [reply]
            self.assertEqual(compressed, [6, 10, 14, 18])

    def test_turns_without_facts_add_nothing(self):
        messages = semanticCompression(conversation(20), NoteModel(), 2000)
        notes = messages[0].rawText
        later = semanticCompression(
            messages + conversation(20), NoteModel(note="None."), 2000
        )
        self.assertEqual(later[0].rawText, notes)
        self.assertLess(len(later), len(messages) + 40)

    def test_summary_keeps_its_own_prompt(self):
        model = NoteModel()
        summaryCompression(conversation(20), model, 2000)
        self.assertEqual(model.requests[0][0][0]["content"], SUMMARY_PROMPT)
        self.assertTrue(model.requests[0][0][1]["content"].startswith(
            "List the facts in this conversation. Use fewer than "
        ))


if __name__ == "__main__":
    unittest.main()
