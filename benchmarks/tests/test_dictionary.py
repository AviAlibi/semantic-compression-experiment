import unittest

from classes.message import Message, Sender
from functions.dictionaryCompression import dictionaryCompression, fromShorthand, toShorthand
from functions.semanticDictionary import LEGEND


class WordModel:
    """Counts words as tokens. Has no completion method: none may be needed."""

    def tokenize(self, text, add_bos=False):
        return text.split()


class DictionaryTests(unittest.TestCase):
    def test_shorthand(self):
        for text, expected in {
            "David is migrating the psql database in prod to a mongodb instance":
                "David migrating psql database in prod -> mongodb instance",
            "The budget has increased from $85,000 to $110,000.": "budget increased $85,000 -> $110,000.",
            "Explain how to test it.": "? test it.",
            "Plan A is the best.": "Plan A = best.",
            "It must not restart and is not ready.": "It must not restart and != ready.",
            "Keep `the x is a` and ```\nthe  y\n``` here": "Keep `the x is a` and ```\nthe  y\n``` here",
        }.items():
            self.assertEqual(toShorthand(text), expected)

    def test_read_back(self):
        self.assertEqual(
            fromShorthand(LEGEND + "\nu: budget $85,000 -> $110,000. ? tests.\na: takes ~5 days"),
            "User: budget $85,000 to $110,000. Asked about: tests.\nAssistant: takes about 5 days",
        )

    def test_repeated_compression_keeps_user_facts_and_limit(self):
        messages = []
        for number in range(60):
            messages += [Message(f"Locker {number} is number {number * 7}.")]
            messages = dictionaryCompression(messages, WordModel(), 2000)
            self.assertLess(sum(len(m.rawText.split()) + 8 for m in messages), 1700)
            messages += [Message("word " * 200, Sender.MODEL)]
        memory = messages[0].rawText
        self.assertEqual(memory.count(LEGEND), 1)
        for number in range(50):
            self.assertIn(f"u: Locker {number} = number {number * 7}.", memory)


if __name__ == "__main__":
    unittest.main()
