"""Dictionary compression: shortens older messages with fixed rules, not the model."""
import re
from typing import Any

from classes.message import Message, Sender
from functions.helpers import intervalReached, splitHistory
from functions.semanticDictionary import LEGEND, READ_BACK, RULES
from functions.terminal import value

# Code must survive exactly, so the rules never touch it.
CODE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]+`|https?://\S+)", re.DOTALL)


def toShorthand(text: str) -> str:
    """Shorten text with the rules in semanticDictionary.py."""
    parts = CODE.split(text)
    for index in range(0, len(parts), 2):
        part = re.sub(r"^\s*(?:#+|[-*•])\s+|\*\*", " ", parts[index], flags=re.MULTILINE)
        for pattern, shorthand in RULES:
            part = re.sub(pattern, shorthand, part, flags=re.IGNORECASE)
        parts[index] = re.sub(r"\s+", " ", part)
    return "".join(parts).strip()


def fromShorthand(memory: str) -> str:
    """Readable version of stored memory, for people; the model reads the shorthand."""
    lines = []
    for line in memory.replace(LEGEND, "").strip().splitlines():
        parts = CODE.split(line)
        for index in range(0, len(parts), 2):
            for pattern, words in READ_BACK:
                parts[index] = re.sub(pattern, words, parts[index])
        lines.append("".join(parts))
    return "\n".join(lines)


def dictionaryCompression(
    messages: list[Message],
    model: Any,
    tokenLimit: int,
    threshold: float = 0.8,
    retainRatio: float = 0.2,
    replyExcerptTokens: int = 40,
    everyMessages: int = 0,
) -> list[Message]:
    """Replace older messages with dictionary shorthand. Uses no model calls."""

    def countTokens(text: str) -> int:
        return len(model.tokenize(text.encode("utf-8"), add_bos=False))

    def contextTokens(items: list[Message]) -> int:
        return sum(countTokens(m.rawText) + 8 for m in items)

    if (
        contextTokens(messages) < tokenLimit * threshold
        and not intervalReached(messages, everyMessages)
    ):
        return messages

    system = [m for m in messages if m.sender == Sender.SYSTEM]
    memory = [m.rawText for m in messages if m.sender == Sender.SUMMARY]
    history = [m for m in messages if m.sender in (Sender.USER, Sender.MODEL)]

    splitIndex = splitHistory(
        history, lambda m: countTokens(m.rawText) + 8, tokenLimit,
        0 if everyMessages else retainRatio,
    )
    if splitIndex == 0:
        return messages

    entries = [
        entry for text in memory
        for entry in re.split(r"\n(?=[ua]: )", text.replace(LEGEND, "").strip())
    ]

    for message in history[:splitIndex]:
        text = toShorthand(message.rawText)
        if message.sender == Sender.MODEL:
            # Replies hold most of the tokens but few facts: keep the start.
            size = countTokens(text)
            if size > replyExcerptTokens:
                text = text[:len(text) * replyExcerptTokens // size] + "..."
        entries.append(("u: " if message.sender == Sender.USER else "a: ") + text)

    # Keep at most half the context: drop old replies first, then old messages.
    total = len(entries)
    while len(entries) > 1 and countTokens("\n".join(entries)) > tokenLimit // 2:
        oldest = next((i for i, e in enumerate(entries) if e.startswith("a: ")), 0)
        entries.pop(oldest)
    if len(entries) < total:
        print(value(f"[Dictionary] Dropped {total - len(entries)} old entries to save space."))

    compressed = [
        *system,
        Message("\n".join([LEGEND, *entries]), Sender.SUMMARY),
        *history[splitIndex:],
    ]
    if contextTokens(compressed) >= contextTokens(messages):
        return messages
    return compressed
