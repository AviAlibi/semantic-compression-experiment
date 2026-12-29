from pathlib import Path
from typing import Callable

from classes.message import Message, Sender


def getModels(folder_path: str | Path) -> list[str]:
    return [
        entry.name
        for entry in sorted(Path(folder_path).iterdir())
        if entry.is_file()
    ]

def splitHistory(
    history: list[Message],
    countMessageTokens: Callable[[Message], int],
    tokenLimit: int,
    retainRatio: float,
) -> int:
    """Index where the recent messages that stay word for word begin."""
    # Keep the last question and reply with the new message, so follow-ups such
    # as "fix that code" work, unless that reply fills most of the context.
    latestTokens = sum(countMessageTokens(m) for m in history[-3:])
    minimumKept = 3 if latestTokens <= tokenLimit // 2 else 1

    retainedTokens = 0
    splitIndex = len(history)

    for index in range(len(history) - 1, -1, -1):
        messageTokens = countMessageTokens(history[index])

        if history[index].sender == Sender.SUMMARY:
            break

        if (
            retainedTokens + messageTokens > int(tokenLimit * retainRatio)
            and len(history) - splitIndex >= minimumKept
        ):
            break

        retainedTokens += messageTokens
        splitIndex = index

    # Avoid splitting a user/assistant turn.
    while (
        0 < splitIndex < len(history)
        and history[splitIndex].sender == Sender.MODEL
    ):
        splitIndex -= 1

    return splitIndex


def clearScreen():
    import os
    os.system('cls' if os.name == 'nt' else 'clear')


def modelSelectorLoop(folder_path: str | Path) -> str:
    models = getModels(folder_path)
    if not models:
        print("No models found in the selected folder.")
        raise SystemExit(0)

    clearScreen()
    for index, model in enumerate(models):
        print(f"{index + 1}. {model}")
    print(f"{len(models) + 1}. Quit")

    while True:
        choice = input("\nSelect a model by number: ").strip()
        if choice.isdecimal():
            number = int(choice)
            if 1 <= number <= len(models):
                return str(Path(folder_path).resolve() / models[number - 1])
            if number == len(models) + 1:
                print("Exiting...")
                raise SystemExit(0)
        print("Please enter a valid number.")