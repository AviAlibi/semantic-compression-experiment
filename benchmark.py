"""Asks for benchmark settings, then runs benchmarks/runBenchmark.py with them.

Compare the finished runs with comparison.py.
"""
import subprocess
import sys
from pathlib import Path

from functions.setParentFolder import setParentFolder
from functions.helpers import modelSelectorLoop, clearScreen
from functions.terminal import bad, good, heading, label, option, value


ROOT = Path(__file__).resolve().parent


def selectCompressionMethod():
    methods = ["none", "summary", "semantic", "dictionary", "both", "all"]

    clearScreen()

    print(heading("Select a compression method:\n"))

    for index, method in enumerate(methods, 1):
        print(option(index, method.capitalize()))

    print(option(len(methods) + 1, "Quit"))

    while True:
        choice = input(label("\nSelect by number: ")).strip()

        if choice.isdecimal():
            number = int(choice)

            if 1 <= number <= len(methods):
                return methods[number - 1]

            if number == len(methods) + 1:
                raise SystemExit(0)

        print(bad("Please enter a valid number."))


def getNumber(prompt, default, minimum=0):
    """Ask for a whole number; pressing Enter accepts the default."""
    while True:
        answer = input(f"{label(prompt)} {value(f'[{default}]')}: ").strip()

        if not answer:
            return default

        if answer.isdecimal() and int(answer) >= minimum:
            return int(answer)

        print(bad("Please enter a valid number."))


def main():
    # Reuse the existing model selection flow.
    folder = setParentFolder()
    model = modelSelectorLoop(folder)

    # Configure the benchmark.
    method = selectCompressionMethod()

    clearScreen()

    print(heading("Benchmark Configuration\n"))

    context = getNumber("Context token limit", 32768, 128)
    compressionContext = min(context, getNumber(
        "Compression context (triggers at 80% of this)", min(10000, context), 128
    ))
    compressEvery = 0
    if method != "none":
        compressEvery = getNumber("Compress every X messages (0 = by size)", 8)
    replyTokens = getNumber("Response token limit (0 = unlimited)", 1024)
    maxTurns = getNumber("Maximum turns (0 = all)", 0)

    replay = input(
        label("Replay conversation path (blank = new conversation): ")
    ).strip().strip('"')

    accuracy = input(f"{label('Run accuracy evaluation?')} {value('[Y/n]')}: ").lower() != "n"
    showReplies = input(f"{label('Show model responses?')} {value('[y/N]')}: ").lower() == "y"

    command = [
        sys.executable,
        "-m", "benchmarks.runBenchmark",
        "--model", model,
        "--method", method,
        "--context", str(context),
        "--compression-context", str(compressionContext),
        "--compress-every", str(compressEvery),
        "--reply-tokens", str(replyTokens),
    ]

    if maxTurns > 0:
        command.extend(["--max-turns", str(maxTurns)])

    if replay:
        command.extend(["--replay", replay])

    if not accuracy:
        command.append("--skip-accuracy")

    if showReplies:
        command.append("--show-replies")

    clearScreen()

    print(good("Starting benchmark...\n"))

    result = subprocess.run(command, cwd=ROOT)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())