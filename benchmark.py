import subprocess
import sys
from pathlib import Path

from functions.setParentFolder import setParentFolder
from functions.helpers import modelSelectorLoop, clearScreen


ROOT = Path(__file__).resolve().parent


def selectCompressionMethod():
    methods = ["none", "summary", "semantic", "both", "all"]

    clearScreen()

    print("Select a compression method:\n")

    for index, method in enumerate(methods, 1):
        print(f"{index}. {method.capitalize()}")

    print(f"{len(methods) + 1}. Quit")

    while True:
        choice = input("\nSelect by number: ").strip()

        if choice.isdecimal():
            number = int(choice)

            if 1 <= number <= len(methods):
                return methods[number - 1]

            if number == len(methods) + 1:
                raise SystemExit(0)

        print("Please enter a valid number.")


def getNumber(prompt, default, minimum=0):
    while True:
        value = input(f"{prompt} [{default}]: ").strip()

        if not value:
            return default

        if value.isdecimal() and int(value) >= minimum:
            return int(value)

        print("Please enter a valid number.")


def main():
    # Reuse the existing model selection flow.
    folder = setParentFolder()
    model = modelSelectorLoop(folder)

    # Configure the benchmark.
    method = selectCompressionMethod()

    clearScreen()

    print("Benchmark Configuration\n")

    context = getNumber("Context token limit", 10000, 128)
    replyTokens = getNumber("Response token limit (0 = unlimited)", 320)
    maxTurns = getNumber("Maximum turns (0 = all)", 0)

    replay = input(
        "Replay conversation path (blank = new conversation): "
    ).strip().strip('"')

    accuracy = input("Run accuracy evaluation? [Y/n]: ").lower() != "n"
    showReplies = input("Show model responses? [y/N]: ").lower() == "y"

    command = [
        sys.executable,
        "-m", "benchmarks.runBenchmark",
        "--model", model,
        "--method", method,
        "--context", str(context),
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

    print("Starting benchmark...\n")

    result = subprocess.run(command, cwd=ROOT)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())