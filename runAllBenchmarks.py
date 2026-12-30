"""Runs every compression method with the default settings and the accuracy questions.

The only thing it asks for is the model. Model responses are not shown.
Compare the finished runs with comparison.py.
"""
import subprocess
import sys
from pathlib import Path

from functions.helpers import clearScreen, modelSelectorLoop
from functions.setParentFolder import setParentFolder
from functions.terminal import good


ROOT = Path(__file__).resolve().parent


def main():
    model = modelSelectorLoop(setParentFolder())

    clearScreen()
    print(good("Running none, summary, semantic and dictionary...\n"), flush=True)

    # Settings left out here use the defaults in benchmarks/runBenchmark.py, which
    # also asks the accuracy questions and hides model responses by default.
    command = [
        sys.executable,
        "-m", "benchmarks.runBenchmark",
        "--model", model,
        "--method", "all",
    ]
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
