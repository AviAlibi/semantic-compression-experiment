from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch
import transformers

from runtime import InferenceRuntime, MAX_OUTPUT_TOKENS, Message, ModelConfig, ModelRuntime


ROOT = Path(__file__).resolve().parent
SCENARIOS = ROOT / "benchmark_scenarios.json"
LONG_PROBLEM = (
    "Explain how a local large language model handles a growing conversation. "
    "Address the requested section with concrete examples and practical trade-offs."
)
LONG_SECTIONS = [
    "Explain how text becomes tokens, including why words and tokens are different.",
    "Explain the context window and how conversation history is included in a prompt.",
    "Explain what happens when the conversation and requested output exceed the context window.",
    "Explain the difference between model weights, conversation history, and a generation cache.",
    "Explain why generating a long response on a CPU takes time and memory.",
    "Explain how to measure input tokens, output tokens, latency, and generation speed.",
    "Compare removing old messages, summarizing history, and keeping the full conversation.",
    "Explain how to test whether a model remembers updated facts without misleading scores.",
]


def score(response: str, expected: str, forbidden: list[str]) -> bool:
    words = set(re.findall(r"\b\w+\b", response.casefold()))
    return expected.casefold() in words and not any(
        word.casefold() in words for word in forbidden
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_long_benchmark(runtime: InferenceRuntime, duration_seconds: float) -> dict:
    rows = []
    start = perf_counter()
    while True:
        index = len(rows)
        section = LONG_SECTIONS[index % len(LONG_SECTIONS)]
        messages: list[Message] = [
            {"role": "system", "content": runtime.config.system_prompt},
            {"role": "user", "content": f"{LONG_PROBLEM}\n\n{section}"},
        ]
        result = runtime.generate(messages)
        elapsed = perf_counter() - start
        rows.append({
            "iteration": index + 1,
            "section": section,
            "response": result.response,
            "metrics": result.metrics.to_dict(),
        })
        print(
            f"Section {index + 1}: {result.metrics.output_tokens} output tokens; "
            f"{elapsed:.1f}/{duration_seconds:.1f}s elapsed",
            flush=True,
        )
        if elapsed >= duration_seconds:
            break
    generation_seconds = sum(row["metrics"]["generation_seconds"] for row in rows)
    output_tokens = sum(row["metrics"]["output_tokens"] for row in rows)
    return {
        "problem": LONG_PROBLEM,
        "sections": LONG_SECTIONS,
        "target_seconds": duration_seconds,
        "elapsed_seconds": elapsed,
        "total_input_tokens": sum(row["metrics"]["input_tokens"] for row in rows),
        "total_output_tokens": output_tokens,
        "generation_seconds": generation_seconds,
        "tokens_per_second": output_tokens / generation_seconds if generation_seconds > 0 else None,
        "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local full-context baseline benchmark")
    parser.add_argument("--model", type=Path, default=ModelConfig().model_path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--long", action="store_true", help="Run the longer timed workload")
    parser.add_argument("--duration-seconds", type=float, help="Long workload target duration (default: 600)")
    args = parser.parse_args()
    if args.duration_seconds is not None and not args.long:
        parser.error("--duration-seconds requires --long")
    duration = 600.0 if args.duration_seconds is None else args.duration_seconds
    if not math.isfinite(duration) or duration <= 0:
        parser.error("--duration-seconds must be a positive finite number")
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else (64 if args.long else 16)
    if not 1 <= max_new_tokens <= MAX_OUTPUT_TOKENS:
        parser.error(f"--max-new-tokens must be between 1 and {MAX_OUTPUT_TOKENS}")
    output = args.output or Path("data") / (
        f"{'long-benchmark' if args.long else 'baseline'}-{uuid.uuid4().hex}.json"
    )
    if output.exists():
        parser.error(f"Output already exists: {output}; choose a new path")
    config = ModelConfig(
        model_path=args.model, max_new_tokens=max_new_tokens, do_sample=False
    )
    torch.manual_seed(42)
    print("Loading model for baseline benchmark...", flush=True)
    runtime = ModelRuntime(config)
    warmup: list[Message] = [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": "Say hello."},
    ]
    runtime.generate(warmup)
    if args.long:
        results = {"workload": "timed-sections-v1", **run_long_benchmark(runtime, duration)}
    else:
        scenarios = json.loads(SCENARIOS.read_text(encoding="utf-8"))
        rows = []
        for scenario in scenarios["scenarios"]:
            messages: list[Message] = [{"role": "system", "content": config.system_prompt}]
            for user, assistant in scenario["history"]:
                messages.extend([
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ])
            messages.append({"role": "user", "content": scenario["question"]})
            result = runtime.generate(messages)
            correct = score(result.response, scenario["expected"], scenario["forbidden"])
            rows.append({
                "id": scenario["id"],
                "history_turns": len(scenario["history"]),
                "response": result.response,
                "expected": scenario["expected"],
                "correct": correct,
                "metrics": result.metrics.to_dict(),
            })
            print(f"{scenario['id']}: {'pass' if correct else 'fail'}; "
                  f"{result.metrics.input_tokens} input tokens; {result.response}", flush=True)
        results = {
            "scenario_version": scenarios["version"],
            "scenario_sha256": sha256(SCENARIOS),
            "scoring": "expected whole word present and forbidden whole words absent",
            "recall_correct": sum(row["correct"] for row in rows),
            "recall_total": len(rows),
            "scenarios": rows,
        }
    files = [args.model / "config.json", args.model / "tokenizer.json"]
    files.extend(sorted(args.model.glob("*.safetensors")))
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_files_sha256": {file.name: sha256(file) for file in files},
        "config": {**asdict(config), "model_path": str(config.model_path)},
        "seed": 42,
        "device": "cpu",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model_load_seconds": runtime.load_seconds,
        "warmup": "one untimed-for-report generation",
        **results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    if args.long:
        print(f"Completed {len(results['runs'])} sections in {results['elapsed_seconds']:.1f}s; report: {output}")
    else:
        print(f"Recall: {results['recall_correct']}/{results['recall_total']}; report: {output}")


if __name__ == "__main__":
    main()
