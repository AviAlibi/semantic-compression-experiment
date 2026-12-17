from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from runtime import Message, ModelConfig, ModelRuntime


ROOT = Path(__file__).resolve().parent
SCENARIOS = ROOT / "benchmark_scenarios.json"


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local full-context baseline benchmark")
    parser.add_argument("--model", type=Path, default=ModelConfig().model_path)
    parser.add_argument("--output", type=Path, default=Path("data") / "baseline.json")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    scenarios = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    config = ModelConfig(
        model_path=args.model, max_new_tokens=args.max_new_tokens, do_sample=False
    )
    torch.manual_seed(42)
    print("Loading model for baseline benchmark...", flush=True)
    runtime = ModelRuntime(config)
    warmup: list[Message] = [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": "Say hello."},
    ]
    runtime.generate(warmup)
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
    files = [args.model / "config.json", args.model / "tokenizer.json"]
    files.extend(sorted(args.model.glob("*.safetensors")))
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scenario_version": scenarios["version"],
        "scenario_sha256": sha256(SCENARIOS),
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
        "scoring": "expected whole word present and forbidden whole words absent",
        "recall_correct": sum(row["correct"] for row in rows),
        "recall_total": len(rows),
        "scenarios": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Recall: {report['recall_correct']}/{report['recall_total']}; report: {args.output}")


if __name__ == "__main__":
    main()
