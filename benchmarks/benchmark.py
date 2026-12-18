from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import platform
import statistics
import subprocess
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import psutil
import torch
import transformers

from benchmark import sha256
from benchmarks.baseline import BaselineRunner, BenchmarkCase, CaseRunner
from benchmarks.code_validation import validate_code
from benchmarks.longitudinal import run_longitudinal_case
from benchmarks.sandbox import SandboxError, resolve_local_image
from benchmarks.scaling import build_scaled_case
from runtime import MAX_OUTPUT_TOKENS, Message, ModelConfig, ModelRuntime


ROOT = Path(__file__).resolve().parent
CODE_CATEGORIES = ("code_generation", "contextual_coding")
SUPPORTED_CATEGORIES = ("context_recall", "context_mutation", "context_scaling", "longitudinal", *CODE_CATEGORIES)
ALL_CATEGORIES = (
    "code_generation", "context_recall", "contextual_coding",
    "context_scaling", "context_mutation", "longitudinal",
)


def load_dataset(path: Path) -> tuple[str, list[BenchmarkCase]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("version"), str) or not data["version"]:
        raise ValueError("Dataset must have a nonempty string version")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Dataset must contain cases")
    ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each benchmark case must be an object")
        for key in ("id", "category", "description", "difficulty", "question"):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError(f"Case {key} must be a nonempty string")
        if case["id"] in ids:
            raise ValueError(f"Duplicate case ID: {case['id']}")
        ids.add(case["id"])
        if case["category"] not in SUPPORTED_CATEGORIES:
            raise ValueError(f"Unsupported dataset category: {case['category']}")
        for key in ("initial_context", "messages"):
            messages = case.get(key)
            if not isinstance(messages, list) or any(
                not isinstance(message, dict)
                or message.get("role") not in ("user", "assistant")
                or not isinstance(message.get("content"), str)
                for message in messages
            ):
                raise ValueError(f"Case {case['id']} has invalid {key}")
        answers = case.get("accepted_answers")
        if not isinstance(answers, list) or any(
            not isinstance(answer, str) or not answer.strip() for answer in answers
        ) or (case["category"] not in CODE_CATEGORIES and not answers):
            raise ValueError(f"Case {case['id']} must have valid accepted answers")
        if case["category"] in CODE_CATEGORIES:
            entry = case.get("entry_point")
            if not isinstance(entry, str) or not entry.isidentifier():
                raise ValueError(f"Case {case['id']} must have a valid entry point")
            checks = case.get("checks")
            if not isinstance(checks, list) or not checks:
                raise ValueError(f"Case {case['id']} must have hidden checks")
            check_ids: set[str] = set()
            for check in checks:
                if not isinstance(check, dict) or not isinstance(check.get("id"), str) or not check["id"].strip():
                    raise ValueError(f"Case {case['id']} has an invalid check")
                if check["id"] in check_ids:
                    raise ValueError(f"Case {case['id']} has duplicate check ID: {check['id']}")
                check_ids.add(check["id"])
                if ("expected" in check) == ("expected_exception" in check):
                    raise ValueError(f"Check {check['id']} must specify exactly one expected outcome")
                if "expected_exception" in check and (
                    not isinstance(check["expected_exception"], str) or not check["expected_exception"].isidentifier()
                ):
                    raise ValueError(f"Check {check['id']} has an invalid exception name")
                for key in ("args", "method_args"):
                    if key in check and not isinstance(check[key], list):
                        raise ValueError(f"Check {check['id']} has invalid {key}")
                for key in ("kwargs", "method_kwargs"):
                    if key in check and not isinstance(check[key], dict):
                        raise ValueError(f"Check {check['id']} has invalid {key}")
                if "method" in check and (
                    not isinstance(check["method"], str) or not check["method"].isidentifier()
                ):
                    raise ValueError(f"Check {check['id']} has an invalid method")
            validation_timeout = case.get("validation_timeout_seconds")
            if isinstance(validation_timeout, bool) or not isinstance(validation_timeout, (int, float)) \
                    or not math.isfinite(validation_timeout) or validation_timeout <= 0:
                raise ValueError(f"Case {case['id']} must have a positive finite validation timeout")
            if "disallow_import_statements" in case and not isinstance(case["disallow_import_statements"], bool):
                raise ValueError(f"Case {case['id']} has an invalid import restriction")
        timeout = case.get("timeout_seconds")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"Case {case['id']} must have a positive finite timeout")
    return data["version"], cases


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT.parent, check=True,
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logging.warning("Could not determine Git commit: %s", exc)
        return None
    return result.stdout.strip()


def git_worktree_dirty() -> bool | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT.parent, check=True,
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logging.warning("Could not determine Git worktree state: %s", exc)
        return None
    return bool(result.stdout)


def summarize(records: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(record["case_id"], []).append(record)
    summaries = []
    for case_id, rows in groups.items():
        completed = [row for row in rows if row["status"] == "completed"]
        latencies = sorted(row["metrics"]["total_response_seconds"] for row in completed)
        passes = sum(row["task_success"] is True for row in completed)
        standard_deviation = statistics.stdev(latencies) if len(latencies) > 1 else None
        position = 0.95 * (len(latencies) - 1) if latencies else 0
        lower = math.floor(position)
        upper = math.ceil(position)
        p95 = (
            latencies[lower] + (latencies[upper] - latencies[lower]) * (position - lower)
            if latencies else None
        )
        margin = (
            1.96 * standard_deviation / math.sqrt(len(latencies))
            if standard_deviation is not None and len(latencies) >= 30 else None
        )
        mean = statistics.mean(latencies) if latencies else None
        cold_totals = [
            row["metrics"]["model_load_plus_response_seconds"] for row in completed
            if row["metrics"].get("model_load_plus_response_seconds") is not None
        ]
        summaries.append({
            "case_id": case_id,
            "category": rows[0]["category"],
            "difficulty": rows[0]["difficulty"],
            "attempts": len(rows),
            "completed": len(completed),
            "errors_or_timeouts": len(rows) - len(completed),
            "passed": passes,
            "task_success_percent_completed_only": 100 * passes / len(completed) if completed else None,
            "mean_check_accuracy_percent_completed_only": (
                statistics.mean(row["accuracy_percent"] for row in completed) if completed else None
            ),
            "latency_min_seconds": min(latencies) if latencies else None,
            "latency_max_seconds": max(latencies) if latencies else None,
            "latency_mean_seconds": mean,
            "latency_median_seconds": statistics.median(latencies) if latencies else None,
            "latency_stdev_seconds": standard_deviation,
            "latency_p95_seconds": p95,
            "latency_mean_95ci_low_seconds": mean - margin if mean is not None and margin is not None else None,
            "latency_mean_95ci_high_seconds": mean + margin if mean is not None and margin is not None else None,
            "model_load_plus_response_mean_seconds": statistics.mean(cold_totals) if cold_totals else None,
        })
    return summaries


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, ensure_ascii=False)
        output.write("\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the baseline context benchmark")
    parser.add_argument("--mode", choices=("baseline", "experimental", "summarization", "all"), default="baseline")
    parser.add_argument("--category", choices=ALL_CATEGORIES)
    parser.add_argument("--case")
    parser.add_argument("--dataset", choices=("development", "evaluation"), default="development")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=Path, default=ModelConfig().model_path)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--context-size", default="256", help="Scaling input target in tokens, or max")
    parser.add_argument("--position", choices=("beginning", "middle", "end", "multiple"), default="beginning")
    parser.add_argument("--conversation-length", type=int, default=10)
    parser.add_argument("--execution", choices=("warm", "cold"), default="warm")
    parser.add_argument("--sandbox-image", default="python:3.12-slim")
    parser.add_argument("--output-dir", type=Path, default=Path("data") / "benchmark-results")
    args = parser.parse_args(argv)
    if args.mode != "baseline":
        parser.error(f"{args.mode} mode is not implemented")
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.conversation_length < 1:
        parser.error("--conversation-length must be at least 1")
    if not 1 <= args.max_new_tokens <= MAX_OUTPUT_TOKENS:
        parser.error(f"--max-new-tokens must be between 1 and {MAX_OUTPUT_TOKENS}")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout must be a positive finite number")
    if args.context_size != "max":
        try:
            target_tokens = int(args.context_size)
        except ValueError:
            parser.error("--context-size must be a positive integer or max")
        if target_tokens <= 0:
            parser.error("--context-size must be a positive integer or max")
    dataset_path = ROOT / "datasets" / f"{args.dataset}.json"
    version, cases = load_dataset(dataset_path)
    selected = [
        case for case in cases
        if (args.category is None or case["category"] == args.category)
        and (args.case is None or case["id"] == args.case)
        and (args.category is not None or args.case is not None
             or case["category"] not in ("longitudinal", *CODE_CATEGORIES))
    ]
    if not selected:
        parser.error("No dataset cases match the requested category and case")

    logging.basicConfig(level=logging.INFO)
    sandbox_image = None
    if any(case["category"] in CODE_CATEGORIES for case in selected):
        try:
            sandbox_image = resolve_local_image(args.sandbox_image)
        except SandboxError as exc:
            parser.error(f"Code validation requires a local Docker sandbox and image: {exc}")
    config = ModelConfig(model_path=args.model, max_new_tokens=args.max_new_tokens, do_sample=False)
    torch.manual_seed(args.seed)
    print("Loading original model on CPU...", flush=True)
    runtime = ModelRuntime(config)
    idle_rss = psutil.Process().memory_info().rss
    if args.context_size == "max":
        window = getattr(runtime.model.config, "max_position_embeddings", None)
        if not isinstance(window, int) or isinstance(window, bool) or window <= config.max_new_tokens:
            parser.error("The model does not report a usable context window for --context-size max")
        target_tokens = window - config.max_new_tokens
    prepared: list[BenchmarkCase] = []
    scaling_errors: dict[str, str] = {}
    for case in selected:
        if case["category"] == "context_scaling":
            try:
                scaled, actual_tokens = build_scaled_case(runtime, case, target_tokens, args.position)
            except ValueError as exc:
                logging.warning("Skipping scaling case %s: %s", case["id"], exc)
                scaling_errors[case["id"]] = str(exc)
                scaled = {**case}
                scaled["target_input_tokens"] = target_tokens
                scaled["fact_position"] = args.position
                prepared.append(scaled)
                continue
            scaled["target_input_tokens"] = target_tokens
            scaled["prepared_input_tokens"] = actual_tokens
            scaled["fact_position"] = args.position
            prepared.append(scaled)
        else:
            prepared.append(case)
    selected = prepared
    warmup: list[Message] = [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": "Say hello."},
    ]
    if args.execution == "warm":
        runtime.generate(warmup)
    run_id = uuid.uuid4().hex
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    model_files = sorted({
        args.model / "config.json", args.model / "tokenizer.json",
        *(file for file in args.model.glob("*") if file.is_file()
          and file.suffix in (".json", ".txt", ".model", ".bin", ".safetensors")),
    })
    metadata = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "implementation": "baseline",
        "dataset": args.dataset,
        "dataset_version": version,
        "dataset_sha256": sha256(dataset_path),
        "git_commit": git_commit(),
        "git_worktree_dirty": git_worktree_dirty(),
        "model_files_sha256": {file.name: sha256(file) for file in model_files},
        "model_config": {**asdict(config), "model_path": str(config.model_path)},
        "seed": args.seed,
        "repetitions": args.runs,
        "execution": (
            "warm; one unrecorded warmup" if args.execution == "warm"
            else "cold model reload per repetition; OS and process caches are not cleared"
        ),
        "model_load_seconds": runtime.load_seconds,
        "idle_process_rss_bytes": idle_rss,
        "hardware": {
            "device": "cpu",
            "cpu": platform.processor(),
            "gpu": None,
            "total_ram_bytes": psutil.virtual_memory().total,
            "available_ram_bytes": psutil.virtual_memory().available,
            "available_vram_bytes": None,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "model_dtype": "float32",
            "quantization": None,
        },
        "sandbox": {
            "image_id": sandbox_image.image_id,
            "network": "none",
            "memory_limit_bytes": 256 * 1024 * 1024,
            "cpu_limit": 1,
            "process_limit": 32,
            "filesystem": "read-only; bounded temporary filesystem; no host mounts",
        } if sandbox_image else None,
        "limitations": [
            "Code validation uses separate local containers; sandbox resource usage is not included in process RSS.",
            "Import-statement compliance is a static check, not a proof against indirect imports.",
            "Cold execution reloads the model but does not clear OS or process caches.",
            "Cross-implementation comparisons are not implemented.",
            "Timeout cancellation is cooperative at token boundaries, not a hard deadline.",
            "Process RSS is sampled every 50 ms; brief peaks may be missed.",
            "First-token timing from request submission, prompt processing, and generation-only time are unavailable.",
            "Runtime generate-call time includes prompt processing.",
            "Serialized context size is UTF-8 JSON bytes, not Python object memory.",
            "Infrastructure errors, skipped cases, and inference timeouts are excluded from accuracy and latency summaries.",
            "Evaluation datasets are small and not evidence of general capability.",
        ],
    }
    write_json(run_dir / "metadata.json", metadata)
    runner: CaseRunner = BaselineRunner(runtime, args.timeout)
    records = []
    for case in selected:
        for repetition in range(args.runs):
            seed = args.seed + repetition
            if args.execution == "cold" and records:
                del runner
                del runtime
                gc.collect()
                torch.manual_seed(seed)
                runtime = ModelRuntime(config)
                idle_rss = psutil.Process().memory_info().rss
                runner = BaselineRunner(runtime, args.timeout)
            torch.manual_seed(seed)
            if case["id"] in scaling_errors:
                outcome = {
                    "status": "skipped_context",
                    "error": scaling_errors[case["id"]],
                    "raw_response": None,
                    "validation": {"method": "normalized exact match", "passed": None},
                    "accuracy_percent": None,
                    "task_success": None,
                    "conversation_length": None,
                    "metrics": {},
                }
            elif case["category"] == "longitudinal":
                outcome = run_longitudinal_case(runner, case, args.conversation_length)
            else:
                outcome = runner.run_case(case)
            if case["category"] in CODE_CATEGORIES and outcome["status"] == "completed":
                if sandbox_image is None:
                    raise RuntimeError("Code validation requires a configured sandbox")
                start = perf_counter()
                validation = validate_code(outcome["raw_response"], case, sandbox_image)
                outcome["metrics"]["validation_seconds"] = perf_counter() - start
                outcome.update(validation)
            if case["category"] == "context_scaling" and outcome["status"] == "completed":
                actual = outcome["metrics"]["input_tokens"]
                if actual != case["prepared_input_tokens"]:
                    raise RuntimeError(f"Prepared token count {case['prepared_input_tokens']} differs from actual {actual}")
            if args.execution == "cold":
                response_seconds = outcome["metrics"].get("total_response_seconds")
                outcome["metrics"]["model_load_seconds"] = runtime.load_seconds
                outcome["metrics"]["idle_process_rss_bytes"] = idle_rss
                outcome["metrics"]["model_load_plus_response_seconds"] = (
                    runtime.load_seconds + response_seconds if response_seconds is not None else None
                )
            record = {
                "run_id": run_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "case_id": case["id"],
                "category": case["category"],
                "difficulty": case["difficulty"],
                "dataset_version": version,
                "dataset_sha256": metadata["dataset_sha256"],
                "implementation": "baseline",
                "execution": metadata["execution"],
                "model_config": metadata["model_config"],
                "model_files_sha256": metadata["model_files_sha256"],
                "hardware": metadata["hardware"],
                "sandbox": metadata["sandbox"],
                "git_commit": metadata["git_commit"],
                "git_worktree_dirty": metadata["git_worktree_dirty"],
                "case": case,
                "repetition": repetition + 1,
                "seed": seed,
                **outcome,
            }
            records.append(record)
            write_json(run_dir / f"case-{len(records):05d}.json", record)
            print(f"{case['id']} [{repetition + 1}/{args.runs}]: {outcome['status']}; "
                  f"passed={outcome['task_success']}", flush=True)
    summary = summarize(records)
    write_json(run_dir / "summary.json", {"run_id": run_id, "cases": summary})
    with (run_dir / "summary.csv").open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Results: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
