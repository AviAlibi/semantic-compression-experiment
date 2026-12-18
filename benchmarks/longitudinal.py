from __future__ import annotations

import json

from benchmarks.baseline import BenchmarkCase, CaseRunner
from runtime import Message


def run_longitudinal_case(runner: CaseRunner, case: BenchmarkCase, interactions: int) -> dict:
    if interactions < 1:
        raise ValueError("A longitudinal conversation requires at least one interaction")
    context: list[Message] = [*case["initial_context"], *case["messages"]]
    turns: list[dict] = []
    for index in range(interactions):
        question = (
            f"Conversation update {index + 1}: another routine meeting was scheduled. "
            f"{case['question']}"
        )
        turn_case: BenchmarkCase = {**case, "initial_context": [], "messages": list(context), "question": question}
        outcome = runner.run_case(turn_case)
        turns.append({"interaction": index + 1, "question": question, **outcome})
        if outcome["status"] != "completed":
            break
        context.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": outcome["raw_response"]},
        ])

    completed = [turn for turn in turns if turn["status"] == "completed"]
    fully_completed = len(completed) == interactions
    correct = sum(turn["task_success"] is True for turn in completed)
    last = turns[-1]

    def total(key: str) -> float | int | None:
        values = [turn["metrics"][key] for turn in completed]
        return sum(values) if fully_completed and all(value is not None for value in values) else None

    rss_values = [turn["metrics"]["peak_process_rss_bytes"] for turn in completed]
    response_seconds = total("total_response_seconds")
    generation_seconds = total("runtime_generate_call_seconds")
    output_tokens = total("output_tokens")
    metrics = {
        "total_response_seconds": response_seconds,
        "average_response_seconds": response_seconds / interactions if response_seconds is not None else None,
        "input_tokens": total("input_tokens"),
        "output_tokens": output_tokens,
        "total_tokens": total("total_tokens"),
        "runtime_generate_call_seconds": generation_seconds,
        "tokens_per_second": (
            output_tokens / generation_seconds
            if output_tokens is not None and generation_seconds is not None and generation_seconds > 0 else None
        ),
        "peak_process_rss_bytes": max(rss_values) if fully_completed and all(
            value is not None for value in rss_values
        ) else None,
        "peak_vram_bytes": None,
        "context_memory_bytes": None,
        "serialized_context_bytes": len(
            json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ),
        "compression_seconds": None,
        "decompression_seconds": None,
        "compression_ratio": None,
        "token_reduction_percent": None,
    }
    return {
        "status": "completed" if fully_completed else last["status"],
        "error": None if fully_completed else last["error"],
        "raw_response": completed[-1]["raw_response"] if completed else None,
        "validation": {
            "method": "normalized exact match on each interaction",
            "passed_checks": correct,
            "completed_checks": len(completed),
            "required_checks": interactions,
            "accuracy_percent_completed_only": 100 * correct / len(completed) if completed else None,
        },
        "accuracy_percent": 100 * correct / interactions if fully_completed else None,
        "task_success": correct == interactions if fully_completed else None,
        "conversation_length": interactions,
        "completed_interactions": len(completed),
        "metrics": metrics,
        "turns": turns,
    }
