from __future__ import annotations

import json
import logging
import re
import threading
import unicodedata
from time import perf_counter
from typing import NotRequired, Protocol, TypedDict

import psutil

from runtime import GenerationCancelled, InferenceRuntime, Message, TurnResult


logger = logging.getLogger(__name__)


class BenchmarkCase(TypedDict):
    id: str
    category: str
    description: str
    difficulty: str
    initial_context: list[Message]
    messages: list[Message]
    question: str
    accepted_answers: list[str]
    timeout_seconds: float
    target_input_tokens: NotRequired[int]
    prepared_input_tokens: NotRequired[int]
    fact_position: NotRequired[str]
    entry_point: NotRequired[str]
    checks: NotRequired[list[dict]]
    validation_timeout_seconds: NotRequired[float]
    disallow_import_statements: NotRequired[bool]


class CaseRunner(Protocol):
    def run_case(self, case: BenchmarkCase) -> dict: ...


def normalize_answer(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().strip()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n.,!?;:\"'")


class MemorySampler:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.stop_event = threading.Event()
        self.peak_rss_bytes: int | None = None
        self.error: str | None = None
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while True:
            try:
                rss = self.process.memory_info().rss
            except psutil.Error as exc:
                self.error = str(exc)
                logger.warning("Process memory sampling failed: %s", exc)
                return
            self.peak_rss_bytes = max(self.peak_rss_bytes or 0, rss)
            if self.stop_event.wait(0.05):
                return

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join()


class BaselineRunner:
    def __init__(self, runtime: InferenceRuntime, timeout_override: float | None = None) -> None:
        self.runtime = runtime
        self.timeout_override = timeout_override

    def run_case(self, case: BenchmarkCase) -> dict:
        context = [*case["initial_context"], *case["messages"]]
        messages: list[Message] = [
            {"role": "system", "content": self.runtime.config.system_prompt},
            *context,
            {"role": "user", "content": case["question"]},
        ]
        context_bytes = len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        cancelled = threading.Event()
        timeout = self.timeout_override if self.timeout_override is not None else case["timeout_seconds"]
        timer = threading.Timer(timeout, cancelled.set)
        sampler = MemorySampler()
        result: TurnResult | None = None
        error: str | None = None
        status = "completed"
        start = perf_counter()
        sampler.start()
        timer.start()
        try:
            result = self.runtime.generate(messages, cancelled)
            if cancelled.is_set():
                result = None
                status = "timeout"
                error = "Generation exceeded the cooperative timeout"
        except GenerationCancelled:
            status = "timeout" if cancelled.is_set() else "cancelled"
            error = f"Generation {status}; cancellation is checked at token boundaries"
        except Exception as exc:
            logger.exception("Benchmark case %s failed", case["id"])
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
        finally:
            timer.cancel()
            sampler.stop()
        elapsed = perf_counter() - start
        correct = None
        code_case = case["category"] in ("code_generation", "contextual_coding")
        if result is not None and not code_case:
            correct = normalize_answer(result.response) in {
                normalize_answer(answer) for answer in case["accepted_answers"]
            }
        measured = result.metrics if result is not None else None
        return {
            "status": status,
            "error": error,
            "raw_response": result.response if result is not None else None,
            "validation": {
                "method": "pending code validation" if code_case else "normalized exact match",
                "accepted_answers": case["accepted_answers"],
                "passed": correct,
            },
            "accuracy_percent": (100.0 if correct else 0.0) if correct is not None else None,
            "task_success": correct,
            "conversation_length": sum(message["role"] == "user" for message in context),
            "metrics": {
                "total_response_seconds": elapsed,
                "time_to_first_token_seconds": None,
                "runtime_first_token_seconds": measured.time_to_first_token_seconds if measured else None,
                "prompt_processing_seconds": None,
                "generation_only_seconds": None,
                "runtime_generate_call_seconds": measured.generation_seconds if measured else None,
                "input_tokens": measured.input_tokens if measured else None,
                "output_tokens": measured.output_tokens if measured else None,
                "total_tokens": measured.input_tokens + measured.output_tokens if measured else None,
                "tokens_per_second": measured.tokens_per_second if measured else None,
                "hit_token_limit": measured.hit_token_limit if measured else None,
                "hit_context_limit": measured.hit_context_limit if measured else None,
                "peak_process_rss_bytes": sampler.peak_rss_bytes if sampler.error is None else None,
                "memory_sampling_error": sampler.error,
                "peak_vram_bytes": None,
                "context_memory_bytes": None,
                "serialized_context_bytes": context_bytes,
                "compression_seconds": None,
                "decompression_seconds": None,
                "compression_ratio": None,
                "token_reduction_percent": None,
            },
        }
