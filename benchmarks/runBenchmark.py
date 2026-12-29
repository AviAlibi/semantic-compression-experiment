"""Live and fixed-history context compression benchmarks for the existing Chat class."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from llama_cpp.llama_types import ChatCompletionRequestMessage

from classes.chat import Chat, CompressionMethod
from classes.message import Message, Sender
from functions.gpuDetection import detectGpu


HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE / "datasets" / "atlas.json"
METHODS = {
    "none": CompressionMethod.NONE,
    "summary": CompressionMethod.SUMMARY,
    "semantic": CompressionMethod.SEMANTIC,
}


def write_json(path: Path, data: Any) -> None:
    # Replace atomically so a crash does not leave a half-written report.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, data: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(data, ensure_ascii=False) + "\n")


def append_metrics_csv(path: Path, row: dict) -> None:
    """Flat per-turn metrics for spreadsheet analysis."""
    columns = [
        "turn", "status", "compressed", "context_before_estimated",
        "context_after_estimated", "raw_history_estimated", "active_history_estimated",
        "saved_history_tokens_estimated", "history_reduction_percent_estimated",
        "prompt_tokens_actual", "completion_tokens_actual", "total_tokens_actual",
        "compression_prompt_tokens", "compression_completion_tokens", "compression_seconds",
        "inference_seconds", "preparation_seconds", "seconds", "finish_reason",
        "replayed_reply_content_tokens", "replay_turn_total_estimated", "snapshot", "error",
    ]
    usage = row.get("usage") or {}
    flattened = {key: row.get(key) for key in columns}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        flattened[key + "_actual"] = usage.get(key)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerow(flattened)


def serialize(messages: list[Message]) -> list[dict]:
    return [{"sender": m.sender.value, "text": m.rawText} for m in messages]


def estimate_tokens(model: Any, messages: list[Message]) -> int:
    """Same approximation as summaryCompression; not exact chat-template tokens."""
    return sum(
        len(model.tokenize(m.rawText.encode("utf-8"), add_bos=False)) + 8
        for m in messages
    )


def percent(part: int | float, total: int | float) -> float | None:
    return round(100 * part / total, 2) if total else None


def usage_sum(calls: list[dict], key: str) -> int:
    return sum(int((call.get("usage") or {}).get(key, 0)) for call in calls)


def fmt(n: int | float | None) -> str:
    return "n/a" if n is None else f"{n:,}"


class MeasuredModel:
    """Delegate all Llama operations, timing individual completion calls.

    Chat.send() calls the callback AFTER compression, so the caller can clearly
    distinguish compression calls from normal inference without changing Chat.
    """

    def __init__(self, model: Any, reply_tokens: int, eval_tokens: int):
        self.inner = model
        self.reply_tokens = reply_tokens
        self.eval_tokens = eval_tokens
        self.phase = "compression"
        self.calls: list[dict] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def create_chat_completion(self, *args: Any, **kwargs: Any) -> Any:
        if self.phase in ("reply", "probe", "recall"):
            # Greedy decoding for reproducibility. Do not change compression settings.
            kwargs["temperature"] = 0.0
            if self.phase == "reply":
                kwargs["max_tokens"] = self.reply_tokens or None
            elif self.phase == "probe":
                kwargs["max_tokens"] = 1
            else:
                kwargs["max_tokens"] = self.eval_tokens

        record: dict[str, Any] = {
            "phase": self.phase,
            "requested_max_tokens": kwargs.get("max_tokens"),
        }
        start = time.perf_counter()
        try:
            result = self.inner.create_chat_completion(*args, **kwargs)
            if isinstance(result, dict):
                record["usage"] = result.get("usage")
                choices = result.get("choices", [])
                if choices:
                    record["finish_reason"] = choices[0].get("finish_reason")
            return result
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            record["seconds"] = round(time.perf_counter() - start, 6)
            self.calls.append(record)


def normalize_answer(text: str) -> str:
    text = text.strip()
    # Accept simple surrounding Markdown formatting, not extra explanatory prose.
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1])
    text = text.strip().strip("`*\"' .!?")
    text = text.casefold().replace(",", "").replace("’", "'")
    return " ".join(text.split())


def grade(answer: str, question: dict) -> bool:
    if question["kind"] == "number":
        cleaned = normalize_answer(answer).strip()
        match = re.fullmatch(r"\$?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*%?", cleaned)
        if not match:
            return False
        value = Decimal(match.group(1))
        expected = Decimal(str(question["expected"]))
        tolerance = Decimal(str(question.get("tolerance", 0.000001)))
        return abs(value - expected) <= tolerance
    if question["kind"] == "text":
        return normalize_answer(answer) in {
            normalize_answer(value) for value in question["accepted"]
        }
    raise ValueError(f"Unknown question kind: {question['kind']}")


def load_dataset(path: Path) -> dict:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    turns = dataset["turns"]
    questions = dataset["questions"]
    if not isinstance(turns, list) or not turns:
        raise ValueError("Dataset must have a nonempty turns list.")
    for index, turn in enumerate(turns, 1):
        if turn["id"] != index or not isinstance(turn["prompt"], str) or not turn["prompt"].strip():
            raise ValueError("Dataset turn IDs must be consecutive integers starting at 1.")
    ids = set()
    for question in questions:
        if question["id"] in ids or not 1 <= question["after_turn"] <= len(turns):
            raise ValueError(f"Invalid question: {question['id']}")
        ids.add(question["id"])
        kind = question["kind"]
        if kind == "number":
            float(question["expected"])
        elif kind == "text":
            if not question["accepted"] or not all(isinstance(s, str) for s in question["accepted"]):
                raise ValueError(f"Missing accepted answers: {question['id']}")
        else:
            raise ValueError(f"Invalid question kind: {kind}")
    return dataset


def load_replay(path: Path, dataset: dict) -> list[dict]:
    archive = json.loads(path.read_text(encoding="utf-8"))
    turns = archive["turns"]
    if not turns:
        raise ValueError("Replay archive has no completed turns.")
    if len(turns) > len(dataset["turns"]):
        raise ValueError("Replay archive has more turns than the dataset.")
    for index, turn in enumerate(turns):
        source = dataset["turns"][index]
        if turn["id"] != source["id"] or turn["user"] != source["prompt"]:
            raise ValueError(f"Replay archive differs from dataset at turn {index + 1}.")
        if not isinstance(turn["assistant"], str):
            raise ValueError(f"Replay turn {index + 1} has no assistant response.")
    return turns


def is_context_error(error: Exception) -> bool:
    message = str(error).lower()
    return (
        "context window" in message
        or "maximum context" in message
        or "context length" in message
        or "n_ctx" in message
        or ("requested tokens" in message and "exceed" in message)
    )


def evaluate(
    chat: Chat,
    meter: MeasuredModel,
    questions: list[dict],
    completed_turns: int,
    output: Path,
) -> dict:
    # Every question sees exactly the same frozen final context. Compression is
    # disabled here so we measure the stored representation, not a new summary.
    frozen_messages = list(chat.messages)
    frozen_usage = chat.lastUsage
    frozen_method = chat.compression_method
    eligible = [q for q in questions if q["after_turn"] <= completed_turns]
    skipped = [q["id"] for q in questions if q["after_turn"] > completed_turns]
    results = []
    categories: dict[str, dict] = {}
    chat.compression_method = CompressionMethod.NONE

    print(f"\nAccuracy: {len(eligible)} eligible questions, {len(skipped)} skipped", flush=True)
    try:
        for index, question in enumerate(eligible, 1):
            chat.messages = list(frozen_messages)
            chat.lastUsage = frozen_usage
            meter.phase = "recall"
            start_index = len(meter.calls)
            row = {
                "id": question["id"],
                "category": question["category"],
                "prompt": question["prompt"],
                "expected": question.get("expected", question.get("accepted")),
                "answer": None,
                "passed": False,
            }
            try:
                answer = chat.send(question["prompt"])
                row["answer"] = answer
                row["passed"] = grade(answer, question)
                row["status"] = "pass" if row["passed"] else "fail"
            except Exception as error:
                row["status"] = "error"
                row["error"] = f"{type(error).__name__}: {error}"
            row["calls"] = meter.calls[start_index:]
            results.append(row)
            category = categories.setdefault(question["category"], {"eligible": 0, "passed": 0, "errors": 0})
            category["eligible"] += 1
            category["passed"] += int(row["passed"])
            category["errors"] += int(row["status"] == "error")
            result_text = row["status"].upper()
            print(f"  [{index:02}/{len(eligible):02}] {result_text:5} {question['id']}: {str(row['answer'] or row.get('error', ''))[:120]}", flush=True)
            append_jsonl(output / "accuracy.jsonl", row)
    finally:
        chat.messages = frozen_messages
        chat.lastUsage = frozen_usage
        chat.compression_method = frozen_method

    passed = sum(row["passed"] for row in results)
    errors = sum(row["status"] == "error" for row in results)
    for category in categories.values():
        category["accuracy_percent"] = percent(category["passed"], category["eligible"])
    return {
        "questions_total": len(questions),
        "eligible": len(eligible),
        "skipped_not_yet_introduced": skipped,
        "passed": passed,
        "failed_answers": len(results) - passed - errors,
        "errors": errors,
        "accuracy_percent": percent(passed, len(eligible)),
        "answered_accuracy_percent": percent(passed, len(eligible) - errors),
        "coverage_percent": percent(len(eligible), len(questions)),
        "categories": categories,
        "results": results,
    }


def run_method(args: argparse.Namespace, method: str, dataset: dict, replay: list[dict] | None, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    planned = dataset["turns"][:len(replay)] if replay is not None else dataset["turns"]
    if args.max_turns is not None:
        planned = planned[:args.max_turns]
    config = {
        "method": method,
        "model_path": str(args.model),
        "context_limit": args.context,
        "mode": "replay" if replay is not None else "live",
        "reply_token_limit": args.reply_tokens if replay is None else None,
        "probe_tokens": 1 if replay is not None else None,
        "eval_token_limit": args.eval_tokens,
        "dataset": str(args.dataset),
        "replay_source": str(args.replay) if args.replay else None,
        "turns_planned": len(planned),
        "use_gpu": detectGpu().available,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / "config.json", config)
    print(f"\n{'=' * 68}\n{method.upper()} | {config['mode']} | context {args.context:,} | {len(planned)} turns\n{'=' * 68}", flush=True)
    print(f"Results: {output}", flush=True)

    chat = Chat(
        model_path=str(args.model),
        compression_method=METHODS[method],
        tokenLimit=args.context,
        useGpu=config["use_gpu"],
    )
    meter = MeasuredModel(chat.model, args.reply_tokens, args.eval_tokens)
    # No edits to the project's Chat class: the adapter delegates to its Llama.
    setattr(chat, "model", meter)
    archive: list[dict] = []
    raw_messages: list[Message] = []
    metrics: list[dict] = []
    compression_events = 0
    status = "completed"
    stop_reason = None
    accuracy: dict | None = None
    archive_path = output / "conversation.json"
    write_json(archive_path, {"config": config, "turns": archive})

    try:
        for turn in planned:
            turn_id = turn["id"]
            prompt = turn["prompt"]
            original_context = list(chat.messages)
            before = original_context + [Message(prompt, Sender.USER)]
            before_tokens = estimate_tokens(meter, before)
            turn_start = time.perf_counter()
            calls_start = len(meter.calls)
            meter.phase = "compression"
            row: dict[str, Any] = {
                "turn": turn_id,
                "context_before_estimated": before_tokens,
                "compressed": False,
                "status": "ok",
            }
            event: dict | None = None
            event_path: Path | None = None
            print(f"\n[{turn_id:02}/{len(planned):02}] {prompt[:100]}", flush=True)

            def on_prepared(
                context: list[Message],
                model_messages: list[ChatCompletionRequestMessage],
                compressed: bool,
            ) -> None:
                nonlocal compression_events, event, event_path
                row["context_after_estimated"] = estimate_tokens(meter, context)
                row["compressed"] = compressed
                row["preparation_seconds"] = round(time.perf_counter() - turn_start, 6)
                if compressed:
                    compression_events += 1
                    event_path = output / "summaries" / f"summary_{compression_events:03}.json"
                    event = {
                        "event": compression_events,
                        "turn": turn_id,
                        "before_estimated": before_tokens,
                        "after_estimated": row["context_after_estimated"],
                        "reclaimed_estimated": before_tokens - row["context_after_estimated"],
                        "context_before": serialize(before),
                        "context_after": serialize(context),
                        "summaries": [m.rawText for m in context if m.sender == Sender.SUMMARY],
                        "rendered_model_messages": model_messages,
                        "compression_calls": meter.calls[calls_start:],
                    }
                    write_json(event_path, event)
                    row["snapshot"] = str(event_path.relative_to(output))
                    print(
                        f"  COMPRESSED: ~{before_tokens:,} -> ~{row['context_after_estimated']:,} tokens | "
                        f"saved ~{event['reclaimed_estimated']:,} | {event_path.name}",
                        flush=True,
                    )
                meter.phase = "probe" if replay is not None else "reply"

            try:
                generated_reply = chat.send(prompt, onContextPrepared=on_prepared)
                reply = generated_reply if replay is None else replay[turn_id - 1]["assistant"]
                if replay is not None:
                    # Actual prompt tokens come from the one-token inference probe.
                    # The archived assistant is forced into history, not the probe text.
                    prompt_tokens = (chat.lastUsage or {}).get("prompt_tokens")
                    reply_tokens = len(meter.tokenize(reply.encode("utf-8"), add_bos=False))
                    row["replayed_reply_content_tokens"] = reply_tokens
                    row["replay_turn_total_estimated"] = (
                        prompt_tokens + reply_tokens if prompt_tokens is not None
                        else row.get("context_after_estimated", before_tokens) + reply_tokens
                    )
                    if row["replay_turn_total_estimated"] > args.context:
                        raise ValueError("Recorded assistant reply would exceed the context window.")
                    chat.messages[-1] = Message(reply, Sender.MODEL)
                raw_messages.extend([Message(prompt, Sender.USER), Message(reply, Sender.MODEL)])
                archive.append({"id": turn_id, "user": prompt, "assistant": reply})
                write_json(archive_path, {"config": config, "turns": archive})
                row["raw_history_estimated"] = estimate_tokens(meter, raw_messages)
                row["active_history_estimated"] = estimate_tokens(meter, chat.messages)
                row["saved_history_tokens_estimated"] = row["raw_history_estimated"] - row["active_history_estimated"]
                row["history_reduction_percent_estimated"] = percent(
                    row["saved_history_tokens_estimated"], row["raw_history_estimated"]
                )
                if args.show_replies:
                    print(f"  Assistant: {reply}", flush=True)
            except KeyboardInterrupt:
                if len(archive) < turn_id:
                    chat.messages = original_context
                row["status"] = "interrupted"
                row["error"] = "Keyboard interrupt"
                raise
            except Exception as error:
                chat.messages = original_context
                row["status"] = "context_limit" if is_context_error(error) else "error"
                row["error"] = f"{type(error).__name__}: {error}"
                status = row["status"]
                stop_reason = row["error"]
            finally:
                row["seconds"] = round(time.perf_counter() - turn_start, 6)
                row["calls"] = meter.calls[calls_start:]
                compression_calls = [c for c in row["calls"] if c["phase"] == "compression"]
                inference_calls = [c for c in row["calls"] if c["phase"] in ("reply", "probe")]
                row["compression_seconds"] = round(sum(c["seconds"] for c in compression_calls), 6)
                row["compression_prompt_tokens"] = usage_sum(compression_calls, "prompt_tokens")
                row["compression_completion_tokens"] = usage_sum(compression_calls, "completion_tokens")
                row["inference_seconds"] = round(sum(c["seconds"] for c in inference_calls), 6)
                last_call = inference_calls[-1] if inference_calls else {}
                row["usage"] = last_call.get("usage")
                row["finish_reason"] = last_call.get("finish_reason")
                if event is not None and event_path is not None:
                    event["actual_reply_or_probe_usage"] = row["usage"]
                    event["turn_status"] = row["status"]
                    write_json(event_path, event)
                metrics.append(row)
                append_jsonl(output / "metrics.jsonl", row)
                append_metrics_csv(output / "metrics.csv", row)

            usage = row["usage"] or {}
            print(
                f"  Actual {'probe' if replay is not None else 'reply'}: "
                f"prompt={fmt(usage.get('prompt_tokens'))} | completion={fmt(usage.get('completion_tokens'))} | "
                f"total={fmt(usage.get('total_tokens'))}/{args.context:,} | {row['inference_seconds']:.2f}s",
                flush=True,
            )
            if row["compression_seconds"]:
                print(
                    f"  Compression: {row['compression_seconds']:.2f}s | "
                    f"input={row['compression_prompt_tokens']:,}, output={row['compression_completion_tokens']:,}",
                    flush=True,
                )
            if row["status"] != "ok":
                print(f"  STOPPED: {stop_reason}", flush=True)
                break
            print(
                f"  Estimated stored history: ~{row['active_history_estimated']:,} / "
                f"~{row['raw_history_estimated']:,} raw | "
                f"saved ~{row['saved_history_tokens_estimated']:,} | {row['seconds']:.2f}s",
                flush=True,
            )
            if replay is None and row["finish_reason"] == "length":
                print("  Response reached its output/context limit; partial answer stored.", flush=True)
    except KeyboardInterrupt:
        status = "interrupted"
        stop_reason = "Keyboard interrupt"
        print("\nInterrupted; preserving completed turns.", flush=True)

    history_seconds = time.perf_counter() - start
    write_json(output / "final_context.json", {
        "messages": serialize(chat.messages),
        "active_tokens_estimated": estimate_tokens(meter, chat.messages),
        "raw_tokens_estimated": estimate_tokens(meter, raw_messages),
    })

    try:
        if not args.skip_accuracy and status != "interrupted":
            accuracy = evaluate(chat, meter, dataset["questions"], len(archive), output)
            write_json(output / "accuracy.json", accuracy)
    except KeyboardInterrupt:
        print("\nRecall evaluation interrupted; completed questions are in accuracy.jsonl.", flush=True)
        status = "interrupted"
        stop_reason = "Keyboard interrupt during recall"
    finally:
        all_history_calls = [call for row in metrics for call in row["calls"]]
        inference_calls = [c for c in all_history_calls if c["phase"] in ("reply", "probe")]
        compression_calls = [c for c in all_history_calls if c["phase"] == "compression"]
        recall_calls = [c for c in meter.calls if c["phase"] == "recall"]
        raw_total = estimate_tokens(meter, raw_messages)
        active_total = estimate_tokens(meter, chat.messages)
        actual_prompt_peak = max(
            (int((c.get("usage") or {}).get("prompt_tokens", 0)) for c in inference_calls),
            default=0,
        )
        actual_total_peak = max(
            (int((c.get("usage") or {}).get("total_tokens", 0)) for c in inference_calls),
            default=0,
        )
        report = {
            **config,
            "status": status,
            "stop_reason": stop_reason,
            "turns_completed": len(archive),
            "original_messages": len(raw_messages),
            "compression_events": compression_events,
            "compression_calls": len(compression_calls),
            "reply_or_probe_calls": len(inference_calls),
            "raw_history_tokens_estimated": raw_total,
            "active_history_tokens_estimated": active_total,
            "saved_history_tokens_estimated": raw_total - active_total,
            "history_reduction_percent_estimated": percent(raw_total - active_total, raw_total),
            "peak_actual_reply_or_probe_prompt_tokens": actual_prompt_peak,
            "peak_actual_reply_or_probe_total_tokens": actual_total_peak,
            "reply_or_probe_prompt_tokens_total": usage_sum(inference_calls, "prompt_tokens"),
            "reply_or_probe_completion_tokens_total": usage_sum(inference_calls, "completion_tokens"),
            "compression_prompt_tokens_total": usage_sum(compression_calls, "prompt_tokens"),
            "compression_completion_tokens_total": usage_sum(compression_calls, "completion_tokens"),
            "recall_prompt_tokens_total": usage_sum(recall_calls, "prompt_tokens"),
            "recall_completion_tokens_total": usage_sum(recall_calls, "completion_tokens"),
            "reply_or_probe_seconds": round(sum(c["seconds"] for c in inference_calls), 6),
            "compression_seconds": round(sum(c["seconds"] for c in compression_calls), 6),
            "recall_seconds": round(sum(c["seconds"] for c in recall_calls), 6),
            "history_wall_seconds_including_model_load": round(history_seconds, 6),
            "total_wall_seconds_before_model_close": round(time.perf_counter() - start, 6),
            "length_limited_live_replies": sum(
                row["status"] == "ok" and row["finish_reason"] == "length" for row in metrics
            ) if replay is None else None,
            "accuracy": None if accuracy is None else {k: v for k, v in accuracy.items() if k != "results"},
        }
        write_json(output / "report.json", report)
        meter.inner.close()

    print(f"\n{'=' * 68}\nFINAL REPORT: {method.upper()} ({status})", flush=True)
    print(f"  Turns completed:       {len(archive)}/{len(planned)}", flush=True)
    print(f"  Compression events:   {compression_events} ({len(compression_calls)} LLM compression calls)", flush=True)
    print(f"  Raw history (est.):    {raw_total:,} tokens", flush=True)
    print(f"  Active history (est.): {active_total:,} tokens", flush=True)
    print(f"  Saved (est.):          {raw_total - active_total:,} tokens", flush=True)
    print(f"  Reduction (est.):      {fmt(report['history_reduction_percent_estimated'])}%", flush=True)
    print(f"  Compression time:      {report['compression_seconds']:.2f}s", flush=True)
    print(f"  Reply/probe time:      {report['reply_or_probe_seconds']:.2f}s", flush=True)
    if accuracy is not None:
        print(f"  Recall accuracy:       {accuracy['passed']}/{accuracy['eligible']} ({fmt(accuracy['accuracy_percent'])}%)", flush=True)
        print(f"  Question coverage:     {fmt(accuracy['coverage_percent'])}% | evaluation errors: {accuracy['errors']}", flush=True)
    print(f"  Report: {output / 'report.json'}", flush=True)
    return output / "report.json"


def common_prefix_report(run_root: Path, reports: list[dict], replay: list[dict] | None) -> dict | None:
    """Compare archived-history sizes at the longest shared completed prefix."""
    if replay is None:
        return None
    usable = [
        r for r in reports
        if r.get("status") in ("completed", "context_limit") and r.get("turns_completed", 0) > 0
    ]
    if len(usable) < 2:
        return None
    prefix = min(r["turns_completed"] for r in usable)
    rows = []
    for report in usable:
        path = run_root / report["method"] / "metrics.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        completed = [r for r in records if r["status"] == "ok" and r["turn"] <= prefix]
        checkpoint = completed[-1]
        rows.append({
            "method": report["method"],
            "turns_completed": prefix,
            "raw_history_tokens_estimated": checkpoint["raw_history_estimated"],
            "active_history_tokens_estimated": checkpoint["active_history_estimated"],
            "saved_history_tokens_estimated": checkpoint["saved_history_tokens_estimated"],
            "history_reduction_percent_estimated": checkpoint["history_reduction_percent_estimated"],
            "checkpoint_actual_probe_prompt_tokens": (checkpoint["usage"] or {}).get("prompt_tokens"),
            "compression_seconds_through_prefix": round(sum(r["compression_seconds"] for r in completed), 6),
            "compression_prompt_tokens_through_prefix": sum(r["compression_prompt_tokens"] for r in completed),
            "compression_completion_tokens_through_prefix": sum(r["compression_completion_tokens"] for r in completed),
        })
    return {"common_completed_turns": prefix, "methods": rows,
            "excluded_methods": [r["method"] for r in reports if r not in usable],
            "note": "Same replay transcript prefix. History sizes are estimates; checkpoint probe prompt tokens are model-reported. Recall scores in individual reports may use different final prefixes."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Path to a local .gguf model.")
    parser.add_argument("--method", choices=[*METHODS, "both", "all"], default="summary")
    parser.add_argument("--context", type=int, default=10000, help="Llama context window size.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--reply-tokens", type=int, default=320, help="Maximum live reply tokens; 0 = remaining context.")
    parser.add_argument("--eval-tokens", type=int, default=64)
    parser.add_argument("--max-turns", type=int, help="Limit to the first N conversation turns.")
    parser.add_argument("--replay", type=Path, help="Replay an existing conversation.json using one-token inference probes.")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--show-replies", action="store_true")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model does not exist: {args.model}")
    if args.context < 128 or args.reply_tokens < 0 or args.eval_tokens < 1 or (args.max_turns is not None and args.max_turns < 1):
        parser.error("Use context >= 128, reply tokens >= 0, eval tokens >= 1, and max turns >= 1.")
    args.model = args.model.resolve()
    args.dataset = args.dataset.resolve()

    try:
        dataset = load_dataset(args.dataset)
        replay = load_replay(args.replay, dataset) if args.replay else None
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"Invalid dataset or replay: {error}")

    methods = (
        list(METHODS) if args.method == "all"
        else ["none", "summary"] if args.method == "both"
        else [args.method]
    )
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    run_root = args.output.resolve() / run_id
    reports = []
    for method in methods:
        try:
            path = run_method(args, method, dataset, replay, run_root / method)
            reports.append(json.loads(path.read_text(encoding="utf-8")))
            if reports[-1]["status"] == "interrupted":
                break
        except Exception as error:
            failure = {"method": method, "status": "error", "stop_reason": f"{type(error).__name__}: {error}"}
            reports.append(failure)
            print(f"Benchmark failed for {method}: {failure['stop_reason']}", file=sys.stderr, flush=True)

    prefix = common_prefix_report(run_root, reports, replay)
    write_json(run_root / "comparison.json", {"runs": reports, "common_replay_prefix": prefix})
    if prefix is not None:
        print(f"\nSAME HISTORY: {prefix['common_completed_turns']} completed turns", flush=True)
        for row in prefix["methods"]:
            print(f"  {row['method']:8} ~{row['active_history_tokens_estimated']:,} / "
                  f"~{row['raw_history_tokens_estimated']:,} tokens | "
                  f"saved ~{row['saved_history_tokens_estimated']:,}", flush=True)
    print(f"\nComparison: {run_root / 'comparison.json'}", flush=True)
    return 1 if any(report["status"] == "error" for report in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
