from __future__ import annotations

from benchmarks.baseline import BenchmarkCase
from runtime import Message, ModelRuntime


FILLER = "The team reviewed the schedule, discussed details, and noted another routine update. "


def input_token_count(runtime: ModelRuntime, messages: list[Message]) -> int:
    prompt = runtime.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if not isinstance(prompt, str):
        raise TypeError("The tokenizer did not return a text chat prompt")
    return int(runtime.tokenizer(prompt, return_tensors="pt").input_ids.shape[1])


def build_scaled_case(
    runtime: ModelRuntime, case: BenchmarkCase, target_tokens: int, position: str,
) -> tuple[BenchmarkCase, int]:
    context_limit = getattr(runtime.model.config, "max_position_embeddings", None)
    if not isinstance(context_limit, int) or isinstance(context_limit, bool) or context_limit <= 0:
        raise ValueError("The model does not report a usable context window")
    if target_tokens <= 0 or target_tokens + runtime.config.max_new_tokens > context_limit:
        raise ValueError(
            f"Target input {target_tokens} plus output reserve {runtime.config.max_new_tokens} "
            f"exceeds the model context window of {context_limit} or is not positive"
        )
    if position not in ("beginning", "middle", "end", "multiple"):
        raise ValueError(f"Unknown fact position: {position}")
    fact = [*case["initial_context"], *case["messages"]]

    def candidate(repetitions: int) -> tuple[list[Message], int]:
        left = repetitions if position == "end" else repetitions // 2 if position == "middle" else 0
        right = repetitions - left
        before: list[Message] = ([{"role": "user", "content": FILLER * left},
                                  {"role": "assistant", "content": "Noted."}] if left else [])
        after: list[Message] = ([{"role": "user", "content": FILLER * right},
                                 {"role": "assistant", "content": "Noted."}] if right else [])
        context = [*before, *fact, *after]
        if position == "multiple":
            context.extend(fact)
        messages: list[Message] = [
            {"role": "system", "content": runtime.config.system_prompt},
            *context,
            {"role": "user", "content": case["question"]},
        ]
        return context, input_token_count(runtime, messages)

    best_context, best_count = candidate(0)
    if best_count > target_tokens:
        raise ValueError(f"The minimum scenario needs {best_count} input tokens, more than target {target_tokens}")
    low, high = 0, 1
    while candidate(high)[1] <= target_tokens:
        if high >= target_tokens * 4:
            raise ValueError("Could not construct a context at the requested token size")
        low, high = high, high * 2
    while low <= high:
        middle = (low + high) // 2
        context, count = candidate(middle)
        if count <= target_tokens:
            if count > best_count:
                best_context, best_count = context, count
            low = middle + 1
        else:
            high = middle - 1
    return {**case, "initial_context": [], "messages": best_context}, best_count
