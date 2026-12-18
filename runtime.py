from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, Lock
from time import perf_counter
from typing import Callable, Protocol, TypedDict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList, TextStreamer


DEFAULT_SYSTEM_PROMPT = "You are a helpful, concise assistant."
MAX_OUTPUT_TOKENS = 32768


class Message(TypedDict):
    role: str
    content: str


@dataclass(frozen=True)
class ModelConfig:
    model_path: Path = Path("models") / "qwen3"
    max_new_tokens: int = 4096
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.8
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


@dataclass(frozen=True)
class TurnMetrics:
    input_tokens: int
    output_tokens: int
    total_seconds: float
    generation_seconds: float
    time_to_first_token_seconds: float | None
    hit_token_limit: bool = False
    hit_context_limit: bool = False

    @property
    def tokens_per_second(self) -> float | None:
        if self.output_tokens == 0 or self.generation_seconds <= 0:
            return None
        return self.output_tokens / self.generation_seconds

    def to_dict(self) -> dict:
        return {**asdict(self), "tokens_per_second": self.tokens_per_second}


@dataclass(frozen=True)
class TurnResult:
    response: str
    metrics: TurnMetrics
    thinking: str = ""


class InferenceRuntime(Protocol):
    @property
    def config(self) -> ModelConfig: ...

    @property
    def load_seconds(self) -> float: ...

    def generate(
        self, messages: list[Message], cancel_event: Event | None = None, *,
        max_new_tokens: int | None = None, enable_thinking: bool = False,
        on_text: Callable[[str], None] | None = None, no_output_limit: bool = False,
    ) -> TurnResult: ...


class GenerationCancelled(Exception):
    pass


def split_model_output(text: str, enable_thinking: bool) -> tuple[str, str]:
    if not enable_thinking:
        return "", text.strip()
    text = text.lstrip()
    opening = "<think>"
    if opening.startswith(text):
        return "", ""
    if not text.startswith(opening):
        return "", text.strip()
    thinking, separator, answer = text[len(opening):].partition("</think>")
    return thinking.strip(), answer.strip() if separator else ""


def reached_token_limit(
    generated: torch.Tensor, limit: int, eos_token_id: int | list[int] | None
) -> bool:
    if generated.numel() < limit:
        return False
    end_tokens = [eos_token_id] if isinstance(eos_token_id, int) else eos_token_id or []
    return int(generated[-1].item()) not in end_tokens


def resolve_output_limit(
    requested: int, input_tokens: int, context_limit: int | None, no_output_limit: bool,
) -> int:
    if no_output_limit:
        if not isinstance(context_limit, int) or isinstance(context_limit, bool) or context_limit <= 0:
            raise ValueError("This model does not report a usable context window; choose an output token limit")
        remaining = context_limit - input_tokens
        if remaining <= 0:
            raise ValueError("The conversation fills the model's context window; start a new chat")
        return remaining
    if not 1 <= requested <= MAX_OUTPUT_TOKENS:
        raise ValueError(f"Output token limit must be between 1 and {MAX_OUTPUT_TOKENS}")
    if isinstance(context_limit, int) and input_tokens + requested > context_limit:
        raise ValueError(f"Input and output limit exceed the model's {context_limit}-token context window")
    return requested


class CancelStoppingCriteria(StoppingCriteria):
    def __init__(self, event: Event) -> None:
        self.event = event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: object) -> torch.BoolTensor:
        return torch.full((input_ids.shape[0],), self.event.is_set(), dtype=torch.bool, device=input_ids.device)


class GenerationStreamer(TextStreamer):
    def __init__(self, tokenizer, on_text: Callable[[str], None] | None) -> None:
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.first_token_time: float | None = None
        self._prompt_seen = False
        self.on_text = on_text

    def put(self, value: torch.Tensor) -> None:
        if not self._prompt_seen:
            self._prompt_seen = True
        elif self.first_token_time is None and value.numel() > 0:
            self.first_token_time = perf_counter()
        super().put(value)

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        if self.on_text is not None and text:
            self.on_text(text)


class ModelRuntime:
    def __init__(self, config: ModelConfig) -> None:
        if config.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if not config.model_path.is_dir():
            raise FileNotFoundError(f"Model directory not found: {config.model_path}")
        self.config = config
        self._lock = Lock()
        start = perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_path, local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_path, dtype=torch.float32, device_map="cpu",
            local_files_only=True,
        )
        self.model.eval()
        self.load_seconds = perf_counter() - start

    def generate(
        self, messages: list[Message], cancel_event: Event | None = None, *,
        max_new_tokens: int | None = None, enable_thinking: bool = False,
        on_text: Callable[[str], None] | None = None, no_output_limit: bool = False,
    ) -> TurnResult:
        requested = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
            start = perf_counter()
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            if not isinstance(prompt, str):
                raise TypeError("The tokenizer did not return a text chat prompt")
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            input_tokens = int(inputs.input_ids.shape[1])
            context_limit = getattr(self.model.config, "max_position_embeddings", None)
            limit = resolve_output_limit(requested, input_tokens, context_limit, no_output_limit)
            timer = GenerationStreamer(self.tokenizer, on_text)
            options = {
                "max_new_tokens": limit,
                "do_sample": self.config.do_sample,
                "return_dict_in_generate": False,
                "streamer": timer,
            }
            if self.config.do_sample:
                options.update(
                    temperature=self.config.temperature, top_p=self.config.top_p
                )
            if cancel_event is not None:
                options["stopping_criteria"] = StoppingCriteriaList([CancelStoppingCriteria(cancel_event)])
                if cancel_event.is_set():
                    raise GenerationCancelled()
            generation_start = perf_counter()
            with torch.inference_mode():
                # Transformers' generation protocol does not match its auto-model type.
                output = self.model.generate(**inputs, **options)  # pyright: ignore[reportAttributeAccessIssue]
            generation_end = perf_counter()
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
            if not isinstance(output, torch.Tensor):
                raise TypeError("Expected generation to return token IDs")
            generated = output[0, input_tokens:]
            decoded = self.tokenizer.decode(
                generated, skip_special_tokens=True
            ).strip()
            thinking, response = split_model_output(decoded, enable_thinking)
            end = perf_counter()
            first = timer.first_token_time
            hit_limit = reached_token_limit(
                generated, limit, self.model.generation_config.eos_token_id,
            )
            return TurnResult(
                response=response,
                metrics=TurnMetrics(
                    input_tokens=input_tokens,
                    output_tokens=int(generated.numel()),
                    total_seconds=end - start,
                    generation_seconds=generation_end - generation_start,
                    time_to_first_token_seconds=(
                        first - generation_start if first is not None else None
                    ),
                    hit_token_limit=hit_limit,
                    hit_context_limit=hit_limit and no_output_limit,
                ),
                thinking=thinking,
            )


class Conversation:
    def __init__(self, runtime: InferenceRuntime) -> None:
        self.runtime = runtime
        self.messages: list[Message] = [
            {"role": "system", "content": runtime.config.system_prompt}
        ]
        self.turns: list[TurnResult] = []
        self._lock = Lock()

    def send(self, text: str) -> TurnResult:
        if not text.strip():
            raise ValueError("Message cannot be empty")
        with self._lock:
            user: Message = {"role": "user", "content": text}
            result = self.runtime.generate([*self.messages, user])
            self.messages.extend(
                [user, {"role": "assistant", "content": result.response}]
            )
            self.turns.append(result)
            return result

    def statistics(self) -> list[dict]:
        total_input = 0
        total_output = 0
        result = []
        for index, turn in enumerate(self.turns, 1):
            total_input += turn.metrics.input_tokens
            total_output += turn.metrics.output_tokens
            result.append({
                "turn": index,
                **turn.metrics.to_dict(),
                "cumulative_input_tokens": total_input,
                "cumulative_output_tokens": total_output,
            })
        return result
