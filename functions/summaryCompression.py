import json

from llama_cpp import Llama, llama_chat_format
from llama_cpp.llama_types import ChatCompletionRequestMessage

from classes.message import Message, Sender


SUMMARY_LABEL = "Previous conversation summary:"


def modelMessages(messages: list[Message]) -> list[ChatCompletionRequestMessage]:
    system_messages = [
        message.rawText for message in messages if message.sender == Sender.SYSTEM
    ]
    summaries = [message.rawText for message in messages if message.sender == Sender.SUMMARY]
    if len(summaries) > 1:
        raise ValueError("A conversation can have only one rolling summary.")
    if summaries:
        system_messages.append(f"{SUMMARY_LABEL}\n{summaries[0]}")

    result: list[ChatCompletionRequestMessage] = []
    if system_messages:
        result.append({"role": "system", "content": "\n\n".join(system_messages)})
    for message in messages:
        if message.sender == Sender.USER:
            result.append({"role": "user", "content": message.rawText})
        elif message.sender == Sender.MODEL:
            result.append({"role": "assistant", "content": message.rawText})
        elif message.sender not in (Sender.SYSTEM, Sender.SUMMARY):
            raise ValueError(f"Unsupported message sender: {message.sender}")
    return result


def promptTokenCount(model: Llama, messages: list[Message]) -> int:
    model_messages = modelMessages(messages)
    if model.chat_handler is not None:
        raise ValueError("Token counting does not support a custom chat handler.")

    formatters = {
        "llama-2": llama_chat_format.format_llama2,
        "llama-3": llama_chat_format.format_llama3,
        "chatml": llama_chat_format.format_chatml,
        "mistral-instruct": llama_chat_format.format_mistral_instruct,
    }
    if model.chat_format == "chat_template.default":
        eos_id = model.token_eos()
        bos_id = model.token_bos()
        # Match the token text used by llama-cpp-python's own chat formatter.
        formatter = llama_chat_format.Jinja2ChatFormatter(
            template=model.metadata["tokenizer.chat_template"],
            eos_token=model._model.token_get_text(eos_id) if eos_id != -1 else "",
            bos_token=model._model.token_get_text(bos_id) if bos_id != -1 else "",
            stop_token_ids=[eos_id],
        )
    elif model.chat_format in formatters:
        formatter = formatters[model.chat_format]
    else:
        raise ValueError(
            f"Token counting does not support chat format: {model.chat_format}"
        )

    formatted = formatter(messages=model_messages)
    if any(
        message.sender == Sender.SUMMARY for message in messages
    ):
        without_summary = [
            message for message in messages if message.sender != Sender.SUMMARY
        ]
        if (
            SUMMARY_LABEL not in formatted.prompt
            or formatted.prompt == formatter(messages=modelMessages(without_summary)).prompt
        ):
            raise ValueError(
                "The model's chat format does not include the rolling summary."
            )
    for message in messages:
        if (
            message.sender == Sender.SYSTEM
            and message.rawText.strip()
            and message.rawText.strip() not in formatted.prompt
        ):
            raise ValueError("The model's chat format does not include the system prompt.")
    return len(
        model.tokenize(
            formatted.prompt.encode("utf-8"),
            add_bos=not formatted.added_special,
            special=True,
        )
    )


def summaryCompression(
        model: Llama,
        messages: list[Message],
        recentMessageBias: int = 5,
        tokenThreshold: float = 0.75,
        tokenLimit: int = 4096,
        maxSummaryTokens: int = 256,
        maxResponseTokens: int = 256,
        ) -> list[Message]:
    if recentMessageBias < 1:
        raise ValueError("recentMessageBias must be at least 1.")
    if not 0 < tokenThreshold <= 1:
        raise ValueError("tokenThreshold must be greater than 0 and at most 1.")
    if tokenLimit < 1 or maxSummaryTokens < 1 or maxResponseTokens < 1:
        raise ValueError("Token limits must be positive.")
    if tokenLimit > model.n_ctx():
        raise ValueError("tokenLimit exceeds the model's configured context window.")

    prompt_tokens = promptTokenCount(model, messages)
    systems = [message for message in messages if message.sender == Sender.SYSTEM]
    summaries = [message for message in messages if message.sender == Sender.SUMMARY]
    conversation = [
        message for message in messages if message.sender in (Sender.USER, Sender.MODEL)
    ]
    older = conversation[:-recentMessageBias]
    recent = conversation[-recentMessageBias:]

    needs_compression = (
        len(conversation) > recentMessageBias
        or prompt_tokens >= tokenThreshold * tokenLimit
    )
    if needs_compression and older:
        source = [
            {"role": message.sender.value, "content": message.rawText}
            for message in summaries + older
        ]
        instruction = (
            "Update the conversation summary using the previous summary and older messages below. "
            "Preserve important facts, decisions, preferences, and unresolved questions. "
            "Do not invent details. Return only the updated summary.\n\n"
            + json.dumps(source, ensure_ascii=False)
        )
        summary_request = [Message(instruction, Sender.USER)]
        if promptTokenCount(model, summary_request) + maxSummaryTokens > tokenLimit:
            raise ValueError(
                "The messages to summarize exceed the model's context window."
            )

        response = model.create_chat_completion(
            messages=modelMessages(summary_request),
            max_tokens=maxSummaryTokens,
            stream=False,
        )
        if not isinstance(response, dict) or not response["choices"]:
            raise RuntimeError("The model returned no summary.")
        summary = response["choices"][0]["message"]["content"]
        if not isinstance(summary, str) or not summary.strip():
            raise RuntimeError("The model returned an empty summary.")
        if response["choices"][0]["finish_reason"] == "length":
            raise RuntimeError("The summary reached its token limit before completion.")
        messages = systems + [Message(summary.strip(), Sender.SUMMARY)] + recent
        prompt_tokens = promptTokenCount(model, messages)

    if prompt_tokens + maxResponseTokens > tokenLimit:
        raise ValueError(
            "The protected messages and summary leave too little room for a response."
        )
    return messages
