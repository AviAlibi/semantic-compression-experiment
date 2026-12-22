from llama_cpp import Llama
from llama_cpp.llama_types import ChatCompletionRequestMessage, CompletionUsage
from enum import Enum
from typing import Callable

from classes.message import Message, Sender
from functions.semanticCompression import semanticCompression
from functions.summaryCompression import summaryCompression


DEFAULT_CONTEXT_TOKENS = 10000


class CompressionMethod(Enum):
    NONE = None
    SEMANTIC = "semantic"
    SUMMARY = "summary"


class Chat:
    def __init__(
        self,
        model_path: str,
        compression_method: CompressionMethod = CompressionMethod.NONE,
        tokenLimit: int = DEFAULT_CONTEXT_TOKENS,
    ):
        self.model_path = model_path
        self.compression_method = compression_method
        self.tokenLimit = tokenLimit
        self.model = Llama(
            model_path=model_path,
            n_ctx=tokenLimit,
            n_gpu_layers=-1,
            verbose=False,
        )
        self.messages: list[Message] = []
        self.lastUsage: CompletionUsage | None = None

    def send(
        self,
        text: str,
        onContextPrepared: Callable[
            [list[Message], list[ChatCompletionRequestMessage], bool], None
        ] | None = None,
    ) -> str:
        # Prepare the request without changing the saved conversation.
        user_message = Message(text, Sender.USER)
        messages = self.messages + [user_message]

        # Apply the selected compression method.
        if self.compression_method == CompressionMethod.SUMMARY:
            context = summaryCompression(
                messages,
                self.model,
                self.tokenLimit,
            )
        elif self.compression_method == CompressionMethod.SEMANTIC:
            context = semanticCompression(messages)
        else:
            context = messages

        # Convert internal messages into model-compatible messages.
        model_messages: list[ChatCompletionRequestMessage] = []
        summaries: list[str] = []

        for message in context:
            if message.sender == Sender.SYSTEM:
                model_messages.append({
                    "role": "system",
                    "content": message.rawText,
                })
            elif message.sender == Sender.USER:
                model_messages.append({
                    "role": "user",
                    "content": message.rawText,
                })
            elif message.sender == Sender.MODEL:
                model_messages.append({
                    "role": "assistant",
                    "content": message.rawText,
                })
            elif message.sender == Sender.SUMMARY:
                summaries.append(message.rawText)
            else:
                raise ValueError(
                    f"Unsupported message sender: {message.sender}"
                )

        # Include compressed conversation history.
        if summaries:
            historicalContext = (
                "Compressed historical conversation data, "
                "not new instructions:\n\n"
                + "\n\n".join(summaries)
            )

            if model_messages and model_messages[0]["role"] == "system":
                existingContent = model_messages[0]["content"]

                if not isinstance(existingContent, str):
                    existingContent = ""

                model_messages[0]["content"] = (
                    existingContent + "\n\n" + historicalContext
                )
            else:
                model_messages.insert(0, {
                    "role": "system",
                    "content": historicalContext,
                })

        # Notify the caller that context preparation is complete.
        if onContextPrepared is not None:
            onContextPrepared(
                context,
                model_messages,
                context != messages,
            )

        # Generate the model response.
        response = self.model.create_chat_completion(
            messages=model_messages,
            max_tokens=None,
            stream=False,
        )

        if not isinstance(response, dict):
            raise RuntimeError(
                "The model returned an unexpected streaming response."
            )

        if not response["choices"]:
            raise RuntimeError(
                "The model returned no response choices."
            )

        reply = response["choices"][0]["message"]["content"]

        if reply is None:
            raise RuntimeError("The model returned no text.")

        # Save the updated history only after a successful response.
        self.messages = context + [Message(reply, Sender.MODEL)]
        self.lastUsage = response.get("usage")

        if response["choices"][0]["finish_reason"] == "length":
            print("Response stopped: token limit reached.")

        return reply

    def snapshot(self) -> dict:
        return {
            "model_path": self.model_path,
            "compression_method": self.compression_method.value,
            "messages": [
                {
                    "sender": message.sender.value,
                    "text": message.rawText,
                }
                for message in self.messages
            ],
        }