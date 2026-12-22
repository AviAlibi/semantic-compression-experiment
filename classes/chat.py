from llama_cpp import Llama
from llama_cpp.llama_types import ChatCompletionRequestMessage, CompletionUsage
from enum import Enum
from typing import Callable

from classes.message import Message, Sender
from functions.semanticCompression import semanticCompression
from functions.summaryCompression import modelMessages, summaryCompression

class CompressionMethod(Enum):
    NONE = None
    SEMANTIC = "semantic"
    SUMMARY = "summary"

class Chat:
    def __init__(
        self,
        model_path: str,
        compression_method: CompressionMethod = CompressionMethod.SUMMARY,
        tokenLimit: int = 4096,
        recentMessageBias: int = 5,
        tokenThreshold: float = 0.75,
        maxSummaryTokens: int = 256,
        maxResponseTokens: int = 256,
    ):
        self.model_path = model_path
        self.compression_method = compression_method
        self.tokenLimit = tokenLimit
        self.recentMessageBias = recentMessageBias
        self.tokenThreshold = tokenThreshold
        self.maxSummaryTokens = maxSummaryTokens
        self.maxResponseTokens = maxResponseTokens
        self.model = Llama(model_path=model_path, n_ctx=tokenLimit, verbose=False)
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
        if self.compression_method == CompressionMethod.SUMMARY:
            context = summaryCompression(
                model=self.model,
                messages=messages,
                recentMessageBias=self.recentMessageBias,
                tokenThreshold=self.tokenThreshold,
                tokenLimit=self.tokenLimit,
                maxSummaryTokens=self.maxSummaryTokens,
                maxResponseTokens=self.maxResponseTokens,
            )
        elif self.compression_method == CompressionMethod.SEMANTIC:
            context = semanticCompression(messages)
        else:
            context = messages

        model_messages = modelMessages(context)
        if onContextPrepared is not None:
            onContextPrepared(context, model_messages, context != messages)

        # Request a complete response rather than a stream.
        if self.compression_method == CompressionMethod.SUMMARY:
            response = self.model.create_chat_completion(
                messages=model_messages, max_tokens=self.maxResponseTokens, stream=False
            )
        else:
            response = self.model.create_chat_completion(
                messages=model_messages, stream=False
            )
        if not isinstance(response, dict):
            raise RuntimeError("The model returned an unexpected streaming response.")
        if not response["choices"]:
            raise RuntimeError("The model returned no response choices.")
        reply = response["choices"][0]["message"]["content"]
        if reply is None:
            raise RuntimeError("The model returned no text.")

        # Save the updated history only after the model responds successfully.
        if self.compression_method == CompressionMethod.SUMMARY:
            self.messages = context + [Message(reply, Sender.MODEL)]
        else:
            self.messages.append(user_message)
            self.messages.append(Message(reply, Sender.MODEL))
        self.lastUsage = response.get("usage")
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