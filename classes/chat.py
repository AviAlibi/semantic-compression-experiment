from llama_cpp import Llama
from llama_cpp.llama_chat_format import Jinja2ChatFormatter
from llama_cpp.llama_types import ChatCompletionRequestMessage, CompletionUsage
from enum import Enum
from typing import Callable

from classes.message import Message, Sender
from functions.dictionaryCompression import dictionaryCompression
from functions.semanticCompression import semanticCompression
from functions.summaryCompression import summaryCompression
from functions.terminal import value


DEFAULT_CONTEXT_TOKENS = 10000
# Fewest free tokens worth continuing a cut-off reply for.
MINIMUM_ROOM = 32


class CompressionMethod(Enum):
    """How older messages are shortened. Each has its own file in functions/."""
    NONE = None
    SEMANTIC = "semantic"
    DICTIONARY = "dictionary"
    SUMMARY = "summary"


class Chat:
    """A loaded model and the conversation with it.

    send() compresses older messages if it is time to, asks the model for a reply,
    and saves the result only if every step worked.

    self.messages is the saved conversation: any compressed memory first, then the
    recent messages word for word.
    """
    def __init__(
        self,
        model_path: str,
        compression_method: CompressionMethod = CompressionMethod.NONE,
        tokenLimit: int = DEFAULT_CONTEXT_TOKENS,
        useGpu: bool = False,
        maxResponseTokens: int | None = None,
        compressEvery: int = 0,
    ):
        self.model_path = model_path
        self.compression_method = compression_method
        self.tokenLimit = tokenLimit
        self.useGpu = useGpu
        # User messages between compressions; 0 compresses by size only.
        self.compressEvery = compressEvery
        # None allows a response to use all remaining context.
        self.maxResponseTokens = maxResponseTokens
        self.model = Llama(
            model_path=model_path,
            n_ctx=tokenLimit,
            n_gpu_layers=-1 if useGpu else 0,
            # Zero GPU layers alone can still leave some work on the GPU.
            offload_kqv=useGpu,
            op_offload=useGpu,
            verbose=False,
        )
        self.messages: list[Message] = []
        self.lastUsage: CompletionUsage | None = None
        self.lastResponseTruncated = False
        # Optional; told what is happening while a request is processed.
        self.onStatus: Callable[[str], None] | None = None

    @staticmethod
    def buildModelMessages(
        context: list[Message],
    ) -> list[ChatCompletionRequestMessage]:
        """Convert the conversation into the format the model expects.

        Compressed memory is added to the system message, so that the model treats
        it as background rather than as something the user just said.
        """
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

        return model_messages

    def compress(self, messages: list[Message]) -> list[Message]:
        """Apply the selected compression method, if the context needs it."""
        if self.compression_method == CompressionMethod.SUMMARY:
            return summaryCompression(
                messages, self.model, self.tokenLimit, onStatus=self.onStatus,
                everyMessages=self.compressEvery,
            )
        if self.compression_method == CompressionMethod.SEMANTIC:
            return semanticCompression(
                messages, self.model, self.tokenLimit, onStatus=self.onStatus,
                everyMessages=self.compressEvery,
            )
        if self.compression_method == CompressionMethod.DICTIONARY:
            return dictionaryCompression(
                messages, self.model, self.tokenLimit,
                everyMessages=self.compressEvery,
            )
        return messages

    def send(
        self,
        text: str,
        onContextPrepared: Callable[
            [list[Message], list[ChatCompletionRequestMessage], bool], None
        ] | None = None,
    ) -> str:
        """Send a message and return the reply.

        onContextPrepared is called just before the model starts, with the
        conversation, the exact request, and whether it was compressed.
        """
        # Prepare the request without changing the saved conversation.
        user_message = Message(text, Sender.USER)
        messages = self.messages + [user_message]

        context = self.compress(messages)

        model_messages = self.buildModelMessages(context)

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
            max_tokens=self.maxResponseTokens,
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

        self.lastResponseTruncated = (
            response["choices"][0]["finish_reason"] == "length"
        )

        if self.lastResponseTruncated:
            print(value("Response stopped: token limit reached."))

        return reply

    def canContinue(self) -> bool:
        """Whether the last reply was cut off and there is room to resume it."""
        if not self.lastResponseTruncated:
            return False
        # Compression can free up space; otherwise it must exist already.
        return (
            self.compression_method != CompressionMethod.NONE
            or self.lastUsage is None
            or self.model.n_ctx() - self.lastUsage["total_tokens"] >= MINIMUM_ROOM
        )

    def continueReply(self) -> str:
        """Resume the last reply where it was cut off; returns the new text."""
        if not self.lastResponseTruncated:
            raise RuntimeError("The last reply was not cut off.")

        # The unfinished reply also uses context, so compress if needed.
        messages = self.compress(self.messages)

        partial = messages[-1].rawText

        # Format the conversation up to the reply, then add the unfinished text
        # so the model carries on from it instead of starting a new reply.
        template = self.model.metadata.get("tokenizer.chat_template")

        if template is None:
            raise RuntimeError(
                "This model has no chat template, so replies cannot be continued."
            )

        bos, eos = (
            self.model.detokenize([token], special=True).decode("utf-8")
            if token != -1 else ""
            for token in (self.model.token_bos(), self.model.token_eos())
        )
        formatted = Jinja2ChatFormatter(
            template=template, eos_token=eos, bos_token=bos,
        )(messages=self.buildModelMessages(messages[:-1]))

        prompt = self.model.tokenize(
            (formatted.prompt + partial).encode("utf-8"),
            add_bos=not formatted.added_special,
            special=True,
        )
        room = self.model.n_ctx() - len(prompt)

        if room < MINIMUM_ROOM:
            raise RuntimeError(
                "There is no room left in the context to continue this reply."
            )

        if self.onStatus is not None:
            self.onStatus("Continuing reply")

        response = self.model.create_completion(
            prompt=prompt,
            max_tokens=min(self.maxResponseTokens or room, room),
            # The defaults of create_chat_completion, to match the first part.
            temperature=0.2,
            top_p=0.95,
            repeat_penalty=1.0,
            stop=formatted.stop,
            stream=False,
        )

        if not isinstance(response, dict) or not response["choices"]:
            raise RuntimeError("The model returned no text.")

        text = response["choices"][0]["text"]

        # Save the longer reply only after a successful response.
        self.messages = messages[:-1] + [Message(partial + text, Sender.MODEL)]
        self.lastUsage = response.get("usage")
        self.lastResponseTruncated = (
            response["choices"][0]["finish_reason"] == "length"
        )

        return text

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
