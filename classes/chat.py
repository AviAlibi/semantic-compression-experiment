from llama_cpp import Llama
from llama_cpp.llama_types import ChatCompletionRequestMessage
from enum import Enum

from classes.message import Message, Sender
from functions.semanticCompression import semanticCompression
from functions.summaryCompression import summaryCompression

class CompressionMethod(Enum):
    NONE = None
    SEMANTIC = "semantic"
    SUMMARY = "summary"

class Chat:
    def __init__(self, model_path: str, compression_method: CompressionMethod = CompressionMethod.SUMMARY, tokenLimit: int = 4096):
        self.model_path = model_path
        self.compression_method = compression_method
        self.tokenLimit = tokenLimit
        self.model = Llama(model_path=model_path, n_ctx=tokenLimit, verbose=False)
        self.messages: list[Message] = []

    def send(self, text: str) -> str:
        # Prepare the request without changing the saved conversation.
        user_message = Message(text, Sender.USER)
        messages = self.messages + [user_message]
        if self.compression_method == CompressionMethod.SUMMARY:
            context = summaryCompression(model=self.model, messages=messages, tokenLimit=self.tokenLimit)
        elif self.compression_method == CompressionMethod.SEMANTIC:
            context = semanticCompression(messages)
        else:
            context = messages

        model_messages: list[ChatCompletionRequestMessage] = []
        for message in context:
            if message.sender == Sender.USER:
                model_messages.append({"role": "user", "content": message.rawText})
            elif message.sender == Sender.MODEL:
                model_messages.append({"role": "assistant", "content": message.rawText})
            else:
                raise ValueError(f"Unsupported message sender: {message.sender}")

        # Request a complete response rather than a stream.
        response = self.model.create_chat_completion(messages=model_messages, stream=False)
        if not isinstance(response, dict):
            raise RuntimeError("The model returned an unexpected streaming response.")
        if not response["choices"]:
            raise RuntimeError("The model returned no response choices.")
        reply = response["choices"][0]["message"]["content"]
        if reply is None:
            raise RuntimeError("The model returned no text.")

        # Save both messages only after the model responds successfully.
        self.messages.append(user_message)
        self.messages.append(Message(reply, Sender.MODEL))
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