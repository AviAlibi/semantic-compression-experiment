from classes.chat import Chat
from llama_cpp import Llama
from classes.message import Message

def summaryCompression(
        model: Llama,
        messages: list[Message],
        recentMessageBias: int = 5,
        tokenThreshold: float = 0.75,
        tokenLimit: int = 4096
        ) -> list[Message]:

    # Format messages with the same chat handler and template used for generation.
    # Tokenize the formatted prompt with the model's tokenizer and special-token settings.
    # If the count is below tokenThreshold * tokenLimit, return messages unchanged.
    # Keep the core system prompt and last recentMessageBias conversation messages unchanged.
    # Select the remaining older messages, including any previous summary.
    # Ask the model to summarize those older messages.
    # Replace them with one summary message before the protected recent messages.
    # Check that the resulting prompt fits, leaving room for the model's response.
    # Return the compressed messages; on failure, report it and keep the originals.
    raise NotImplementedError("Summary compression is not implemented yet.")
