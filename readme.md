# Semantic Context Compression Experiment 
This project was built to test the concepts of using semantic references of data points rather than summaries for context storage to severely reduce the amount of tokens burned in long conversations, with the hope that the loss in data accuracy will not effect the overall use of the models outputs.

## Setup
1. py -m venv .VirtualEnvironment
2. .\.VirtualEnvironment\Scripts\python.exe -m pip install -r requirements.txt
3. .\.VirtualEnvironment\Scripts\python.exe main.py

The requirements use the official prebuilt CPU wheel for `llama-cpp-python`
when available, so a C++ compiler is not needed for that installation.
Version 0.3.36 is pinned because the 0.3.38 CPU wheel failed to initialize
on the Ryzen 7 5800X used for development.

The Tkinter window lets you select a models folder, choose a file and compression
method, and load the model. The folder is remembered between runs. Files are
listed without filtering; choose a compatible model file. Unload the model to
choose another model or compression method. The interface uses a dark theme;
the title bar and native dialogs follow the operating system's appearance.

## Conversation context

Choose `none` for uncompressed chat. Uncompressed chat passes the full
conversation history to the model until its context window is reached. The chat
and backend context are displayed side by side, and a working timer updates while
the model loads and while each response is generated. The chat shows colored
speaker labels and a progress indicator beneath the conversation.

The context panel shows the rolling summary, saved or prepared conversation,
the exact messages sent for the latest request, whether compression was applied,
and token usage after a response. Prepared context is not saved until the
response succeeds. Token usage describes the last request, not the saved context
after its response was added.

Summary compression keeps a rolling summary and protects the five latest
conversation messages when preparing a request. Older messages are summarized
with the selected model, incorporating the previous summary. A newly generated
reply remains in history until the next request, so history may temporarily
contain one more message than the protected count.

The `Chat` constructor configures the context limit, protected message count,
token threshold, and token budgets for the summary and response. With a strict
five-message cap, the count trigger already selects all compressible messages;
crossing the threshold cannot compress the protected messages. Response output
is capped by the configured response budget. If the protected context or the summary
request cannot fit within its token budget, the app reports an error without
replacing the saved history. Summary compression uses the selected model's chat
format and tokenizer; unsupported formats or formats that omit the summary
are reported explicitly.

Semantic compression remains a placeholder and raises `NotImplementedError`.
The chat's `snapshot()` returns its data as a dictionary; saving or restoring
that data is not implemented.