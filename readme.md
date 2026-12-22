# Semantic Context Compression Experiment 
This project was built to test the concepts of using semantic references of data points rather than summaries for context storage to severely reduce the amount of tokens burned in long conversations, with the hope that the loss in data accuracy will not effect the overall use of the models outputs.

## Setup
1. py -m venv .VirtualEnvironment
2. py -m pip install -r requirements.txt
3. py main.py

The requirements use the official prebuilt CPU wheel for `llama-cpp-python`
when available, so a C++ compiler is not needed for that installation.
Version 0.3.36 is pinned because the 0.3.38 CPU wheel failed to initialize
on the Ryzen 7 5800X used for development.

After confirming a models folder, `getModels` returns its file names unchanged,
including their `.gguf` extensions. Choose a file by number to get its full
path. The app does not filter or load the files.

## Conversation context

After selecting a model, choose `none` for uncompressed chat, then enter messages
in the terminal. Type `exit` or `quit` to stop. Uncompressed chat passes the full
conversation history to the model until its context window is reached. A
working timer updates while the model loads and while each response is generated.

Summary and semantic compression are placeholders and raise
`NotImplementedError`. The chat's `snapshot()` returns its data as a dictionary;
saving or restoring that data is not implemented.