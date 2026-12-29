# Semantic Context Compression Experiment 
This project was built to test the concepts of using semantic references of data points rather than summaries for context storage to severely reduce the amount of tokens burned in long conversations, with the hope that the loss in data accuracy will not effect the overall use of the models outputs.

## Setup
### Windows
```powershell
py -m venv .VirtualEnvironment
.\.VirtualEnvironment\Scripts\python.exe -m pip install -r requirements.txt
.\.VirtualEnvironment\Scripts\python.exe main.py
```

### macOS
```bash
python3 -m venv .VirtualEnvironment
.VirtualEnvironment/bin/python -m pip install -r requirements.txt
.VirtualEnvironment/bin/python main.py
```

Python must include Tkinter. If a compatible prebuilt wheel is unavailable,
installing `llama-cpp-python` may require Xcode command-line tools
(`xcode-select --install`). Select a GGUF model available on your Mac.

The requirements use the official prebuilt CPU wheel for `llama-cpp-python`
when available, so a C++ compiler is not needed for that installation.
Version 0.3.36 is pinned because the 0.3.38 CPU wheel failed to initialize
on the Ryzen 7 5800X used for development.

The Tkinter window lets you select a models folder, choose a file, compression
method, and context token limit, and load the model. The limit defaults to
10,000 tokens and can be changed before loading; unload the model to change it.
The backend panel shows the actual context size and the requested size if the
runtime adjusts it. The folder is remembered between runs. Files are
listed without filtering; choose a compatible model file. Unload the model to
choose another model or compression method. The interface uses a dark theme;
the title bar and native dialogs follow the operating system's appearance.

**Allow GPU Utilization?** defaults to `false`, which runs the model on the CPU.
It can be changed only when a usable GPU is found; otherwise it stays `false`
and the reason is shown beside it. Intel Macs always use the CPU because
llama.cpp's Metal backend produces garbled text on their AMD GPUs.

**Max response tokens** caps each reply. Choose a preset, type a number, or use
`unlimited` to allow all remaining context. If a reply is cut off, the chat asks
whether to keep generating; the reply then resumes where it stopped. Both settings are locked while a
model is loaded.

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
The panel displays its fields before a model is loaded, with placeholders until
the corresponding information is available.

Choose `summary` to compress as you chat: near 80% of the context limit, older
messages are replaced with a summary and recent ones stay as they are. This
repeats, updating the same summary, whenever the context fills up again.

Choose `semantic` to store older messages as shorthand instead. A dictionary
turns phrases into symbols and drops filler words, so "David is migrating the
psql database in prod to a mongodb instance" becomes "David migrating psql
database in prod -> mongodb instance". It uses no model calls, so it is instant.
Your messages are kept in full as shorthand; older replies keep only their start.
The model reads the shorthand using a short legend, and the context panel also
shows it read back as words. Edit `functions/semanticDictionary.py` to change it.

The chat's `snapshot()` returns its data as a dictionary; saving or restoring
that data is not implemented.