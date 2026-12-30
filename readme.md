# Semantic Context Compression Experiment

Chat with an AI model on your own computer, and see how well it remembers a long
conversation after the older parts are compressed.

Every message you send normally makes the model reread the whole conversation,
which gets slower and uses more tokens as it grows. This project replaces older
messages with short notes, and tests how short they can get before the model starts
forgetting things.

Everything runs locally. Your conversations are never sent anywhere.

## Install

You need [Python](https://www.python.org/downloads/) 3.12 or newer, and about 5 GB
of free space for the app and a small model.

### Windows

Open PowerShell and run these one at a time:

```powershell
git clone https://github.com/AviAlibi/semantic-compression-experiment.git
cd semantic-compression-experiment
py -m venv .VirtualEnvironment
.\.VirtualEnvironment\Scripts\python.exe -m pip install -r requirements.txt
```

**Have a graphics card?** This optional step makes replies much faster on most AMD,
NVIDIA and Intel cards:

```powershell
.\.VirtualEnvironment\Scripts\python.exe -m pip install --force-reinstall --no-deps llama-cpp-python==0.3.38 --index-url https://abetlen.github.io/llama-cpp-python/whl/vulkan
```

### Mac

Open Terminal and run these one at a time:

```bash
git clone https://github.com/AviAlibi/semantic-compression-experiment.git
cd semantic-compression-experiment
python3 -m venv .VirtualEnvironment
```

On a Mac with Apple silicon (M1 or later), run this next. Skip it on an Intel Mac:

```bash
.VirtualEnvironment/bin/python -m pip install llama-cpp-python==0.3.36 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal --only-binary llama-cpp-python
```

Then, on any Mac:

```bash
.VirtualEnvironment/bin/python -m pip install -r requirements.txt
```

## Get a model

The app needs a model file ending in `.gguf`. Download one into a folder of its own,
such as `Documents/models`:

| Model | Size | Good for |
|---|---|---|
| [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf) | 2.7 GB | most computers |
| [Qwen3.5-9B](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf) | 5.7 GB | better answers, with a 12 GB graphics card |

**We use Qwen3.5-9B** for this project's benchmarks: the `Qwen3.5-9B-Q4_K_M.gguf` file
from [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF). Use the
same file if you want to compare your results with ours.

## Start chatting

Windows:

```powershell
.\.VirtualEnvironment\Scripts\python.exe main.py
```

Mac:

```bash
.VirtualEnvironment/bin/python main.py
```

Then, in the window:

1. Click **Models folder...** and choose the folder with your model. The app
   remembers it.
2. Pick your **Model**.
3. Pick a **Compression** method. `summary` is a good first choice.
4. Set **Allow GPU Utilization?** to `true` if it's available.
5. Click **Load model**, wait for it to finish, and send a message.

The chat is on one side. The other side shows what the model actually receives,
including its compressed memory.

## Compression methods

| Method | What happens to older messages | Extra model work |
|---|---|---|
| `none` | They stay as they are, until the model runs out of room | none |
| `summary` | The model turns them into a list of facts | some |
| `semantic` | The model writes the shortest notes it can, leaving out what a reader could work out | some |
| `dictionary` | Fixed rules shorten the wording, without the model | none |

Your newest messages always stay word for word.

## Settings

These are locked while a model is loaded. Click **Unload model** to change them.

| Setting | What it does |
|---|---|
| **Context tokens** | How much the model can hold at once. Older messages are compressed when this is about 80% full. |
| **Compress every X messages** | Also compresses after this many of your messages. `0` waits until the space fills up. |
| **Max response tokens** | The longest reply allowed. If a reply is cut off, the app offers to continue it. |
| **Allow GPU Utilization?** | Uses your graphics card. If it can't be used, the app says why. |

## How it works

![Flow from sending a message, through compression when it is due, to the saved reply, and the benchmark that uses the same steps](documentation/app-flow.svg)

If anything fails along the way, your saved conversation stays as it was.

## Test the methods

The benchmark has the same long conversation with a model, then asks 40 questions to
see what it remembers. It asks for each setting, and pressing Enter accepts the
suggested value.

```powershell
.\.VirtualEnvironment\Scripts\python.exe benchmark.py
```

To run every method with the default settings, choosing only the model:

```powershell
.\.VirtualEnvironment\Scripts\python.exe runAllBenchmarks.py
```

When it finishes, compare up to five runs side by side:

```powershell
.\.VirtualEnvironment\Scripts\python.exe comparison.py
```

On a Mac, use `.VirtualEnvironment/bin/python` instead. A run can take 20 minutes or
more, so close games and other heavy programs first. The
[benchmark guide](benchmarks/README.md) covers every option and how to compare the
methods fairly.

## If something goes wrong

| Problem | Try this |
|---|---|
| `py` or `python3` isn't found | Install Python, then open a new terminal. |
| `git` isn't found | Install [Git](https://git-scm.com/downloads), or use **Code > Download ZIP** on GitHub. |
| "No module named tkinter" | Reinstall Python from [python.org](https://www.python.org/downloads/), which includes it. |
| The install tries to compile something and fails on a Mac | Run `xcode-select --install`, then try again. |
| The GPU setting stays `false` | Do the optional graphics card step. Intel Macs always use the CPU, because their GPUs produce garbled text. |
| The model won't load | Use a smaller model or fewer context tokens, and check that the file ends in `.gguf` and isn't an `mmproj` file. |
| Replies turn into nonsense in long chats | Lower **Context tokens**, or try another model. |

## Find your way around the code

| Path | What's there |
|---|---|
| `main.py` | Opens the chat window |
| `classes/chat.py` | Runs the conversation and decides when to compress |
| `classes/chatWindow.py` | The window itself |
| `functions/summaryCompression.py` | The `summary` method, and the steps `semantic` shares with it |
| `functions/semanticCompression.py` | The prompt and settings for `semantic` |
| `functions/dictionaryCompression.py` | The `dictionary` method |
| `functions/semanticDictionary.py` | The symbols and wording rules, meant to be edited |
| `benchmark.py`, `runAllBenchmarks.py`, `comparison.py` | Run benchmarks and compare the results |
| `benchmarks/` | The test conversation, questions, scoring and saved results |
| `documentation/` | The diagram above, [how the benchmark works](documentation/benchmarking.md), and [findings from earlier versions](documentation/context-compression-findings.md) |

To check your changes without a model:

```powershell
.\.VirtualEnvironment\Scripts\python.exe -m unittest discover -s benchmarks/tests -t .
```
