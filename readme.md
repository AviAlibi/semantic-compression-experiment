# Context Lab

A local CPU baseline for experimenting with conversation context and token use. This milestone uses full natural-language history; it does **not** implement semantic compression or fine-tuning.

## Setup on Windows

From the project directory, create the virtual environment if it does not already exist:

```powershell
py -m venv .VirtualEnvironment
```

Activate it in PowerShell:

```powershell
.\.VirtualEnvironment\Scripts\Activate.ps1
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try again. This change only affects the current PowerShell session.

With the environment active, install the dependencies and download the model:

```powershell
py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
py -m pip install -r requirements.txt
hf download Qwen/Qwen3-0.6B --local-dir models\qwen3
```

Skip the download if the model is already in `models\qwen3`. After updating the project, rerun `py -m pip install -r requirements.txt` to install any new dependencies. Downloading requires internet access; inference uses local files only. The current setup has been tested with Python 3.14; Python 3.12 is recommended by the research specification.

Activate `.VirtualEnvironment` whenever you open a new terminal. All commands below assume it is active and that you are in the project directory.

## Browser chat

```powershell
py main.py
```

After the model loads, the app opens in your browser. If it does not, visit `http://127.0.0.1:8000`. Write Markdown in the composer; press Enter to send or Shift+Enter for a new line. The sidebar displays usage and a graph. **New chat** clears the current session. Stop the server with Ctrl+C. To avoid opening a browser automatically, add `--no-browser`.

Starting browser chat with `main.py` stops your older browser instances from this project, including ones on other ports, to avoid stale servers. This interrupts any response and clears their in-memory conversations. Other users' processes, terminal chats, and unrelated processes are left running. If another process occupies the chosen port, stop it yourself or choose another port with `--port`.

Submitted messages appear immediately with an elapsed-time indicator. You can draft the next message while the model works, but sending waits until the current response finishes or you cancel it. Cancellation stops generation at the next token boundary; cancelled messages and partial responses are not added to conversation history or statistics.

Use **Generation settings** in the sidebar to choose an output token limit (1–32768) and enable **Show thinking** for the next message. The model's generated thinking and answer appear as they are generated; thinking is not a guaranteed view into the model's actual reasoning. Thinking tokens count toward the output limit and can increase latency. If the limit is reached before thinking finishes, there may be no final answer; increase the limit and try again. Settings apply to subsequent messages and reset when the page is reloaded. Completed thinking is available in the conversation but is not included in later model context.

Select **No output cap** to remove the user-set reply limit. Generation can still end naturally, be cancelled, or reach the model's context window; input and output share that window. Qwen3's configured window is 40,960 tokens. Long generations can consume substantial memory and time, and may fail if the machine runs out of resources. If a model does not report its context size, this option reports an error instead of guessing.

The server listens only on localhost. All browser tabs connected to the same server share its in-memory conversation; restarting it clears the conversation. The terminal runs in a separate process and does not share state. Do not expose the server to an untrusted network.

## Terminal chat

```powershell
py main.py --terminal
```

Enter a single line of Markdown per message. Type `/stats` to display the token-growth chart or `exit` to quit. Both interfaces accept `--model` for a local model directory and `--max-new-tokens` to limit response length; browser chat also accepts `--port`. The default output limit is 4096 tokens; responses that hit the limit without an end token are marked as potentially incomplete. You can set a different limit, for example `py main.py --max-new-tokens 512`. Long responses can take several minutes on CPU. Thinking is off by default, and inference uses sampling. The existing `web.py` and `chat.py` commands also remain available.

## Metrics

- **Input per turn:** the actual number of token IDs passed to the model after applying the chat template, including the system message, conversation history, current user message, and template tokens.
- **Output per turn:** newly generated token IDs, including generated special tokens. This may exceed the number of visible tokens.
- **Cumulative input/output:** sums of the respective per-turn counts. Cumulative input counts earlier history again each time it is resent; it is not the current context size. These are token counts, not monetary charges.
- **Generation speed:** generated token count divided by time spent inside `generate`, including prompt processing. It is not a steady-state decoding-only rate.
- **Time to first token:** time from starting `generate` until its first generated token is received by the timing streamer. **Total latency** includes prompt formatting, tokenization, generation, and decoding, but not model loading or time waiting for the runtime lock.

The graph compares input tokens for each request with cumulative input and cumulative output over conversation turns. These quantities have different meanings even though they share a token-count axis.

## Baseline benchmark

```powershell
py benchmark.py
```

The benchmark runs one warmup, then four fixed, controlled recall questions using scripted previous conversation turns. It uses greedy generation, CPU, a fixed seed, and a 16-token output limit. It records model/tokenizer hashes, scenario version, settings, model-load time, per-scenario token counts, timings, responses, and a simple exact-word recall score in `data\baseline.json`. Pass `--output` to choose another report location and `--max-new-tokens` to adjust the limit.

The cases are deliberately small and synthetic. The word-based scorer rejects specified contradictory colors but cannot judge all natural-language answers; inspect responses as well as scores. One warmup does not eliminate all machine or cache variability. Model-load time is measured separately; request timings are warmed and exclude loading. No compression or net performance improvement is claimed.

## Tests

```powershell
py -m unittest discover -s tests -v
```

The automated tests use a fake runtime for conversation and HTTP behavior; the benchmark and a real chat turn exercise the local model. Generated reports and model files are ignored by Git.