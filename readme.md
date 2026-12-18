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

The in-progress benchmark framework supports **context recall**, **context mutation**, **context scaling**, **longitudinal conversations**, **standalone code generation**, and **contextual coding** using the original model:

```powershell
py -m benchmarks.benchmark --mode baseline
```

By default this runs the development recall, mutation, and scaling cases 10 times with greedy generation on CPU. Use `--dataset evaluation`, `--category context_recall`, `--category context_mutation`, `--category context_scaling`, `--case CASE_ID`, `--runs 1`, or `--timeout 60` to select a smaller or different run. Each run creates a unique directory under `data\benchmark-results` containing configuration and hardware metadata, individual JSON records, and JSON/CSV summaries; previous results are not overwritten. Check the recorded responses and validation outcomes, not just aggregate accuracy.

Warm runs load the model once and perform one unrecorded warmup. Add `--execution cold` to reload the model for each case repetition without a warmup. Cold reports include model load time and the sum of load and response time; their results are stored separately from warm runs. This does not clear operating-system or process-level caches and is not a full machine cold boot. Longitudinal cold runs load once per conversation, not once per turn.

For scaling, `--context-size 1024` sets an input-token target (default 256); the tokenizer measures the actual input, which can be slightly below the target. `--position beginning`, `middle`, `end`, or `multiple` places the fact within the added context. `--context-size max` reserves the configured output limit and targets the remaining model window. Large contexts may take substantial time and memory. Cases that cannot fit are recorded as skipped, not silently truncated.

Run a longitudinal conversation separately with `py -m benchmarks.benchmark --category longitudinal --conversation-length 10 --runs 1`. The length controls follow-up interactions after the initial fact; model-generated responses remain in the growing history. Try lengths 10, 25, 50, 100, or 200 as resources allow. Each interaction is recorded, along with cumulative tokens and timings. These longer cases are excluded from the default run. Context-window errors stop the conversation rather than silently truncating it.

### Code benchmarks

Code cases are excluded from the default run. Start Docker Desktop with its local Linux engine and make a trusted `python:3.12-slim` image available locally (for example, `docker pull python:3.12-slim`). Then run:

```powershell
py -m benchmarks.benchmark --category code_generation --case dev-code-deduplicate --runs 1 --max-new-tokens 512
py -m benchmarks.benchmark --category contextual_coding --case dev-context-active-users --runs 1 --max-new-tokens 512
```

Omit `--case` to run a category's entire dataset, or use `--dataset evaluation` for the evaluation cases. The default 16-token output limit is usually too small for code. Use `--sandbox-image` to select another trusted local Linux Python image; its resolved immutable image ID is recorded. Docker and the image are checked before the model loads. Remote Docker engines are rejected.

Each hidden check executes in a fresh container without external networking or host mounts, with a read-only filesystem, a non-root user, reduced privileges, bounded temporary storage, CPU, memory, process and output limits, and a hard validation timeout. Containers share the engine's kernel; they are not a security guarantee against hostile code or a substitute for a hardened dedicated environment. Expected answers stay outside the container, and hidden checks are not sent to the model. Reports include raw responses, extracted source, individual check outcomes, functional accuracy, and separate requirement compliance. Import-statement compliance is a static check and does not detect every indirect import. Validation time is recorded separately from inference; container resource use is not included in process RSS.

The datasets are intentionally small and do not yet meet the specification's full coverage. Comparative reporting, summarization, and semantic compression are **not implemented**. Scaling currently runs one configured size and position per invocation. The inference timeout is cooperative at token boundaries, not a hard deadline. RAM is sampled process RSS; VRAM, context-specific memory, submission-to-first-token time, and separate prompt-processing and generation-only times are recorded as unavailable. Serialized context size measures UTF-8 JSON, not Python object memory. Summary accuracy includes failed checks in completed cases but excludes infrastructure errors, skipped cases, and inference timeouts, which are reported separately.

The original quick recall benchmark remains available:

```powershell
py benchmark.py
```

It runs one warmup, then four fixed recall questions using scripted previous conversation turns. It uses greedy generation, CPU, a fixed seed, and a 16-token output limit. Results are saved to a uniquely named `data\baseline-<id>.json`. Pass `--output` to choose a new report path and `--max-new-tokens` to adjust the limit; an existing report is never overwritten.

The cases are deliberately small and synthetic. The word-based scorer rejects specified contradictory colors but cannot judge all natural-language answers; inspect responses as well as scores. One warmup does not eliminate all machine or cache variability. Model-load time is measured separately; request timings are warmed and exclude loading. No compression or net performance improvement is claimed.

For a roughly 10-minute CPU workload:

```powershell
py benchmark.py --long
```

This works through eight sections of a longer problem about local-model context, repeating them until at least 600 seconds have elapsed after warmup. Each section is an independent request, not a continuation of the previous answer. The current request finishes before the timer is checked, so the run may exceed 10 minutes; model loading and warmup are additional. Progress appears after each section. The default limit is 64 output tokens per section, so an answer may be cut short; `--max-new-tokens` can change it. Use `--duration-seconds` to choose a different target.

The long workload saves its prompts, responses, token counts, and timings to a uniquely named `data\long-benchmark-<id>.json`, separate from the quick baseline. It measures sustained generation, not answer correctness or recall, and the number of completed sections depends on the machine. Interrupting it before completion does not save a report.

## Tests

```powershell
py -m unittest discover -s tests -v
```

The automated tests use a fake runtime for conversation and HTTP behavior; the benchmark and a real chat turn exercise the local model. Generated reports and model files are ignored by Git.

To include the Docker integration tests, start Docker and ensure `python:3.12-slim` is available locally, then run:

```powershell
$env:SEMANTIC_DOCKER_TESTS = "1"
py -m unittest discover -s tests -v
```