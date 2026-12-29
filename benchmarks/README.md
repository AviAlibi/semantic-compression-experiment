# Semantic Context Compression Experiment — benchmark suite

This folder integrates with the supplied `classes/chat.py`, `classes/message.py`,
`functions/summaryCompression.py`, and `functions/semanticCompression.py`. No
changes to those files or the Tkinter entry point are required. It adds no third-party
dependencies beyond the project's existing llama-cpp-python installation.

## Install / run

Extract the ZIP **into your existing semantic-compression-experiment project root**.
You should see `benchmarks/` alongside `classes/`, `functions/`, and `main.py`.
Activate the same virtual environment you use for the application.

From a PowerShell terminal at the project root:

```powershell
python -m benchmarks.runBenchmark --model "D:\AI\models\YOUR_MODEL.gguf" --method summary
```

Replace the model path with your actual GGUF filename. A smaller smoke run:

```powershell
python -m benchmarks.runBenchmark --model "D:\AI\models\YOUR_MODEL.gguf" --method summary --max-turns 5
```

The five-turn smoke run validates loading, inference, metrics and evaluation, but
probably won't reach the compression threshold. Run the full benchmark afterward.

- The GPU is used automatically when a usable one is found, otherwise the CPU;
  `use_gpu` in `config.json` records which
- `--context 10000`: default context window
- `--reply-tokens 320`: default maximum live reply size (helps control compute cost)
- `--reply-tokens 0`: use the remaining context, like your current application
- `--show-replies`: print full generated responses
- `--skip-accuracy`: skip the recall phase
- `--max-turns N`: process only the first N conversation prompts
- `--method none`, `summary`, `semantic`, `both`, or `all`
- `--dataset PATH`: select a different JSON dataset
- `--output PATH`: custom results location

`both` runs no compression and summary; `all` includes semantic. If your semantic
compression is still a stub, the semantic run will record a real error rather
than inventing results. Each method loads one model, completes its run, and
closes the model before the next method begins.

## Which experiment should I use?

### A. Live integration test

Start with `--method summary`. It sends the 64 original Atlas prompts through
your existing `Chat.send()`, then probes memory with up to 45 independent
recall checks. It saves a full archive even though the original Chat class
replaces its active messages with summaries.

You can run `--method both` to exercise both implementations. However, live
assistant replies can diverge (especially after compression), so this alone
is not a controlled compression-efficiency comparison.

### B. Fixed-history replay (recommended for comparing compression ratios)

1. Generate a complete live summary run, as above. Terminal output tells you the
   exact directory containing its `conversation.json`.
2. Use the generated conversation as a fixed reference. Both methods will
   receive the same user prompts **and** the same prerecorded assistant replies.

```powershell
python -m benchmarks.runBenchmark --model "D:\AI\models\YOUR_MODEL.gguf" --method both --replay "benchmarks\results\RUN_ID\summary\conversation.json"
```

Replace RUN_ID with the actual directory name. The runner calls the existing
Chat.send() for each turn, but limits ordinary generation to one token so it can
obtain actual formatted request-token usage inexpensively. It then replaces the
probe reply in history with the original archived assistant response. Compression
still uses the real model and your original threshold/summary settings.
Probe completion counts and timing describe the probe, not the prerecorded answer.
The existing Chat class may print "Response stopped: token limit reached" on these
intentional one-token probes.

Replay stops if the actual model rejects the prompt or if the estimated
prompt-plus-recorded-reply token total exceeds the context limit. It does not
truncate recorded replies to squeeze them in. The latter check uses tokenized
reply text rather than exact next-turn template formatting, so it is approximate.
The actual prompt token count for each subsequent successful probe is model-reported.

With both/all, `comparison.json` compares history sizes for the longest prefix
successfully completed by every usable method. At that checkpoint, each method
has consumed exactly the same original conversation. Final per-method accuracy
scores can refer to different prefix lengths. To compare recall on the same
checkpoint, rerun both with `--max-turns N` where N is a shared prefix (ideally
leave space for recall answers in the uncompressed context).

## Dataset

`datasets/atlas.json` has a list of 64 original turns and 45 evaluation questions.
Turn IDs must be one-based and consecutive. Edit prompts and questions freely,
but update the associated expected answers and `after_turn` values.

Question types:

- `text`: a list of acceptable exact answers, case-insensitive and tolerant of
  simple surrounding punctuation/formatting.
- `number`: a numeric expected value, optionally with absolute tolerance.

Each question has an `after_turn` number; the evaluator skips questions that
require turns the run never reached. Questions don't contain the expected answers.

## Output

Each run produces its own time-stamped folder, containing one subfolder per method.

```
benchmarks/results/RUN_ID/
  comparison.json
  summary/
    config.json
    metrics.jsonl
    metrics.csv
    conversation.json
    final_context.json
    accuracy.jsonl
    accuracy.json
    report.json
    summaries/
      summary_001.json
      summary_002.json
```

- **metrics.csv**: flat table for plotting and filtering in Excel.
- **metrics.jsonl**: one detailed record per attempted turn, appended as it runs.
- **conversation.json**: full successful user/assistant archive; rewritten after
  each completed turn so you can replay a partial run.
- **final_context.json**: exactly the final active internal messages.
- **summaries/**: separate snapshot before/after each accepted compression,
  including summary text, rendered model messages, approximate reclaimed tokens
  and actual summarization-call usage.
- **accuracy.jsonl**: per-question answers and scores, appended immediately.
- **accuracy.json**: aggregate accuracy, category breakdown, expected/actual answers,
  evaluation errors, and skipped questions.
- **report.json**: totals for timing, actual LLM token usage, estimated history
  sizes, compression events, and accuracy.
- **comparison.json**: report for every requested method and, when replaying
  multiple usable runs, a controlled shared-prefix comparison.

Result files contain conversation content, so keep them local if you test with
private information. The included .gitignore excludes results from Git by default.

## Interpreting results correctly

**Actual vs estimated tokens:** Llama's reported completion usage gives actual
formatted prompt, completion, and total token counts. History size estimates
use the project's existing tokenizer calculation (+8 per internal message).
These are not exact because GGUF chat templates and the summary-to-system
conversion can change formatting overhead. The reported history reduction
consistently compares two estimates; the actual prompt token counter is separate.
Summarization calls are measured separately from normal inference/probe calls.

**Accuracy:** each eligible question is sent independently using the exact same
frozen final internal context. The evaluator temporarily disables compression
and restores the active messages and lastUsage afterward, so it does not allow
recent test answers to leak into subsequent questions or change the saved
conversation. Expected answer comparisons are deliberately deterministic and strict
rather than using an AI grader. An otherwise correct answer that includes extra
text might fail format validation. See the individual saved answers for review.

The report gives both accuracy out of all eligible questions (errors count as
failures) and answered-only accuracy, along with question coverage. If the
uncompressed context is nearly full, some independent recall prompts may not fit
at all; those are recorded as errors, not misclassified as wrong facts. Don't
compare final accuracy percentages obtained from substantially different
conversation prefixes as if they test the same knowledge.

**Speed:** live inference and summarization durations are separate. Replay
performs a one-token probe and is useful for context efficiency, not as a
measurement of full-length reply generation time. Greedy generation
(temperature zero) is used for benchmark replies and evaluation, while your
compression implementation keeps its own settings. GPU/CPU configurations and
llama-cpp versions may still affect reproducibility. The runner doesn't yet
measure RAM, VRAM, or time to first token (your existing Chat uses non-streaming
generation).

**Stopping:** a context-limit error or other inference error ends the history
phase, preserves the last successful state, and runs eligible recall questions.
A normal length-limited generated reply is stored as-is. Ctrl+C preserves
completed turns, and recall evaluation is skipped when interrupted in history.

**Summary implementation limits:** your original compressor uses an approximate
token-count threshold and doesn't guarantee room for its own summary-generation
prompt. A very large message or reply can still cause a context-limit error.
The benchmark records such failures rather than silently altering your compression
algorithm.

## Smoke tests (no model file needed)

```powershell
python -m unittest benchmarks.tests.test_benchmark -v
```

These use a fake Llama model with the actual Chat and summarizer interfaces to
test instrumentation, deterministic grading, rolling compression, archive
preservation and replay. They do not measure real model performance.
