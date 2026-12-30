# Semantic Context Compression Experiment — benchmark suite

The benchmark holds a fixed 64-message conversation with a model, then asks 40
questions to see what it remembers. It uses the same `Chat` class as the app, so it
tests the real compression code.

## Run it

Install the project first, following the [main README](../readme.md). The easiest way
to run a benchmark is `python benchmark.py`, which asks for each setting. To compare
finished runs, use `python comparison.py`.

The commands below give you every option. Run them from the project's main folder with
the virtual environment active (`.\.VirtualEnvironment\Scripts\Activate.ps1`):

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
- `--context 32768`: default context window. Check that your model supports it
- `--compression-context 10000`: default size compression is tuned for. It triggers
  at 80% of this (about 8,000 tokens), and the summary budget, recent history and
  semantic memory cap scale with it. The window can grow without changing compression
- `--compress-every 8`: default number of user messages between compressions, so
  short conversations still get compressed. Only the latest exchange then stays word
  for word. The size limit above still applies; `0` compresses by size only
- `--reply-tokens 1024`: default maximum live reply size (helps control compute cost)
- `--reply-tokens 0`: use the remaining context, like your current application
- `--show-replies`: print full generated responses
- `--skip-accuracy`: skip the recall phase
- `--max-turns N`: process only the first N conversation prompts
- `--method none`, `summary`, `semantic`, `dictionary`, `both`, or `all`
- `--dataset PATH`: select a different JSON dataset
- `--output PATH`: custom results location

`both` runs no compression and summary; `all` runs every method. `semantic` has the
model write exceptionally short notes; `dictionary` shortens text with fixed rules
and no model calls. Each method loads one model, completes its run, and
closes the model before the next method begins.

## Which experiment should I use?

### A. Live integration test

Start with `--method summary`. It sends the 64 original Atlas prompts through
your existing `Chat.send()`, then probes memory with up to 40 independent
recall checks. It saves a full archive even though the original Chat class
replaces its active messages with summaries.

You can run `--method both` to exercise both implementations. However, live
assistant replies can diverge (especially after compression), so this alone
is not a controlled compression-efficiency comparison.

### B. Fixed-history replay (recommended for comparing compression ratios)

1. Generate a complete live run with `--method none`, so compression does not
   influence the replies. Terminal output tells you the exact directory containing
   its `conversation.json`. Its recall score is the uncompressed baseline.
2. Use the generated conversation as a fixed reference. All methods will
   receive the same user prompts **and** the same prerecorded assistant replies.

```powershell
python -m benchmarks.runBenchmark --model "D:\AI\models\YOUR_MODEL.gguf" --method all --replay "benchmarks\results\RUN_ID\none\conversation.json"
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

`datasets/atlas.json` has a list of 64 original turns and 40 evaluation questions.
Turn IDs must be one-based and consecutive. Edit prompts and questions freely,
but update the associated expected answers and `after_turn` values.

Question types:

- `text`: a list of acceptable answers.
- `number`: a numeric expected value, optionally with absolute tolerance.

Answers worded differently can still pass; see **Accuracy** below.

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

**Tokens processed:** `conversation_tokens_processed_total` in `report.json` adds
every prompt, reply and compression call over the conversation, excluding recall
questions. Replay counts the recorded replies instead of the one-token probes.
Compare it only between runs that completed the same turns; `comparison.json`
gives it for the shared prefix. Read it alongside recall, because a method that
forgets everything also uses few tokens.

**Accuracy:** each eligible question is sent independently using the exact same
frozen final internal context. The evaluator temporarily disables compression
and restores the active messages and lastUsage afterward, so it does not allow
recent test answers to leak into subsequent questions or change the saved
conversation.

Answers are graded in two steps:

1. **Direct match.** Capitals, formatting, a trailing note in brackets, an opening
   such as "The answer is", and units named in the question are ignored.
2. **Model comparison.** If that fails, the model is shown the question, the expected
   answer and the given answer, and decides whether they reasonably mean the same.
   The question sets how precise it should be: "light blue" may pass for "blue" when
   the shade doesn't matter, but not when the question asks for the exact shade. A
   plain wrong number fails without being compared.

`accuracy.json` records `graded_by` for each answer and the model's `judge_reason`, and
`passed_by_model_judge` counts the passes that relied on it. The model being tested is
also the judge and can be wrong, so read those reasons before trusting a close result.
Runs made before this step existed were graded by direct match only.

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
python -m unittest discover -s benchmarks/tests -t . -v
```

These use a fake Llama model with the actual Chat and summarizer interfaces to
test instrumentation, grading, rolling compression, archive
preservation and replay. They do not measure real model performance.
