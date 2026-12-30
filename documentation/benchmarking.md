# How the benchmark works

The benchmark answers one question: **if we shorten a long conversation, how much does
the model still remember, and how many tokens does that save?**

It holds the same conversation once per compression method, then gives the model the same
memory test each time. This page explains what happens and how to read the results. For
every command and option, see the [benchmark guide](../benchmarks/README.md).

## Running it

From the project's main folder on Windows:

| To do this | Run |
|---|---|
| Test every method with the default settings | `.\.VirtualEnvironment\Scripts\python.exe runAllBenchmarks.py` |
| Choose the method and settings yourself | `.\.VirtualEnvironment\Scripts\python.exe benchmark.py` |
| Compare up to five finished runs, or review one | `.\.VirtualEnvironment\Scripts\python.exe comparison.py` |

On a Mac, use `.VirtualEnvironment/bin/python` instead. The project's own runs use
Qwen3.5-9B (`Qwen3.5-9B-Q4_K_M.gguf`). Results from different models aren't comparable.

## What happens in a run

1. **Conversation.** The model answers 64 fixed prompts, one after another. They come from
   a made-up user, Marcus, who is building an inventory app called Atlas. Facts are
   introduced along the way, and some change later, such as the budget and the deadline.
2. **Compression.** Every so often, older messages are replaced with something shorter.
   With `none`, this step never happens.
3. **Memory test.** The context is frozen as it stands after the last turn. The model gets
   40 questions, each asked separately from that same frozen context, so one answer can't
   help with another. Nothing is compressed during the test.
4. **Grading.** Each answer is marked right or wrong, and a report is saved.

The benchmark uses the same `Chat` class as the app, so it tests the real compression code.

## The methods

| Method | What replaces the older messages | Uses the model to compress? |
|---|---|---|
| `none` | Nothing; the full conversation is kept. The baseline. | No |
| `summary` | A list of facts, one per line | Yes |
| `semantic` | Exceptionally short notes that leave the model to infer the obvious | Yes |
| `dictionary` | The original text, shortened by fixed wording rules | No |

`summary` and `semantic` share the same steps. They differ in their prompts and in how
much space the notes may take: up to 2,500 tokens for `summary` and 1,000 for `semantic`
with the default settings.

## Default settings

| Setting | Default | Meaning |
|---|---|---|
| Context | 32,768 tokens | The most the model can see at once |
| Compress every | 8 messages | User messages between compressions |
| Compression context | 10,000 tokens | Sets the size of the notes, and also triggers compression at 80% of this |
| Reply limit | 1,024 tokens | Longest reply during the conversation |
| Answer limit | 64 tokens | Longest answer during the memory test |

The context is much larger than the compression context on purpose. It leaves room for
`none` to finish the whole conversation, while the other methods still compress as if
space were tight.

The latest exchange always stays word for word, so the first compression comes at turn 10.
With the defaults, the full conversation is compressed at turns 10, 18, 26, 34, 42, 50
and 58, or sooner if it grows past 8,000 tokens.

## The memory test

The prompts and questions are in
[`benchmarks/datasets/atlas.json`](../benchmarks/datasets/atlas.json).

| Category | Questions | Tests |
|---|---|---|
| `updated_facts` | 8 | The current value of something that changed |
| `personal_facts` | 8 | Preferences, pets and similar details |
| `early_facts` | 6 | Facts from the start of the conversation |
| `historical_facts` | 6 | The original value of something that changed |
| `requirements` | 4 | Project requirements |
| `late_facts` | 4 | Facts from near the end |
| `relationships` | 2 | Who does what |
| `numerical_facts` | 2 | Exact numbers |

If a run stops early, questions about facts it never reached are skipped.

### Grading

1. **Direct match.** The answer is compared with the accepted answers, ignoring capitals,
   formatting and openings such as "The answer is".
2. **Model comparison.** If that fails, the model sees the question, the expected answer
   and the given answer, and decides whether they reasonably mean the same thing.

The question decides how strict the comparison is. "Light blue" may pass for "blue" when
the shade doesn't matter, but not when the question asks for the exact shade. "2 hours"
can pass for 120 minutes. A plain wrong number fails straight away.

The tested model is also the judge, so it can be wrong. Its reasoning is printed and saved
as `judge_reason`, and the report counts how many passes relied on it.

## Where results go

Each run gets its own folder, named after the date and time, with one folder per method:

```
benchmarks/results/20261229_205849_1f92f7/
  comparison.json          every method's report together
  none/
  summary/
    report.json            totals: score, tokens and time
    accuracy.json          every question, answer and grade
    summaries/             the context before and after each compression
    conversation.json      the full original conversation
    final_context.json     what the model could see during the memory test
    metrics.csv            figures for each turn, for a spreadsheet
  ...
```

To find out why an answer was wrong, look it up in `accuracy.json`, then check whether the
fact is in `final_context.json`. If it's missing or garbled, compression lost it. If it's
there and clear, the model had the fact and used it badly.

`comparison.py` can show this without opening the files. Type `r` and a run's number to see
its context size turn by turn, what each compression replaced and wrote, and the final
context.

## Reading the results

Look at these together, because a method that forgets everything also uses few tokens:

- **Recall:** the share of questions answered correctly.
- **Tokens processed:** everything read and written during the conversation, including the
  work of compressing. The memory test isn't counted. Lower is better.
- **Time:** replies and compression are timed separately.

Keep in mind:

- **One question is 2.5 points.** 39 against 40 out of 40 is not a meaningful difference.
- **`none` won't always score 100%.** The facts are all there, but the model can still pick
  the wrong one from a long conversation.
- **Repeating a run adds little.** Randomness is turned off, so the same model, settings and
  code should give the same or nearly the same result. Different questions or another
  conversation tell you more.
- **There is only one test conversation.** A prompt tuned on it may not do as well elsewhere.
- **Replies differ between methods.** Once the context differs, the model's replies do too.
  To give every method an identical conversation, use the replay mode in the
  [benchmark guide](../benchmarks/README.md).
- **Compare like with like.** Runs made with different questions, prompts, settings or
  grading rules can't be compared directly.

## Where the code is

| File | Job |
|---|---|
| `runAllBenchmarks.py` | Runs every method with the defaults |
| `benchmark.py` | Asks for settings, then starts a run |
| `comparison.py` | Shows finished runs side by side, and how one run's context changed |
| `benchmarks/runBenchmark.py` | The benchmark itself: conversation, memory test, grading and reports |
| `benchmarks/datasets/atlas.json` | The prompts, questions and accepted answers |
| `benchmarks/tests/` | Quick checks that use a fake model |

Results from earlier versions, which used a different model and settings, are in the
[older findings](context-compression-findings.md).
