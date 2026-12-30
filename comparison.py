"""Compare up to five saved benchmark runs side by side in the terminal, or review
how the context of one run changed over time.

Only reads files in benchmarks/results; it never changes them or loads a model.
"""
import difflib
import json
import shutil
import textwrap
from datetime import datetime
from pathlib import Path

from functions.helpers import clearScreen
from functions.terminal import bad, good, heading, label, note, value


RESULTS = Path(__file__).resolve().parent / "benchmarks" / "results"
MAX_RUNS = 5
LABEL_WIDTH = 24


def readJson(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def loadRuns():
    """Finished runs, newest first, and how many have no usable report."""
    runs = []
    unfinished = 0
    for config in RESULTS.glob("*/*/config.json"):
        folder = config.parent
        report = readJson(folder / "report.json")
        if not isinstance(report, dict):
            unfinished += 1
            continue
        report["name"] = folder.parent.name
        report["folder"] = folder
        runs.append(report)
    runs.sort(key=lambda run: run.get("started_at") or "", reverse=True)
    return runs, unfinished


# Reading values. Each returns None when a run did not record that value.

def recallPercent(run):
    accuracy = run.get("accuracy") or {}
    # A run where every question failed to run was not really tested.
    if not accuracy.get("eligible") or accuracy.get("errors") == accuracy["eligible"]:
        return None
    return accuracy.get("accuracy_percent")


def recallScore(run):
    accuracy = run.get("accuracy") or {}
    if recallPercent(run) is None:
        return "not tested"
    return f"{accuracy['passed']} of {accuracy['eligible']}"


def compressionTokens(run):
    return (run.get("compression_prompt_tokens_total") or 0) + (
        run.get("compression_completion_tokens_total") or 0
    )


def replySeconds(run):
    # Replayed runs reuse saved replies, so they have no real reply time.
    return None if run.get("mode") == "replay" else run.get("reply_or_probe_seconds")


def trigger(run):
    if run.get("method") == "none":
        return "never"
    every = run.get("compress_every")
    return f"{every} messages" if every else "by size"


# Showing values.

def count(value):
    return "-" if value is None else f"{value:,}"


def percent(value):
    return "-" if value is None else f"{value:.0f}%"


def duration(seconds):
    if seconds is None:
        return "-"
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}m {seconds:02}s" if minutes else f"{seconds}s"


class Table:
    def __init__(self, runs):
        self.runs = runs
        space = shutil.get_terminal_size((100, 30)).columns - LABEL_WIDTH - 1
        self.width = max(11, min(24, space // len(runs)))

    def line(self, name, cells, styles=None):
        # Pad first: color codes would otherwise count towards the width.
        text = label(f"{name:<{LABEL_WIDTH}}")
        for cell, style in zip(cells, styles or [value] * len(cells)):
            text += style(f"{cell:>{self.width}}")
        print(text)

    def title(self, text):
        print(f"\n{heading(text)}")
        print(note("-" * (LABEL_WIDTH + self.width * len(self.runs))))

    def header(self):
        self.line("", [letter(i) for i in range(len(self.runs))], [heading] * len(self.runs))
        self.line("Method", [str(r.get("method")) for r in self.runs], [heading] * len(self.runs))
        names = [textwrap.wrap(r["name"].replace("_", " "), self.width - 2) for r in self.runs]
        for row in range(max(map(len, names))):
            self.line(
                "Run" if row == 0 else "",
                [name[row] if row < len(name) else "" for name in names],
            )

    def values(self, name, values, show, best=None):
        """One row. best is min or max, which marks the winning value green."""
        known = [v for v in values if v is not None]
        winner = best(known) if best and len(set(known)) > 1 else None
        self.line(
            name, [show(v) for v in values],
            [good if winner is not None and v == winner else value for v in values],
        )


def letter(index):
    return "ABCDE"[index]


def title(index, run):
    return f"{letter(index)} ({run.get('method')})"


def differences(runs):
    """Reasons these runs are not a fully fair comparison."""
    notes = []

    def differs(key):
        return len({str(run.get(key)) for run in runs}) > 1

    if differs("model_path"):
        notes.append("They used different models.")
    if differs("dataset"):
        notes.append("They used different sets of prompts.")
    if differs("turns_completed"):
        notes.append("They completed a different number of turns, so no winners are marked.")
    conversations = [
        (readJson(run["folder"] / "conversation.json") or {}).get("turns") for run in runs
    ]
    if not differs("turns_completed") and any(c != conversations[0] for c in conversations):
        notes.append(
            "Their prompts or replies differed, so small gaps may be chance. "
            "Replay one saved conversation to compare methods fairly."
        )
    compressing = [run for run in runs if run.get("method") != "none"]
    if len({(trigger(run), run.get("compression_context")) for run in compressing}) > 1:
        notes.append("They compressed at different points.")
    for index, run in enumerate(runs):
        if run.get("status") != "completed":
            notes.append(f"{title(index, run)} stopped early: {run.get('status')}.")
        errors = (run.get("accuracy") or {}).get("errors")
        if errors:
            notes.append(f"{title(index, run)}: {errors} recall questions failed to run.")
    return notes


def takeaways(runs, comparable):
    if len(runs) < 2 or not comparable:
        return []
    lines = []

    def winners(name, values, best, show):
        known = [v for v in values if v is not None]
        if len(known) < 2:
            return
        top = best(known)
        names = [title(i, r) for i, r in enumerate(runs) if values[i] == top]
        if len(names) == len(known):
            lines.append(f"{name}: tie at {show(top)}")
        else:
            lines.append(f"{name}: {', '.join(names)} with {show(top)}")

    winners("Remembered the most", [recallPercent(r) for r in runs], max, percent)
    winners(
        "Used the fewest tokens",
        [r.get("conversation_tokens_processed_total") for r in runs], min, count,
    )

    base = next((i for i, r in enumerate(runs) if r.get("method") == "none"), None)
    if base is None:
        return lines
    baseTokens = runs[base].get("conversation_tokens_processed_total")
    baseRecall = recallPercent(runs[base])
    for index, run in enumerate(runs):
        tokens = run.get("conversation_tokens_processed_total")
        if run.get("method") == "none" or not baseTokens or tokens is None:
            continue
        change = 100 * (tokens - baseTokens) / baseTokens
        text = f"{title(index, run)} used {abs(change):.0f}% {'more' if change > 0 else 'fewer'} tokens"
        recall = recallPercent(run)
        if recall is not None and baseRecall is not None:
            gap = recall - baseRecall
            text += (
                " and remembered the same amount" if round(gap) == 0 else
                f" and scored {abs(gap):.0f} points {'higher' if gap > 0 else 'lower'} on recall"
            )
        lines.append(f"{text} than {title(base, runs[base])}" if "same amount" not in text
                     else f"{text} compared with {title(base, runs[base])}")
    return lines


def showQuestions(table, runs):
    """List only the questions that some runs got right and others did not."""
    answers = []
    order = []
    for run in runs:
        # Untested runs would otherwise make every question look different.
        results = [] if recallPercent(run) is None else (
            readJson(run["folder"] / "accuracy.json") or {}
        ).get("results", [])
        answers.append({row["id"]: row.get("status") for row in results})
        order += [row["id"] for row in results if row["id"] not in order]
    different = [q for q in order if len({a.get(q) for a in answers if a}) > 1]
    if len(runs) < 2 or not different:
        return
    table.title("QUESTIONS WHERE THEY DIFFER")
    words = {"pass": "right", "fail": "wrong", "error": "error", None: "-"}
    styles = {"pass": good, "fail": bad, "error": bad}
    for question in different:
        states = [a.get(question) for a in answers]
        table.line(
            question.replace("_", " ").capitalize()[:LABEL_WIDTH - 1],
            [words.get(s, "-") for s in states], [styles.get(s, note) for s in states],
        )


def showComparison(runs):
    table = Table(runs)
    comparable = len({run.get("turns_completed") for run in runs}) == 1
    low, high = (min, max) if comparable else (None, None)

    def row(label, key, show=count, best=None):
        table.values(label, [run.get(key) for run in runs], show, best)

    table.header()

    width = max(60, LABEL_WIDTH + table.width * len(runs))
    for name, lines, style in (
        ("IN SHORT", takeaways(runs, comparable), good),
        ("KEEP IN MIND", differences(runs) if len(runs) > 1 else [], value),
    ):
        if lines:
            print(f"\n{heading(name)}")
            for text in lines:
                print(style(textwrap.fill(text, width, initial_indent="  - ", subsequent_indent="    ")))

    table.title("MEMORY TEST (higher is better)")
    table.line("Questions right", [recallScore(run) for run in runs])
    table.values("Score", [recallPercent(run) for run in runs], percent, high)

    table.title("TOKENS (lower is better)")
    row("Total used", "conversation_tokens_processed_total", best=low)
    table.values("  spent on compressing", [compressionTokens(r) for r in runs], count)
    row("Largest single prompt", "peak_actual_reply_or_probe_prompt_tokens", best=low)
    row("Memory size at the end", "active_history_tokens_estimated", best=low)
    row("  without compression", "raw_history_tokens_estimated")

    table.title("TIME (lower is better)")
    table.values("Writing replies", [replySeconds(r) for r in runs], duration, low)
    row("Compressing", "compression_seconds", duration)

    table.title("SETUP")
    table.line("Turns completed", [
        f"{r.get('turns_completed', '-')} of {r.get('turns_planned', '-')}" for r in runs
    ])
    row("Times compressed", "compression_events")
    table.line("Compresses every", [trigger(run) for run in runs])
    table.line("Conversation", [
        "replayed" if r.get("mode") == "replay" else "new" for r in runs
    ])

    categories = []
    for run in runs:
        for name in (run.get("accuracy") or {}).get("categories", {}):
            if name not in categories:
                categories.append(name)
    if categories:
        table.title("MEMORY TEST BY TOPIC")
        for name in categories:
            table.values(name.replace("_", " ").capitalize(), [
                (run.get("accuracy") or {}).get("categories", {}).get(name, {}).get("accuracy_percent")
                if recallPercent(run) is not None else None
                for run in runs
            ], percent, high)

    showQuestions(table, runs)

    print(note("\nGreen numbers are the best in their row. '-' means not recorded."))


# Reviewing one run: how its context changed over the conversation.

def readMetrics(run):
    """One row per turn, oldest first."""
    try:
        lines = (run["folder"] / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError):
        return []


def readCompressions(run):
    """The saved context before and after each compression, oldest first."""
    events = [readJson(path) for path in (run["folder"] / "summaries").glob("summary_*.json")]
    return sorted((e for e in events if isinstance(e, dict)), key=lambda e: e["event"])


def noteLines(event):
    return "\n".join(event["summaries"]).splitlines() if event else []


def noteChanges(event, previous):
    """Lines the compressed notes gained and lost since the previous compression."""
    old, new = noteLines(previous), noteLines(event)
    added, removed = [], []
    for kind, a, b, c, d in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if kind != "equal":
            removed += old[a:b]
            added += new[c:d]
    return added, removed


def replacedMessages(event):
    """Messages that stopped being word for word. The newest ones are always kept."""
    before, after = (
        [m for m in event[key] if m["sender"] != "summary"]
        for key in ("context_before", "context_after")
    )
    return before[:len(before) - len(after)]


def chartLines(metrics, width, height=12):
    """Context size after each turn, as rows of text from top to bottom."""
    rows = [r for r in metrics if r.get("active_history_estimated") is not None]
    if not rows:
        return []
    # With more turns than columns, each column shows the last turn of its group.
    step = -(-len(rows) // max(1, width))
    groups = [rows[i:i + step] for i in range(0, len(rows), step)]
    active = [g[-1]["active_history_estimated"] for g in groups]
    raw = [g[-1]["raw_history_estimated"] for g in groups]
    top = max(1, *active, *raw)
    lines = []
    for level in range(height, 0, -1):
        middle = top * (level - 0.5) / height
        bars = "".join("#" if a >= middle else "." if r >= middle else " " for a, r in zip(active, raw))
        lines.append(f"{count(round(top * level / height)):>9} |{bars}")
    lines.append(f"{0:>9} +{'-' * len(groups)}")
    if any(r.get("compressed") for r in rows):
        marks = "".join("^" if any(r.get("compressed") for r in g) else " " for g in groups)
        lines.append(f"{'':>9}  {marks}")
    first, last = f"turn {rows[0]['turn']}", f"turn {rows[-1]['turn']}"
    lines.append(f"{'':>9}  {first}{last:>{max(len(last) + 1, len(groups) - len(first))}}")
    return lines


def screenWidth():
    return max(40, shutil.get_terminal_size((100, 30)).columns - 1)


def printWrapped(text, style, first="", rest=None):
    """Wrap long lines but keep the line breaks the text already has."""
    rest = " " * len(first) if rest is None else rest
    for line in text.splitlines() or [""]:
        print(style(textwrap.fill(line, screenWidth(), initial_indent=first, subsequent_indent=rest) or first))
        first = rest


def showTimeline(run, metrics, events):
    print(heading(f"CONTEXT OVER TIME: {run.get('method')}, {run['name']}\n"))
    chart = chartLines(metrics, screenWidth() - 11)
    if not chart:
        print(bad("This run has no usable metrics.jsonl, so there is no chart."))
    for line in chart:
        print(value(line))
    if chart:
        print(note("\n  # = tokens the model carried   . = extra tokens without compression   ^ = compressed"))
        print(note("  Sizes are estimates, taken at the end of each turn."))

    if not events:
        print(note("\nNo compressions were saved for this run."))
        return
    print(f"\n{heading('COMPRESSIONS')}")
    layout = "{:>4}{:>7}{:>10}{:>10}{:>9}{:>9}{:>11}{:>9}{:>9}"
    print(label(layout.format(
        "#", "Turn", "Before", "After", "Shrunk", "Time", "Messages", "Lines +", "Lines -",
    )))
    seconds = {row["turn"]: row.get("compression_seconds") for row in metrics}
    for previous, event in zip([None, *events], events):
        added, removed = noteChanges(event, previous)
        before, after = event["before_estimated"], event["after_estimated"]
        print(value(layout.format(
            event["event"], event["turn"], count(before), count(after),
            percent(100 * (before - after) / before if before else None),
            duration(seconds.get(event["turn"])),
            len(replacedMessages(event)), len(added), len(removed),
        )))
    print(note("\n  Before and After = tokens in the context, including the new prompt."))
    print(note("  Messages = how many were replaced. Lines = added to or removed from the notes."))


def showChanges(event, previous):
    """What one compression replaced, and what it wrote instead."""
    print(heading(
        f"COMPRESSION {event['event']}, TURN {event['turn']}: "
        f"{count(event['before_estimated'])} -> {count(event['after_estimated'])} tokens"
    ))
    replaced = replacedMessages(event)
    print(f"\n{heading(f'MESSAGES REPLACED ({len(replaced)}, shortened here)')}")
    for message in replaced:
        text = textwrap.shorten(message["text"], 2 * screenWidth() - 20, placeholder=" ...")
        printWrapped(text, note, f"  {message['sender']}: ", "    ")

    added, removed = noteChanges(event, previous)
    print(f"\n{heading(f'NOTES ADDED ({len(added)} lines)')}")
    for line in added:
        printWrapped(line, good, "  + ")
    if removed:
        print(f"\n{heading(f'NOTES REMOVED OR REWRITTEN ({len(removed)} lines)')}")
        for line in removed:
            printWrapped(line, bad, "  - ")
    print(note(f"\n{len(noteLines(event)) - len(added)} earlier lines stayed the same."))


def showContext(name, messages):
    """Every message exactly as it was, with nothing shortened."""
    print(heading(name))
    for message in messages:
        print(f"\n{label(message['sender'].upper())}")
        printWrapped(message["text"], value, "  ")


def reviewRun(run):
    """Look around one run until the user goes back."""
    metrics = readMetrics(run)
    events = readCompressions(run)
    numbers = {str(event["event"]): index for index, event in enumerate(events)}
    clearScreen()
    showTimeline(run, metrics, events)
    while True:
        print()
        if events:
            print(f"{value('1')} {label('what compression 1 changed (any number from the table works)')}")
            print(f"{value('full 1')} {label('the whole context right after compression 1')}")
        print(f"{value('end')} {label('the context used for the memory test')}")
        print(f"{value('t')} {label('back to the timeline')}")
        words = input(label("Choose, or press Enter to go back: ")).lower().split()
        if not words:
            return
        if words == ["t"]:
            clearScreen()
            showTimeline(run, metrics, events)
        elif words == ["end"]:
            final = readJson(run["folder"] / "final_context.json")
            if not final:
                print(bad("This run has no saved final context."))
                continue
            clearScreen()
            showContext(f"FINAL CONTEXT: {count(final['active_tokens_estimated'])} tokens", final["messages"])
        elif len(words) == 1 and words[0] in numbers:
            index = numbers[words[0]]
            clearScreen()
            showChanges(events[index], events[index - 1] if index else None)
        elif len(words) == 2 and words[0] == "full" and words[1] in numbers:
            event = events[numbers[words[1]]]
            clearScreen()
            showContext(
                f"CONTEXT AFTER COMPRESSION {event['event']}, TURN {event['turn']}: "
                f"{count(event['after_estimated'])} tokens",
                event["context_after"],
            )
        else:
            print(bad("Please choose one of the options."))


def totalSeconds(run):
    replies = replySeconds(run)
    return None if replies is None else replies + (run.get("compression_seconds") or 0)


def startDate(run):
    try:
        return datetime.fromisoformat(run["started_at"]).astimezone().strftime("%b %d %H:%M")
    except (KeyError, TypeError, ValueError):
        return "-"


def menuScore(run):
    score = recallPercent(run)
    if score is None:
        return "not tested"
    return f"{run['accuracy']['passed']}/{run['accuracy']['eligible']} ({score:.0f}%)"


def modelName(run):
    path = (run.get("model_path") or "-").replace("\\", "/")
    return path.rsplit("/", 1)[-1].removesuffix(".gguf")


# Menu columns: heading, how to read the value, and the order in which columns
# are hidden when the terminal is too narrow (0 is never hidden).
MENU_COLUMNS = [
    ("Run", lambda r: r["name"], 0),
    ("Method", lambda r: str(r.get("method")), 0),
    ("Memory test", menuScore, 0),
    ("Tokens used", lambda r: count(r.get("conversation_tokens_processed_total")), 0),
    ("Final memory", lambda r: count(r.get("active_history_tokens_estimated")), 6),
    ("Shrunk by", lambda r: percent(r.get("history_reduction_percent_estimated")), 7),
    ("Compressed", lambda r: f"{r.get('compression_events') or 0}x", 5),
    ("Total time", lambda r: duration(totalSeconds(r)), 8),
    ("Turns", lambda r: f"{r.get('turns_completed', '-')}/{r.get('turns_planned', '-')}", 4),
    ("Started", startDate, 2),
    ("Model", modelName, 1),
]
LEFT_ALIGNED = ("Run", "Method", "Model")


def showMenu(runs, unfinished):
    columns = []
    for name, read, hideOrder in MENU_COLUMNS:
        cells = [read(run) for run in runs]
        columns.append((name, cells, max(map(len, [name, *cells])), hideOrder))

    def tableWidth():
        return 5 + sum(width + 2 for _, _, width, _ in columns)

    available = shutil.get_terminal_size((100, 30)).columns
    hidden = 0
    while tableWidth() > available and any(column[3] for column in columns):
        columns.remove(min((c for c in columns if c[3]), key=lambda c: c[3]))
        hidden += 1

    def line(number, texts):
        return f"{number:>4} " + "".join(
            f"  {text:<{width}}" if name in LEFT_ALIGNED else f"  {text:>{width}}"
            for text, (name, _, width, _) in zip(texts, columns)
        )

    print(heading("COMPARE BENCHMARK RUNS\n"))
    print(label(line("#", [column[0] for column in columns])))
    print(note("-" * tableWidth()))
    for index in range(len(runs)):
        print(value(line(index + 1, [column[1][index] for column in columns])))

    print(note("\n  Tokens used = every prompt, reply and compression in the conversation."))
    if any(column[0] == "Final memory" for column in columns):
        print(note("  Final memory = tokens the model still carried at the end."))
    if hidden:
        print(note(f"  {hidden} more columns appear in a wider window."))
    if unfinished:
        print(note(f"  {unfinished} more without a report: still running, or stopped early."))


def selectRuns(runs):
    """Ask until the answer makes sense. Returns the runs and whether to review one.

    None instead of runs means quit.
    """
    print(label(f"\nCompare: type up to {MAX_RUNS} numbers with spaces between them, e.g. 1 2"))
    print(label("Review how one run's context changed: type r and its number, e.g. r 1"))
    while True:
        words = input(label("Choose (or q to quit): ")).replace(",", " ").lower().split()
        if words in (["q"], ["quit"]):
            return None, False
        review = bool(words) and words[0] == "r"
        if review:
            words = words[1:]
            if len(words) != 1:
                print(bad("Please type r and one number, e.g. r 1."))
                continue
        if not words:
            continue
        if not all(w.isdecimal() and 1 <= int(w) <= len(runs) for w in words):
            print(bad(f"Please use numbers from 1 to {len(runs)}."))
            continue
        chosen = list(dict.fromkeys(int(w) for w in words))
        if len(chosen) > MAX_RUNS:
            print(bad(f"Please choose {MAX_RUNS} or fewer."))
            continue
        return [runs[number - 1] for number in chosen], review


def main():
    while True:
        # Reload each time, so a benchmark that has just finished appears.
        runs, unfinished = loadRuns()
        clearScreen()
        if not runs:
            print(bad(f"No finished benchmark runs found in {RESULTS}"))
            return 0
        showMenu(runs, unfinished)
        chosen, review = selectRuns(runs)
        if chosen is None:
            return 0
        if review:
            reviewRun(chosen[0])
            continue
        while True:
            clearScreen()
            showComparison(chosen)
            letters = [letter(i).lower() for i in range(len(chosen))]
            print(label("\nType a run's letter to review how its context changed, e.g. a"))
            answer = input(label("Or press Enter to compare others, or q to quit: ")).strip().lower()
            if answer == "q":
                return 0
            if answer not in letters:
                break
            reviewRun(chosen[letters.index(answer)])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print()
