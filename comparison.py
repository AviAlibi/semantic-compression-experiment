"""Compare up to five saved benchmark runs side by side in the terminal.

Only reads files in benchmarks/results; it never changes them or loads a model.
"""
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
    """Ask for runs until the answer makes sense. None means quit."""
    print(label(f"\nType up to {MAX_RUNS} numbers with spaces between them, e.g. 1 2"))
    while True:
        words = input(label("Compare (or q to quit): ")).replace(",", " ").lower().split()
        if words in (["q"], ["quit"]):
            return None
        if not words:
            continue
        if not all(w.isdecimal() and 1 <= int(w) <= len(runs) for w in words):
            print(bad(f"Please use numbers from 1 to {len(runs)}."))
            continue
        chosen = list(dict.fromkeys(int(w) for w in words))
        if len(chosen) > MAX_RUNS:
            print(bad(f"Please choose {MAX_RUNS} or fewer."))
            continue
        return [runs[number - 1] for number in chosen]


def main():
    while True:
        # Reload each time, so a benchmark that has just finished appears.
        runs, unfinished = loadRuns()
        clearScreen()
        if not runs:
            print(bad(f"No finished benchmark runs found in {RESULTS}"))
            return 0
        showMenu(runs, unfinished)
        chosen = selectRuns(runs)
        if chosen is None:
            return 0
        clearScreen()
        showComparison(chosen)
        if input(label("\nPress Enter to compare others, or q to quit: ")).strip().lower() == "q":
            return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print()
