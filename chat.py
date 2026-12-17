import argparse
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from runtime import Conversation, ModelConfig, ModelRuntime


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chat with a local Qwen model")
    parser.add_argument("--model", type=Path, default=ModelConfig().model_path)
    parser.add_argument("--max-new-tokens", type=lambda value: int(value), default=ModelConfig().max_new_tokens)
    args = parser.parse_args(argv)
    console = Console()
    console.print("Loading local model on CPU...")
    runtime = ModelRuntime(ModelConfig(
        model_path=args.model, max_new_tokens=args.max_new_tokens
    ))
    conversation = Conversation(runtime)
    console.print(f"Model loaded in {runtime.load_seconds:.2f}s. Type 'exit' to quit.")
    console.print("Enter Markdown on one line. Type '/stats' for context growth.")
    while True:
        try:
            text = console.input("\n[bold cyan]You:[/] ")
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye.")
            break
        if text.strip().lower() == "exit":
            break
        if text.strip() == "/stats":
            show_stats(console, conversation)
            continue
        try:
            result = conversation.send(text)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            continue
        console.print("\n[bold magenta]Assistant:[/]")
        console.print(Markdown(result.response))
        metrics = result.metrics
        rate = metrics.tokens_per_second
        rate_text = f"{rate:.2f}" if rate is not None else "n/a"
        totals = conversation.statistics()[-1]
        console.print(
            f"[dim]Input {metrics.input_tokens} tokens | Output {metrics.output_tokens} "
            f"tokens | {rate_text} tokens/s | Cumulative input "
            f"{totals['cumulative_input_tokens']}, output "
            f"{totals['cumulative_output_tokens']}[/]"
        )
        if metrics.hit_token_limit:
            console.print(
                "[yellow]Response reached the output token limit and may be incomplete. "
                "Increase --max-new-tokens for longer replies.[/]"
            )


def show_stats(console: Console, conversation: Conversation) -> None:
    stats = conversation.statistics()
    if not stats:
        console.print("No turns yet.")
        return
    maximum = max(
        max(row["input_tokens"], row["cumulative_input_tokens"],
            row["cumulative_output_tokens"])
        for row in stats
    )
    table = Table(title="Context growth (I: input/turn, C: cumulative input, O: cumulative output)")
    for column in ("Turn", "Input", "Output", "Total input", "Total output", "I / C / O"):
        table.add_column(column)
    for row in stats:
        bars = [
            "#" * max(1, round(10 * row[key] / maximum)) if row[key] else "-"
            for key in ("input_tokens", "cumulative_input_tokens", "cumulative_output_tokens")
        ]
        table.add_row(
            str(row["turn"]), str(row["input_tokens"]), str(row["output_tokens"]),
            str(row["cumulative_input_tokens"]), str(row["cumulative_output_tokens"]),
            " / ".join(bars),
        )
    console.print(table)


if __name__ == "__main__":
    main()
