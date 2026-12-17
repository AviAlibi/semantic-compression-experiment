import argparse
from pathlib import Path

from chat import main as terminal_main
from web import main as web_main


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start the local Context Lab app")
    parser.add_argument("--terminal", action="store_true", help="Use terminal chat instead")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser")
    parser.add_argument("--model", type=Path, help="Local model directory")
    parser.add_argument("--max-new-tokens", type=int, help="Maximum generated tokens per reply")
    parser.add_argument("--port", type=int, help="Browser server port (default: 8000)")
    args = parser.parse_args(argv)
    if args.terminal and (args.no_browser or args.port is not None):
        parser.error("--no-browser and --port are only available for browser chat")

    forwarded = []
    if args.model is not None:
        forwarded.extend(["--model", str(args.model)])
    if args.max_new_tokens is not None:
        forwarded.extend(["--max-new-tokens", str(args.max_new_tokens)])
    if args.terminal:
        terminal_main(forwarded)
    else:
        if args.port is not None:
            forwarded.extend(["--port", str(args.port)])
        web_main(forwarded, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
