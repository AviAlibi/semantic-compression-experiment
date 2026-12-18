import argparse
import re
import sys
from pathlib import Path

import psutil

from chat import main as terminal_main
from web import main as web_main


ROOT = Path(__file__).resolve().parent


def stop_old_browser_instances() -> None:
    current = psutil.Process()
    current_user = current.username()
    protected = {current.pid, *(parent.pid for parent in current.parents())}
    old_processes: list[psutil.Process] = []
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid in protected or not re.fullmatch(
            r"python(?:w|[0-9.]+)?(?:\.exe)?", process.info["name"] or "", re.IGNORECASE
        ):
            continue
        try:
            command = process.cmdline()
            if len(command) < 2 or Path(command[1]).name.lower() not in ("main.py", "web.py"):
                continue
            if process.username() != current_user:
                continue
            script = (Path(process.cwd()) / command[1]).resolve()
            if script not in (ROOT / "main.py", ROOT / "web.py"):
                continue
            if script == ROOT / "main.py" and "--terminal" in command[2:]:
                continue
            old_processes.append(process)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as exc:
            print(f"Could not inspect Python process {process.pid}: {exc}", file=sys.stderr)

    # Old servers can keep the port and serve a stale backend alongside newer browser assets.
    for process in old_processes:
        try:
            print(f"Stopping previous browser app (PID {process.pid}).", flush=True)
            process.terminate()
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as exc:
            raise RuntimeError(f"Cannot stop previous browser app (PID {process.pid})") from exc
    _, alive = psutil.wait_procs(old_processes, timeout=5)
    if alive:
        raise RuntimeError(f"Previous browser app did not stop: {', '.join(str(p.pid) for p in alive)}")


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
        stop_old_browser_instances()
        if args.port is not None:
            forwarded.extend(["--port", str(args.port)])
        web_main(forwarded, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
