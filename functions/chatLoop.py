"""A simple chat in the terminal. The app uses the window in chatWindow.py instead."""
from collections.abc import Iterator
from contextlib import contextmanager
from io import UnsupportedOperation
import os
import sys
from threading import Event, Thread
from time import monotonic
from typing import TextIO

from functions.helpers import clearScreen
from functions.terminal import note
from classes.chat import Chat

from classes.colors import Colors

C = Colors()

def showProgress(stop: Event, output: TextIO):
    start = monotonic()
    status = ""
    while not stop.is_set():
        elapsed = int(monotonic() - start)
        status = f"Working for {elapsed} seconds..."
        print(f"\r{note(status)}", end="", flush=True, file=output)
        stop.wait(1)
    print(f"\r{' ' * len(status)}\r", end="", flush=True, file=output)


@contextmanager
def workingTimer() -> Iterator[None]:
    """Show how long the model has been working, until the block ends."""
    output = sys.stdout
    try:
        descriptor = output.fileno()
    except (AttributeError, UnsupportedOperation):
        owns_output = False
    else:
        # Model loading temporarily redirects stdout; retain the original output.
        output.flush()
        output = os.fdopen(
            os.dup(descriptor), "w", encoding=output.encoding, errors=output.errors
        )
        owns_output = True

    try:
        stop = Event()
        progress = Thread(target=showProgress, args=(stop, output))
        progress.start()
        try:
            yield
        finally:
            stop.set()
            progress.join()
    finally:
        if owns_output:
            output.close()


def chatLoop(chat: Chat):
    clearScreen()
    chatting = True
    while chatting:
        user_input = input(f"\n{C.g}You: {C._r}")
        if user_input.lower() in ["exit", "quit"]:
            chatting = False
            print(note("Exiting chat..."))
        else:
            with workingTimer():
                response = chat.send(user_input)
            print(f"\n{C.b}Model: {C._r}{response}")