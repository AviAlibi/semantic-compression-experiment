"""Colors for terminal output, so each one means the same thing everywhere."""
import os
import sys

from colorama import Fore, just_fix_windows_console

from classes.colors import Colors


just_fix_windows_console()


def paint(text: object, code: str) -> str:
    """Color text, or leave it plain when the output goes to a file."""
    if "NO_COLOR" in os.environ or not (sys.stdout.isatty() or "FORCE_COLOR" in os.environ):
        return str(text)
    return f"{code}{text}{Colors._r}"


def heading(text: object) -> str:
    return paint(text, Fore.LIGHTMAGENTA_EX)


def label(text: object) -> str:
    return paint(text, Colors.c)


def value(text: object) -> str:
    return paint(text, Colors.y)


def good(text: object) -> str:
    return paint(text, Colors.g)


def bad(text: object) -> str:
    return paint(text, Fore.LIGHTRED_EX)


def note(text: object) -> str:
    return paint(text, Fore.LIGHTBLACK_EX)


def option(number: int, text: object) -> str:
    """One line of a numbered menu."""
    return f"{value(f'{number}.')} {label(text)}"
