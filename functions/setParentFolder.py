"""Remembers which folder holds the models, in config.json."""
import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

from functions.terminal import bad, heading, label, value


CONFIG_FILE = Path(__file__).resolve().parents[1] / "config.json"


def load_folder():
    try:
        config = json.loads(CONFIG_FILE.read_text())
        return config.get("models_folder", "")
    except (ValueError, OSError):
        return ""

def save_folder(folder):
    config = {"models_folder": str(folder)}
    CONFIG_FILE.write_text(json.dumps(config, indent=4))

def choose_folder():
    root = tk.Tk()
    root.withdraw()
    try:
        return filedialog.askdirectory(title="Select Models Folder")
    finally:
        root.destroy()


def setParentFolder():
    """Confirm the saved folder in the terminal, or ask for another one."""
    folder = load_folder()

    while True:
        if folder and Path(folder).is_dir():
            folder_path = Path(folder).resolve()
            print(f"\n{heading('Models folder:')} {value(folder_path)}\n")
            for entry in sorted(folder_path.iterdir()):
                print(label(f"  {entry.name}"))
            while True:
                answer = input(f"\n{label('Is this correct?')} {value('(y/n)')}: ").strip().lower()
                if answer in ("y", "n"):
                    break
            if answer == "y":
                save_folder(folder_path)
                return folder_path
        elif folder:
            print(bad(f"Folder not found: {folder}"))

        folder = choose_folder()
        if not folder:
            print(bad("No folder selected. Please select a folder."))