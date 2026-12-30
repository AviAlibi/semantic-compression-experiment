from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable

from llama_cpp.llama_types import ChatCompletionRequestMessage, CompletionUsage

from classes.chat import Chat, CompressionMethod, DEFAULT_CONTEXT_TOKENS
from classes.message import Message, Sender
from functions.gpuDetection import detectGpu
from functions.helpers import getModels
from functions.dictionaryCompression import fromShorthand
from functions.setParentFolder import load_folder, save_folder


BACKGROUND = "#1e1e1e"
SURFACE = "#252526"
CONTROL = "#383838"
HOVER = "#4a4a4a"
BORDER = "#555555"
FOREGROUND = "#eeeeee"
DISABLED = "#999999"
ACCENT = "#4d9ee8"
UNLIMITED = "unlimited"


@dataclass
class PreparedContext:
    """What is about to be sent to the model, for the context panel."""
    messages: list[Message]
    request: list[ChatCompletionRequestMessage]
    compressed: bool


class ChatWindow:
    """The app's window: settings on top, chat and context panel below.

    Loading a model and writing replies are slow, so they run on a background
    thread. Only the main thread may touch the window, so the background thread
    puts results in self.events, and pollEvents picks them up.
    """
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Semantic Compression Experiment")
        self.root.geometry("1200x750")
        self.root.minsize(800, 500)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.chat: Chat | None = None
        self.events: Queue[tuple[str, object]] = Queue()
        self.busy = False
        self.close_when_idle = False
        self.started = 0.0
        self.stage = ""
        self.pending_text = ""
        self.display_messages: list[Message] = []
        self.context_label = "Saved context"
        self.last_request: list[ChatCompletionRequestMessage] | None = None
        self.request_label = "No request sent yet"
        self.compressed: bool | None = None
        self.last_usage: CompletionUsage | None = None

        self.folder = tk.StringVar()
        self.model = tk.StringVar()
        self.compression = tk.StringVar(value="none")
        self.token_limit = tk.StringVar(value=str(DEFAULT_CONTEXT_TOKENS))
        self.max_response = tk.StringVar(value=UNLIMITED)
        self.compress_every = tk.StringVar(value="0")
        self.gpu_status = detectGpu()
        self.allow_gpu = tk.StringVar(value="false")
        self.status = tk.StringVar(value="Select a models folder and model.")
        self.progress = tk.StringVar()
        self.input_text = tk.StringVar()
        self.configureTheme()
        self.build()

        folder = load_folder()
        if folder and Path(folder).is_dir():
            self.setFolder(Path(folder), save=False)
        self.updateControls()
        self.renderContext()
        self.root.after(100, self.pollEvents)

    def configureTheme(self):
        self.root.configure(background=BACKGROUND)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            ".", background=BACKGROUND, foreground=FOREGROUND,
            fieldbackground=SURFACE, bordercolor=BORDER, troughcolor=SURFACE,
            lightcolor=CONTROL, darkcolor=BACKGROUND,
            selectbackground=CONTROL, selectforeground=FOREGROUND,
        )
        style.map(
            ".", background=[("disabled", BACKGROUND), ("active", BACKGROUND)],
            foreground=[("disabled", DISABLED)],
            selectbackground=[("!focus", CONTROL)],
            selectforeground=[("!focus", FOREGROUND)],
        )
        style.configure("TLabelframe", background=BACKGROUND, bordercolor=BORDER)
        style.configure("TLabelframe.Label", background=BACKGROUND, foreground=FOREGROUND)
        style.configure("TButton", background=CONTROL, foreground=FOREGROUND)
        style.map(
            "TButton",
            background=[("disabled", BACKGROUND), ("pressed", CONTROL), ("active", HOVER)],
            foreground=[("disabled", DISABLED)],
            lightcolor=[("pressed", CONTROL)],
            darkcolor=[("pressed", BACKGROUND)],
        )
        style.configure(
            "TEntry", fieldbackground=SURFACE, foreground=FOREGROUND,
            insertcolor=FOREGROUND, bordercolor=BORDER,
        )
        style.map(
            "TEntry",
            fieldbackground=[("disabled", BACKGROUND)],
            foreground=[("disabled", DISABLED)],
        )
        style.configure(
            "TCombobox", background=CONTROL, fieldbackground=SURFACE,
            foreground=FOREGROUND, arrowcolor=FOREGROUND, bordercolor=BORDER,
        )
        style.map(
            "TCombobox",
            background=[("disabled", BACKGROUND), ("pressed", CONTROL), ("active", HOVER)],
            fieldbackground=[("disabled", BACKGROUND), ("readonly", SURFACE)],
            foreground=[("disabled", DISABLED), ("readonly", FOREGROUND)],
            arrowcolor=[("disabled", DISABLED)],
            selectbackground=[("readonly", SURFACE)],
            selectforeground=[("readonly", FOREGROUND)],
        )
        style.configure("TPanedwindow", background=BACKGROUND)
        style.configure(
            "Vertical.TScrollbar", background=CONTROL, troughcolor=SURFACE,
            arrowcolor=FOREGROUND, bordercolor=BACKGROUND,
        )
        style.map("Vertical.TScrollbar", background=[("active", HOVER)])
        style.configure(
            "Horizontal.TProgressbar", background=ACCENT, troughcolor=SURFACE,
            bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT,
        )
        self.root.option_add("*TCombobox*Listbox.background", SURFACE)
        self.root.option_add("*TCombobox*Listbox.foreground", FOREGROUND)
        self.root.option_add("*TCombobox*Listbox.selectBackground", CONTROL)
        self.root.option_add("*TCombobox*Listbox.selectForeground", FOREGROUND)

    @staticmethod
    def createTextArea(parent: ttk.LabelFrame) -> tuple[ttk.Frame, tk.Text]:
        frame = ttk.Frame(parent)
        text = tk.Text(
            frame, wrap=tk.WORD, state="disabled", background=SURFACE,
            foreground=FOREGROUND, insertbackground=FOREGROUND,
            selectbackground=CONTROL, selectforeground=FOREGROUND,
            relief=tk.FLAT, borderwidth=0, highlightthickness=1,
            highlightbackground=BORDER, highlightcolor=ACCENT,
        )
        scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        return frame, text

    def build(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        settings = ttk.LabelFrame(self.root, text="Model")
        settings.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 5))
        settings.columnconfigure(1, weight=1)

        self.folder_button = ttk.Button(settings, text="Models folder...", command=self.chooseFolder)
        self.folder_button.grid(row=0, column=0, padx=5, pady=5)
        ttk.Label(settings, textvariable=self.folder).grid(row=0, column=1, columnspan=4, sticky="w")
        ttk.Label(settings, text="Model:").grid(row=1, column=0, padx=5, sticky="e")
        self.model_select = ttk.Combobox(settings, textvariable=self.model, state="readonly")
        self.model_select.grid(row=1, column=1, sticky="ew", padx=5, pady=5)
        ttk.Label(settings, text="Compression:").grid(row=1, column=2, padx=5)
        self.compression_select = ttk.Combobox(
            settings, textvariable=self.compression, values=("none", "summary", "semantic", "dictionary"),
            state="readonly", width=10,
        )
        self.compression_select.grid(row=1, column=3, padx=5)
        self.compression_select.bind(
            "<<ComboboxSelected>>", lambda _event: self.updateControls()
        )
        self.load_button = ttk.Button(settings, text="Load model", command=self.loadModel)
        self.load_button.grid(row=1, column=4, padx=5)
        self.unload_button = ttk.Button(settings, text="Unload model", command=self.unloadModel)
        self.unload_button.grid(row=1, column=5, padx=5)
        ttk.Label(settings, text="Context tokens:").grid(row=2, column=0, padx=5, sticky="e")
        options = ttk.Frame(settings)
        options.grid(row=2, column=1, columnspan=5, sticky="w")
        self.token_limit_entry = ttk.Entry(options, textvariable=self.token_limit, width=12)
        self.token_limit_entry.pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Label(options, text="Max response tokens:").pack(side=tk.LEFT, padx=(15, 5))
        self.max_response_select = ttk.Combobox(
            options, textvariable=self.max_response, width=10,
            values=(UNLIMITED, "320", "1024", "2048", "4096"),
        )
        self.max_response_select.pack(side=tk.LEFT)
        ttk.Label(options, text="Compress every X messages (0 = by size):").pack(
            side=tk.LEFT, padx=(15, 5)
        )
        self.compress_every_entry = ttk.Entry(options, textvariable=self.compress_every, width=6)
        self.compress_every_entry.pack(side=tk.LEFT)

        ttk.Label(settings, text="Allow GPU Utilization?").grid(
            row=3, column=0, padx=5, sticky="e"
        )
        gpu_options = ttk.Frame(settings)
        gpu_options.grid(row=3, column=1, columnspan=5, sticky="w")
        self.gpu_select = ttk.Combobox(
            gpu_options, textvariable=self.allow_gpu, values=("false", "true"),
            state="readonly", width=10,
        )
        self.gpu_select.pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Label(
            gpu_options, text=self.gpu_status.reason, foreground=DISABLED
        ).pack(side=tk.LEFT, padx=5)

        ttk.Label(self.root, textvariable=self.status).grid(
            row=1, column=0, sticky="w", padx=12, pady=5
        )
        panes = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        panes.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))

        chat_frame = ttk.LabelFrame(panes, text="Chat")
        chat_frame.columnconfigure(0, weight=1)
        chat_frame.rowconfigure(0, weight=1)
        transcript_frame, self.transcript = self.createTextArea(chat_frame)
        self.transcript.tag_configure("You", foreground="#80d99c")
        self.transcript.tag_configure("Model", foreground="#92c4ff")
        self.transcript.tag_configure("System", foreground="#ff9a93")
        transcript_frame.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        ttk.Label(chat_frame, textvariable=self.progress).grid(
            row=1, column=0, columnspan=2, sticky="w", padx=5
        )
        # Shares the progress row, which is empty whenever this is shown.
        self.continue_prompt = ttk.Frame(chat_frame)
        self.continue_prompt.grid(row=1, column=0, columnspan=2, sticky="w", padx=5)
        ttk.Label(
            self.continue_prompt, text="The reply was cut off. Keep generating?"
        ).pack(side=tk.LEFT)
        ttk.Button(
            self.continue_prompt, text="Keep generating", command=self.continueReply
        ).pack(side=tk.LEFT, padx=5)
        ttk.Button(
            self.continue_prompt, text="Stop here", command=self.continue_prompt.grid_remove
        ).pack(side=tk.LEFT)
        self.continue_prompt.grid_remove()
        self.progress_bar = ttk.Progressbar(chat_frame, mode="indeterminate")
        self.progress_bar.grid(row=2, column=0, columnspan=2, sticky="ew", padx=5, pady=(0, 5))
        self.entry = ttk.Entry(chat_frame, textvariable=self.input_text)
        self.entry.grid(row=3, column=0, sticky="ew", padx=(5, 2), pady=(0, 5))
        self.entry.bind("<Return>", lambda _: self.sendMessage())
        self.send_button = ttk.Button(chat_frame, text="Send", command=self.sendMessage)
        self.send_button.grid(row=3, column=1, padx=(2, 5), pady=(0, 5))
        panes.add(chat_frame, weight=1)

        context_frame = ttk.LabelFrame(panes, text="Backend context")
        context_frame.columnconfigure(0, weight=1)
        context_frame.rowconfigure(0, weight=1)
        context_text_frame, self.context_view = self.createTextArea(context_frame)
        context_text_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        panes.add(context_frame, weight=1)

    def setFolder(self, folder: Path, save: bool):
        try:
            folder = folder.resolve()
            models = getModels(folder)
            if save:
                save_folder(folder)
        except (OSError, UnicodeError) as error:
            messagebox.showerror("Models folder", str(error), parent=self.root)
            return
        self.folder.set(str(folder))
        self.model_select.configure(values=models)
        self.model.set("")
        if not models:
            self.status.set("No files found in the selected folder.")

    def chooseFolder(self):
        folder = filedialog.askdirectory(
            parent=self.root, title="Select Models Folder", initialdir=self.folder.get() or None
        )
        if folder:
            self.setFolder(Path(folder), save=True)

    def updateControls(self):
        """Enable only what can be used now; settings lock once a model is loaded."""
        selecting = not self.busy and self.chat is None
        chatting = not self.busy and self.chat is not None
        self.folder_button.configure(state="normal" if selecting else "disabled")
        self.model_select.configure(state="readonly" if selecting else "disabled")
        self.compression_select.configure(state="readonly" if selecting else "disabled")
        self.token_limit_entry.configure(state="normal" if selecting else "disabled")
        self.max_response_select.configure(state="normal" if selecting else "disabled")
        self.compress_every_entry.configure(
            state="normal" if selecting and self.compression.get() != "none" else "disabled"
        )
        self.gpu_select.configure(
            state="readonly" if selecting and self.gpu_status.available else "disabled"
        )
        self.load_button.configure(state="normal" if selecting else "disabled")
        self.unload_button.configure(state="normal" if chatting else "disabled")
        self.entry.configure(state="normal" if chatting else "disabled")
        self.send_button.configure(state="normal" if chatting else "disabled")

    def startWork(self, stage: str, action: Callable[[], object], result_event: str):
        """Run action in the background, then report its result as result_event."""
        self.busy = True
        self.continue_prompt.grid_remove()
        self.stage = stage
        self.started = monotonic()
        self.updateControls()
        self.updateProgress()
        self.progress_bar.start()

        def run():
            try:
                result = action()
            except Exception as error:
                self.events.put(("error", error))
            else:
                self.events.put((result_event, result))

        try:
            Thread(target=run, daemon=True).start()
        except RuntimeError as error:
            self.events.put(("error", error))

    def loadModel(self):
        folder = self.folder.get()
        name = self.model.get()
        path = Path(folder) / name
        if not folder or not name or not path.is_file():
            messagebox.showerror("Load model", "Select an existing model file.", parent=self.root)
            return
        try:
            token_limit = int(self.token_limit.get().strip())
        except ValueError:
            messagebox.showerror("Context tokens", "Enter a whole number of tokens.", parent=self.root)
            return
        if not 0 < token_limit <= 2**32 - 1:
            messagebox.showerror(
                "Context tokens", "Enter a token limit from 1 to 4294967295.", parent=self.root
            )
            return
        response_text = self.max_response.get().strip().lower()
        max_response = None
        if response_text != UNLIMITED:
            if not response_text.isdecimal() or int(response_text) < 1:
                messagebox.showerror(
                    "Max response tokens",
                    f"Enter a whole number of at least 1, or '{UNLIMITED}'.",
                    parent=self.root,
                )
                return
            max_response = int(response_text)
        use_gpu = self.gpu_status.available and self.allow_gpu.get() == "true"
        compression = CompressionMethod[self.compression.get().upper()]
        compress_every = 0
        if compression != CompressionMethod.NONE:
            every_text = self.compress_every.get().strip()
            if not every_text.isdecimal():
                messagebox.showerror(
                    "Compress every X messages",
                    "Enter a whole number of messages, or 0 to compress by size.",
                    parent=self.root,
                )
                return
            compress_every = int(every_text)
        self.startWork(
            "Loading model",
            lambda: Chat(
                model_path=str(path), compression_method=compression,
                tokenLimit=token_limit, useGpu=use_gpu, maxResponseTokens=max_response,
                compressEvery=compress_every,
            ),
            "loaded",
        )

    def unloadModel(self):
        if self.chat is None:
            return
        if self.chat.messages and not messagebox.askyesno(
            "Unload model", "Unload the model and discard this conversation?", parent=self.root
        ):
            return
        try:
            self.chat.model.close()
        except (OSError, RuntimeError) as error:
            messagebox.showerror("Unload model", str(error), parent=self.root)
            return
        self.chat = None
        self.continue_prompt.grid_remove()
        self.display_messages = []
        self.last_request = None
        self.last_usage = None
        self.compressed = None
        self.context_label = "Saved context"
        self.request_label = "No request sent yet"
        self.replaceText(self.transcript, "")
        self.status.set("Select a model and load it to start a new conversation.")
        self.updateControls()
        self.renderContext()

    def sendMessage(self):
        chat = self.chat
        text = self.input_text.get()
        if self.busy or chat is None or not text.strip():
            return
        self.pending_text = text
        self.input_text.set("")
        self.appendChat("You", text)
        self.last_request = None
        self.last_usage = None
        self.compressed = None
        self.request_label = "Preparing request"
        self.renderContext()

        def prepared(
            messages: list[Message],
            request: list[ChatCompletionRequestMessage],
            compressed: bool,
        ):
            self.events.put(("prepared", PreparedContext(messages, request, compressed)))

        self.startWork(
            "Preparing context",
            lambda: chat.send(text, onContextPrepared=prepared),
            "reply",
        )

    def continueReply(self):
        if self.busy or self.chat is None:
            return
        self.pending_text = ""
        self.startWork("Continuing reply", self.chat.continueReply, "continued")

    def pollEvents(self):
        """Show results from the background thread, ten times a second.

        prepared: the request is ready and the model is starting its reply
        stage: new progress text
        loaded, reply, continued: the work finished
        error: the work failed, and the saved conversation is unchanged
        """
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "prepared" and isinstance(value, PreparedContext):
                    self.display_messages = value.messages
                    self.context_label = "Prepared context (not yet saved)"
                    self.last_request = value.request
                    self.request_label = "Request being generated"
                    self.compressed = value.compressed
                    self.stage = "Generating response"
                    self.renderContext()
                    continue
                if kind == "stage" and isinstance(value, str):
                    self.stage = value
                    continue
                self.busy = False
                self.progress_bar.stop()
                self.progress.set("")
                if kind == "loaded" and isinstance(value, Chat):
                    self.chat = value
                    self.chat.onStatus = lambda text: self.events.put(("stage", text))
                    self.display_messages = value.messages
                    self.status.set("Model loaded. Enter a message to begin.")
                elif (
                    kind in ("reply", "continued")
                    and isinstance(value, str) and self.chat is not None
                ):
                    if kind == "reply":
                        self.appendChat("Model", value)
                    else:
                        self.extendReply(value)
                    self.display_messages = self.chat.messages
                    self.context_label = "Saved context"
                    self.request_label = "Last completed request"
                    self.last_usage = self.chat.lastUsage
                    self.status.set("Ready.")
                    if self.chat.canContinue():
                        self.continue_prompt.grid()
                    elif self.chat.lastResponseTruncated:
                        self.status.set("The reply was cut off because the context is full.")
                elif kind == "error" and isinstance(value, Exception):
                    if self.chat is not None:
                        self.display_messages = self.chat.messages
                        self.context_label = "Saved context"
                        self.request_label = (
                            "Last request failed" if self.last_request is not None
                            else "Request was not sent"
                        )
                        if self.pending_text:
                            self.input_text.set(self.pending_text)
                            self.appendChat("System", "Request failed; it was not saved.")
                        else:
                            self.appendChat("System", "The reply could not be continued.")
                    self.status.set("An error occurred.")
                    messagebox.showerror(
                        "Error", f"{type(value).__name__}: {value}", parent=self.root
                    )
                else:
                    raise RuntimeError(f"Unexpected background event: {kind}")
                self.updateControls()
                self.renderContext()
                if self.close_when_idle:
                    self.root.destroy()
                    return
        except Empty:
            pass

        if self.busy:
            self.updateProgress()
        self.root.after(100, self.pollEvents)

    def updateProgress(self):
        elapsed = int(monotonic() - self.started)
        text = f"{self.stage}... Working for {elapsed} seconds"
        self.status.set(text)
        self.progress.set(text)

    def appendChat(self, sender: str, text: str):
        self.transcript.configure(state="normal")
        self.transcript.insert(tk.END, f"{sender}: ", (sender,))
        self.transcript.insert(tk.END, text)
        if sender == "Model":
            # Marks where a continued reply is added.
            self.transcript.mark_set("reply_end", "end-1c")
            self.transcript.mark_gravity("reply_end", tk.LEFT)
        self.transcript.insert(tk.END, "\n\n")
        self.transcript.configure(state="disabled")
        self.transcript.see(tk.END)

    def extendReply(self, text: str):
        """Add text to the last reply, for one that was cut off and then continued."""
        self.transcript.configure(state="normal")
        self.transcript.mark_gravity("reply_end", tk.RIGHT)
        self.transcript.insert("reply_end", text)
        self.transcript.mark_gravity("reply_end", tk.LEFT)
        self.transcript.configure(state="disabled")
        self.transcript.see(tk.END)

    @staticmethod
    def replaceText(widget: tk.Text, text: str):
        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def renderContext(self):
        """Rebuild the panel that shows what the model receives."""
        chat = self.chat
        context_limit = response_limit = gpu = "(not loaded)"
        if chat:
            response_limit = (
                UNLIMITED if chat.maxResponseTokens is None
                else f"{chat.maxResponseTokens} tokens"
            )
            gpu = "true" if chat.useGpu else "false"
            actual_limit = chat.model.n_ctx()
            context_limit = f"{actual_limit} tokens"
            if actual_limit != chat.tokenLimit:
                context_limit += f" (requested {chat.tokenLimit})"
        lines = [
            f"Model: {chat.model_path if chat else '(not loaded)'}",
            f"Compression: {chat.compression_method.name.lower() if chat else '(not loaded)'}",
            f"Context limit: {context_limit}",
            f"Max response: {response_limit}",
            f"GPU allowed: {gpu}",
        ]
        if self.last_usage is not None:
            lines.extend([
                f"Last request prompt: {self.last_usage['prompt_tokens']} tokens",
                f"Last response: {self.last_usage['completion_tokens']} tokens",
                f"Last request total: {self.last_usage['total_tokens']} tokens",
            ])
        else:
            unavailable = (
                "(unavailable from model)"
                if self.request_label == "Last completed request"
                else "(not available yet)"
            )
            lines.extend([
                f"Last request prompt: {unavailable}",
                f"Last response: {unavailable}",
                f"Last request total: {unavailable}",
            ])
        compression = "(not available yet)"
        if self.compressed is not None:
            compression = "yes" if self.compressed else "no"
        lines.append(f"Compression applied to request: {compression}")

        summaries = [
            m.rawText for m in self.display_messages if m.sender == Sender.SUMMARY
        ]
        lines.extend(["", "COMPRESSED MEMORY", "\n\n".join(summaries) or "(none yet)"])
        if summaries and chat and chat.compression_method == CompressionMethod.DICTIONARY:
            lines.extend(["", "SHORTHAND READ BACK", fromShorthand("\n".join(summaries))])
        lines.extend(["", self.context_label.upper()])
        if self.display_messages:
            for message in self.display_messages:
                if message.sender == Sender.SUMMARY:
                    continue
                lines.extend([f"{message.sender.value}:", message.rawText, ""])
        else:
            lines.append("(empty)")
        lines.extend(["", "LATEST REQUEST", self.request_label])
        if self.last_request:
            for message in self.last_request:
                lines.extend([f"{message['role']}:", str(message.get("content", "")), ""])
        else:
            lines.append("(empty)")
        self.replaceText(self.context_view, "\n".join(lines))

    def close(self):
        if self.busy:
            if messagebox.askyesno(
                "Work in progress",
                "Close the app after the current operation finishes?",
                parent=self.root,
            ):
                self.close_when_idle = True
            return
        self.root.destroy()
