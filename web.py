from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock
from urllib.parse import parse_qs, urlsplit

from markdown_it import MarkdownIt

from runtime import (
    MAX_OUTPUT_TOKENS, Conversation, GenerationCancelled, InferenceRuntime,
    Message, ModelConfig, ModelRuntime, split_model_output,
)


ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ROOT / "web" / "index.html",
    "/app.js": ROOT / "web" / "app.js",
    "/style.css": ROOT / "web" / "style.css",
}
MARKDOWN = MarkdownIt("commonmark", {"html": False}).disable("image")
MAX_BODY = 128 * 1024
logger = logging.getLogger(__name__)


class ConversationBusy(Exception):
    pass


def render_markdown(text: str) -> str:
    return MARKDOWN.render(text)


class ChatApplication:
    def __init__(self, runtime: InferenceRuntime) -> None:
        self.runtime = runtime
        self.conversation = Conversation(runtime)
        self.lock = Lock()
        self.active_id: str | None = None
        self.cancel_event: Event | None = None
        self.partial_text = ""
        self.active_thinking = False

    def state(self) -> dict:
        return {
            "messages": [
                {
                    **message,
                    "html": render_markdown(message["content"]),
                    "thinking_html": (
                        render_markdown(self.conversation.turns[(index - 2) // 2].thinking)
                        if message["role"] == "assistant" else ""
                    ),
                }
                for index, message in enumerate(self.conversation.messages)
                if message["role"] != "system"
            ],
            "statistics": self.conversation.statistics(),
            "load_seconds": self.runtime.load_seconds,
            "model_name": self.runtime.config.model_path.name,
            "default_max_new_tokens": self.runtime.config.max_new_tokens,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        }

    def send(
        self, text: str, request_id: str, max_new_tokens: int,
        enable_thinking: bool, no_output_limit: bool,
    ) -> dict:
        if not text.strip():
            raise ValueError("Message cannot be empty")
        with self.lock:
            if self.active_id is not None:
                raise ConversationBusy("A message is already processing")
            self.active_id = request_id
            cancel_event = Event()
            self.cancel_event = cancel_event
            self.partial_text = ""
            self.active_thinking = enable_thinking
            user: Message = {"role": "user", "content": text}
            messages = [*self.conversation.messages, user]
        try:
            def on_text(chunk: str) -> None:
                with self.lock:
                    self.partial_text += chunk

            result = self.runtime.generate(
                messages, cancel_event, max_new_tokens=max_new_tokens,
                enable_thinking=enable_thinking, on_text=on_text,
                no_output_limit=no_output_limit,
            )
            with self.lock:
                if cancel_event.is_set():
                    raise GenerationCancelled()
                self.conversation.messages.extend([
                    user, {"role": "assistant", "content": result.response},
                ])
                self.conversation.turns.append(result)
                self.active_id = None
                self.cancel_event = None
                return self.state()
        finally:
            with self.lock:
                if self.cancel_event is cancel_event:
                    self.active_id = None
                    self.cancel_event = None

    def progress(self, request_id: str) -> dict:
        with self.lock:
            if self.active_id != request_id:
                return {"active": False}
            thinking, answer = split_model_output(self.partial_text, self.active_thinking)
            return {"active": True, "thinking": thinking, "answer": answer}

    def cancel(self, request_id: str) -> None:
        with self.lock:
            if self.active_id != request_id or self.cancel_event is None:
                raise ConversationBusy("This message is no longer processing")
            self.cancel_event.set()

    def reset(self) -> dict:
        with self.lock:
            if self.active_id is not None:
                raise ConversationBusy("Cancel or wait for the current message first")
            self.conversation = Conversation(self.runtime)
            return self.state()


class LocalServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], application: ChatApplication) -> None:
        self.application = application
        super().__init__(address, ChatHandler)


class ChatHandler(BaseHTTPRequestHandler):
    @property
    def local_server(self) -> LocalServer:
        if not isinstance(self.server, LocalServer):
            raise TypeError("ChatHandler requires a LocalServer")
        return self.server

    def _local_request(self) -> bool:
        port = self.local_server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "").lower() not in allowed:
            return False
        origin = self.headers.get("Origin")
        if origin:
            parsed = urlsplit(origin)
            if parsed.scheme != "http" or parsed.netloc.lower() not in allowed:
                return False
        return True

    def _send(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: int, value: dict) -> None:
        self._send(status, json.dumps(value).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if not self._local_request():
            self._json(403, {"error": "Only local requests are allowed"})
            return
        parsed = urlsplit(self.path)
        if parsed.path == "/api/progress":
            request_id = parse_qs(parsed.query).get("request_id", [""])[0]
            self._json(200, self.local_server.application.progress(request_id))
            return
        if self.path == "/api/state":
            with self.local_server.application.lock:
                self._json(200, self.local_server.application.state())
            return
        asset = ASSETS.get(self.path)
        if asset is None:
            self._json(404, {"error": "Not found"})
            return
        content_type = mimetypes.guess_type(str(asset))[0] or "application/octet-stream"
        self._send(200, asset.read_bytes(), f"{content_type}; charset=utf-8")

    def do_POST(self) -> None:
        if not self._local_request():
            self._json(403, {"error": "Only local requests are allowed"})
            return
        if self.path not in ("/api/message", "/api/reset", "/api/cancel"):
            self._json(404, {"error": "Not found"})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Expected application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError(f"Request size must be between 1 and {MAX_BODY} bytes")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            if self.path == "/api/reset":
                result = self.local_server.application.reset()
            else:
                request_id = data.get("request_id")
                if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
                    raise ValueError("A valid request ID is required")
                if self.path == "/api/cancel":
                    self.local_server.application.cancel(request_id)
                    result = {"cancelling": True}
                else:
                    text = data.get("text")
                    if not isinstance(text, str):
                        raise ValueError("Message must be a string")
                    max_new_tokens = data.get("max_new_tokens", self.local_server.application.runtime.config.max_new_tokens)
                    enable_thinking = data.get("enable_thinking", False)
                    no_output_limit = data.get("no_output_limit", False)
                    if not isinstance(no_output_limit, bool):
                        raise ValueError("No output limit must be enabled or disabled")
                    if no_output_limit:
                        max_new_tokens = self.local_server.application.runtime.config.max_new_tokens
                    elif type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_OUTPUT_TOKENS:
                        raise ValueError(f"Output token limit must be an integer between 1 and {MAX_OUTPUT_TOKENS}")
                    if not isinstance(enable_thinking, bool):
                        raise ValueError("Thinking must be enabled or disabled")
                    result = self.local_server.application.send(
                        text, request_id, max_new_tokens, enable_thinking, no_output_limit,
                    )
            self._json(200, result)
        except GenerationCancelled:
            self._json(409, {"error": "Message cancelled", "cancelled": True})
        except ConversationBusy as exc:
            self._json(409, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception:
            logger.exception("Chat request failed")
            self._json(500, {"error": "Inference failed; see server console for details"})


def main(argv: list[str] | None = None, *, open_browser: bool = False) -> None:
    parser = argparse.ArgumentParser(description="Local browser chat demo")
    parser.add_argument("--model", type=Path, default=ModelConfig().model_path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-new-tokens", type=int, default=ModelConfig().max_new_tokens)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    print("Loading local model on CPU...", flush=True)
    runtime = ModelRuntime(ModelConfig(
        model_path=args.model, max_new_tokens=args.max_new_tokens
    ))
    server = LocalServer(("127.0.0.1", args.port), ChatApplication(runtime))
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Open {url} (Ctrl+C to stop)", flush=True)
    try:
        if open_browser:
            try:
                if not webbrowser.open(url):
                    logger.warning("Could not open a browser; visit %s manually", url)
            except (OSError, webbrowser.Error) as exc:
                logger.warning("Could not open a browser: %s; visit %s manually", exc, url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
