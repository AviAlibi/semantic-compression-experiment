from __future__ import annotations

import json
import math
import os
import re
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from urllib.parse import urlsplit


MAX_STREAM_BYTES = 64 * 1024
MAX_INPUT_BYTES = 512 * 1024
DRIVER = r"""
import contextlib
import io
import json
import sys

request = json.loads(sys.stdin.read())
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        namespace = {"__name__": "__candidate__"}
        exec(compile(request["source"], "<candidate>", "exec"), namespace)
        value = namespace[request["entry_point"]](*request["args"], **request["kwargs"])
        if request["method"] is not None:
            value = getattr(value, request["method"])(*request["method_args"], **request["method_kwargs"])
        result = {"kind": "return", "value": value}
        encoded = json.dumps(result, allow_nan=False)
except BaseException as exc:
    encoded = json.dumps({
        "kind": "exception", "type": type(exc).__name__,
        "mro": [cls.__name__ for cls in type(exc).__mro__],
        "message": str(exc)[:1000],
    })
print(request["marker"] + encoded, flush=True)
"""


class SandboxError(Exception):
    pass


@dataclass(frozen=True)
class SandboxResult:
    status: str
    result: dict | None = None
    error: str | None = None


@dataclass(frozen=True)
class SandboxImage:
    image_id: str
    endpoint: str


def _docker_env(endpoint: str) -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("DOCKER_CONTEXT", None)
    environment["DOCKER_HOST"] = endpoint
    return environment


def _docker_command(
    args: list[str], timeout: float = 20, endpoint: str | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["docker", *args], capture_output=True, text=True, timeout=timeout, check=True,
            env=_docker_env(endpoint) if endpoint else None,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        raise SandboxError(f"Docker {' '.join(args[:2])} failed: {detail}") from exc


def _local_endpoint(endpoint: str) -> bool:
    if endpoint.lower().startswith("npipe:////./pipe/"):
        return True
    if os.name != "nt":
        parsed = urlsplit(endpoint)
        return parsed.scheme == "unix" and not parsed.netloc and parsed.path.startswith("/")
    return False


def resolve_local_image(image: str) -> SandboxImage:
    override = os.environ.get("DOCKER_HOST")
    if override and not os.environ.get("DOCKER_CONTEXT"):
        endpoint = override
    else:
        endpoint = _docker_command(["context", "inspect", "--format", "{{.Endpoints.docker.Host}}"]).stdout.strip()
    if not _local_endpoint(endpoint):
        raise SandboxError("Code validation requires a local Docker engine; remote Docker endpoints are not allowed")
    result = _docker_command(
        ["image", "inspect", image, "--format", "{{.Id}} {{.Os}}"], endpoint=endpoint,
    ).stdout.strip().split()
    if len(result) != 2 or not re.fullmatch(r"sha256:[0-9a-f]{64}", result[0]) or result[1] != "linux":
        raise SandboxError("The sandbox requires a local Linux image with an immutable image ID")
    return SandboxImage(result[0], endpoint)


def _remove_container(name: str, endpoint: str) -> None:
    try:
        _docker_command(["rm", "-f", name], endpoint=endpoint)
    except SandboxError as exc:
        if "No such container" not in str(exc):
            raise


def execute_check(
    image: SandboxImage, source: str, entry_point: str, check: dict, timeout_seconds: float,
) -> SandboxResult:
    if not _local_endpoint(image.endpoint) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image.image_id):
        raise SandboxError("A local Docker endpoint and immutable image ID are required")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Sandbox timeout must be a positive finite number")
    marker = f"BENCHMARK_{uuid.uuid4().hex}:"
    payload = json.dumps({
        "source": source,
        "entry_point": entry_point,
        "args": check.get("args", []),
        "kwargs": check.get("kwargs", {}),
        "method": check.get("method"),
        "method_args": check.get("method_args", []),
        "method_kwargs": check.get("method_kwargs", {}),
        "marker": marker,
    }, ensure_ascii=False).encode("utf-8")
    if len(payload) > MAX_INPUT_BYTES:
        return SandboxResult("error", error="Source and input exceed the sandbox input limit")
    name = f"semantic-bench-{uuid.uuid4().hex}"
    create = [
        "create", "--name", name, "--interactive", "--network", "none",
        "--read-only", "--memory", "256m", "--memory-swap", "256m", "--cpus", "1",
        "--pids-limit", "32", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", "65534:65534", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m",
        "--ulimit", "nofile=64:64", "--entrypoint", "python",
        image.image_id, "-I", "-S", "-c", DRIVER,
    ]
    process: subprocess.Popen[bytes] | None = None
    try:
        _docker_command(create, endpoint=image.endpoint)
    except SandboxError:
        _remove_container(name, image.endpoint)
        raise
    try:
        try:
            process = subprocess.Popen(
                ["docker", "start", "--attach", "--interactive", name],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=_docker_env(image.endpoint),
            )
        except OSError as exc:
            raise SandboxError(f"Could not start sandbox: {exc}") from exc
        if process.stdin is None or process.stdout is None or process.stderr is None:
            process.kill()
            process.wait()
            raise SandboxError("Docker did not provide the required sandbox streams")
        buffers = [bytearray(), bytearray()]
        overflow = threading.Event()
        write_error: list[str] = []

        def read_stream(stream, buffer: bytearray) -> None:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    return
                remaining = MAX_STREAM_BYTES - len(buffer)
                buffer.extend(chunk[:max(remaining, 0)])
                if len(chunk) > remaining:
                    overflow.set()

        def write_input() -> None:
            try:
                process.stdin.write(payload)
                process.stdin.close()
            except (BrokenPipeError, OSError, ValueError) as exc:
                write_error.append(str(exc))

        threads = [
            threading.Thread(target=read_stream, args=(process.stdout, buffers[0]), daemon=True),
            threading.Thread(target=read_stream, args=(process.stderr, buffers[1]), daemon=True),
            threading.Thread(target=write_input, daemon=True),
        ]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + timeout_seconds
        status = "completed"
        while process.poll() is None:
            if overflow.is_set():
                status = "output_limit"
                break
            if time.monotonic() >= deadline:
                status = "timeout"
                break
            time.sleep(0.02)
        if status != "completed":
            _remove_container(name, image.endpoint)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for thread in threads:
            thread.join(timeout=10)
        if any(thread.is_alive() for thread in threads):
            raise SandboxError("Sandbox streams did not close after execution")
        if overflow.is_set():
            return SandboxResult("output_limit", error="Sandbox output exceeded the limit")
        if status == "timeout":
            return SandboxResult("timeout", error=f"Sandbox exceeded {timeout_seconds:g} seconds")
        stderr = buffers[1].decode("utf-8", errors="replace")
        if process.returncode != 0:
            state_text = _docker_command(
                ["inspect", "--format", "{{json .State}}", name], endpoint=image.endpoint,
            ).stdout
            try:
                state = json.loads(state_text)
            except json.JSONDecodeError as exc:
                raise SandboxError(f"Docker returned invalid container state: {exc}") from exc
            if not isinstance(state, dict) or state.get("Status") != "exited":
                return SandboxResult("error", error=f"Docker attach failed: {stderr}")
            return SandboxResult(
                "runtime_error",
                error=f"Sandbox exited with code {state.get('ExitCode')}; OOM killed: {state.get('OOMKilled')}",
            )
        if write_error:
            return SandboxResult("error", error=f"Could not send sandbox input: {write_error[0]}")
        output = buffers[0].decode("utf-8", errors="replace")
        matches = [line[len(marker):] for line in output.splitlines() if line.startswith(marker)]
        if len(matches) != 1:
            return SandboxResult("runtime_error", error="Sandbox did not return exactly one valid result")
        try:
            result = json.loads(matches[0])
        except json.JSONDecodeError as exc:
            return SandboxResult("runtime_error", error=f"Sandbox returned invalid JSON: {exc}")
        if not isinstance(result, dict) or result.get("kind") not in ("return", "exception"):
            return SandboxResult("runtime_error", error="Sandbox returned an invalid result")
        return SandboxResult("completed", result=result)
    finally:
        try:
            _remove_container(name, image.endpoint)
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream is not None and not stream.closed:
                        try:
                            stream.close()
                        except BrokenPipeError:
                            pass
