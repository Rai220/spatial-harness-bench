"""Run a file agent in a fresh Docker container, without evaluator mounts."""

import json
import os
import re
import subprocess
import tarfile
from dataclasses import dataclass, replace
from io import BytesIO
from selectors import EVENT_READ, DefaultSelector
from tempfile import TemporaryFile
from time import monotonic
from uuid import uuid4

from .svg import MAX_SVG_BYTES as MAX_ANSWER_BYTES

PUBLIC_FILES = ("template.svg", "task.json", "prompt.txt")
NATIVE_AGENTS = ("codex", "claude-code")
_LOG_LIMIT = 64 * 1024
_EVENT_LIMIT = 1024 * 1024
_CONTROL_TIMEOUT = 20
_OUTPUT_LIMITS = ("length", "max_tokens", "max_output_tokens", "output_limit")
_USAGE_KEYS = ("input_tokens", "output_tokens", "reasoning_output_tokens", "cached_input_tokens",
               "cache_write_input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


@dataclass(frozen=True)
class SandboxResult:
    answer: bytes | None = None
    stdout: bytes = b""
    stderr: bytes = b""
    technical_error: str | None = None
    agent_error: str | None = None
    returncode: int | None = None
    logs_truncated: bool = False
    error_code: str | None = None
    native_metrics: dict | None = None
    worker_seconds: float | None = None


def _counters(raw, keys: tuple[str, ...]) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    return {k: raw[k] for k in keys if type(raw.get(k)) is int and 0 <= raw[k] < 2**63}


class _NativeEvents:
    """Inspect complete native JSONL records independently of retained log bytes."""

    def __init__(self, agent: str):
        self.agent = agent
        self.pending = bytearray()
        self.discard = False
        self.completed = False
        self.error: str | None = None
        self.claude_stop = None
        self.reported: dict = {}
        self.tool_events = 0
        self.answer_revision_events = 0

    def metrics(self) -> dict:
        # Observed events need not be a complete count (a run may stop early).
        # Absence of any event family is not evidence of a zero value.
        stats = dict(self.reported)
        if self.tool_events:
            stats["observed_tool_events"] = self.tool_events
        if self.answer_revision_events:
            stats["observed_answer_revision_events"] = self.answer_revision_events
        return stats

    def _usage(self, event: dict) -> None:
        if usage := _counters(event.get("usage"), _USAGE_KEYS):
            self.reported["reported_tokens"] = usage

    def feed(self, chunk: bytes) -> None:
        lines = chunk.split(b"\n")
        for i, part in enumerate(lines):
            if not self.discard:
                if len(self.pending) + len(part) <= _EVENT_LIMIT:
                    self.pending.extend(part)
                else:
                    prefix = self.pending.lstrip() or part.lstrip()
                    if not prefix or prefix.startswith(b"{"):
                        self.completed = False
                        if self.error is None:
                            self.error = "harness_execution"
                    self.pending.clear()
                    self.discard = True
            if i + 1 < len(lines):
                self.finish()
                self.discard = False

    def finish(self) -> None:
        if not self.pending:
            return
        try:
            event = json.loads(self.pending)
        except (ValueError, RecursionError):
            return
        finally:
            self.pending.clear()
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if self.agent == "codex":
            if kind == "turn.failed":
                error = event.get("error")
                reason = error.get("code") if isinstance(error, dict) else None
                self.error = "output_limit" if reason in _OUTPUT_LIMITS else "provider_error"
                self.completed = False
            elif kind == "turn.completed":
                self.error = None
                self.completed = True
                self._usage(event)
            elif kind == "item.completed" and isinstance(item := event.get("item"), dict):
                if item.get("type") in ("command_execution", "mcp_tool_call", "web_search"):
                    self.tool_events += 1
                if item.get("type") == "file_change" and isinstance(changes := item.get("changes"), list):
                    if any(isinstance(change, dict) and change.get("kind") in ("add", "update")
                           and change.get("path") in ("answer.svg", "./answer.svg", "/task/answer.svg")
                           for change in changes):
                        self.answer_revision_events += 1
        elif kind == "assistant":
            message = event.get("message")
            if isinstance(message, dict) and isinstance(blocks := message.get("content"), list):
                for block in blocks:
                    if not isinstance(block, dict) or block.get("type") != "tool_use":
                        continue
                    self.tool_events += 1
                    params = block.get("input")
                    if (block.get("name") in ("Write", "Edit") and isinstance(params, dict)
                            and params.get("file_path") in ("answer.svg", "./answer.svg", "/task/answer.svg")):
                        self.answer_revision_events += 1
            stop = message.get("stop_reason") if isinstance(message, dict) else None
            error = event.get("error")
            self.claude_stop = ("output_limit" if stop in _OUTPUT_LIMITS or error in _OUTPUT_LIMITS
                                else "provider_error" if error else None)
        elif kind == "result":
            self._usage(event)
            self.reported.update(_counters(event, ("duration_ms", "duration_api_ms", "num_turns")))
            subtype = event.get("subtype")
            if event.get("is_error") is True or (isinstance(subtype, str) and subtype.startswith("error_")):
                self.error = self.claude_stop or (
                    "harness_execution" if subtype in ("error_max_turns", "error_max_budget_usd")
                    else "provider_error"
                )
                self.completed = False
            elif subtype == "success" or event.get("is_error") is False:
                self.error = self.claude_stop
                self.completed = self.error is None


@dataclass(frozen=True)
class _DockerResult:
    returncode: int | None
    stdout: bytes = b""
    stderr: bytes = b""
    truncated: bool = False
    native_code: str | None = None
    native_metrics: dict | None = None
    worker_seconds: float | None = None


def _docker(*args: str, stdin: bytes = b"", timeout: float = _CONTROL_TIMEOUT,
            limit: int = _LOG_LIMIT, native_agent: str | None = None) -> _DockerResult:
    started = monotonic()
    deadline = started + timeout
    streams = [bytearray(), bytearray()]
    events = [_NativeEvents(native_agent), _NativeEvents(native_agent)] if native_agent else []
    truncated = False
    # File-backed finite stdin prevents a write-before-read deadlock.
    with TemporaryFile() as payload:
        payload.write(stdin)
        payload.seek(0)
        with subprocess.Popen(["docker", *args], stdin=payload, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as proc, DefaultSelector() as selector:
            assert proc.stdout is not None and proc.stderr is not None
            try:
                selector.register(proc.stdout, EVENT_READ, 0)
                selector.register(proc.stderr, EVENT_READ, 1)
                while selector.get_map():
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(args, timeout)
                    for key, _ in selector.select(remaining):
                        chunk = os.read(key.fd, 64 * 1024)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        stream = streams[key.data]
                        space = limit - len(stream)
                        stream.extend(chunk[:space])
                        truncated |= len(chunk) > space
                        if events:
                            events[key.data].feed(chunk)
                returncode = proc.wait(timeout=max(0, deadline - monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                returncode = None
            except BaseException:
                proc.kill()
                raise
    code = None
    metrics = None
    if events:
        if returncode is not None:
            for stream in events:
                stream.finish()
            code = events[0].error or (None if events[0].completed else events[1].error)
        metrics = events[0].metrics() or events[1].metrics() or None
    return _DockerResult(returncode, bytes(streams[0]), bytes(streams[1]), truncated, code, metrics,
                         round(monotonic() - started, 3))


class _TransportError(RuntimeError):
    pass


class _ArtifactError(ValueError):
    pass


def _required(result: _DockerResult, stage: str) -> bytes:
    if result.returncode is None:
        raise _TransportError(f"{stage}: Docker operation timed out")
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()[:1500]
        raise _TransportError(f"{stage}: {detail or 'Docker operation failed'}")
    return result.stdout


def _input_archive(files: dict[str, bytes]) -> bytes:
    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        directory = tarfile.TarInfo("task")
        directory.type, directory.mode = tarfile.DIRTYPE, 0o1777
        archive.addfile(directory)
        for name in PUBLIC_FILES:
            contents = files[name]
            entry = tarfile.TarInfo(f"task/{name}")
            entry.mode, entry.size = 0o444, len(contents)
            archive.addfile(entry, BytesIO(contents))
    return buffer.getvalue()


def _answer(container: str) -> bytes | None:
    copied = _docker("cp", f"{container}:/task/answer.svg", "-", limit=MAX_ANSWER_BYTES + 16 * 1024)
    if copied.returncode == 1 and b"Could not find the file /task/answer.svg in container " in copied.stderr:
        return None
    data = _required(copied, "copy answer")
    if copied.truncated:
        raise _ArtifactError("answer.svg exceeds the artifact limit")
    # Inspect the allowlisted member only. Never extract untrusted tar paths.
    try:
        with tarfile.open(fileobj=BytesIO(data), mode="r:") as archive:
            entry = archive.next()
            if (entry is None or entry.name != "answer.svg"
                    or entry.type not in (tarfile.REGTYPE, tarfile.AREGTYPE)
                    or entry.sparse is not None or not 0 <= entry.size <= MAX_ANSWER_BYTES):
                raise _ArtifactError("answer.svg must be a bounded regular file")
            stream = archive.extractfile(entry)
            if stream is None:
                raise _ArtifactError("answer.svg must be a regular file")
            answer = stream.read(MAX_ANSWER_BYTES + 1)
            if len(answer) != entry.size or archive.next() is not None:
                raise _ArtifactError("invalid answer.svg archive")
            return answer
    except _ArtifactError:
        raise
    except (OSError, tarfile.TarError, ValueError) as exc:
        raise _ArtifactError("invalid answer.svg archive") from exc


def _technical(result: SandboxResult, message: str, code: str) -> SandboxResult:
    if result.technical_error:
        return replace(result, technical_error=f"{result.technical_error}; {message}")
    return replace(result, technical_error=message, agent_error=None, error_code=code)


def execute(*, image: str, command: list[str], files: dict[str, bytes], timeout: float,
            network: str = "none", native_agent: str | None = None) -> SandboxResult:
    """Run an evaluator-supplied image with /task reserved for the three public inputs.

    The deadline bounds the attached worker; Docker control/cleanup operations
    have independent short timeouts so a stopped worker's answer can be saved.
    """
    if not image or image.startswith("-") or not command or not command[0]:
        raise ValueError("a Docker image and harness command are required")
    if not 0 < timeout < float("inf"):
        raise ValueError("timeout must be positive and finite")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", network) or network.startswith("-") or network == "host":
        raise ValueError("use 'none' or a dedicated internal Docker bridge")
    if native_agent is not None and native_agent not in NATIVE_AGENTS:
        raise ValueError("unknown native agent profile")
    if set(files) != set(PUBLIC_FILES) or not all(isinstance(data, bytes) for data in files.values()):
        raise ValueError("inputs must be bytes for template.svg, task.json, and prompt.txt only")

    container = "paperfold-" + uuid4().hex
    result = SandboxResult()
    create_attempted = False
    stopped = False
    try:
        if network != "none":
            profile = _required(_docker("network", "inspect", "--format", "{{.Driver}} {{.Internal}}", network),
                                "inspect network").strip()
            if profile != b"bridge true":
                raise _TransportError("harness network must be a dedicated internal Docker bridge")
        create_attempted = True
        _required(_docker(
            "create", "--pull=never", "--name", container, "--workdir", "/task",
            "--interactive", "--user", "65532:65532", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--network", network,
            "--memory", "1g", "--memory-swap", "1g", "--cpus", "2", "--pids-limit", "256",
            "--ulimit", "fsize=67108864:67108864", "--log-driver", "none", "--no-healthcheck",
            "--env", "HOME=/tmp", "--entrypoint", command[0], image, *command[1:],
        ), "create container")
        mounts = _required(_docker("inspect", "--format", "{{json .Mounts}}", container), "inspect mounts")
        if mounts.strip() != b"[]":
            raise _TransportError("harness images with declared volumes are not allowed")
        _required(_docker("cp", "-", f"{container}:/", stdin=_input_archive(files)), "stage public inputs")
        try:
            attached = _docker("start", "-ai", container, stdin=files["prompt.txt"],
                               timeout=timeout, native_agent=native_agent)
        except OSError as exc:
            result = _technical(result, f"attach container: {exc}", "docker")
            attached = _DockerResult(None)
        result = replace(result, stdout=attached.stdout, stderr=attached.stderr, logs_truncated=attached.truncated,
                         native_metrics=attached.native_metrics, worker_seconds=attached.worker_seconds)
        if attached.returncode is None:
            if not result.technical_error:
                result = _technical(result, "harness exceeded its deadline", "timeout")
            try:
                _docker("kill", container)
            except OSError:
                pass  # Inspect even if kill failed or raced with normal exit.
        state = json.loads(_required(_docker("inspect", "--format", "{{json .State}}", container),
                                     "inspect container"))
        stopped = state["Status"] == "exited"
        if not stopped or state["Error"]:
            raise _TransportError(f"container did not run normally: {state['Error'] or state['Status']}")
        if attached.returncode is not None:
            result = replace(result, returncode=state["ExitCode"])
        if state["OOMKilled"]:
            result = _technical(result, "harness ran out of sandbox memory", "oom")
        elif not result.technical_error:
            code = attached.native_code
            if code == "output_limit" and result.returncode in (0, 1) and attached.returncode in (0, 1):
                result = replace(result, agent_error="native agent exhausted its output token budget", error_code=code)
            elif code:
                result = _technical(result, "native agent reported a terminal failure", code)
            elif result.returncode != 0 or attached.returncode != 0:
                exit_code = result.returncode or attached.returncode
                result = _technical(result, f"harness process did not finish normally (exit {exit_code})",
                                    "harness_execution")
    except (OSError, _TransportError, ValueError, KeyError, TypeError) as exc:
        result = _technical(result, str(exc), "docker")
    finally:
        # Preserve usable partial output for diagnostics, without copying from
        # a running container or turning technical failures into scored answers.
        if stopped:
            try:
                answer = _answer(container)
                result = replace(result, answer=answer)
                if answer is None and not (result.technical_error or result.agent_error):
                    result = replace(result, agent_error="agent did not submit answer.svg", error_code="missing_artifact")
            except _ArtifactError as exc:
                if not (result.technical_error or result.agent_error):
                    result = replace(result, agent_error=str(exc), error_code="invalid_artifact")
            except (OSError, _TransportError) as exc:
                result = _technical(result, str(exc), "docker")
        if create_attempted:
            try:
                removed = _docker("rm", "-fv", container)
                if not (removed.returncode == 1 and b"No such container:" in removed.stderr):
                    _required(removed, "remove container")
            except (OSError, _TransportError) as exc:
                result = _technical(result, str(exc), "docker")
    return result
