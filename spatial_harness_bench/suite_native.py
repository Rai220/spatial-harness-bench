"""Native, isolated Codex and OpenCode transports. No benchmark or verifier imports."""

import json
import os
import re
import secrets
import socket
import subprocess
import sys
from collections import Counter
from selectors import EVENT_READ, DefaultSelector
from time import monotonic, sleep

if __package__:
    from . import svg_protocol
    from .gateway import gateway_failure
else:
    import svg_protocol
    from gateway import gateway_failure


class TransportError(Exception):
    pass


class ProviderError(TransportError):
    pass


class ToolViolation(TransportError):
    pass


DIAGNOSTIC = re.compile(rb"^spatial-native: ([a-z][a-z0-9_]{0,47})(?: http_status=([1-5][0-9]{2}))?$", re.MULTILINE)

PARTIAL_PREFIX = b"spatial-native-partial: "
PARTIAL_LIMIT = 16 * 1024
OUTPUT_LIMIT_NO_ANSWER = "output_limit_no_answer"
OPENCODE_EXPORT_CONFIRMED_LIMIT = "opencode_export_confirmed_limit"


def partial_text(agent, data):
    result = ""
    for record in events(data):
        if agent == "codex":
            item = record.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                result = item["text"]
        elif record.get("type") == "text":
            part = record.get("part")
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                result += part["text"]
        if len(result) >= PARTIAL_LIMIT:
            break
    return result


def report_partial(text):
    if text:
        clipped = text.encode("utf-8", errors="replace")[:PARTIAL_LIMIT].decode("utf-8", errors="ignore")
        sys.stderr.buffer.write(PARTIAL_PREFIX + (json.dumps(clipped, ensure_ascii=False) + "\n").encode())
        sys.stderr.buffer.flush()


def diagnostics(stderr):
    for code, status in DIAGNOSTIC.findall(stderr):
        entry = {"code": code.decode("ascii")}
        if status:
            entry["http_status"] = int(status)
        yield entry


def report_failure(code, http_status=None):
    detail = "" if http_status is None else f" http_status={http_status}"
    print(f"spatial-native: {code}{detail}", file=sys.stderr, flush=True)


def report_terminal_limit(stop_reason, text):
    if stop_reason == "length" and not text.strip():
        # Valid completion signal but no answer. The task still owns grading.
        report_failure(OUTPUT_LIMIT_NO_ANSWER)


def codex_config(model, *, tool_free=False):
    flags = ["--model", model, "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0"]
    disabled = ["apps", "plugins", "hooks", "memories", "multi_agent", "multi_agent_v2", "code_mode", "skill_search"]
    if tool_free:
        disabled += ["shell_tool", "unified_exec"]
    for feature in disabled:
        flags.extend(("--disable", feature))
    return flags


def strict_pairs(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def json_answer(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    return json.loads(text, object_pairs_hook=strict_pairs)


def events(data):
    for line in data.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            yield value


OPENCODE_EVENTS = ("step_start", "step_finish", "retry", "text", "reasoning", "tool_use", "error", "session.error")
OPENCODE_ERRORS = ("APIError", "UnknownError", "ProviderAuthError", "MessageAbortedError",
                   "MessageOutputLengthError", "ContextOverflowError")
OPENCODE_HTTP_ERROR = re.compile(rb"(?:HTTP(?:[ /][0-9.]+)?|status(?: code)?|API Error)\s*[:=]?\s+([45][0-9]{2})\b",
                                 re.IGNORECASE)


def opencode_finish(value):
    if value in ("stop", "length", "tool-calls", "tool_calls", "content-filter", "error", "unknown", "other"):
        return value
    return "other" if isinstance(value, str) and value else None


def opencode_trace(result, requested_id):
    records = list(events(result.stdout))
    ids = {event["sessionID"] for event in records if isinstance(event.get("sessionID"), str) and event["sessionID"]}
    trace = {
        "exit_code": result.returncode, "stdout_bytes": len(result.stdout), "stderr_bytes": len(result.stderr),
        "unparsed_lines": max(0, len(result.stdout.splitlines()) - len(records)),
        "events": Counter(kind if kind in OPENCODE_EVENTS else "other" for kind in (e.get("type") for e in records)),
        "session_count": len(ids), "session_matches": ids == {requested_id} if requested_id else None,
        "has_text": False,
    }
    for event in records:
        part = event.get("part")
        if isinstance(part, dict):
            if event.get("type") == "text" and isinstance(part.get("text"), str) and part["text"].strip():
                trace["has_text"] = True
            if event.get("type") == "step_finish":
                trace["finish"] = opencode_finish(part.get("reason"))
        error = event.get("error")
        if event.get("type") in ("error", "session.error") and isinstance(error, dict):
            name = error.get("name")
            trace["error_kind"] = name if name in OPENCODE_ERRORS else "other"
            data = error.get("data")
            status = data.get("statusCode") if isinstance(data, dict) else error.get("statusCode")
            if type(status) is int and 400 <= status < 600:
                trace["http_status"] = status
    if "http_status" not in trace and (status := OPENCODE_HTTP_ERROR.search(result.stderr)):
        trace["http_status"] = int(status[1])
    return trace


def report_opencode_trace(result, requested_id):
    trace = opencode_trace(result, requested_id)
    print("spatial-opencode-trace: " + json.dumps(trace, separators=(",", ":")), file=sys.stderr, flush=True)


def event_failure(records):
    pi_failed = False
    for event in records:
        if event.get("type") in {"error", "session.error", "turn.failed"}:
            return True
        message = event.get("message")
        if (event.get("type") == "message_end" and isinstance(message, dict)
                and message.get("role") in {None, "assistant"}):
            stop = message.get("stopReason")
            if stop in {"error", "aborted", "stop", "length"}:
                # Pi can log a failed request before recovering in the same CLI invocation.
                pi_failed = stop in {"error", "aborted"}
    return pi_failed


def opencode_timeline(records):
    timeline = [e for e in records if e.get("type") in ("step_start", "step_finish", "retry", "text")]
    # Reconciliation can append a whole older step. Stock CLI timestamps are
    # integer milliseconds; preserve wire order for ties or legacy records.
    if all(type(e.get("timestamp")) is int and e["timestamp"] >= 0 for e in timeline):
        timeline.sort(key=lambda e: e["timestamp"])
    return timeline


def opencode_message_id(part):
    message_id = part.get("messageID") if isinstance(part, dict) else None
    return message_id if isinstance(message_id, str) and message_id else None


def final_opencode_step(timeline):
    start, message_id, terminal = 0, None, None
    seen_messages, previous_messages = set(), set()
    for index, event in enumerate(timeline):
        kind = event["type"]
        part = event.get("part")
        step_message = opencode_message_id(event if kind == "retry" else part)
        if kind in ("step_start", "retry"):
            start, message_id, terminal = index + 1, step_message, None
            previous_messages = seen_messages.copy() if not message_id else set()
        elif (kind == "step_finish" and isinstance(part, dict)
              and step_message not in previous_messages and (message_id is None or step_message in (None, message_id))):
            terminal = part
        if step_message:
            seen_messages.add(step_message)
    return start, message_id or opencode_message_id(terminal), previous_messages, terminal


def opencode_typed_output_limit(records, terminal):
    # Newer OpenCode releases may exit 1 with a native output-limit event after length stops.
    # Do not map this to EX_TEMPFAIL: that would start a new model session for the same budget.
    errors = [e.get("error") for e in records if e.get("type") in ("error", "session.error", "turn.failed")]
    return (terminal is not None and terminal.get("reason") == "length" and bool(errors)
            and all(isinstance(e, dict) and e.get("type") == "output-limit" for e in errors))


def parse_turn(agent, result, requested_id):
    records = list(events(result.stdout))
    timeline = opencode_timeline(records) if agent == "opencode" else []
    start, message_id, previous_messages, terminal = final_opencode_step(timeline)
    exhausted = agent == "opencode" and result.returncode in (0, 1) and opencode_typed_output_limit(records, terminal)
    if event_failure(records) and not exhausted:
        if any(isinstance(err := e.get("error"), dict) and (
                str(err.get("type", "")).startswith("provider.") or err.get("message"))
               for e in records if e.get("type") in {"error", "session.error", "turn.failed"}):
            raise ProviderError
        raise TransportError
    if result.returncode and not exhausted:
        raise TransportError
    if agent == "codex":
        ids = {e["thread_id"] for e in records if e.get("type") == "thread.started" and e.get("thread_id")}
        if any("item" in e and (e["item"] or {}).get("type") not in {"agent_message", "reasoning"} for e in records):
            raise ToolViolation
        # Codex emits thread.started on initial execution. Resume may omit it.
        ids = ids or ({requested_id} if requested_id else set())
        messages = [e["item"].get("text", "") for e in records if e.get("type") == "item.completed"
                    and e.get("item", {}).get("type") == "agent_message"]
        text = messages[-1] if messages else ""
        complete = any(e.get("type") == "turn.completed" for e in records)
    else:
        ids = {e["sessionID"] for e in records if e.get("sessionID")}
        if any(e.get("type") == "tool_use" for e in records):
            raise ToolViolation
        messages = {}
        has_text = False
        for index, e in enumerate(timeline):
            if e.get("type") == "text":
                part = e.get("part")
                if not isinstance(part, dict) or not isinstance(part.get("text"), str):
                    continue
                has_text |= bool(part["text"].strip())
                # Text from a superseded step may also arrive after the final
                # step as part of the CLI reconciling saved messages.
                text_message = opencode_message_id(part)
                if index < start or text_message in previous_messages or (message_id and text_message != message_id):
                    continue
                group = messages.setdefault(text_message, {})
                group[part.get("id", part.get("partID", len(group)))] = part["text"]
        text = "".join(list(messages.values())[-1].values()) if messages else ""
        # OpenCode 2.0.20 may emit only text. An empty reply requires a finish
        # of the current step and must not hide earlier visible partial output.
        complete = bool(text.strip()) or (terminal is not None and not has_text)
        if exhausted and has_text:
            raise TransportError("opencode_output_limit_partial_answer")
    if len(ids) != 1 or (requested_id and ids != {requested_id}) or not complete:
        raise TransportError
    return next(iter(ids)), text


def response(request, text):
    if request["type"] == "room":
        return {"move": text.strip()}
    try:
        answer = json_answer(text)
        if isinstance(answer, dict):
            if request.get("observation", {}).get("scenario") == "memory":
                # Memory asks the model for a bare action. Its outer envelope
                # belongs to the evaluator protocol, not the model response.
                if isinstance(answer.get("type"), str):
                    return {"action": answer}
            elif set(answer) == {"action"}:
                return answer
    except (ValueError, RecursionError):
        pass
    return {"action": {"type": "invalid"}}


def turn_prompt(request):
    instructions = request.get("instructions", "")
    if request["type"] == "room":
        return (f"{instructions}\nХод {request['turn']}. {request['text']}\n"
                "Ответь одним направлением: вперёд, вправо, назад или влево.")
    if request["type"] != "observation":
        raise TransportError
    return f"{instructions}\nObservation: " + json.dumps(request["observation"], ensure_ascii=False)


def exported_opencode_limit(data, session_id, turns_sent):
    """Verify that the current turn, not an earlier one, ended at the output limit."""
    try:
        document = json.loads(data)
    except (ValueError, RecursionError):
        return False
    if not isinstance(document, dict):
        return False
    info, messages = document.get("info"), document.get("messages")
    if (not isinstance(info, dict) or info.get("id") != session_id or info.get("outcome") != "succeeded"
            or not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages)):
        return False
    turns = [m for m in messages if m.get("type") in ("user", "assistant")]
    if turns_sent < 1 or [m["type"] for m in turns] != ["user", "assistant"] * turns_sent:
        return False
    terminal = turns[-1]
    time, parts = terminal.get("time"), terminal.get("content")
    return (terminal.get("finish") == "length" and terminal.get("rawFinish") in (None, "length")
            and isinstance(time, dict) and type(time.get("completed")) is int
            and isinstance(parts, list)
            and all(isinstance(part, dict) and part.get("type") == "reasoning" for part in parts))


class Native:
    def __init__(self, agent, model, command, timeout):
        self.agent, self.model, self.command, self.timeout = agent, model, command, timeout
        self.session = None
        self.turns_sent = 0
        self.server = None
        self.address = None
        self.env = None
        self.partial = ""

    def start_server(self):
        # The listener is private to this worker container. It is never published.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        # A native OpenCode 2 server authenticates even on loopback. Set an
        # episode-only password and pass it to both the server and clients.
        self.env = {**os.environ, "OPENCODE_PASSWORD": secrets.token_urlsafe(32)}
        self.server = subprocess.Popen([*self.command, "serve", "--hostname", "127.0.0.1", "--port", str(port)],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=self.env)
        self.address = f"http://127.0.0.1:{port}"
        deadline = monotonic() + min(10, self.timeout)
        while monotonic() < deadline:
            if self.server.poll() is not None:
                break
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    return
            except OSError:
                sleep(0.05)
        raise TransportError

    def close(self):
        if self.server is not None and self.server.poll() is None:
            self.server.terminate()
            try:
                self.server.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.server.kill()
                self.server.wait()

    def recover_opencode_limit(self, session_id, *, ephemeral):
        # The native CLI reads the private session, without making a new model request.
        endpoint = ["--standalone"] if ephemeral else ["--server", self.address]
        try:
            saved = subprocess.run([*self.command, "session", "export", *endpoint, "--sanitize", session_id],
                                   stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=5, env=self.env)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return saved.returncode == 0 and exported_opencode_limit(saved.stdout, session_id, self.turns_sent)

    def turn(self, prompt, *, ephemeral=False):
        active_session = self.session
        if self.agent == "codex":
            flags = ["--json", "--skip-git-repo-check", "--ignore-rules", *codex_config(self.model, tool_free=True)]
            if self.session:
                cmd = [*self.command, "exec", "resume", *flags, self.session, "-"]
            else:
                cmd = [*self.command, "exec", *flags, "--sandbox", "read-only"]
                if ephemeral:
                    cmd += ["--ephemeral"]
                cmd += ["-"]
        else:
            flags = ["--standalone"] if ephemeral else ["--server", self.address]
            cmd = [*self.command, "run", *flags, "--format", "json", "--model", self.model,
                   "--agent", "svg-source"]
            if not active_session:
                # Bind recovery to the private session, never to "latest".
                active_session = "ses_" + secrets.token_hex(16)
                if not ephemeral:
                    cmd += ["--title", "Spatial Benchmark Episode"]
            cmd += ["--session", active_session]
            self.turns_sent += 1
        self.partial = ""
        try:
            result = subprocess.run(cmd, input=prompt.encode(), check=False, capture_output=True,
                                    timeout=self.timeout, env=self.env)
        except subprocess.TimeoutExpired as exc:
            self.partial = partial_text(self.agent, exc.stdout or b"")
            if self.agent == "opencode":
                report_opencode_trace(subprocess.CompletedProcess([], None, exc.stdout or b"", exc.stderr or b""),
                                       active_session)
            raise
        try:
            self.session, text = parse_turn(self.agent, result, active_session)
        except TransportError as exc:
            self.partial = partial_text(self.agent, result.stdout)
            if self.agent == "opencode":
                report_opencode_trace(result, active_session)
                if type(exc) is TransportError and result.returncode == 0 and not result.stdout.strip():
                    if active_session and self.recover_opencode_limit(active_session, ephemeral=ephemeral):
                        self.session = active_session
                        report_failure(OPENCODE_EXPORT_CONFIRMED_LIMIT)
                        report_terminal_limit("length", "")
                        return ""
                    raise TransportError("opencode_empty_stdout") from exc
            raise
        if self.agent == "opencode" and not text.strip():
            _, _, _, final_step = final_opencode_step(opencode_timeline(events(result.stdout)))
            if final_step is not None:
                report_terminal_limit(final_step.get("reason"), text)
        return text


def claude_flags(model, *, tool_free):
    argv = ["-p", "--bare", "--no-session-persistence", "--strict-mcp-config",
            "--model", model, "--output-format", "stream-json", "--verbose"]
    if tool_free:
        return [*argv, "--tools", "", "--disallowedTools", "mcp__*"]
    tools = "Read,Write,Edit,Bash"
    return [*argv, "--tools", tools, "--allowedTools", tools]


class Claude:
    """One-shot Claude Code in prompt-JSON mode; not a gameplay session adapter."""

    def __init__(self, model, command, timeout):
        self.model, self.command, self.timeout = model, command, timeout
        self.partial = ""

    def close(self):
        pass

    def capture_reply(self, records):
        for event in records:
            if event.get("type") not in {"assistant", "stream_event"}:
                continue
            if event["type"] == "stream_event":
                inner = event.get("event", {})
                delta = inner.get("delta", {})
                if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                    self.partial = (self.partial + delta["text"])[:PARTIAL_LIMIT]
                continue
            content = event.get("message", {}).get("content", [])
            text = "".join(block["text"] for block in content
                           if block.get("type") == "text" and isinstance(block.get("text"), str))
            if text:
                self.partial = text[:PARTIAL_LIMIT]
            if any(block.get("type") in {"tool_use", "server_tool_use"} for block in content):
                raise ToolViolation

    def turn(self, prompt, *, ephemeral=False):
        argv = [*self.command, *claude_flags(self.model, tool_free=True), "--include-partial-messages"]
        try:
            result = subprocess.run(argv, input=prompt.encode(), capture_output=True, check=False, timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            self.capture_reply(events(exc.stdout or b""))
            raise
        records = list(events(result.stdout))
        self.capture_reply(records)
        if gateway_failure(result.returncode, result.stderr.decode(errors="replace"),
                           result.stdout.decode(errors="replace")):
            raise ProviderError
        replies = [row for row in records if row.get("type") == "result"]
        if (result.returncode or len(replies) != 1 or replies[0].get("is_error") is not False
                or not isinstance(replies[0].get("result"), str)):
            raise TransportError("invalid_claude_result")
        return replies[0]["result"]


def pi_flags(model):
    flags = ["--offline", "--no-session", "--no-context-files", "--no-extensions", "--no-skills",
             "--no-prompt-templates", "--no-themes", "--no-mcp"]
    if model:
        flags += ["--model", model]
    return flags


class Pi:
    """One stock Pi RPC process per SVG stage or Memory episode."""

    def __init__(self, model, command, timeout):
        self.model, self.command, self.timeout = model, command, timeout
        self.process = None
        self.buffer = bytearray()
        self.partial = ""

    def close(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()

    def read_event(self, ready, deadline):
        while True:
            if b"\n" in self.buffer:
                line, _, rest = self.buffer.partition(b"\n")
                self.buffer = rest
                return json.loads(line, object_pairs_hook=strict_pairs)
            remaining = deadline - monotonic()
            if remaining <= 0 or not ready.select(remaining):
                raise subprocess.TimeoutExpired(self.command, self.timeout)
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise TransportError("rpc_closed")
            if len(self.buffer) + len(chunk) > 16 * 1024 * 1024:
                raise TransportError("rpc_event_too_large")
            self.buffer.extend(chunk)

    def turn(self, prompt, *, ephemeral=False):
        if self.process is None:
            self.process = subprocess.Popen(
                [*self.command, *pi_flags(self.model), "--mode", "rpc", "--no-tools"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            )
        packet = json.dumps({"type": "prompt", "message": prompt}, ensure_ascii=False).encode() + b"\n"
        self.partial = ""
        self.process.stdin.write(packet)
        self.process.stdin.flush()
        deadline = monotonic() + self.timeout
        message = None
        with DefaultSelector() as ready:
            ready.register(self.process.stdout, EVENT_READ)
            while True:
                event = self.read_event(ready, deadline)
                kind = event.get("type")
                if kind == "message_update":
                    delta = event.get("assistantMessageEvent") or {}
                    if (isinstance(delta, dict) and delta.get("type") == "text_delta"
                            and isinstance(delta.get("delta"), str)):
                        self.partial = (self.partial + delta["delta"])[:PARTIAL_LIMIT]
                if kind == "response" and not event.get("success"):
                    raise TransportError("rpc_rejected")
                if kind == "message_end" and event.get("message", {}).get("role") == "assistant":
                    message = event["message"]
                    self.partial = "".join(block["text"] for block in (message.get("content") or [])
                                           if isinstance(block, dict) and block.get("type") == "text"
                                           and isinstance(block.get("text"), str))[:PARTIAL_LIMIT] or self.partial
                    if message.get("stopReason") in {"error", "aborted"}:
                        error = message.get("errorMessage")
                        status = re.search(r"(?:^|\b)([45][0-9]{2}) (?:status code|HTTP\b)", error) if isinstance(error, str) else None
                        if status:
                            raise ProviderError(int(status[1]))
                        raise ProviderError
                    if any(block.get("type") == "toolCall" for block in message["content"]):
                        raise ToolViolation
                if kind == "agent_end":
                    if message is None:
                        raise TransportError
                    text = "".join(block["text"] for block in message["content"] if block.get("type") == "text")
                    report_terminal_limit(message.get("stopReason"), text)
                    return text


def main():
    mode, agent, model, seconds, *command = sys.argv[1:]
    transport_cls = {"pi": Pi, "claude-code": Claude}.get(agent)
    transport = (transport_cls(model, command, float(seconds)) if transport_cls
                 else Native(agent, model, command, float(seconds)))
    try:
        if mode == "source":
            content = sys.stdin.read()
            if agent == "codex":
                request = json.loads(content)
                try:
                    reply = svg_protocol.codex_reply(request["prompt"], request["schema"], model,
                                                     executable=command, timeout=float(seconds),
                                                     on_failure=lambda text: setattr(transport, "partial", text))
                except subprocess.TimeoutExpired as exc:
                    transport.partial = transport.partial or partial_text(agent, exc.stdout or b"")
                    raise
                except svg_protocol.CodexGateway as exc:
                    raise ProviderError from exc
                except RuntimeError as exc:
                    raise TransportError("stock_codex_failure") from exc
                print(reply, end="")
            else:
                print(transport.turn(content, ephemeral=True))
        else:
            if agent == "opencode":
                transport.start_server()
            for line in sys.stdin:
                req = json.loads(line, object_pairs_hook=strict_pairs)
                if req.get("type") == "end":
                    break
                text = transport.turn(turn_prompt(req))
                print(json.dumps(response(req, text), ensure_ascii=False), flush=True)
    except ProviderError as exc:
        report_partial(transport.partial)
        status = exc.args[0] if len(exc.args) == 1 and type(exc.args[0]) is int else None
        report_failure("provider_error", status)
        if mode == "session":
            print('{"type":"gateway_error","exhausted":true,"attempts":1}', flush=True)
        return 75
    except subprocess.TimeoutExpired:
        report_partial(transport.partial)
        report_failure("turn_timeout")
        return 70
    except ToolViolation:
        report_partial(transport.partial)
        report_failure("unexpected_tool_call")
        return 70
    except TransportError as exc:
        report_partial(transport.partial)
        report_failure(exc.args[0] if exc.args else "invalid_native_turn")
        return 70
    except (OSError, ValueError):
        report_partial(transport.partial)
        report_failure("native_io_or_protocol_error")
        return 70
    finally:
        transport.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
