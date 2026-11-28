"""Typed terminal events from native file harnesses, independent of retained logs."""

import json

from ..gateway import CONNECTION_ERROR, HTTP_ERROR, TEMPFAIL

NATIVE_AGENTS = ("codex", "opencode", "pi", "claude-code")
EVENT_LIMIT = 1024 * 1024
_LIMIT = ("length", "max_tokens", "max_output_tokens", "output-limit", "output_limit")


def _strongest(*codes):
    return next((code for code in ("gateway", "provider_error", "harness_execution", "output_limit")
                 if code in codes), None)


def _gateway_message(message):
    return HTTP_ERROR.search(message) or CONNECTION_ERROR.search(message)


def nonzero_gateway(code, stdout, stderr):
    # Typed JSON was already inspected while draining the pipes. Never reparse a
    # clipped untrusted record here; only retain the legacy transport signals.
    return code == TEMPFAIL or any(_gateway_message(log.decode(errors="replace")) for log in (stdout, stderr))


def _object(value):
    return value if isinstance(value, dict) else {}


def _failure(payload):
    """Interpret structured provider errors, never the text of normal agent events."""
    event = _object(payload)
    data = _object(event.get("data"))
    kind = event.get("type") or event.get("code") or event.get("name")
    if isinstance(kind, str) and kind.startswith("provider."):
        kind = kind.removeprefix("provider.")
        provider = True
    else:
        provider = False
    statuses = (event.get("status"), event.get("statusCode"), data.get("statusCode"))
    message = payload if isinstance(payload, str) else (event.get("message") or data.get("message"))
    if any(type(status) is int and 400 <= status < 600 for status in statuses) or (
        isinstance(message, str) and _gateway_message(message)
    ):
        return "gateway"
    if kind in _LIMIT:
        return "output_limit"
    if provider or message or kind in ("APIError", "ProviderAuthError", "rate_limit", "authentication_failed",
                                       "billing_error", "invalid_request", "server_error", "unknown"):
        return "provider_error"
    return "harness_execution"


class NativeEvents:
    """Scan JSONL with bounded memory and track uninspectable native events."""

    def __init__(self, agent: str):
        self.agent = agent
        self.pending = bytearray()
        self.discard = False
        self.unknown = False
        self.completed = False
        self.failure = None
        self.fallback = None

    @property
    def code(self):
        return _strongest(self.reported_code, "harness_execution" if self.unknown else None)

    @property
    def reported_code(self):
        return _strongest(self.failure, self.fallback)

    def _complete(self):
        self.completed = True
        self.unknown = False

    def feed(self, chunk: bytes):
        lines = chunk.split(b"\n")
        for i, line in enumerate(lines):
            if not self.discard:
                if len(self.pending) + len(line) <= EVENT_LIMIT:
                    self.pending.extend(line)
                else:
                    # An oversized JSON object could be an unscorable terminal
                    # event. Do not let the missing classification silently pass.
                    prefix = self.pending.lstrip() or line.lstrip()
                    if not prefix or prefix.startswith(b"{"):
                        self.unknown = True
                        self.completed = False
                    self.pending.clear()
                    self.discard = True
            if i < len(lines) - 1:
                self.finish()
                self.discard = False

    def finish(self):
        if not self.pending:
            return
        try:
            event = _object(json.loads(self.pending))
        except (ValueError, RecursionError):
            return
        finally:
            self.pending.clear()
        event_type = event.get("type")
        if self.agent == "codex":
            if event_type == "turn.failed":
                self.failure = _strongest(self.failure, _failure(event.get("error")))
            elif event_type == "error":
                # Codex may emit reconnect warnings before successfully finishing.
                self.fallback = _failure(event.get("error") or event.get("message"))
            elif event_type == "turn.completed":
                self.failure = self.fallback = None
                self._complete()
        elif self.agent == "opencode":
            if event_type in ("error", "session.error"):
                self.failure = _strongest(self.failure, _failure(event.get("error")))
            elif event_type == "step_start":
                self.fallback = None
            elif event_type == "step_finish":
                reason = _object(event.get("part")).get("reason")
                self.fallback = "output_limit" if reason in _LIMIT else None
                if reason == "stop":
                    self._complete()
        elif self.agent == "pi":
            if event_type == "message_end":
                self._pi_message(_object(event.get("message")))
            elif event_type == "agent_end" and isinstance(event.get("messages"), list):
                for message in reversed(event["messages"]):
                    if _object(message).get("role") == "assistant":
                        self._pi_message(message)
                        break
        elif self.agent == "claude-code":
            if event_type == "assistant":
                self.fallback = self._claude_turn(event)
            elif event_type == "result":
                subtype = event.get("subtype")
                if event.get("is_error") is True or (isinstance(subtype, str) and subtype.startswith("error_")):
                    errors = event.get("errors")
                    diagnostics = [_failure(value) for value in errors] if isinstance(errors, list) else []
                    result = event.get("result")
                    if isinstance(result, str) and _gateway_message(result):
                        diagnostics.append("gateway")
                    self.failure = _strongest(self.failure, self.fallback, *diagnostics) or "harness_execution"
                elif event.get("is_error") is False or subtype == "success":
                    self.failure = None
                    self._complete()
                    if self.fallback != "output_limit":
                        self.fallback = None

    def _pi_message(self, message):
        if message.get("role") != "assistant":
            return
        stop = message.get("stopReason")
        if stop == "error":
            code = _failure(message.get("errorMessage"))
            self.failure = _strongest(self.failure, "gateway" if code == "gateway" else "provider_error")
        elif stop == "aborted":
            self.failure = _strongest(self.failure, "harness_execution")
        elif stop in _LIMIT:
            self.failure = _strongest(self.failure, "output_limit")
        elif stop in ("stop", "toolUse"):
            self.failure = None
            if stop == "stop":
                self._complete()

    @staticmethod
    def _claude_turn(event):
        message = _object(event.get("message"))
        if message.get("stop_reason") in _LIMIT or event.get("error") in _LIMIT:
            return "output_limit"
        if event.get("error"):
            return _failure({"type": event["error"]})
        return None


def terminal_code(stdout: NativeEvents, stderr: NativeEvents):
    # Native responses normally come from stdout. Uninspectable stderr alone
    # is not evidence against a completed stdout response.
    return _strongest(stdout.code, stderr.reported_code if stdout.completed else stderr.code)
