"""Run an episode and retain a private observation/action trace."""

from contextlib import contextmanager
import json
import os
import signal
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
import time

from ..gateway import gateway_failure, tail
from ..jsonl import _Lines, _send, _unique_pairs, _write_private
from ..maze import MAX_RESPONSES_PER_MOVE


class AdapterFailure(Exception):
    def __init__(self, reason, diagnostic=""):
        super().__init__(reason)
        self.reason = reason
        self.diagnostic = diagnostic


def canonical(action):
    if isinstance(action, dict):
        kind = action.get("type")
        if kind == "stop" and set(action) == {"type"}:
            return action
        if kind == "measure" and set(action) == {"type", "port"} and isinstance(action["port"], str):
            return action
        if kind == "isolate" and set(action) == {"type", "valve"} and isinstance(action["valve"], str):
            return action
    return {"type": "invalid"}


@contextmanager
def adapter(command, timeout):
    """Run the existing AD&D JSONL turn envelope in a clean working directory."""
    with TemporaryDirectory(prefix="spatial-harness-") as work, TemporaryFile() as diagnostics:
        try:
            agent = subprocess.Popen(command, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=diagnostics, bufsize=0, start_new_session=True)
        except OSError as exc:
            raise AdapterFailure("launch", exc.strerror or "") from exc
        assert agent.stdin is not None and agent.stdout is not None
        try:
            os.set_blocking(agent.stdin.fileno(), False)
            lines = _Lines(agent.stdout)

            def decide(packet):
                deadline = time.monotonic() + timeout
                try:
                    _send(agent.stdin, (json.dumps(packet) + "\n").encode(), deadline)
                    raw = lines.read(max(0, deadline - time.monotonic()))
                except TimeoutError as exc:
                    raise AdapterFailure("timeout", tail(diagnostics)) from exc
                except (EOFError, OSError, ValueError) as exc:
                    if agent.poll() is None:
                        try:
                            agent.wait(timeout=0.2)
                        except subprocess.TimeoutExpired:
                            pass
                    detail = tail(diagnostics)
                    reason = "gateway" if gateway_failure(agent.poll(), detail) else "adapter"
                    raise AdapterFailure(reason, detail) from exc
                try:
                    reply = json.loads(raw, object_pairs_hook=_unique_pairs)
                except (ValueError, RecursionError):
                    return None
                if isinstance(reply, dict):
                    if reply.get("type") in ("gateway_error", "output_limit"):
                        reason = "gateway" if reply["type"] == "gateway_error" else "output_limit"
                        raise AdapterFailure(reason, tail(diagnostics))
                    if reply.get("type") == "response_limit":
                        reason = "response_limit" if reply.get("responses") == MAX_RESPONSES_PER_MOVE else "adapter"
                        raise AdapterFailure(reason, tail(diagnostics))
                    if set(reply) == {"action"}:
                        return reply["action"]
                return None

            yield decide
            try:
                _send(agent.stdin, b'{"type":"end","status":"complete"}\n', time.monotonic() + 1)
                agent.stdin.close()
                agent.wait(timeout=2)
            except (OSError, TimeoutError, subprocess.TimeoutExpired):
                pass
        finally:
            try:
                os.killpg(agent.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            agent.wait()
            agent.stdin.close()
            agent.stdout.close()


def play(state, folder, instructions, *, policy=None, command=None, timeout=120):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    fd = os.open(folder / "trace.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    records = []

    def loop(decide):
        nonlocal state
        while state.status == "running":
            obs = state.observe()
            packet = {"type": "observation", "turn": len(records) + 1, "observation": obs}
            if not records:
                packet["instructions"] = instructions
            action = canonical(decide(packet))
            state = state.step(action)
            row = {"observation": obs, "action": action, "next_observation": state.observe()}
            records.append(row)
            print(json.dumps(row), file=trace, flush=True)

    reason = None
    with os.fdopen(fd, "w", encoding="utf-8") as trace:
        if policy is not None:
            loop(policy)
        else:
            try:
                with adapter(command, timeout) as decide:
                    loop(decide)
            except AdapterFailure as exc:
                reason = exc.reason
                if exc.diagnostic:
                    _write_private(folder / "adapter.json", {"reason": reason, "stderr_tail": exc.diagnostic})
    return state, records, reason
