"""Drive a configured Pi CLI in RPC mode from the maze JSON-lines protocol."""

import argparse
import json
import os
import signal
import subprocess
import sys
from contextlib import suppress

from ..gateway import TEMPFAIL, GatewayError
from . import MAX_RESPONSES_PER_MOVE


class MoveResponseLimit(Exception):
    """The last available assistant reply requested tools instead of submitting a move."""


class TurnTimeout(Exception):
    """Pi did not finish the current RPC turn before its deadline."""


def _expire_turn(_signum, _frame):
    raise TurnTimeout


def _stop(pi, grace):
    with suppress(ProcessLookupError):
        os.killpg(pi.pid, signal.SIGTERM)
    try:
        return pi.wait(timeout=grace)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(pi.pid, signal.SIGKILL)


def read_move(events):
    """Return the final assistant message for one room. Pi executes its own tools."""
    replies = 0
    last = None
    for event in events:
        kind = event["type"]
        if kind == "response" and not event.get("success"):
            raise RuntimeError(event.get("error", "Pi rejected the RPC command"))
        if kind == "message_end" and event["message"].get("role") == "assistant":
            last = event["message"]
            if last.get("stopReason") in ("error", "aborted"):
                raise GatewayError(last.get("errorMessage") or "Pi inference interrupted")
            replies += 1
            tools = any(block["type"] == "toolCall" for block in last["content"])
            if replies > MAX_RESPONSES_PER_MOVE or (replies == MAX_RESPONSES_PER_MOVE and tools):
                raise MoveResponseLimit
        if kind == "agent_end":
            if last is None:
                raise RuntimeError("Pi ended the turn without an assistant message")
            return last
    raise RuntimeError("Pi closed the RPC stream during a move")


def room_prompt(room):
    instructions = ""
    if room["turn"] == 1:
        instructions = (room["instructions"] + " Можно вести заметки в файле. "
                        "Ответь одним словом: вперёд, назад, вправо или влево.\n")
    return instructions + f"Ход {room['turn']}. " + room["text"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, help="seconds per Pi move, including any tool calls")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="Pi launcher with file access isolated to the current notes directory")
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("Укажите команду запуска изолированного Pi после --")
    if args.timeout is not None and not 0 < args.timeout < float("inf"):
        parser.error("--timeout must be positive and finite")
    command += [
        "--mode", "rpc", "--no-session", "--no-context-files", "--no-extensions", "--no-skills",
        "--no-prompt-templates", "--no-themes", "--tools", "read,write",
    ]
    decision = None
    code = 0
    if args.timeout is not None:
        signal.signal(signal.SIGALRM, _expire_turn)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", bufsize=1, start_new_session=True) as pi:
        assert pi.stdin is not None and pi.stdout is not None
        events = (json.loads(line) for line in pi.stdout)
        try:
            for line in sys.stdin:
                room = json.loads(line)
                if room["type"] == "end":
                    break
                try:
                    if args.timeout is not None:
                        # Limit the whole request, even if Pi writes partial JSON or tool events.
                        signal.setitimer(signal.ITIMER_REAL, args.timeout)
                    print(json.dumps({"type": "prompt", "message": room_prompt(room)}, ensure_ascii=False),
                          file=pi.stdin, flush=True)
                    msg = read_move(events)
                finally:
                    if args.timeout is not None:
                        signal.setitimer(signal.ITIMER_REAL, 0)
                move = "".join(b["text"] for b in msg["content"] if b["type"] == "text").strip()
                print(json.dumps({"move": move}, ensure_ascii=False), flush=True)
        except MoveResponseLimit:
            decision = {"type": "response_limit", "responses": MAX_RESPONSES_PER_MOVE}
        except GatewayError:
            decision = {"type": "gateway_error"}
            code = TEMPFAIL
        except TurnTimeout:
            decision = {"type": "turn_timeout"}
        finally:
            # The suite adapter can take up to 15 seconds to remove its named container.
            try:
                cleanup_failed = _stop(pi, 20 if args.timeout is not None else 5) == os.EX_IOERR
            except subprocess.TimeoutExpired:
                print("Pi shutdown exceeded its cleanup grace period.", file=sys.stderr, flush=True)
                cleanup_failed = True
            with suppress(BrokenPipeError):
                pi.stdin.close()
    # Keep the timeout as the primary result, but do not retry or grade on failed cleanup.
    if decision and (not cleanup_failed or decision["type"] == "turn_timeout"):
        print(json.dumps(decision), flush=True)
    return os.EX_IOERR if cleanup_failed else code


if __name__ == "__main__":
    sys.exit(main())
