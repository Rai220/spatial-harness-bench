"""Bounded JSONL transport for interactive benchmark adapters."""

import json
import os
from pathlib import Path
import select
import time
from typing import Any

MAX_LINE = 65536


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


class _Lines:
    """Bound line length and waiting time without blocking on partial adapter output."""
    def __init__(self, stream):
        self.stream = stream
        self.buffer = b""

    def read(self, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.stream], [], [], remaining)[0]:
                raise TimeoutError("adapter timed out")
            part = os.read(self.stream.fileno(), 4096)
            if not part:
                raise EOFError("adapter closed output")
            self.buffer += part
            if len(self.buffer) > MAX_LINE:
                raise ValueError("adapter output exceeds limit")
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line


def _send(stream, data: bytes, deadline: float) -> None:
    """Write a complete request without blocking past the turn deadline."""
    written = 0
    while written < len(data):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([], [stream], [], remaining)[1]:
            raise TimeoutError("adapter did not read input")
        try:
            written += os.write(stream.fileno(), data[written:])
        except BlockingIOError:
            continue


def _write_private(path: Path, data: dict[str, Any]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
