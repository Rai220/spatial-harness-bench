"""Shared JSON parsing, schema validation, and formatting helpers for Time Sense."""

from __future__ import annotations

import json
import re
from typing import Any


ANSWER_INSTRUCTIONS = (
    "Инструменты отключены. В конце ответа приведи один JSON-объект по схеме задания. "
    "Можно оформить его блоком кода Markdown."
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_object(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a single JSON object from a model response without guessing fields."""
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty_response"
    text = raw.strip()

    def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate_key:{k}")
            out[k] = v
        return out

    # 1. Try direct parse.
    try:
        parsed = json.loads(text, object_pairs_hook=_reject_dups)
        if isinstance(parsed, dict):
            return parsed, None
    except ValueError:
        pass

    # 2. Try fenced JSON block (take the last one, since models sometimes think then output JSON).
    fences = _CODE_FENCE_RE.findall(text)
    for candidate in reversed(fences):
        try:
            parsed = json.loads(candidate, object_pairs_hook=_reject_dups)
            if isinstance(parsed, dict):
                return parsed, None
        except ValueError:
            continue

    # 3. Scan from the end for the last balanced {...} JSON object.
    decoder = json.JSONDecoder(object_pairs_hook=_reject_dups)
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for idx in reversed(starts):
        try:
            parsed, end = decoder.raw_decode(text, idx)
            if isinstance(parsed, dict) and text[end:].strip() in ("", "```"):
                return parsed, None
        except ValueError:
            continue

    # 4. Fallback: any balanced {...} object from the end.
    for idx in reversed(starts):
        try:
            parsed, _ = decoder.raw_decode(text, idx)
            if isinstance(parsed, dict):
                return parsed, None
        except ValueError:
            continue

    return None, "invalid_json"


def as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None
