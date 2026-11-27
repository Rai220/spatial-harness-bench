"""File adapter for SVG recall using a fresh, tool-free Codex prompt per stage."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_harness_bench.gateway import TEMPFAIL
from spatial_harness_bench.svg_protocol import (
    CodexGateway,
    codex_reply,
    request,
    write_codex_artifacts,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", default="medium")
    args = parser.parse_args()
    stage = os.environ["SVG_RECALL_STAGE"]
    difficulty = os.environ.get("SVG_RECALL_DIFFICULTY")
    count = int(os.environ.get("SVG_RECALL_COUNT", "10"))
    folder = Path.cwd()
    prompt = sys.stdin.read()
    if stage not in {"draw", "code"}:
        parser.error(f"Неизвестный этап: {stage}")
    prompt, field, size, schema = request(folder, stage, difficulty, count, prompt)
    try:
        raw = codex_reply(prompt, schema, args.model, effort=args.effort)
    except CodexGateway:
        sys.exit(TEMPFAIL)
    write_codex_artifacts(folder, stage, field, size, raw)


if __name__ == "__main__":
    main()
