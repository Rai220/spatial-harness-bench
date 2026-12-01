"""Run one or ten independent CAD sessions, or grade an existing submission."""
import argparse
import hashlib
import json
import secrets
import subprocess
import sys
from pathlib import Path

from spatial_harness_bench.gateway import GatewayError, run_stage
from .tasks import cases as make_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--level", type=int, choices=range(1, 11))
    parser.add_argument("--tooling", action="store_true", help="use the fabrication tooling drawings")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grade", type=Path, metavar="MODEL.SCAD",
                        help="grade an existing file (requires --level and --seed)")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.grade and (args.level is None or args.seed is None or cmd):
        parser.error("--grade requires --level, --seed and no harness command")
    if not args.grade and not cmd:
        parser.error("provide a harness command after -- or use --grade")
    from .grade import grade
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    cases = make_cases(seed, args.level, tooling=args.tooling)
    identity = {"task": "print3d", "version": 4 if args.tooling else 2, "seed": seed,
                "mode": "tooling" if args.tooling else "drawing"}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scores = []
    for case in cases:
        folder = output / f"{case.level:02d}"
        room = folder / "room"
        room.mkdir(parents=True)
        prompt = case.instructions()
        (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
        result = {**identity, "level": case.level,
                  "name": case.name, "max_score": 1,
                  "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
        try:
            if cmd:
                run_stage(cmd, room, prompt)
            result.update(grade(case, args.grade or room / "model.scad", folder), status="graded")
        except GatewayError as exc:
            result.update(exc.report("design"))
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            result.update(status="error", score=None, reason=str(exc))
        (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        scores.append(result["score"])
    complete = all(score is not None for score in scores)
    summary = {**identity, "max_score": len(scores),
               "score": sum(scores) if complete else None, "status": "complete" if complete else "error",
               "levels": {str(case.level): score for case, score in zip(cases, scores)}}
    (output / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
