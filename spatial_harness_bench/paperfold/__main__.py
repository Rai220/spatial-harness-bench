"""Standalone PaperFold generator, verifier and isolated file-agent runner."""

from __future__ import annotations

import argparse
import errno
import json
import os
from math import isfinite
from pathlib import Path
from secrets import randbits
from stat import S_ISREG

from .geometry import validate_template
from .model import TASKS, Instance
from .preview import assembled_svg
from .sandbox import execute
from .task import instance_json, load_instance, make_instance, public_files
from .template import ENVELOPE_V1
from .verifier import CHECKS, format_failure, verify

MAX_COUNT = 100
MAX_SEED = (1 << 63) - 1
MAX_ANSWER = 16 * 1024
MAX_INSTANCE = 64 * 1024


def _read(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        return stream.read(limit + 1)


class InvalidAnswer(ValueError):
    pass


def _read_answer(path: Path) -> bytes | None:
    # Never follow a submitted link or wait for a writer on a named pipe.
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENXIO):
            raise InvalidAnswer("answer.svg must be a regular file, not a link or special file") from exc
        raise
    try:
        stat = os.fstat(fd)
        if not S_ISREG(stat.st_mode) or stat.st_nlink != 1:
            raise InvalidAnswer("answer.svg must be a single-link regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            return stream.read(MAX_ANSWER + 1)
    finally:
        os.close(fd)


def _write(path: Path, data: bytes, *, private: bool = False) -> None:
    with path.open("xb") as stream:
        if private:
            path.chmod(0o600)
        stream.write(data)


def _json(path: Path, value: dict) -> None:
    _write(path, (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode(), private=True)


def _directories(public: Path, private: Path) -> tuple[Path, Path]:
    public, private = public.resolve(), private.resolve()
    if public == private or public.is_relative_to(private) or private.is_relative_to(public):
        raise ValueError("public and private directories must be separate and not nested")
    if public.exists() or private.exists():
        raise ValueError("choose new public and private directories")
    public.mkdir(mode=0o700, parents=True)
    private.mkdir(mode=0o700, parents=True)
    return public, private


def check_seed(seed: int, count: int = 1) -> None:
    if not 1 <= count <= MAX_COUNT or not 0 <= seed <= seed + count - 1 <= MAX_SEED:
        raise ValueError(f"count must be in [1, {MAX_COUNT}] and all seeds in [0, {MAX_SEED}]")


def generate(task: str, seed: int, public: Path, private: Path) -> None:
    check_seed(seed)
    instance = make_instance(task, seed)
    files, manifest = public_files(instance), instance_json(instance)
    public, private = _directories(public, private)
    for filename, data in files.items():
        _write(public / filename, data)
    _write(private / "instance.json", manifest, private=True)


def _id(instance: Instance) -> dict:
    return {"schema_version": 1, "task": "paperfold-v0", "case": instance.task, "seed": instance.seed,
            "template": instance.template.id}


def run(command: list[str], output: Path, *, image: str, task: str, seed: int, count: int = 1,
        timeout: float = 180, network: str = "none", native_agent: str | None = None) -> dict:
    check_seed(seed, count)
    if task not in (*TASKS, "all") or not command or not image:
        raise ValueError("select a PaperFold task, Docker image, and harness command")
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for variant in TASKS if task == "all" else (task,):
        for offset in range(count):
            instance = make_instance(variant, seed + offset)
            files = public_files(instance)
            name = f"{len(rows) + 1:04d}"
            folder = output / name
            folder.mkdir(mode=0o700)
            for filename, content in files.items():
                _write(folder / filename, content, private=True)
            _write(folder / "instance.json", instance_json(instance), private=True)
            row = {**_id(instance), "artifacts": name, "score": None, "max_score": 1}
            try:
                answer = execute(image=image, command=command, files=files, timeout=timeout,
                                 network=network, native_agent=native_agent)
            except (OSError, ValueError) as exc:
                row.update(status="technical_error", code="harness_config", detail=str(exc))
            else:
                row.update(returncode=answer.returncode, logs_truncated=answer.logs_truncated,
                           worker_seconds=answer.worker_seconds, native_metrics=answer.native_metrics)
                for filename, content in (("stdout.log", answer.stdout), ("stderr.log", answer.stderr),
                                          ("answer.svg", answer.answer)):
                    if content is not None:
                        _write(folder / filename, content, private=True)
                if answer.technical_error:
                    row.update(status="technical_error", code=answer.error_code or "harness_execution",
                               detail=answer.technical_error)
                    if answer.answer is not None:
                        row["offline_artifact_diagnostic"] = {
                            "not_a_score_override": True,
                            "verdict": verify(instance, answer.answer).as_dict(),
                        }
                elif answer.agent_error:
                    row.update(status="agent_error", score=0, code=answer.error_code or "invalid_artifact",
                               detail=answer.agent_error)
                else:
                    row.update(verify(instance, answer.answer).as_dict())
            if "checks" not in row:
                checks: dict[str, bool | None] = dict.fromkeys(CHECKS)
                if row["code"] in ("missing_artifact", "invalid_artifact"):
                    checks["format_valid"] = False
                row.update(checks=checks,
                           unassessed={key: row["code"] for key, value in checks.items() if value is None})
            _json(folder / "result.json", row)
            rows.append(row)
    statuses = [r["status"] for r in rows]
    passed, agent_errors = statuses.count("passed"), statuses.count("agent_error")
    technical_errors = statuses.count("technical_error")
    graded = passed + agent_errors
    report = {"schema_version": 1, "task": "paperfold-v0", "case": task, "seed": seed, "count_per_task": count,
              "image": image, "native_agent": native_agent, "timeout_seconds": timeout,
              "total": len(rows), "passed": passed, "agent_errors": agent_errors,
              "technical_errors": technical_errors, "score": passed if graded else None,
              "max_score": graded, "items": rows}
    _json(output / "result.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    gen = commands.add_parser("generate", help="prepare public inputs and private instance")
    gen.add_argument("--task", choices=TASKS, required=True)
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--public-dir", type=Path, required=True)
    gen.add_argument("--private-dir", type=Path, required=True)

    grade = commands.add_parser("verify", help="grade one file with the private instance")
    grade.add_argument("--instance", type=Path, required=True)
    grade.add_argument("--answer", type=Path, required=True)
    grade.add_argument("--output", type=Path, required=True)

    preview = commands.add_parser("preview", help="render an assembled view, never used for scoring")
    preview.add_argument("--instance", type=Path, required=True)
    preview.add_argument("--answer", type=Path, required=True)
    preview.add_argument("--state", choices=("closed", "open"), required=True)
    preview.add_argument("--output", type=Path, required=True)

    batch = commands.add_parser("run", help="evaluate a file-capable harness in fresh containers")
    batch.add_argument("--task", choices=(*TASKS, "all"), required=True)
    batch.add_argument("--seed", type=int)
    batch.add_argument("--count", type=int, default=1)
    batch.add_argument("--image", required=True)
    batch.add_argument("--network", default="none")
    batch.add_argument("--timeout", type=float, default=180)
    batch.add_argument("--native-agent", choices=("codex", "claude-code"))
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("command", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    try:
        validate_template(ENVELOPE_V1)
        if args.action == "generate":
            generate(args.task, args.seed, args.public_dir, args.private_dir)
            return 0
        if args.action in ("verify", "preview"):
            payload = _read(args.instance, MAX_INSTANCE)
            if len(payload) > MAX_INSTANCE:
                raise ValueError("private instance exceeds its size budget")
            instance = load_instance(payload)
            try:
                data = _read_answer(args.answer)
            except InvalidAnswer as exc:
                if args.action == "preview":
                    raise
                verdict = format_failure("invalid_artifact", str(exc))
                _json(args.output, {**_id(instance), **verdict.as_dict()})
                return 1
            if args.action == "preview":
                if data is None:
                    raise ValueError("preview requires answer.svg")
                _write(args.output, assembled_svg(instance, data, args.state))
                return 0
            verdict = verify(instance, data)
            _json(args.output, {**_id(instance), **verdict.as_dict()})
            return int(not verdict.passed)
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            parser.error("provide the harness command after --")
        seed = args.seed if args.seed is not None else randbits(62)
        report = run(command, args.output, image=args.image, task=args.task, seed=seed, count=args.count,
                     timeout=args.timeout, network=args.network, native_agent=args.native_agent)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"{report['passed']}/{report['max_score']} passed, "
          f"{report['technical_errors']} technical errors, {report['total']} planned.")
    return 2 if report["technical_errors"] else int(bool(report["agent_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
