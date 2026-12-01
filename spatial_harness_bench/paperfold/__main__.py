"""Standalone PaperFold generator, verifier and isolated file-agent runner."""

from __future__ import annotations

import argparse
import errno
import json
import os
from hashlib import sha256
from math import isfinite
from pathlib import Path
from secrets import randbits
from stat import S_ISREG
from tempfile import NamedTemporaryFile

from spatial_harness_bench.gateway import retry_result

from .geometry import validate_template
from .model import EDGE_TASK, PAIR_TASKS, PF03_TASK, PF04_TASK, PF05_TASK, PF06_TASK, PF07_TASK, SUPPORTED_TASKS, TASKS, Instance
from .preview import assembled_svg
from .sandbox import CPU_LIMIT, FILE_LIMIT_BYTES, MEMORY_LIMIT, PID_LIMIT, execute
from .task import instance_json, load_instance, make_instance, public_files
from .template import ENVELOPE_V1
from .verifier import check_names, format_failure, verify

MAX_COUNT = 100
MAX_SEED = (1 << 63) - 1
MAX_ANSWER = 16 * 1024
MAX_INSTANCE = 64 * 1024
RESULT_SCHEMA = 2
BUDGET_POLICY = "strict_stop_no_artifact_credit"


def _source_fingerprint(*names: str) -> str:
    digest = sha256()
    for name in names:
        digest.update(name.encode("ascii") + b"\0")
        digest.update(sha256((Path(__file__).parent / name).read_bytes()).digest())
    return digest.hexdigest()


def _verifier_fingerprint(task: str = "all") -> str:
    base = ("geometry.py", "model.py", "svg.py", "task.py", "template.py", "verifier.py")
    if task == PF03_TASK:
        return _source_fingerprint(*base, "rigid.py", "fold_program.py", "views.py", "pf03_layout.py", "pf03_task.py")
    if task == PF04_TASK:
        return _source_fingerprint(*base, "rigid.py", "fold_program.py", "pf04_layout.py", "pf04_task.py", "pf04_grade.py")
    if task == PF05_TASK:
        return _source_fingerprint(*base, "rigid.py", "views.py", "depth.py", "pf05_layout.py", "pf05_task.py")
    if task == PF06_TASK:
        return _source_fingerprint(*base, "rigid.py", "views.py", "depth.py", "pf06_layout.py", "pf06_ink.py",
                                   "pf06_task.py", "pf06_grade.py", "data/pf06_atlas.json")
    if task == PF07_TASK:
        return _source_fingerprint(*base, "rigid.py", "fold_program.py", "pf07_task.py", "pf07_svg.py",
                                   "pf07_flat.py", "pf07_spatial.py", "pf07_grade.py")
    return _source_fingerprint(*base)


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


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _json(path: Path, value: dict) -> None:
    _write(path, _json_bytes(value), private=True)


def _publish_json(path: Path, value: dict) -> None:
    """Publish a complete snapshot in an evaluator-owned run directory."""
    data = _json_bytes(value)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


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
    return {"schema_version": RESULT_SCHEMA, "task": "paperfold-v0", "case": instance.task, "seed": instance.seed,
            "template": instance.template.id}


def _task_selection(selection: str) -> tuple[str, ...]:
    if selection == "all":
        return TASKS
    if selection == "spatial":
        return PF03_TASK, PF04_TASK, PF05_TASK, PF06_TASK, PF07_TASK
    if selection == "suite":
        return SUPPORTED_TASKS
    selected = tuple(name.strip() for name in selection.split(","))
    if any(name not in SUPPORTED_TASKS for name in selected) or len(set(selected)) != len(selected):
        raise ValueError("select an existing PaperFold task, unique comma-separated tasks, all, spatial or suite")
    return selected


def run(command: list[str], output: Path, *, image: str, task: str, seed: int,
        count: int | None = None, pairs: int | None = None,
        timeout: float = 180, network: str = "none", native_agent: str | None = None,
        model_id: str | None = None, harness_version: str | None = None, provider_label: str | None = None,
        request_limit: int | None = None, request_limit_exit_code: int | None = None,
        turn_limit: int | None = None, output_token_limit: int | None = None,
        cost_limit_usd: float | None = None) -> dict:
    variants = _task_selection(task)
    if pairs is not None:
        if count is not None:
            raise ValueError("specify either count or pairs, not both")
        if len(variants) != 1 or variants[0] not in PAIR_TASKS or not 1 <= pairs <= MAX_COUNT // 2 or seed % 2:
            raise ValueError(f"pairs requires a paired task, an even seed and 1–{MAX_COUNT // 2} pairs")
        count = 2 * pairs
    count = 1 if count is None else count
    check_seed(seed, count)
    if not command or not image:
        raise ValueError("select a Docker image and harness command")
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if any(value is not None and value < 1 for value in (request_limit, turn_limit, output_token_limit)):
        raise ValueError("declared count limits must be positive")
    if cost_limit_usd is not None and (not isfinite(cost_limit_usd) or cost_limit_usd <= 0):
        raise ValueError("declared cost limit must be positive and finite")
    if request_limit_exit_code is not None and (request_limit is None or not 3 <= request_limit_exit_code <= 124):
        raise ValueError("request-limit exit code requires --request-limit and must be in [3, 124]")
    by_task = {variant: _verifier_fingerprint(variant) for variant in variants}
    fingerprint = (next(iter(by_task.values())) if len(set(by_task.values())) == 1
                   else sha256(_json_bytes(by_task)).hexdigest())
    manifest = {
        "schema_version": RESULT_SCHEMA, "task": "paperfold-v0", "case": task, "seed": seed,
        "count_per_task": count, "pair_count": pairs, "planned": len(variants) * count,
        "completed": 0, "items": [], "argv": list(command), "native_agent": native_agent, "model_id": model_id,
        "harness_version": harness_version, "provider_label": provider_label, "requested_image": image,
        "network": network, "verifier_sha256": fingerprint,
        "runner_sha256": _source_fingerprint("__main__.py", "sandbox.py"), "budget_policy": BUDGET_POLICY,
        "limits": {
            "sandbox": {"worker_seconds": timeout, "memory": MEMORY_LIMIT, "memory_with_swap": MEMORY_LIMIT,
                        "cpus": CPU_LIMIT, "pids": PID_LIMIT, "max_file_bytes": FILE_LIMIT_BYTES},
            "declared_harness": {"requests": request_limit, "turns": turn_limit,
                                 "output_tokens": output_token_limit, "cost_usd": cost_limit_usd,
                                 "request_limit_exit_code": request_limit_exit_code},
        },
    }
    if len(set(by_task.values())) > 1:
        manifest["verifier_sha256_by_task"] = by_task
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest_path = output / "manifest.json"
    _publish_json(manifest_path, manifest)
    rows = []
    manifest_fields = ("case", "seed", "status", "artifacts", "image_id", "input_sha256", "answer_sha256")
    for variant in variants:
        for offset in range(count):
            instance = make_instance(variant, seed + offset)
            files = public_files(instance)
            name = f"{len(rows) + 1:04d}"
            folder = output / name
            folder.mkdir(mode=0o700)
            for filename, content in files.items():
                _write(folder / filename, content, private=True)
            _write(folder / "instance.json", instance_json(instance), private=True)
            row = {**_id(instance), "artifacts": name, "score": None, "max_score": 1, "image_id": None,
                   "input_sha256": {filename: sha256(content).hexdigest() for filename, content in files.items()},
                   "answer_sha256": None}
            try:
                answer, row["attempts"] = retry_result(
                    lambda: execute(image=image, command=command, files=files, timeout=timeout,
                                    network=network, native_agent=native_agent,
                                    request_limit_exit_code=request_limit_exit_code),
                    lambda result: result.technical_error and not result.budget_reason
                    and result.error_code in {"provider_error", "gateway"},
                )
            except (OSError, ValueError) as exc:
                row.update(status="technical_error", code="harness_config", detail=str(exc))
            else:
                row.update(returncode=answer.returncode, logs_truncated=answer.logs_truncated,
                           worker_seconds=answer.worker_seconds, native_metrics=answer.native_metrics,
                           image_id=answer.image_id)
                if answer.native_terminal is not None:
                    _json(folder / "native_terminal.json", answer.native_terminal)
                    row["native_terminal"] = "native_terminal.json"
                if answer.answer is not None:
                    row["answer_sha256"] = sha256(answer.answer).hexdigest()
                for filename, content in (("stdout.log", answer.stdout), ("stderr.log", answer.stderr),
                                          ("answer.svg", answer.answer)):
                    if content is not None:
                        _write(folder / filename, content, private=True)
                if answer.budget_reason:
                    row.update(status="budget_exhausted", score=0, code="budget_exhausted",
                               budget_reason=answer.budget_reason)
                    if answer.technical_error:
                        row["post_stop_technical_detail"] = answer.technical_error
                elif answer.technical_error:
                    row.update(status="technical_error", code=answer.error_code or "harness_execution",
                               detail=answer.technical_error)
                elif answer.agent_error:
                    row.update(status="agent_error", score=0, code=answer.error_code or "invalid_artifact",
                               detail=answer.agent_error)
                else:
                    row.update(verify(instance, answer.answer).as_dict())
                if (answer.budget_reason or answer.technical_error) and answer.answer is not None:
                    row["offline_artifact_diagnostic"] = {
                        "not_a_score_override": True, "verdict": verify(instance, answer.answer).as_dict(),
                    }
            if "checks" not in row:
                checks: dict[str, bool | None] = dict.fromkeys(check_names(variant))
                if row["code"] in ("missing_artifact", "invalid_artifact"):
                    checks["format_valid"] = False
                row.update(checks=checks,
                           unassessed={key: row["code"] for key, value in checks.items() if value is None})
            _publish_json(folder / "result.json", row)
            rows.append(row)
            manifest["items"].append({key: row[key] for key in manifest_fields})
            manifest["completed"] = len(rows)
            _publish_json(manifest_path, manifest)
    statuses = [r["status"] for r in rows]
    passed, agent_errors = statuses.count("passed"), statuses.count("agent_error")
    technical_errors = statuses.count("technical_error")
    budget_exhausted = statuses.count("budget_exhausted")
    graded = passed + agent_errors + budget_exhausted
    report = {"schema_version": RESULT_SCHEMA, "task": "paperfold-v0", "case": task, "seed": seed,
              "count_per_task": count, "pair_count": pairs, "image": image, "native_agent": native_agent,
              "timeout_seconds": timeout,
              "total": len(rows), "passed": passed, "agent_errors": agent_errors, "budget_exhausted": budget_exhausted,
              "technical_errors": technical_errors, "score": passed if graded else None, "max_score": graded,
              "pass_rate_graded": passed / graded if graded else None, "pass_rate_planned": passed / len(rows),
              "manifest": "manifest.json", "items": rows}
    if provider_label is not None:
        report["provider_label"] = provider_label
    _publish_json(output / "result.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    gen = commands.add_parser("generate", help="prepare public inputs and private instance")
    gen.add_argument("--task", choices=SUPPORTED_TASKS, required=True)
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
    preview.add_argument("--state", choices=("closed", "open", "top", "bottom", "seam", "aperture-a",
                                           "aperture-b", "reveal", "net", "petal-back", "closed-base",
                                           "final-front", "final-rear"), required=True)
    preview.add_argument("--output", type=Path, required=True)

    batch = commands.add_parser("run", help="evaluate a file-capable harness in fresh containers")
    batch.add_argument("--task", required=True, help="one task, a comma-separated list, all (V0 pf01/pf02), "
                                                     "spatial (pf03–pf07), or suite (all PaperFold tasks)")
    batch.add_argument("--seed", type=int)
    size = batch.add_mutually_exclusive_group()
    size.add_argument("--count", type=int, help="number of consecutive cases (default: 1)")
    size.add_argument("--pairs", type=int, help="complete even/odd pairs; requires a paired task and an even seed")
    batch.add_argument("--image", required=True)
    batch.add_argument("--network", default="none")
    batch.add_argument("--timeout", type=float, default=180)
    batch.add_argument("--native-agent", choices=("codex", "claude-code"))
    batch.add_argument("--model-id", help="declarative model ID for the manifest")
    batch.add_argument("--harness-version", help="declarative harness version for the manifest")
    batch.add_argument("--provider-label", help="public provider label, not an endpoint")
    batch.add_argument("--request-limit", type=int, help="request cap enforced externally; recorded in the manifest")
    batch.add_argument("--request-limit-exit-code", type=int, help="trusted wrapper's exit code for its request cap")
    batch.add_argument("--turn-limit", type=int, help="declared harness cap; configure separately in the CLI")
    batch.add_argument("--output-token-limit", type=int, help="declared model cap; configure separately in the harness")
    batch.add_argument("--cost-limit-usd", type=float, help="declared cost cap; configure separately in the harness")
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
                verdict = format_failure("invalid_artifact", str(exc), task=instance.task)
                _json(args.output, {**_id(instance), **verdict.as_dict()})
                return 1
            if args.action == "preview":
                if data is None:
                    raise ValueError("preview requires answer.svg")
                if instance.task == PF06_TASK:
                    from .pf06_grade import preview_crane

                    _write(args.output, preview_crane(instance, data, args.state))
                    return 0
                if instance.task == PF07_TASK:
                    from .pf07_grade import preview_construction

                    _write(args.output, preview_construction(instance, data, args.state))
                    return 0
                if instance.task == PF04_TASK:
                    from .pf04_grade import preview_box

                    _write(args.output, preview_box(instance, data, args.state))
                    return 0
                if f"visibility_{args.state}_correct" not in check_names(instance.task):
                    raise ValueError("view is unavailable for this task")
                _write(args.output, assembled_svg(instance, data, args.state))
                return 0
            verdict = verify(instance, data)
            _json(args.output, {**_id(instance), **verdict.as_dict()})
            return int(not verdict.passed)
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            parser.error("provide the harness command after --")
        seed = args.seed
        if seed is None:
            # Align randomly selected starts for paired experiments: two
            # arms for a window pair, or eight cases for an edge block.
            alignment = (3 if args.task.strip() == EDGE_TASK else 1) if args.pairs is not None else 0
            seed = randbits(62 - alignment) << alignment
        report = run(command, args.output, image=args.image, task=args.task, seed=seed, count=args.count,
                     pairs=args.pairs,
                     timeout=args.timeout, network=args.network, native_agent=args.native_agent,
                     model_id=args.model_id, harness_version=args.harness_version, provider_label=args.provider_label,
                     request_limit=args.request_limit, request_limit_exit_code=args.request_limit_exit_code,
                     turn_limit=args.turn_limit, output_token_limit=args.output_token_limit,
                     cost_limit_usd=args.cost_limit_usd)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"{report['passed']}/{report['total']} planned passed ({report['max_score']} graded), "
          f"{report['budget_exhausted']} budget stops, {report['technical_errors']} technical errors.")
    return 2 if report["technical_errors"] else int(bool(report["agent_errors"] or report["budget_exhausted"]))


if __name__ == "__main__":
    raise SystemExit(main())
