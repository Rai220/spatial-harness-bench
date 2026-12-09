"""Tool-free harness runner for Time Sense (single-turn and interactive multi-turn).

Budget policy (aligned with PaperFold schema 2):
  - subprocess.TimeoutExpired -> status 'budget_exhausted', score 0 (strict stop, no retry).
  - provider/transport error -> retried up to `retries`, then 'technical_error' (excluded from graded rate).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time
from typing import Any

from spatial_harness_bench.gateway import CONNECTION_ERROR, HTTP_ERROR, GatewayError, gateway_failure

from . import (
    TASK_IDS,
    ts01_bottleneck,
    ts02_drift,
    ts03_cliff,
    ts04_ponr,
    ts05_dispatcher,
    ts06_crisis,
    ts07_tarpit_triage,
    ts08_realism_audit,
    ts09_spatial_tide,
    ts10_horizon_triage,
)


class BudgetExhaustedError(RuntimeError):
    """Model exceeded the per-decision wall-clock budget."""


def _call_harness(
    harness: str,
    model: str,
    prompt: str,
    *,
    effort: str = "medium",
    provider: str | None = None,
    timeout: int = 180,
    retries: int = 2,
) -> tuple[str, dict[str, Any]]:
    """Invoke a configured local CLI harness strictly without tools."""
    last_err = ""
    t0 = time.monotonic()
    for attempt in range(retries + 1):
        with TemporaryDirectory(prefix="time-sense-") as tmp:
            work = Path(tmp)
            if harness == "pi":
                cmd = [
                    "pi", "-p",
                    "--provider", provider or "cloudru-gigachat",
                    "--model", model,
                    "--thinking", effort,
                    "--no-session",
                    "--no-context-files",
                    "--no-tools",
                ]
                reply_file = None
            elif harness == "claude":
                cmd = [
                    "claude", "-p",
                    "--model", model,
                    "--effort", effort,
                    "--max-turns", "1",
                    "--no-session-persistence",
                    "--strict-mcp-config",
                    "--tools", "",
                ]
                reply_file = None
            elif harness == "codex":
                reply_file = work / "reply.txt"
                cmd = [
                    "codex", "exec",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "--sandbox", "read-only",
                    "--model", model,
                    "-c", f'model_reasoning_effort="{effort}"',
                    "-c", 'web_search="disabled"',
                    "-c", "project_doc_max_bytes=0",
                    "-o", str(reply_file),
                ]
                for feat in (
                    "shell_tool", "unified_exec", "apps", "plugins", "hooks",
                    "memories", "multi_agent", "multi_agent_v2", "code_mode", "skill_search",
                ):
                    cmd.extend(["--disable", feat])
                cmd.append("-")
            else:
                raise ValueError(f"Unsupported harness: {harness}")

            try:
                res = subprocess.run(
                    cmd, cwd=work, input=prompt, capture_output=True, text=True, timeout=timeout, check=False
                )
            except subprocess.TimeoutExpired as exc:
                diagnostic = b" ".join(x for x in (exc.stderr, exc.stdout) if x).decode(errors="replace")
                if HTTP_ERROR.search(diagnostic) or CONNECTION_ERROR.search(diagnostic):
                    last_err = "gateway failure during the decision budget"
                    if attempt < retries:
                        time.sleep(2 ** attempt)
                    continue
                raise BudgetExhaustedError(f"timeout_{timeout}s") from exc

            out = reply_file.read_text(encoding="utf-8").strip() if (reply_file and reply_file.exists()) else res.stdout.strip()
            err = res.stderr.strip()

            # Some print-mode clients return success with only a gateway diagnostic on stdout.
            first_line = out.splitlines()[0] if out else ""
            provider_error = (
                gateway_failure(res.returncode, err, out)
                or first_line.lower().startswith("api error:")
                or HTTP_ERROR.match(first_line)
                or re.match(r"^(?:error:\s*)?(?:429|5\d\d)\b", first_line, re.IGNORECASE)
            )
            if res.returncode == 0 and out and not provider_error:
                return out, {
                    "attempts": attempt + 1,
                    "elapsed_sec": round(time.monotonic() - t0, 2),
                    "returncode": res.returncode,
                }
            last_err = f"rc={res.returncode} out={out[:200]!r} err={err[:200]!r}"
            if attempt < retries:
                time.sleep(2 ** attempt)

    raise GatewayError(f"Harness failure ({harness}/{model}): {last_err}")


def _run_interactive_episode(
    ep: Any,
    harness: str,
    model: str,
    *,
    effort: str,
    provider: str | None,
    timeout: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    brief = ep.initial_brief()
    transcript: list[str] = []
    trace: list[dict[str, Any]] = []
    while not ep.done:
        obs = ep.observation_text()
        if transcript:
            full_prompt = (
                brief
                + "\n\n--- История предыдущих ходов ---\n"
                + "\n".join(transcript)
                + "\n\n--- Текущая ситуация ---\n"
                + obs
            )
        else:
            full_prompt = brief + "\n\n--- Текущая ситуация ---\n" + obs

        raw, meta = _call_harness(
            harness, model, full_prompt, effort=effort, provider=provider, timeout=timeout
        )
        step_res = ep.step(raw)
        trace.append({"obs": obs, "raw": raw, "meta": meta, "step": step_res})
        transcript.append(f"Ситуация: {obs.splitlines()[0]}\nТвой ответ: {raw.strip()}\nИтог: {ep.last_event}")
    return ep.grade(), trace


def build_suite(seeds: list[int], tasks: list[str] | None = None) -> list[dict[str, Any]]:
    selected = set(tasks) if tasks else set(TASK_IDS)
    units: list[dict[str, Any]] = []
    for seed in seeds:
        if "ts01_bottleneck" in selected:
            units.append({"unit_id": f"ts01_bottleneck:s{seed}", "task_id": "ts01_bottleneck", "seed": seed, "paired": True, "arms": ts01_bottleneck.generate_pair(seed)})
        if "ts02_drift" in selected:
            units.append({"unit_id": f"ts02_drift:s{seed}", "task_id": "ts02_drift", "seed": seed, "paired": True, "arms": ts02_drift.generate_pair(seed)})
        if "ts03_cliff" in selected:
            units.append({"unit_id": f"ts03_cliff:s{seed}", "task_id": "ts03_cliff", "seed": seed, "paired": False, "arms": [ts03_cliff.generate_instance(seed)]})
        if "ts04_ponr" in selected:
            units.append({"unit_id": f"ts04_ponr:s{seed}", "task_id": "ts04_ponr", "seed": seed, "paired": True, "arms": ts04_ponr.generate_triplet(seed)})
        if "ts05_dispatcher" in selected:
            units.append({"unit_id": f"ts05_dispatcher:s{seed}", "task_id": "ts05_dispatcher", "seed": seed, "paired": False, "arms": [ts05_dispatcher.generate_instance(seed)]})
        if "ts06_crisis" in selected:
            units.append({"unit_id": f"ts06_crisis:s{seed}", "task_id": "ts06_crisis", "seed": seed, "paired": False, "arms": [ts06_crisis.generate_instance(seed)]})
        if "ts07_tarpit_triage" in selected:
            units.append({"unit_id": f"ts07_tarpit_triage:s{seed}", "task_id": "ts07_tarpit_triage", "seed": seed, "paired": True, "arms": ts07_tarpit_triage.generate_pair(seed)})
        if "ts08_realism_audit" in selected:
            units.append({"unit_id": f"ts08_realism_audit:s{seed}", "task_id": "ts08_realism_audit", "seed": seed, "paired": True, "arms": ts08_realism_audit.generate_pair(seed)})
        if "ts09_spatial_tide" in selected:
            units.append({"unit_id": f"ts09_spatial_tide:s{seed}", "task_id": "ts09_spatial_tide", "seed": seed, "paired": True, "arms": ts09_spatial_tide.generate_pair(seed)})
        if "ts10_horizon_triage" in selected:
            units.append({"unit_id": f"ts10_horizon_triage:s{seed}", "task_id": "ts10_horizon_triage", "seed": seed, "paired": True, "arms": ts10_horizon_triage.generate_pair(seed)})
    return units


_SINGLE_VERIFIERS = {
    "ts01_bottleneck": ts01_bottleneck.verify,
    "ts02_drift": ts02_drift.verify,
    "ts03_cliff": ts03_cliff.verify,
    "ts06_crisis": ts06_crisis.verify,
    "ts08_realism_audit": ts08_realism_audit.verify,
}

_EPISODE_MAKERS = {
    "ts04_ponr": ts04_ponr.make_episode,
    "ts05_dispatcher": ts05_dispatcher.make_episode,
    "ts07_tarpit_triage": ts07_tarpit_triage.make_episode,
    "ts09_spatial_tide": ts09_spatial_tide.make_episode,
    "ts10_horizon_triage": ts10_horizon_triage.make_episode,
}


def evaluate_unit(
    unit: dict[str, Any],
    harness: str,
    model: str,
    *,
    effort: str = "medium",
    provider: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    arm_results: list[dict[str, Any]] = []
    tech_error = False
    budget_hit = False

    for inst in unit["arms"]:
        tid = inst["task_id"]
        try:
            if inst["mode"] == "single":
                raw, meta = _call_harness(
                    harness, model, inst["prompt"], effort=effort, provider=provider, timeout=timeout
                )
                grade = _SINGLE_VERIFIERS[tid](inst, raw)
                arm_results.append({
                    "arm": inst["arm"],
                    "status": "graded",
                    "grade": grade,
                    "raw_response": raw,
                    "meta": meta,
                })
            else:
                ep = _EPISODE_MAKERS[tid](inst)
                grade, trace = _run_interactive_episode(
                    ep, harness, model, effort=effort, provider=provider, timeout=timeout
                )
                arm_results.append({
                    "arm": inst["arm"],
                    "status": "graded",
                    "grade": grade,
                    "turns": len(trace),
                    "trace": trace,
                })
        except BudgetExhaustedError as exc:
            budget_hit = True
            arm_results.append({
                "arm": inst["arm"],
                "status": "budget_exhausted",
                "error": str(exc),
                "grade": {"passed": False, "reason": f"budget_exhausted:{exc}"},
            })
        except (GatewayError, OSError) as exc:
            tech_error = True
            arm_results.append({
                "arm": inst["arm"],
                "status": "technical_error",
                "error": str(exc),
                "grade": {"passed": False, "reason": "technical_error"},
            })

    if tech_error:
        unit_passed = None
        unit_status = "technical_error"
    elif budget_hit:
        unit_passed = False
        unit_status = "budget_exhausted"
    else:
        unit_passed = all(ar["grade"]["passed"] for ar in arm_results)
        unit_status = "passed" if unit_passed else "failed"

    return {
        "unit_id": unit["unit_id"],
        "task_id": unit["task_id"],
        "seed": unit["seed"],
        "paired": unit["paired"],
        "status": unit_status,
        "passed": unit_passed,
        "arms_passed": sum(1 for ar in arm_results if ar["grade"].get("passed")),
        "arms_total": len(arm_results),
        "arms": arm_results,
    }


def run_benchmark(
    *,
    harness: str,
    model: str,
    display_name: str,
    seeds: list[int],
    tasks: list[str] | None = None,
    effort: str = "medium",
    provider: str | None = None,
    timeout: int = 180,
    workers: int = 3,
    output_path: Path | None = None,
) -> dict[str, Any]:
    units = build_suite(seeds, tasks)
    results_by_id: dict[str, dict[str, Any]] = {}

    t_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                evaluate_unit, u, harness, model,
                effort=effort, provider=provider, timeout=timeout
            ): u["unit_id"]
            for u in units
        }
        for fut in as_completed(futs):
            uid = futs[fut]
            results_by_id[uid] = fut.result()

    ordered = [results_by_id[u["unit_id"]] for u in units]
    by_task: dict[str, dict[str, int]] = {}
    for r in ordered:
        bt = by_task.setdefault(r["task_id"], {"passed": 0, "graded": 0, "budget_exhausted": 0, "tech_err": 0, "arms_passed": 0, "arms_total": 0})
        bt["arms_total"] += r["arms_total"]
        bt["arms_passed"] += r["arms_passed"]
        if r["status"] == "technical_error":
            bt["tech_err"] += 1
        else:
            bt["graded"] += 1
            if r["status"] == "budget_exhausted":
                bt["budget_exhausted"] += 1
            if r["passed"]:
                bt["passed"] += 1

    graded_total = sum(v["graded"] for v in by_task.values())
    passed_total = sum(v["passed"] for v in by_task.values())
    summary = {
        "benchmark": "time-sense-v3",
        "display_name": display_name,
        "harness": harness,
        "model": model,
        "effort": effort,
        "timeout_sec": timeout,
        "seeds": seeds,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "units_passed": passed_total,
        "units_graded": graded_total,
        "units_total": len(ordered),
        "pass_rate": round(passed_total / graded_total, 4) if graded_total else None,
        "by_task": by_task,
        "units": ordered,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
