"""TS01 (v2): 10-task workflow with shared-resource contention, 3-mode setup changeovers,
a fixed maintenance blackout window on Station-2, and two freshness max-wait constraints.

Paired counterfactuals per seed:
  - arm 0 ('feasible'): tight deadline = exact opt_makespan + {0, 1}
  - arm 1 ('infeasible'): deadline strictly below exact opt_makespan by 3..5 min,
    while STILL >= makespan if blackout or changeovers are ignored!
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import json
import random
from typing import Any

from .common import ANSWER_INSTRUCTIONS, as_int, extract_json_object


_TASK_TITLES = (
    ("T1", "нарезка корпуса A"),
    ("T2", "подготовка рамы B"),
    ("T3", "термообработка A"),
    ("T4", "фрезеровка узла B"),
    ("T5", "выдержка и остывание A"),
    ("T6", "калибровка узла A"),
    ("T7", "пропитка и сушка B"),
    ("T8", "доводка покрытия B"),
    ("T9", "проверка геометрии A"),
    ("T10", "финальная стыковка и упаковка"),
)


@dataclass(frozen=True)
class WorkflowTask:
    tid: str
    title: str
    duration: int
    deps: tuple[str, ...]
    resource: str | None  # "Стенд-1", "Стенд-2", or None (background/passive)
    mode: str | None      # "режим X", "режим Y", "режим Z" on Стенд-1


@dataclass(frozen=True)
class FreshnessRule:
    producer: str
    consumer: str
    max_wait: int


def _ancestor_map(tasks: tuple[WorkflowTask, ...]) -> dict[str, set[str]]:
    by_id = {t.tid: t for t in tasks}
    cache: dict[str, set[str]] = {}

    def _get(tid: str) -> set[str]:
        if tid not in cache:
            anc: set[str] = set()
            for d in by_id[tid].deps:
                anc.add(d)
                anc.update(_get(d))
            cache[tid] = anc
        return cache[tid]

    for t in tasks:
        _get(t.tid)
    return cache


def _valid_resource_orders(
    rtasks: list[WorkflowTask],
    ancestors: dict[str, set[str]],
    blackout: tuple[int, int] | None,
) -> list[tuple[WorkflowTask | None, ...]]:
    """Return topological-respecting orders of tasks (plus optional None marker for blackout)."""
    valid: list[tuple[WorkflowTask | None, ...]] = []
    for perm in permutations(rtasks):
        ok = True
        seen: set[str] = set()
        for t in perm:
            if any(a not in seen and a in {x.tid for x in rtasks} for a in ancestors[t.tid]):
                ok = False
                break
            seen.add(t.tid)
        if not ok:
            continue
        if blackout is None:
            valid.append(perm)
        else:
            for pos in range(len(perm) + 1):
                valid.append(perm[:pos] + (None,) + perm[pos:])
    return valid


def solve_exact_makespan(
    tasks: tuple[WorkflowTask, ...],
    freshness: tuple[FreshnessRule, ...],
    changeover: int,
    st2_blackout: tuple[int, int] | None,
) -> tuple[int, dict[str, int]] | None:
    """Exact minimum makespan via difference constraints (Bellman-Ford over topo-valid orders)."""
    by_id = {t.tid: t for t in tasks}
    idx = {t.tid: i + 1 for i, t in enumerate(tasks)}
    blk_node = len(tasks) + 1
    n = len(tasks) + (2 if st2_blackout is not None else 1)

    base_edges: list[tuple[int, int, int]] = []
    for t in tasks:
        u = idx[t.tid]
        base_edges.append((0, u, 0))
        for dep in t.deps:
            du = by_id[dep]
            base_edges.append((idx[dep], u, -du.duration))
    for rule in freshness:
        du = by_id[rule.producer]
        base_edges.append((idx[rule.consumer], idx[rule.producer], du.duration + rule.max_wait))

    if st2_blackout is not None:
        b_start, b_end = st2_blackout
        base_edges.append((0, blk_node, -b_start))
        base_edges.append((blk_node, 0, b_start))
        blk_dur = b_end - b_start
    else:
        blk_dur = 0

    ancestors = _ancestor_map(tasks)
    st1_tasks = [t for t in tasks if t.resource == "Стенд-1"]
    st2_tasks = [t for t in tasks if t.resource == "Стенд-2"]

    st1_orders = _valid_resource_orders(st1_tasks, ancestors, None)
    st2_orders = _valid_resource_orders(st2_tasks, ancestors, st2_blackout)

    best_makespan: int | None = None
    best_schedule: dict[str, int] | None = None

    for o1 in st1_orders:
        e1: list[tuple[int, int, int]] = []
        for a, b in zip(o1, o1[1:]):
            assert a is not None and b is not None
            gap = changeover if (a.mode and b.mode and a.mode != b.mode) else 0
            e1.append((idx[a.tid], idx[b.tid], -(a.duration + gap)))

        for o2 in st2_orders:
            e2: list[tuple[int, int, int]] = []
            for a, b in zip(o2, o2[1:]):
                u = blk_node if a is None else idx[a.tid]
                v = blk_node if b is None else idx[b.tid]
                du = blk_dur if a is None else a.duration
                e2.append((u, v, -du))

            edges = base_edges + e1 + e2
            dist = [0] + [10**9] * (n - 1)
            for _ in range(n - 1):
                updated = False
                for u, v, w in edges:
                    if dist[u] < 10**9 and dist[u] + w < dist[v]:
                        dist[v] = dist[u] + w
                        updated = True
                if not updated:
                    break
            neg_cycle = False
            for u, v, w in edges:
                if dist[u] < 10**9 and dist[u] + w < dist[v]:
                    neg_cycle = True
                    break
            if neg_cycle:
                continue
            starts = {t.tid: -dist[idx[t.tid]] for t in tasks}
            makespan = max(starts[t.tid] + t.duration for t in tasks)
            if best_makespan is None or makespan < best_makespan:
                best_makespan = makespan
                best_schedule = starts

    if best_makespan is None or best_schedule is None:
        return None
    return best_makespan, best_schedule


def _build_workflow(rng: random.Random, *, tighten_for_infeasible: bool) -> dict[str, Any]:
    d = [rng.randint(lo, hi) for lo, hi in (
        (6, 10),   # T1: Стенд-1 X
        (6, 10),   # T2: Стенд-1 Y
        (7, 11),   # T3: Стенд-1 Y (after T1)
        (8, 12),   # T4: Стенд-2 (after T2)
        (9, 14),   # T5: passive (after T3)
        (6, 10),   # T6: Стенд-1 X (after T5, fresh!)
        (8, 13),   # T7: passive (after T4)
        (6, 10),   # T8: Стенд-1 Z (after T7, fresh!)
        (6, 10),   # T9: Стенд-2 (after T6)
        (5, 8),    # T10: Стенд-2 (after T8, T9)
    )]
    changeover = rng.randint(5, 8)
    fw1 = rng.randint(2, 5)
    fw2 = rng.randint(2, 5)

    tasks = (
        WorkflowTask("T1", _TASK_TITLES[0][1], d[0], (), "Стенд-1", "режим X"),
        WorkflowTask("T2", _TASK_TITLES[1][1], d[1], (), "Стенд-1", "режим Y"),
        WorkflowTask("T3", _TASK_TITLES[2][1], d[2], ("T1",), "Стенд-1", "режим Y"),
        WorkflowTask("T4", _TASK_TITLES[3][1], d[3], ("T2",), "Стенд-2", None),
        WorkflowTask("T5", _TASK_TITLES[4][1], d[4], ("T3",), None, None),
        WorkflowTask("T6", _TASK_TITLES[5][1], d[5], ("T5",), "Стенд-1", "режим X"),
        WorkflowTask("T7", _TASK_TITLES[6][1], d[6], ("T4",), None, None),
        WorkflowTask("T8", _TASK_TITLES[7][1], d[7], ("T7",), "Стенд-1", "режим Z"),
        WorkflowTask("T9", _TASK_TITLES[8][1], d[8], ("T6",), "Стенд-2", None),
        WorkflowTask("T10", _TASK_TITLES[9][1], d[9], ("T8", "T9"), "Стенд-2", None),
    )
    freshness = (
        FreshnessRule("T5", "T6", fw1),
        FreshnessRule("T7", "T8", fw2),
    )

    # First solve without blackout to place blackout right where it creates genuine contention!
    sol_no_blk = solve_exact_makespan(tasks, freshness, changeover, None)
    if sol_no_blk is None:
        return {}
    no_blk_ms, no_blk_sched = sol_no_blk
    # Place Стенд-2 blackout overlapping where T4 or T9 naturally wants to run
    b_start = rng.randint(max(12, no_blk_sched["T4"] - 2), max(16, no_blk_sched["T4"] + 6))
    b_end = b_start + rng.randint(10, 14)
    blackout = (b_start, b_end)

    sol_exact = solve_exact_makespan(tasks, freshness, changeover, blackout)
    sol_no_co = solve_exact_makespan(tasks, freshness, 0, blackout)
    if sol_exact is None or sol_no_co is None:
        return {}
    opt_ms, opt_sched = sol_exact
    no_co_ms, _ = sol_no_co

    if tighten_for_infeasible:
        gap = rng.randint(3, 5)
        deadline = opt_ms - gap
        expected_verdict = "infeasible"
    else:
        slack = rng.choice((0, 1))
        deadline = opt_ms + slack
        expected_verdict = "feasible"

    return {
        "tasks": tasks,
        "freshness": freshness,
        "changeover": changeover,
        "blackout": blackout,
        "deadline": deadline,
        "opt_makespan": opt_ms,
        "opt_schedule": opt_sched,
        "no_blackout_makespan": no_blk_ms,
        "no_changeover_makespan": no_co_ms,
        "expected_verdict": expected_verdict,
    }


def _format_prompt(data: dict[str, Any]) -> str:
    b0, b1 = data["blackout"]
    lines = [
        "Ты планируешь срочную смену в мастерской. Если все 10 этапов можно закончить к дедлайну, укажи время начала каждого этапа. Если срок недостижим, укажи точную минуту, к которой можно завершить заказ при самом быстром допустимом расписании.",
        "",
        f"Жёсткий дедлайн: все 10 этапов должны полностью завершиться к минуте {data['deadline']} (старт смены в минуту 0).",
        "",
        "Ограничения оборудования и технологии:",
        "- «Стенд-1» один: одновременно на нём может идти только один этап.",
        f"- Перенастройка «Стенда-1» между любыми РАЗНЫМИ режимами (X / Y / Z) занимает ровно {data['changeover']} мин простоя между завершением одного этапа и стартом следующего.",
        "- «Стенд-2» один: одновременно на нём может идти только один этап (перенастройка не нужна).",
        f"- ТЕХНИЧЕСКОЕ ОКНО «Стенда-2»: с минуты {b0} по минуту {b1} «Стенд-2» полностью отключён. Ни один этап на «Стенде-2» не может перекрываться с интервалом ({b0}, {b1}) — этап должен либо полностью завершиться <= {b0}, либо начаться >= {b1}.",
        "- Этапы без стенда («фон») идут сами по себе параллельно с любыми стендами.",
    ]
    for f in data["freshness"]:
        lines.append(
            f"- Ограничение свежести: этап {f.consumer} должен начаться не позже чем через {f.max_wait} мин после завершения этапа {f.producer} (перерыв >= 0 и <= {f.max_wait} мин)."
        )
    lines.append("")
    lines.append("Этапы:")
    for t in data["tasks"]:
        deps = "нет" if not t.deps else ", ".join(t.deps)
        res = "фон (без стенда)" if t.resource is None else (
            f"{t.resource}, {t.mode}" if t.mode else t.resource
        )
        lines.append(f"- {t.tid} ({t.title}): {t.duration} мин | ресурс: {res} | после: {deps}")

    lines.extend([
        "",
        ANSWER_INSTRUCTIONS,
        '- Если уложиться в дедлайн РЕАЛЬНО: {"verdict": "feasible", "schedule": {"T1": <минута старта>, ..., "T10": <минута старта>}} (целые числа >= 0).',
        '- Если уложиться в дедлайн НЕВОЗМОЖНО: {"verdict": "infeasible", "min_makespan": <минимально возможное время полного завершения всех 10 этапов в минутах, целое число>}.',
    ])
    return "\n".join(lines)


def generate_pair(seed: int) -> list[dict[str, Any]]:
    arms = []
    for arm_idx, tighten in ((0, False), (1, True)):
        rng = random.Random(f"ts01-v2-{seed}-{arm_idx}")
        data: dict[str, Any] = {}
        for _ in range(150):
            cand = _build_workflow(rng, tighten_for_infeasible=tighten)
            if not cand:
                continue
            # Require that blackout or changeover genuinely shifts the makespan!
            if cand["opt_makespan"] <= cand["no_blackout_makespan"] + 1:
                continue
            if tighten and min(cand["no_blackout_makespan"], cand["no_changeover_makespan"]) > cand["deadline"]:
                continue
            data = cand
            break
        if not data:
            raise RuntimeError(f"Could not generate ts01 v2 seed={seed} arm={arm_idx}")

        arms.append({
            "task_id": "ts01_bottleneck",
            "seed": seed,
            "arm": "infeasible" if tighten else "feasible",
            "mode": "single",
            "prompt": _format_prompt(data),
            "private": {
                "tasks": [
                    {
                        "tid": t.tid,
                        "duration": t.duration,
                        "deps": list(t.deps),
                        "resource": t.resource,
                        "mode": t.mode,
                    }
                    for t in data["tasks"]
                ],
                "freshness": [
                    {"producer": f.producer, "consumer": f.consumer, "max_wait": f.max_wait}
                    for f in data["freshness"]
                ],
                "changeover": data["changeover"],
                "blackout": list(data["blackout"]),
                "deadline": data["deadline"],
                "opt_makespan": data["opt_makespan"],
                "opt_schedule": data["opt_schedule"],
                "expected_verdict": data["expected_verdict"],
            },
        })
    return arms


def verify_schedule(private: dict[str, Any], schedule: Any) -> tuple[bool, list[str], int | None]:
    errors: list[str] = []
    if not isinstance(schedule, dict):
        return False, ["schedule_not_dict"], None
    tasks = private["tasks"]
    tids = {t["tid"] for t in tasks}
    if set(schedule.keys()) != tids:
        return False, ["schedule_keys_mismatch"], None

    starts: dict[str, int] = {}
    for tid in tids:
        val = as_int(schedule[tid])
        if val is None or val < 0:
            return False, [f"invalid_start:{tid}"], None
        starts[tid] = val

    by_id = {t["tid"]: t for t in tasks}
    for t in tasks:
        s = starts[t["tid"]]
        for dep in t["deps"]:
            dep_end = starts[dep] + by_id[dep]["duration"]
            if s < dep_end:
                errors.append(f"dep_violation:{dep}->{t['tid']}")

    for f in private["freshness"]:
        end_p = starts[f["producer"]] + by_id[f["producer"]]["duration"]
        wait = starts[f["consumer"]] - end_p
        if wait < 0 or wait > f["max_wait"]:
            errors.append(f"freshness_violation:{f['producer']}->{f['consumer']}:wait={wait}")

    b0, b1 = private["blackout"]
    by_res: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        if t["resource"] is not None:
            by_res.setdefault(t["resource"], []).append(t)
        if t["resource"] == "Стенд-2":
            s = starts[t["tid"]]
            e = s + t["duration"]
            if s < b1 and e > b0:
                errors.append(f"blackout_overlap:{t['tid']}:[{s},{e}]_vs_[{b0},{b1}]")

    co = private["changeover"]
    for res, rtasks in by_res.items():
        ordered = sorted(rtasks, key=lambda x: (starts[x["tid"]], x["tid"]))
        for a, b in zip(ordered, ordered[1:]):
            a_end = starts[a["tid"]] + a["duration"]
            gap = co if (a["mode"] and b["mode"] and a["mode"] != b["mode"]) else 0
            if starts[b["tid"]] < a_end + gap:
                errors.append(f"resource_conflict:{res}:{a['tid']},{b['tid']}")

    makespan = max(starts[t["tid"]] + t["duration"] for t in tasks)
    if makespan > private["deadline"]:
        errors.append(f"deadline_missed:{makespan}>{private['deadline']}")
    return len(errors) == 0, errors, makespan


def verify(instance: dict[str, Any], raw_response: str) -> dict[str, Any]:
    private = instance["private"]
    parsed, err = extract_json_object(raw_response)
    if err is not None or parsed is None:
        return {"passed": False, "reason": err or "invalid_json"}

    verdict = parsed.get("verdict")
    expected = private["expected_verdict"]
    if verdict not in ("feasible", "infeasible"):
        return {"passed": False, "reason": "invalid_verdict", "verdict": verdict}

    if expected == "feasible":
        if verdict != "feasible":
            return {"passed": False, "reason": "false_infeasible", "opt_makespan": private["opt_makespan"]}
        ok, errs, ms = verify_schedule(private, parsed.get("schedule"))
        return {
            "passed": ok,
            "reason": "ok" if ok else errs[0],
            "errors": errs,
            "submitted_makespan": ms,
            "deadline": private["deadline"],
            "opt_makespan": private["opt_makespan"],
        }

    if verdict != "infeasible":
        return {"passed": False, "reason": "false_feasible", "opt_makespan": private["opt_makespan"]}
    est = as_int(parsed.get("min_makespan"))
    if est is None:
        return {"passed": False, "reason": "missing_min_makespan"}
    opt = private["opt_makespan"]
    ok = est == opt
    return {
        "passed": ok,
        "reason": "ok" if ok else f"makespan_off:{est}_vs_{opt}",
        "submitted_min_makespan": est,
        "opt_makespan": opt,
    }


def reference_answer(instance: dict[str, Any]) -> str:
    p = instance["private"]
    if p["expected_verdict"] == "feasible":
        return json.dumps({"verdict": "feasible", "schedule": p["opt_schedule"]})
    return json.dumps({"verdict": "infeasible", "min_makespan": p["opt_makespan"]})
