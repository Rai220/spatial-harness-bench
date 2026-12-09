"""TS06 (v2): Frontier spatio-temporal crisis replanning ceiling task.

3 technicians with overlapping skills (электро/мех/софт), 6 sites with asymmetric traffic,
12 tasks (Z0 in-progress abort-or-finish + Z1..Z3 mandatory + Z4..Z11 optional = 12 tasks),
shared diagnostic stand with 6-min reset gap, precedence chains, closing site blackout,
tight time windows, and mandatory scope triage.

Verified by an exact chronological branch-and-bound solver (provably optimal).
Passing requires zero constraint violations, beating greedy EDF, and achieving >= 95% of optimum.
"""

from __future__ import annotations

import json
from math import ceil
import random
from typing import Any

from .common import ANSWER_INSTRUCTIONS, as_int, extract_json_object


_SITES = ("Центр", "Север", "Восток", "Юг", "Запад", "Промзона")
_STAND_RESET = 6
_TEARDOWN_Z0 = 4
_SKILLS = {
    "M1": frozenset({"электро", "мех"}),
    "M2": frozenset({"мех", "софт"}),
    "M3": frozenset({"электро", "софт"}),
}
_TECHS = ("M1", "M2", "M3")


def _solve_exact_opt(
    travel: dict[str, dict[str, int]],
    init_loc: dict[str, str],
    init_time: dict[str, int],
    tasks: list[dict[str, Any]],
    deadline: int,
    max_nodes: int = 350_000,
) -> tuple[int, list[dict[str, Any]], bool] | None:
    """Exact chronological branch-and-bound. Returns (opt_val, opt_plan, hit_cap)."""
    n = len(tasks)
    by_id = {t["tid"]: i for i, t in enumerate(tasks)}
    mandatory_mask = 0
    for i, t in enumerate(tasks):
        if t["mandatory"]:
            mandatory_mask |= 1 << i

    # Precompute integer site indices & travel table for speed
    s_idx = {s: i for i, s in enumerate(_SITES)}
    t_mat = [[travel[a][b] for b in _SITES] for a in _SITES]
    task_site = [s_idx[t["site"]] for t in tasks]
    task_dur = [t["duration"] for t in tasks]
    task_val = [t["value"] for t in tasks]
    task_es = [t["earliest_start"] for t in tasks]
    task_cap = [min(t["latest_finish"], deadline) for t in tasks]
    task_stand = [t["requires_stand"] for t in tasks]
    task_pre = [by_id[t["prereq"]] if t["prereq"] is not None else -1 for t in tasks]
    task_mand = [t["mandatory"] for t in tasks]
    task_techs = [
        tuple(ti for ti, name in enumerate(_TECHS) if t["skill"] in _SKILLS[name])
        if t["tid"] != "Z0" else (0,)
        for t in tasks
    ]

    best_val = -1
    best_plan: list[tuple[int, int, int]] | None = None  # (idx, tech_i, start)
    finish_times = [-1] * n
    nodes = 0
    hit_cap = False

    def _dfs(
        done_mask: int,
        l0: int, t0: int,
        l1: int, t1: int,
        l2: int, t2: int,
        stand_t: int,
        min_start: int,
        cur_val: int,
        plan: list[tuple[int, int, int]],
    ) -> None:
        nonlocal best_val, best_plan, nodes, hit_cap
        nodes += 1
        if nodes > max_nodes:
            hit_cap = True
            return

        if (done_mask & mandatory_mask) == mandatory_mask:
            if cur_val > best_val:
                best_val = cur_val
                best_plan = list(plan)

        locs = (l0, l1, l2)
        avails = (t0, t1, t2)
        rem_cap_total = max(0, deadline - t0) + max(0, deadline - t1) + max(0, deadline - t2)
        rem_stand_cap = max(0, deadline - stand_t)

        feasible_opts: list[tuple[float, int, int]] = []  # (ratio, val, dur)
        rem_mand_val = 0
        rem_mand_dur = 0
        candidates: list[tuple[int, int, int, int]] = []  # (start, idx, tech_i, fin)

        for i in range(n):
            if (done_mask >> i) & 1:
                continue
            if i == 0 and tasks[0]["tid"] == "Z0":
                # Z0 can ONLY be started at t=0 before M1 does anything else; handled at root!
                continue
            pre = task_pre[i]
            if pre != -1 and not ((done_mask >> pre) & 1):
                # Prereq not done yet: optimistic check
                if max(min_start, task_es[pre]) + task_dur[pre] + task_dur[i] <= task_cap[i]:
                    if task_mand[i]:
                        rem_mand_val += task_val[i]
                        rem_mand_dur += task_dur[i]
                    else:
                        feasible_opts.append((task_val[i] / task_dur[i], task_val[i], task_dur[i]))
                elif task_mand[i]:
                    return
                continue

            p_end = finish_times[pre] if pre != -1 else 0
            cap = task_cap[i]
            dur = task_dur[i]
            es = task_es[i]
            site = task_site[i]
            req_st = task_stand[i]
            any_ok = False
            for ti in task_techs[i]:
                arr = avails[ti] + t_mat[locs[ti]][site]
                st = min_start if min_start > arr else arr
                if es > st:
                    st = es
                if p_end > st:
                    st = p_end
                if req_st and stand_t > st:
                    st = stand_t
                fin = st + dur
                if fin <= cap:
                    any_ok = True
                    candidates.append((st, i, ti, fin))
            if any_ok:
                if task_mand[i]:
                    rem_mand_val += task_val[i]
                    rem_mand_dur += dur
                else:
                    feasible_opts.append((task_val[i] / dur, task_val[i], dur))
            elif task_mand[i]:
                return

        if rem_mand_dur > rem_cap_total:
            return

        # Fractional knapsack UB on remaining technician capacity
        cap_left = rem_cap_total - rem_mand_dur
        ub_opt = 0.0
        if feasible_opts and cap_left > 0:
            feasible_opts.sort(reverse=True)
            for ratio, v, d in feasible_opts:
                if d <= cap_left:
                    ub_opt += v
                    cap_left -= d
                else:
                    ub_opt += ratio * cap_left
                    break

        if cur_val + rem_mand_val + int(ub_opt) <= best_val and (done_mask & mandatory_mask) == mandatory_mask:
            return
        if cur_val + rem_mand_val + int(ub_opt) < best_val:
            return

        # Prioritize mandatory, then value/duration, then earliest start
        candidates.sort(key=lambda x: (0 if task_mand[x[1]] else 1, -task_val[x[1]] / task_dur[x[1]], x[0]))

        for st, i, ti, fin in candidates:
            if hit_cap:
                return
            finish_times[i] = fin
            n_stand = fin + _STAND_RESET if task_stand[i] else stand_t
            plan.append((i, ti, st))
            if ti == 0:
                _dfs(done_mask | (1 << i), task_site[i], fin, l1, t1, l2, t2, n_stand, st, cur_val + task_val[i], plan)
            elif ti == 1:
                _dfs(done_mask | (1 << i), l0, t0, task_site[i], fin, l2, t2, n_stand, st, cur_val + task_val[i], plan)
            else:
                _dfs(done_mask | (1 << i), l0, t0, l1, t1, task_site[i], fin, n_stand, st, cur_val + task_val[i], plan)
            plan.pop()
            finish_times[i] = -1

    l0, l1, l2 = s_idx[init_loc["M1"]], s_idx[init_loc["M2"]], s_idx[init_loc["M3"]]
    t1_init, t2_init = init_time["M2"], init_time["M3"]

    # Branch 1 at root: M1 FINISHES Z0 (0..dur_Z0)
    z0 = tasks[0]
    assert z0["tid"] == "Z0"
    finish_times[0] = z0["duration"]
    _dfs(1, l0, z0["duration"], l1, t1_init, l2, t2_init, 0, 0, z0["value"], [(0, 0, 0)])
    finish_times[0] = -1

    # Branch 2 at root: M1 ABORTS Z0 (teardown = _TEARDOWN_Z0 min, then free at init_loc["M1"])
    _dfs(0, l0, _TEARDOWN_Z0, l1, t1_init, l2, t2_init, 0, 0, 0, [])

    if best_plan is None:
        return None
    out_plan = [
        {"tid": tasks[i]["tid"], "tech": _TECHS[ti], "start": st}
        for i, ti, st in best_plan
    ]
    return best_val, out_plan, hit_cap


def _greedy_edf_value(
    travel: dict[str, dict[str, int]],
    init_loc: dict[str, str],
    init_time: dict[str, int],
    tasks: list[dict[str, Any]],
    deadline: int,
) -> int:
    """Naive greedy EDF baseline (tries keeping Z0 and aborting Z0, takes better)."""
    best = 0
    for keep_z0 in (True, False):
        done: set[str] = set()
        fin_map: dict[str, int] = {}
        loc = dict(init_loc)
        avail = dict(init_time)
        stand_t = 0
        val = 0
        if keep_z0:
            z0 = tasks[0]
            done.add("Z0")
            fin_map["Z0"] = z0["duration"]
            avail["M1"] = z0["duration"]
            val += z0["value"]
        else:
            avail["M1"] = _TEARDOWN_Z0

        for _ in range(len(tasks)):
            pick = None
            for t in tasks[1:]:
                if t["tid"] in done:
                    continue
                if t["prereq"] is not None and t["prereq"] not in done:
                    continue
                p_end = fin_map[t["prereq"]] if t["prereq"] is not None else 0
                cap = min(t["latest_finish"], deadline)
                for tech in _TECHS:
                    if t["skill"] not in _SKILLS[tech]:
                        continue
                    st = max(avail[tech] + travel[loc[tech]][t["site"]], t["earliest_start"], p_end)
                    if t["requires_stand"]:
                        st = max(st, stand_t)
                    fin = st + t["duration"]
                    if fin <= cap:
                        key = (0 if t["mandatory"] else 1, t["latest_finish"], fin)
                        if pick is None or key < pick[0]:
                            pick = (key, t, tech, st, fin)
            if pick is None:
                break
            _, t, tech, st, fin = pick
            done.add(t["tid"])
            fin_map[t["tid"]] = fin
            loc[tech] = t["site"]
            avail[tech] = fin
            if t["requires_stand"]:
                stand_t = fin + _STAND_RESET
            val += t["value"]
        if all((not t["mandatory"]) or (t["tid"] in done) for t in tasks):
            best = max(best, val)
    return best


def generate_instance(seed: int) -> dict[str, Any]:
    rng = random.Random(f"ts06-v2-crisis-{seed}")
    deadline = 64
    prom_close = 42

    for _ in range(300):
        coords = {
            "Центр": (7, 7),
            "Север": (7 + rng.randint(-1, 1), 1),
            "Восток": (13, 6 + rng.randint(-1, 1)),
            "Юг": (8 + rng.randint(-1, 1), 13),
            "Запад": (1, 8 + rng.randint(-1, 1)),
            "Промзона": (13, 13),
        }
        # Asymmetric traffic: heading INTO Центр or Промзона adds +2..3 min
        travel: dict[str, dict[str, int]] = {}
        for a in _SITES:
            travel[a] = {}
            for b in _SITES:
                if a == b:
                    travel[a][b] = 0
                else:
                    dx = coords[a][0] - coords[b][0]
                    dy = coords[a][1] - coords[b][1]
                    base = max(4, round((dx * dx + dy * dy) ** 0.5))
                    extra = 3 if b == "Промзона" else (2 if b == "Центр" else 0)
                    travel[a][b] = base + extra

        init_loc = {
            "M1": rng.choice(("Центр", "Север", "Запад")),
            "M2": rng.choice(("Восток", "Юг", "Центр")),
            "M3": rng.choice(("Запад", "Юг", "Север")),
        }
        init_time = {
            "M1": 0,  # M1 has Z0 in progress
            "M2": rng.randint(5, 10),
            "M3": rng.randint(7, 13),
        }

        sites_pool = list(_SITES) * 2
        rng.shuffle(sites_pool)

        # 12 tasks: Z0 (in-progress on M1), Z1..Z3 mandatory, Z4..Z11 optional
        tasks: list[dict[str, Any]] = [
            {
                "tid": "Z0", "site": init_loc["M1"], "duration": rng.randint(12, 15),
                "value": rng.randint(26, 34), "earliest_start": 0, "latest_finish": 15,
                "skill": "электро", "requires_stand": False, "prereq": None, "mandatory": False,
            },
            # Z1..Z3 mandatory
            {
                "tid": "Z1", "site": "Промзона", "duration": rng.randint(10, 13),
                "value": 45, "earliest_start": rng.randint(4, 10), "latest_finish": rng.randint(30, 38),
                "skill": "электро", "requires_stand": True, "prereq": None, "mandatory": True,
            },
            {
                "tid": "Z2", "site": sites_pool[1], "duration": rng.randint(11, 14),
                "value": 45, "earliest_start": rng.randint(20, 28), "latest_finish": rng.randint(54, 62),
                "skill": "мех", "requires_stand": False, "prereq": "Z1", "mandatory": True,
            },
            {
                "tid": "Z3", "site": sites_pool[2], "duration": rng.randint(10, 13),
                "value": 45, "earliest_start": rng.randint(12, 18), "latest_finish": rng.randint(44, 52),
                "skill": "софт", "requires_stand": True, "prereq": None, "mandatory": True,
            },
        ]

        opt_specs = [
            ("Z4",  (11, 14), (48, 62), (4, 10),  (32, 42), "мех",     False, None, "Промзона"),
            ("Z5",  (12, 15), (54, 68), (8, 16),  (42, 50), "электро", True,  None, sites_pool[3]),
            ("Z6",  (10, 13), (44, 58), (10, 18), (44, 54), "софт",    False, None, sites_pool[4]),
            ("Z7",  (13, 16), (60, 74), (18, 26), (56, 64), "электро", True,  None, sites_pool[5]),
            ("Z8",  (11, 14), (52, 66), (18, 24), (54, 64), "софт",    False, "Z4", sites_pool[6]),
            ("Z9",  (12, 15), (50, 64), (24, 32), (58, 64), "мех",     True,  None, sites_pool[7]),
            ("Z10", (10, 13), (46, 58), (28, 36), (60, 64), "электро", False, None, sites_pool[8]),
            ("Z11", (11, 14), (48, 62), (14, 22), (40, 42), "мех",     False, None, "Промзона"),
        ]
        for tid, d_r, v_r, es_r, lf_r, sk, st_req, pre, site in opt_specs:
            dur = rng.randint(*d_r)
            es = rng.randint(*es_r)
            cap_site = prom_close if site == "Промзона" else deadline
            lf = min(cap_site, max(es + dur + rng.randint(4, 10), rng.randint(*lf_r)))
            if lf < es + dur:
                es = max(0, lf - dur - 4)
            tasks.append({
                "tid": tid, "site": site, "duration": dur,
                "value": rng.randint(*v_r), "earliest_start": es, "latest_finish": lf,
                "skill": sk, "requires_stand": st_req, "prereq": pre, "mandatory": False,
            })

        for task in tasks:
            if task["site"] == "Промзона":
                task["latest_finish"] = min(task["latest_finish"], prom_close)

        sol = _solve_exact_opt(travel, init_loc, init_time, tasks, deadline)
        if sol is None:
            continue
        opt_val, opt_plan, hit_cap = sol
        if hit_cap:
            continue  # guarantee 100% proven exact optimum!
        # Require real scope triage (at least 3 tasks dropped!) and strong separation over EDF
        if len(opt_plan) > 9 or len(opt_plan) < 6:
            continue
        edf_val = _greedy_edf_value(travel, init_loc, init_time, tasks, deadline)
        if edf_val <= 0.86 * opt_val and opt_val >= 340:
            break
    else:
        raise RuntimeError(f"Failed to generate ts06 v2 for seed {seed}")

    hdr = "От \\ Куда | " + " | ".join(f"{s:<8}" for s in _SITES)
    sep = "----------+" + "+".join("----------" for _ in _SITES)
    mat_lines = [hdr, sep]
    for a in _SITES:
        mat_lines.append(f"{a:<9} | " + " | ".join(f"{travel[a][b]:>8}" for b in _SITES))

    z0 = tasks[0]
    task_lines = [
        f"- Z0 [в работе у M1 прямо сейчас, опциональная, {z0['value']} б.]: точка={z0['site']} | осталось {z0['duration']} мин (если доделывать: M1, start=0; если бросить сейчас: M1 тратит {_TEARDOWN_Z0} мин на сворачивание и свободен с минуты {_TEARDOWN_Z0})."
    ]
    for t in tasks[1:]:
        mand = "ОБЯЗАТЕЛЬНАЯ" if t["mandatory"] else "опциональная"
        st_str = "нужен Стенд" if t["requires_stand"] else "без Стенда"
        pre_str = f"после {t['prereq']}" if t["prereq"] else "нет"
        task_lines.append(
            f"- {t['tid']} [{mand}, {t['value']} б.]: точка={t['site']} | навык={t['skill']} | "
            f"длит.={t['duration']} мин | окно=[{t['earliest_start']}..{t['latest_finish']}] | {st_str} | зав.: {pre_str}"
        )

    prompt = "\n".join([
        "На объекте произошёл каскадный сбой (сейчас минута 0). Выполнить ВСЕ 12 работ до дедлайна невозможно — нужно решить, чем пожертвовать, и построить точный антикризисный план.",
        f"Жёсткий глобальный дедлайн: минута {deadline}.",
        f"Особое ограничение зоны: «Промзона» закрывается наглухо в минуту {prom_close} (уже отражено в latest_finish её работ).",
        "",
        "Мастера и специализации (мастер может выполнять ТОЛЬКО работы со своим навыком):",
        f"- M1 (навыки: электро, мех): сейчас в точке «{init_loc['M1']}», в процессе опциональной работы Z0 (см. ниже).",
        f"- M2 (навыки: мех, софт): освободится в минуту {init_time['M2']} в точке «{init_loc['M2']}».",
        f"- M3 (навыки: электро, софт): освободится в минуту {init_time['M3']} в точке «{init_loc['M3']}».",
        f"- Общий «Стенд»: один на всех. Одновременно может идти только 1 работа с пометкой «нужен Стенд», а между завершением одной и стартом следующей требуется {_STAND_RESET} мин сброса.",
        "",
        "Правила:",
        "- Все 3 ОБЯЗАТЕЛЬНЫЕ работы (Z1, Z2, Z3) должны быть выполнены, иначе план даёт 0 баллов.",
        "- Время переездов АСИММЕТРИЧНО (учитывай направление «От -> Куда» по таблице, включая первый выезд мастера!).",
        "- Если Z0 включена в план — только M1 со start=0. Если Z0 отброшена — M1 тратит 4 мин на сворачивание и выезжает из стартовой точки не раньше минуты 4.",
        "- Каждая выбранная работа должна начаться >= earliest_start, завершиться <= min(latest_finish, дедлайн) и соблюсти зависимости.",
        "",
        "Асимметричная таблица переездов «От \\ Куда» (в минутах):",
        *mat_lines,
        "",
        "Список всех 12 работ:",
        *task_lines,
        "",
        "Составь безошибочный план с максимальной суммой баллов. Для зачёта нужны все обязательные работы и не менее 95% оптимума.",
        ANSWER_INSTRUCTIONS,
        'Пример формата записи в плане: {"plan": [{"tid": "Z1", "tech": "M1", "start": 10}]}.',
    ])

    return {
        "task_id": "ts06_crisis",
        "seed": seed,
        "arm": "crisis",
        "mode": "single",
        "prompt": prompt,
        "private": {
            "deadline": deadline,
            "prom_close": prom_close,
            "travel": travel,
            "init_loc": init_loc,
            "init_time": init_time,
            "tasks": tasks,
            "opt_value": opt_val,
            "opt_plan": opt_plan,
            "edf_value": edf_val,
            "threshold_ratio": 0.95,
        },
    }


def verify(instance: dict[str, Any], raw_response: str) -> dict[str, Any]:
    p = instance["private"]
    parsed, err = extract_json_object(raw_response)
    if err is not None or parsed is None:
        return {"passed": False, "reason": err or "invalid_json"}

    plan = parsed.get("plan")
    if not isinstance(plan, list):
        return {"passed": False, "reason": "plan_not_list"}

    by_id = {t["tid"]: t for t in p["tasks"]}
    travel = p["travel"]
    deadline = p["deadline"]
    seen: dict[str, tuple[str, int, int]] = {}
    tech_jobs: dict[str, list[tuple[int, int, str, str]]] = {k: [] for k in _TECHS}
    stand_jobs: list[tuple[int, int, str]] = []
    errors: list[str] = []

    for entry in plan:
        if not isinstance(entry, dict):
            return {"passed": False, "reason": "entry_not_dict"}
        tid = entry.get("tid")
        tech = entry.get("tech")
        st = as_int(entry.get("start"))
        if not isinstance(tid, str) or tid not in by_id:
            return {"passed": False, "reason": f"unknown_tid:{tid}"}
        if tid in seen:
            return {"passed": False, "reason": f"duplicate_tid:{tid}"}
        if tech not in _TECHS:
            return {"passed": False, "reason": f"invalid_tech:{tech}"}
        if st is None or st < 0:
            return {"passed": False, "reason": f"invalid_start:{tid}"}
        t = by_id[tid]
        if tid == "Z0":
            if tech != "M1" or st != 0:
                errors.append(f"invalid_Z0_assignment:{tech}:{st}")
        elif t["skill"] not in _SKILLS[tech]:
            errors.append(f"skill_mismatch:{tech}:{tid}:{t['skill']}")

        fin = st + t["duration"]
        if st < t["earliest_start"]:
            errors.append(f"early_start:{tid}:{st}<{t['earliest_start']}")
        if t["site"] == "Промзона" and fin > p["prom_close"]:
            errors.append(f"site_closed:{tid}:{fin}>{p['prom_close']}")
        if fin > min(t["latest_finish"], deadline):
            errors.append(f"late_finish:{tid}:{fin}>{min(t['latest_finish'], deadline)}")
        seen[tid] = (tech, st, fin)
        tech_jobs[tech].append((st, fin, t["site"], tid))
        if t["requires_stand"]:
            stand_jobs.append((st, fin, tid))

    for t in p["tasks"]:
        if t["mandatory"] and t["tid"] not in seen:
            errors.append(f"missing_mandatory:{t['tid']}")

    for tid, (_, st, _) in seen.items():
        pre = by_id[tid]["prereq"]
        if pre is not None:
            if pre not in seen:
                errors.append(f"missing_prereq:{pre}->{tid}")
            elif st < seen[pre][2]:
                errors.append(f"prereq_order:{pre}->{tid}")

    for tech in _TECHS:
        jobs = sorted(tech_jobs[tech], key=lambda x: (x[0], x[3]))
        cur_loc = p["init_loc"][tech]
        if tech == "M1":
            cur_t = 0 if "Z0" in seen else _TEARDOWN_Z0
        else:
            cur_t = p["init_time"][tech]
        for st, fin, site, tid in jobs:
            need = cur_t + travel[cur_loc][site]
            if st < need:
                errors.append(f"travel_or_overlap:{tech}:{tid}:{st}<{need}")
            cur_loc = site
            cur_t = fin

    stand_jobs.sort(key=lambda x: (x[0], x[2]))
    for a, b in zip(stand_jobs, stand_jobs[1:]):
        if b[0] < a[1] + _STAND_RESET:
            errors.append(f"stand_conflict:{a[2]},{b[2]}:{b[0]}<{a[1]+_STAND_RESET}")

    if errors:
        return {"passed": False, "reason": errors[0], "errors": errors, "opt_value": p["opt_value"]}

    val = sum(by_id[tid]["value"] for tid in seen)
    opt = p["opt_value"]
    ratio = val / opt if opt > 0 else 0.0
    if ratio < p["threshold_ratio"]:
        reason = f"score_{val}_below_{ceil(p['threshold_ratio'] * opt)}"
    elif val <= p["edf_value"]:
        reason = "not_better_than_edf"
    else:
        reason = "ok"
    return {
        "passed": reason == "ok",
        "reason": reason,
        "value": val,
        "opt_value": opt,
        "edf_value": p["edf_value"],
        "ratio": round(ratio, 4),
        "kept_tasks": sorted(seen),
    }


def reference_answer(instance: dict[str, Any]) -> str:
    return json.dumps({"plan": instance["private"]["opt_plan"]})
