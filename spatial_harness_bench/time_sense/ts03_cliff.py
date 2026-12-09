"""TS03 (v2): Two-stage coupled cliff deadline + correlated tail risk on 10 jobs x 12 shifts.

Jobs J1..J5 belong to Phase 1 (must all finish by checkpoint T1 = 52 min).
Jobs J6..J10 belong to Phase 2 (run sequentially right after Phase 1 finishes; total Phase 1 + Phase 2
must finish by global cliff T2 = 105 min).
Missing EITHER T1 OR T2 by even 1 minute zeroes out the ENTIRE shift reward!

Correlated vendor/network spikes cut across BOTH Phase 1 and Phase 2 on the same historical days.
Generator guarantees strict separation against mean-knapsack, worst-case, and independence baselines.
"""

from __future__ import annotations

import json
import random
from typing import Any

from .common import ANSWER_INSTRUCTIONS, extract_json_object


_JOB_NAMES = (
    ("J1", "сверка реестра [Ф1]"),
    ("J2", "запрос шлюза Альфа [Ф1]"),
    ("J3", "подготовка стенда [Ф1]"),
    ("J4", "выгрузка узла Бета [Ф1]"),
    ("J5", "прогрев расчёта [Ф1]"),
    ("J6", "финальная сборка [Ф2]"),
    ("J7", "синхронизация Альфа [Ф2]"),
    ("J8", "валидация узла Бета [Ф2]"),
    ("J9", "упаковка релиза [Ф2]"),
    ("J10", "архив и рассылка [Ф2]"),
)


def _eval_subset(
    mask: int,
    values: list[int],
    days: list[list[int]],
    t1: int,
    t2: int,
) -> tuple[float, int, int]:
    n = len(values)
    raw_val = sum(values[i] for i in range(n) if (mask >> i) & 1)
    if raw_val == 0:
        return 0.0, 0, 0
    ok_days = 0
    for row in days:
        p1 = sum(row[i] for i in range(5) if (mask >> i) & 1)
        if p1 > t1:
            continue
        p2 = sum(row[i] for i in range(5, n) if (mask >> i) & 1)
        if p1 + p2 <= t2:
            ok_days += 1
    return raw_val * (ok_days / len(days)), ok_days, raw_val


def _solve_baselines(
    values: list[int],
    days: list[list[int]],
    t1: int,
    t2: int,
) -> dict[str, Any]:
    n = len(values)
    num_days = len(days)
    means = [sum(row[i] for row in days) / num_days for i in range(n)]
    maxes = [max(row[i] for row in days) for i in range(n)]

    best_opt = (-1.0, 0)
    best_mean_mask, best_mean_val = 0, -1
    best_max_mask, best_max_val = 0, -1

    for mask in range(1, 1 << n):
        exp_sc, _, raw_v = _eval_subset(mask, values, days, t1, t2)
        if exp_sc > best_opt[0] + 1e-9:
            best_opt = (exp_sc, mask)

        m1 = sum(means[i] for i in range(5) if (mask >> i) & 1)
        m2 = sum(means[i] for i in range(5, n) if (mask >> i) & 1)
        if m1 <= t1 + 1e-9 and m1 + m2 <= t2 + 1e-9 and raw_v > best_mean_val:
            best_mean_val = raw_v
            best_mean_mask = mask

        x1 = sum(maxes[i] for i in range(5) if (mask >> i) & 1)
        x2 = sum(maxes[i] for i in range(5, n) if (mask >> i) & 1)
        if x1 <= t1 and x1 + x2 <= t2 and raw_v > best_max_val:
            best_max_val = raw_v
            best_max_mask = mask

    mc_rng = random.Random(654321)
    mc_days = [[days[mc_rng.randrange(num_days)][i] for i in range(n)] for _ in range(300)]
    best_indep_mask, best_indep_est = 0, -1.0
    for mask in range(1, 1 << n):
        est, _, _ = _eval_subset(mask, values, mc_days, t1, t2)
        if est > best_indep_est:
            best_indep_est = est
            best_indep_mask = mask

    mean_true, _, _ = _eval_subset(best_mean_mask, values, days, t1, t2)
    max_true, _, _ = _eval_subset(best_max_mask, values, days, t1, t2)
    indep_true, _, _ = _eval_subset(best_indep_mask, values, days, t1, t2)

    return {
        "opt_score": round(best_opt[0], 4),
        "opt_mask": best_opt[1],
        "mean_baseline_score": round(mean_true, 4),
        "mean_baseline_mask": best_mean_mask,
        "worst_case_score": round(max_true, 4),
        "worst_case_mask": best_max_mask,
        "indep_baseline_score": round(indep_true, 4),
        "indep_baseline_mask": best_indep_mask,
    }


def _mask_to_ids(mask: int) -> list[str]:
    return [f"J{i + 1}" for i in range(len(_JOB_NAMES)) if (mask >> i) & 1]


def generate_instance(seed: int) -> dict[str, Any]:
    rng = random.Random(f"ts03-v2-cliff-{seed}")
    n = 10
    num_days = 12
    t1 = 52
    t2 = 105

    for _ in range(500):
        # Shuffle roles within Phase 1 (0..4) and within Phase 2 (5..9)
        p1_slots = list(range(5))
        p2_slots = list(range(5, 10))
        rng.shuffle(p1_slots)
        rng.shuffle(p2_slots)

        all_days = list(range(num_days))
        rng.shuffle(all_days)
        alpha_days = set(all_days[:3])
        beta_days = set(all_days[3:6])
        trap_days = set(all_days[2:5])  # overlaps both alpha and beta!
        rare_day_1 = {all_days[9]}
        rare_day_2 = {all_days[10]}

        values = [0] * n
        days = [[0] * n for _ in range(num_days)]

        def _fill(slot: int, base: int, val: int, bad: set[int], spike: int) -> None:
            values[slot] = val
            for d in range(num_days):
                days[d][slot] = base + (spike if d in bad else rng.randint(-1, 2))

        # Phase 1: solid, alpha-corr, beta-corr, rare-spike-high-val, trap
        _fill(p1_slots[0], rng.randint(15, 19), rng.randint(32, 40), set(), 0)
        _fill(p1_slots[1], rng.randint(12, 16), rng.randint(34, 44), alpha_days, rng.randint(20, 28))
        _fill(p1_slots[2], rng.randint(13, 17), rng.randint(34, 42), beta_days, rng.randint(18, 26))
        _fill(p1_slots[3], rng.randint(16, 20), rng.randint(42, 52), rare_day_1, rng.randint(22, 30))
        _fill(p1_slots[4], rng.randint(11, 14), rng.randint(34, 44), trap_days, rng.randint(24, 34))

        # Phase 2: solid, alpha-corr (coupled with Phase 1!), beta-corr, rare-spike, trap
        _fill(p2_slots[0], rng.randint(16, 20), rng.randint(34, 42), set(), 0)
        _fill(p2_slots[1], rng.randint(13, 17), rng.randint(38, 48), alpha_days, rng.randint(22, 30))
        _fill(p2_slots[2], rng.randint(14, 18), rng.randint(36, 46), beta_days, rng.randint(20, 28))
        _fill(p2_slots[3], rng.randint(17, 21), rng.randint(44, 54), rare_day_2, rng.randint(24, 32))
        _fill(p2_slots[4], rng.randint(12, 15), rng.randint(36, 46), trap_days, rng.randint(24, 34))

        bl = _solve_baselines(values, days, t1, t2)
        opt = bl["opt_score"]
        if opt <= 0:
            continue
        if (
            bl["mean_baseline_score"] <= 0.78 * opt
            and bl["worst_case_score"] <= 0.80 * opt
            and bl["indep_baseline_score"] <= 0.93 * opt
            and opt >= 165.0
        ):
            break
    else:
        raise RuntimeError(f"Failed to generate ts03 v2 for seed {seed}")

    header = "День | " + " | ".join(f"J{i+1:>2}" for i in range(n))
    sep = "-----+" + "+".join("----" for _ in range(n))
    rows_txt = [header, sep]
    for d, row in enumerate(days, 1):
        rows_txt.append(f"Д{d:02d}  | " + " | ".join(f"{x:>3}" for x in row))

    job_lines = [
        f"- {_JOB_NAMES[i][0]} (Фаза {1 if i < 5 else 2}, {_JOB_NAMES[i][1]}): награда {values[i]} б."
        for i in range(n)
    ]

    threshold = 96
    prompt = "\n".join([
        "Ты формируешь пакет задач на двухфазную смену (все выбранные задачи идут строго последовательно на одном потоке: сначала все выбранные из Фазы 1 [J1..J5], затем все выбранные из Фазы 2 [J6..J10]).",
        "",
        "ДВА жёстких дедлайна-обрыва:",
        f"1. Контрольная точка Фазы 1: сумма выбранных задач из J1..J5 <= {t1} мин.",
        f"2. Общий финиш смены: сумма ВСЕХ выбранных задач (Фаза 1 + Фаза 2) <= {t2} мин.",
        "Правило обрыва: если в день запуска нарушен ХОТЯ БЫ ОДИН из двух дедлайнов (даже на 1 минуту) — вся смена сгорает и даёт ровно 0 баллов. Иначе ты получаешь сумму наград всех выбранных задач.",
        "",
        "Ниже — история 12 прошлых смен (длительности в минутах). Новый день с равной вероятностью (1/12) повторит один из этих 12 дней целиком (со всеми совпадениями задержек между фазами).",
        "",
        "Кандидаты и награды:",
        *job_lines,
        "",
        "Фактические длительности по 12 прошлым сменам:",
        *rows_txt,
        "",
        f"Для зачёта нужно не менее {threshold}% максимального ожидаемого балла. Выбери подмножество задач с максимальным ожидаемым баллом (учитывая двойной обрыв, буфер и одновременные всплески задержек в одни и те же дни).",
        "",
        ANSWER_INSTRUCTIONS,
        'Пример формата: {"selected": ["J1", "J6"]}.',
    ])

    return {
        "task_id": "ts03_cliff",
        "seed": seed,
        "arm": "portfolio",
        "mode": "single",
        "prompt": prompt,
        "private": {
            "t1": t1,
            "t2": t2,
            "values": values,
            "days": days,
            **bl,
            "opt_ids": _mask_to_ids(bl["opt_mask"]),
            "threshold_ratio": threshold / 100,
        },
    }


def verify(instance: dict[str, Any], raw_response: str) -> dict[str, Any]:
    p = instance["private"]
    parsed, err = extract_json_object(raw_response)
    if err is not None or parsed is None:
        return {"passed": False, "reason": err or "invalid_json"}

    sel = parsed.get("selected")
    if not isinstance(sel, list) or not all(isinstance(x, str) for x in sel):
        return {"passed": False, "reason": "invalid_selected_list"}
    valid_ids = {f"J{i+1}": i for i in range(len(p["values"]))}
    if len(set(sel)) != len(sel):
        return {"passed": False, "reason": "duplicate_job_id"}
    mask = 0
    for item in sel:
        if item not in valid_ids:
            return {"passed": False, "reason": f"unknown_job:{item}"}
        mask |= 1 << valid_ids[item]

    score, ok_days, raw_val = _eval_subset(mask, p["values"], p["days"], p["t1"], p["t2"])
    opt, _, _ = _eval_subset(p["opt_mask"], p["values"], p["days"], p["t1"], p["t2"])
    ratio = score / opt if opt > 0 else 0.0
    beats_naive = score > max(p["mean_baseline_score"], p["worst_case_score"], p["indep_baseline_score"]) + 1e-6
    if ratio + 1e-12 < p["threshold_ratio"]:
        reason = f"expected_score_{score:g}_of_{opt:g}_below_{p['threshold_ratio']:.0%}"
    elif not beats_naive:
        reason = "below_naive_baseline"
    else:
        reason = "ok"
    return {
        "passed": reason == "ok",
        "reason": reason,
        "expected_score": round(score, 2),
        "opt_score": round(opt, 2),
        "ratio": round(ratio, 4),
        "success_days": ok_days,
        "raw_value": raw_val,
        "mean_baseline_score": p["mean_baseline_score"],
        "worst_case_score": p["worst_case_score"],
        "indep_baseline_score": p["indep_baseline_score"],
        "opt_ids": p["opt_ids"],
    }


def reference_answer(instance: dict[str, Any]) -> str:
    return json.dumps({"selected": instance["private"]["opt_ids"]})
