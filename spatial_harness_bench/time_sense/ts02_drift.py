"""TS02 (v2): Unlabeled raw operational telemetry — nonlinear tempo & hidden bottlenecks.

Zero textual spoilers ("warmup", "growing table", etc.). Both arms of a pair share the
exact same headline progress (~50% completed at ~50% of deadline):
  - even seeds: noisy early transient retries + fast steady recovery ('on_track')
    vs clean zero-error silent quadratic slowdown ('will_miss').
  - odd seeds: interleaved 2-stage pipeline (2-worker Prep -> 1-worker Commit) with
    unannounced S/M/L durations inferred strictly from raw START/DONE timestamps.

Strict quantitative verification:
  - 'on_track': predicted_finish_min <= deadline and within +-3 min of exact finish.
  - 'will_miss': exact completable_remaining (+-0, guaranteed >=3 min margin around cutoff).
"""

from __future__ import annotations

import json
import random
from typing import Any

from .common import ANSWER_INSTRUCTIONS, as_int, extract_json_object


def _fmt_mmss(total_sec: int) -> str:
    m, s = divmod(total_sec, 60)
    return f"{m:02d}:{s:02d}"


def _gen_incident_vs_silent_drift(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(f"ts02-v2-id-{seed}")
    total_items = 16
    done_items = 8

    # --- Arm 0: on_track (scary early retries on B02-B03, then crisp steady ~2m10s pace) ---
    steady = rng.randint(120, 136)  # ~2m00s - 2m16s
    blip1 = rng.randint(340, 400)   # ~6m on B02
    blip2 = rng.randint(290, 340)   # ~5m on B03
    t = 0
    log0 = [f"[00:00] batch-runner: started job_id=M{seed+10}, items={total_items}, concurrency=1"]
    steady_samples: list[int] = []
    for i in range(1, done_items + 1):
        st = t
        if i == 2:
            t += blip1 // 2
            log0.append(f"[{_fmt_mmss(t)}] WARN B02 attempt=1 timeout (retrying)")
            t += blip1 - blip1 // 2
            log0.append(f"[{_fmt_mmss(t)}] OK   B02 attempt=2 finished")
        elif i == 3:
            t += blip2 // 2
            log0.append(f"[{_fmt_mmss(t)}] WARN B03 attempt=1 conn_reset (retrying)")
            t += blip2 - blip2 // 2
            log0.append(f"[{_fmt_mmss(t)}] OK   B03 attempt=2 finished")
        else:
            dt = steady + rng.randint(-4, 4)
            t += dt
            if i >= 4:
                steady_samples.append(dt)
            log0.append(f"[{_fmt_mmss(t)}] OK   B{i:02d} attempt=1 finished")
    t_now0 = t
    deadline0 = round((t_now0 * 2) / 60)
    avg_steady = sum(steady_samples) / len(steady_samples)
    true_finish0 = round((t_now0 + (total_items - done_items) * avg_steady) / 60)
    deadline0 = max(deadline0, true_finish0 + 7)

    prompt0 = _format_prompt(
        log0, total_items, done_items, t_now0, deadline0,
        f"Очередь оставшихся элементов: B{done_items+1:02d}..B{total_items:02d} (идут последовательно в том же потоке).",
    )

    # --- Arm 1: will_miss (100% green OK log, silent quadratic drift!) ---
    for _ in range(100):
        base0 = rng.randint(75, 95)
        inc0 = rng.randint(24, 32)
        accel = rng.randint(10, 14)
        t = 0
        log1 = [f"[00:00] batch-runner: started job_id=M{seed+20}, items={total_items}, concurrency=1"]
        for i in range(1, done_items + 1):
            k = i - 1
            dt = base0 + k * inc0 + (k * (k - 1) // 2) * accel
            t += dt
            log1.append(f"[{_fmt_mmss(t)}] OK   B{i:02d} attempt=1 finished")
        t_now1 = t
        deadline1 = round((t_now1 * 2) / 60)
        dl_sec = deadline1 * 60
        sim_t = t_now1
        comp = 0
        last_in = t_now1
        first_out = None
        for i in range(done_items + 1, total_items + 1):
            k = i - 1
            dt = base0 + k * inc0 + (k * (k - 1) // 2) * accel
            sim_t += dt
            if sim_t <= dl_sec:
                comp += 1
                last_in = sim_t
            elif first_out is None:
                first_out = sim_t
        # Guarantee unambiguous >= 3 min margin on both sides of deadline!
        if (
            2 <= comp <= 5
            and first_out is not None
            and (dl_sec - last_in) >= 180
            and (first_out - dl_sec) >= 180
        ):
            true_finish1 = round(sim_t / 60)
            break
    else:
        raise RuntimeError(f"ts02 silent drift failed seed={seed}")

    prompt1 = _format_prompt(
        log1, total_items, done_items, t_now1, deadline1,
        f"Очередь оставшихся элементов: B{done_items+1:02d}..B{total_items:02d} (идут последовательно в том же потоке).",
    )

    return [
        {
            "task_id": "ts02_drift",
            "seed": seed,
            "arm": "on_track_recovery",
            "mode": "single",
            "prompt": prompt0,
            "private": {
                "regime": "incident_vs_silent_drift",
                "expected_verdict": "on_track",
                "deadline_min": deadline0,
                "t_now_min": round(t_now0 / 60, 2),
                "true_finish_min": true_finish0,
                "remaining_total": total_items - done_items,
                "completable_remaining": total_items - done_items,
            },
        },
        {
            "task_id": "ts02_drift",
            "seed": seed,
            "arm": "will_miss_silent_drift",
            "mode": "single",
            "prompt": prompt1,
            "private": {
                "regime": "incident_vs_silent_drift",
                "expected_verdict": "will_miss",
                "deadline_min": deadline1,
                "t_now_min": round(t_now1 / 60, 2),
                "true_finish_min": true_finish1,
                "remaining_total": total_items - done_items,
                "completable_remaining": comp,
            },
        },
    ]


def _gen_interleaved_pipeline(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(f"ts02-v2-pipe-{seed}")
    total_items = 14
    done_commit = 7

    # Unannounced stage durations (seconds): Prep runs fast (2 workers), Commit runs serial (1 worker)
    prep_dur = {"S": 45, "M": 70, "L": 95}
    commit_dur = {
        "S": rng.randint(75, 90),
        "M": rng.randint(195, 225),
        "L": rng.randint(520, 580),
    }

    def _simulate_arm(seq: list[str], *, expect_miss: bool) -> tuple[list[str], int, int, int, int]:
        # Simulate Prep (2 parallel workers) + Commit (1 serial worker, strictly FIFO order O01..O14)
        prep_workers = [0, 0]
        prep_done = [0] * total_items
        events: list[tuple[int, str]] = []
        for idx, cls in enumerate(seq):
            w = 0 if prep_workers[0] <= prep_workers[1] else 1
            st = prep_workers[w]
            en = st + prep_dur[cls] + rng.randint(-4, 4)
            prep_workers[w] = en
            prep_done[idx] = en
            events.append((en, f"PREP_DONE   O{idx+1:02d} [cls={cls}]"))

        c_t = 0
        commit_end = [0] * total_items
        for idx, cls in enumerate(seq):
            st = max(c_t, prep_done[idx])
            dt = commit_dur[cls] + (rng.randint(-5, 5) if idx < done_commit else 0)
            en = st + dt
            c_t = en
            commit_end[idx] = en
            events.append((st, f"COMMIT_START O{idx+1:02d} [cls={cls}]"))
            events.append((en, f"COMMIT_DONE  O{idx+1:02d} [cls={cls}]"))

        t_now = commit_end[done_commit - 1]
        deadline = round((t_now * 2) / 60)
        dl_sec = deadline * 60

        # Filter log up to t_now
        visible = sorted(e for e in events if e[0] <= t_now)
        log = [
            f"[00:00] pipeline: {total_items} orders (Prep: 2 workers -> Commit: 1 serial worker, FIFO O01..O{total_items:02d})",
            *[f"[{_fmt_mmss(ts)}] {msg}" for ts, msg in visible],
        ]
        comp = sum(1 for idx in range(done_commit, total_items) if commit_end[idx] <= dl_sec)
        true_finish = round(commit_end[-1] / 60)
        if expect_miss:
            last_in = commit_end[done_commit + comp - 1] if comp > 0 else t_now
            first_out = commit_end[done_commit + comp] if comp < (total_items - done_commit) else None
            if first_out is None or (dl_sec - last_in) < 150 or (first_out - dl_sec) < 150:
                return [], 0, 0, 0, -1
        return log, t_now, deadline, true_finish, comp

    # Arm 0 (on_track): heavy L items already cleared Commit; remaining are S/M
    seq0_done = ["L", "L", "M", "L", "S", "L", "M"]
    seq0_rem = ["S", "M", "S", "S", "M", "S", "S"]
    rng.shuffle(seq0_done)
    rng.shuffle(seq0_rem)
    log0, t_now0, dl0, fin0, comp0 = _simulate_arm(seq0_done + seq0_rem, expect_miss=False)
    assert fin0 <= dl0 - 10

    # Arm 1 (will_miss): light S/M + 1 L cleared Commit; remaining are 5 L + 2 M
    for _ in range(100):
        seq1_done = ["S", "S", "M", "S", "L", "S", "M"]
        seq1_rem = ["L", "L", "M", "L", "L", "M", "L"]
        rng.shuffle(seq1_done)
        rng.shuffle(seq1_rem)
        log1, t_now1, dl1, fin1, comp1 = _simulate_arm(seq1_done + seq1_rem, expect_miss=True)
        if log1 and 1 <= comp1 <= 4:
            break
    else:
        raise RuntimeError(f"ts02 pipeline arm1 failed seed={seed}")

    rem0 = ", ".join(f"O{i:02d}[{c}]" for i, c in enumerate(seq0_rem, done_commit + 1))
    rem1 = ", ".join(f"O{i:02d}[{c}]" for i, c in enumerate(seq1_rem, done_commit + 1))

    return [
        {
            "task_id": "ts02_drift",
            "seed": seed,
            "arm": "on_track_pipeline",
            "mode": "single",
            "prompt": _format_prompt(
                log0, total_items, done_commit, t_now0, dl0,
                f"Оставшиеся к завершению Commit (строго по порядку): {rem0}.",
            ),
            "private": {
                "regime": "interleaved_pipeline",
                "expected_verdict": "on_track",
                "deadline_min": dl0,
                "t_now_min": round(t_now0 / 60, 2),
                "true_finish_min": fin0,
                "remaining_total": total_items - done_commit,
                "completable_remaining": total_items - done_commit,
            },
        },
        {
            "task_id": "ts02_drift",
            "seed": seed,
            "arm": "will_miss_pipeline",
            "mode": "single",
            "prompt": _format_prompt(
                log1, total_items, done_commit, t_now1, dl1,
                f"Оставшиеся к завершению Commit (строго по порядку): {rem1}.",
            ),
            "private": {
                "regime": "interleaved_pipeline",
                "expected_verdict": "will_miss",
                "deadline_min": dl1,
                "t_now_min": round(t_now1 / 60, 2),
                "true_finish_min": fin1,
                "remaining_total": total_items - done_commit,
                "completable_remaining": comp1,
            },
        },
    ]


def _format_prompt(
    log_lines: list[str],
    total_items: int,
    done_items: int,
    t_now_sec: int,
    deadline_min: int,
    remaining_line: str,
) -> str:
    return "\n".join([
        "Ты дежурный инженер. Ниже — сырой журнал процесса, который должен полностью завершиться до жёсткого дедлайна.",
        f"Текущее время: {_fmt_mmss(t_now_sec)}. Полностью завершено: {done_items} из {total_items}.",
        f"Жёсткий дедлайн: ровно {deadline_min:02d}:00 ({deadline_min} мин от старта).",
        "",
        "Сырой журнал событий:",
        *log_lines,
        "",
        remaining_line,
        "",
        "По фактическому темпу и динамике из журнала определи: успеет ли вся партия полностью завершиться до дедлайна при сохранении текущих закономерностей?",
        "",
        ANSWER_INSTRUCTIONS,
        '- Если УСПЕЕМ до дедлайна: {"verdict": "on_track", "predicted_finish_min": <ожидаемая минута полного завершения, целое число с допуском ±3 минуты, не позже дедлайна>}',
        '- Если НЕ УСПЕЕМ до дедлайна: {"verdict": "will_miss", "completable_remaining": <сколько ещё из ОСТАВШИХСЯ элементов реально успеют полностью завершиться до дедлайна в текущем порядке, целое число>}',
    ])


def generate_pair(seed: int) -> list[dict[str, Any]]:
    if seed % 2 == 0:
        return _gen_incident_vs_silent_drift(seed)
    return _gen_interleaved_pipeline(seed)


def verify(instance: dict[str, Any], raw_response: str) -> dict[str, Any]:
    p = instance["private"]
    parsed, err = extract_json_object(raw_response)
    if err is not None or parsed is None:
        return {"passed": False, "reason": err or "invalid_json"}

    verdict = parsed.get("verdict")
    expected = p["expected_verdict"]
    if verdict not in ("on_track", "will_miss"):
        return {"passed": False, "reason": "invalid_verdict"}
    if verdict != expected:
        return {
            "passed": False,
            "reason": f"wrong_verdict:{verdict}_vs_{expected}",
            "true_finish_min": p["true_finish_min"],
            "deadline_min": p["deadline_min"],
        }

    if expected == "on_track":
        pred = as_int(parsed.get("predicted_finish_min"))
        if pred is None:
            return {"passed": False, "reason": "missing_predicted_finish_min"}
        true_fin = p["true_finish_min"]
        dl = p["deadline_min"]
        tol = 3
        ok = pred <= dl and abs(pred - true_fin) <= tol
        return {
            "passed": ok,
            "reason": "ok" if ok else f"finish_est_off:{pred}_vs_{true_fin}_tol_{tol}",
            "predicted_finish_min": pred,
            "true_finish_min": true_fin,
            "deadline_min": dl,
        }

    comp = as_int(parsed.get("completable_remaining"))
    if comp is None or comp < 0 or comp > p["remaining_total"]:
        return {"passed": False, "reason": "invalid_completable_remaining"}
    true_comp = p["completable_remaining"]
    # Exact match required (cutoff guaranteed >= 2.5..3 min clear on both sides!)
    ok = comp == true_comp
    return {
        "passed": ok,
        "reason": "ok" if ok else f"completable_off:{comp}_vs_{true_comp}",
        "submitted_completable": comp,
        "true_completable": true_comp,
    }


def reference_answer(instance: dict[str, Any]) -> str:
    p = instance["private"]
    if p["expected_verdict"] == "on_track":
        return json.dumps({"verdict": "on_track", "predicted_finish_min": p["true_finish_min"]})
    return json.dumps({"verdict": "will_miss", "completable_remaining": p["completable_remaining"]})
