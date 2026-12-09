"""TS08: audit three timed operations using rates, parallel capacity and local clocks."""

from __future__ import annotations

from dataclasses import dataclass
import json
import random

from .common import ANSWER_INSTRUCTIONS, extract_json_object


@dataclass(frozen=True)
class Operation:
    template: str
    minutes_per_batch: int
    batch_size: int = 1

    def describe(self, batches: int) -> str:
        return self.template.format(amount=batches * self.batch_size, minutes=self.minutes_per_batch)


def _operations(domain: str, rng: random.Random) -> tuple[Operation, Operation, Operation]:
    if domain == "data_migration":
        mbps = rng.choice((100, 200, 400, 800))
        return (
            Operation(f"Передать {{amount}} ГБ по каналу {mbps} Мбит/с без сжатия.", 4, mbps * 3 // 100),
            Operation("Проверить {amount} томов, два параллельно за {minutes} мин.", rng.randint(3, 8), 2),
            Operation("Развернуть {amount} разделов, по одному за {minutes} мин.", rng.randint(3, 8)),
        )
    if domain == "timezone_delivery":
        return (
            Operation("Доставить плату прямым рейсом. Полёт длится {amount} мин.", 5, 5),
            Operation("Оформить {amount} разрешений, два одновременно за {minutes} мин.", rng.randint(4, 9), 2),
            Operation("Провести {amount} последовательных монтажных циклов по {minutes} мин.", rng.randint(4, 8)),
        )
    if domain == "print3d":
        flow = rng.choice((10, 15, 20, 25))
        return (
            Operation(f"Напечатать {{amount}} см³ пластика с расходом {flow} мм³/с.", 10, flow * 6 // 10),
            Operation("Обработать {amount} вставок, три параллельно за {minutes} мин.", rng.randint(4, 9), 3),
            Operation("Испытать {amount} деталей по очереди, по {minutes} мин на деталь.", rng.randint(3, 8)),
        )
    if domain == "banquet_oven":
        return (
            Operation("Испечь {amount} противней, одновременно в духовку помещаются два. Партия печётся {minutes} мин.", rng.randint(8, 14), 2),
            Operation("Приготовить {amount} порций на плите, три параллельно за {minutes} мин.", rng.randint(4, 9), 3),
            Operation("Оформить {amount} подач, одна подача за {minutes} мин.", rng.randint(3, 7)),
        )
    speed = rng.choice((30, 45, 60, 75))
    return (
        Operation(f"Проехать {{amount}} км при постоянной скорости {speed} км/ч.", 4, speed // 15),
        Operation("Снять показания с {amount} датчиков, два одновременно за {minutes} мин.", rng.randint(3, 9), 2),
        Operation("Обслужить {amount} узлов по очереди, каждый занимает {minutes} мин.", rng.randint(3, 8)),
    )


def _clock(minute: int, utc_offset: int) -> str:
    hour, minute = divmod(minute + utc_offset * 60, 60)
    return f"{hour:02d}:{minute:02d} UTC{utc_offset:+d}"


def generate_pair(seed: int) -> list[dict]:
    rng = random.Random(f"ts08-realism-v3-{seed}")
    domains = ("data_migration", "timezone_delivery", "print3d", "banquet_oven", "mountain_route")
    domain = domains[seed % len(domains)]
    ops = _operations(domain, rng)
    origin = rng.choice((1, 2, 3))
    dest = rng.choice((4, 5, 6)) if domain == "timezone_delivery" else origin
    if domain == "timezone_delivery" and rng.choice((True, False)):
        origin, dest = dest, origin
    start = rng.randint(330, 420)
    prep = rng.randint(4, 14)
    batch_counts = [rng.randint(3, 9) for _ in ops]
    windows = [op.minutes_per_batch * n + rng.randint(1, op.minutes_per_batch)
               for op, n in zip(ops, batch_counts)]
    changed = rng.randrange(3)
    extra = rng.randint(2, 4)
    # The independent acceptance windows prevent a single late packet from
    # also making a subsequent packet miss its own appointment.
    appointment = start + prep + max(windows[:2]) + 4 * max(op.minutes_per_batch for op in ops) + 5
    setup, handoff = rng.randint(3, 8), rng.randint(2, 7)
    release = (start + prep, start + prep, appointment + setup)
    cutoffs = [t + w for t, w in zip(release, windows)]
    ids = ("S2", "S3", "S5")
    arms = []
    for extra_batches in (0, extra):
        counts = batch_counts.copy()
        counts[changed] += extra_batches
        finish = [t + n * op.minutes_per_batch for t, n, op in zip(release, counts, ops)]
        late = [sid for sid, end, cap in zip(ids, finish, cutoffs) if end > cap]
        verdict = "impossible" if late else "feasible"
        def packet(i: int) -> str:
            return f"{ids[i]}. {ops[i].describe(counts[i])} Приём закрывается в {_clock(cutoffs[i], dest)}."
        prompt = "\n".join([
            "Проверь план одной смены. Длительности и устойчивые скорости указаны точно, все даты относятся к одному дню. ГБ и Мбит — десятичные единицы. Работа на границе окна засчитывается.",
            f"S1. Начать в {_clock(start, origin)}. За {prep} мин подготовить площадку. Затем две независимые бригады одновременно начинают S2 и S3.",
            packet(0), packet(1),
            f"S4. Забронированный сеанс сборки начинается в {_clock(appointment, dest)} после завершения S2 и S3. Подготовка займёт {setup} мин, сразу после неё начинается S5.",
            packet(2),
            f"S6. Передача результата занимает {handoff} мин после S5. Общий дедлайн — {_clock(cutoffs[2] + handoff, dest)}.",
            ANSWER_INSTRUCTIONS,
            'Обязательны все три окна и общий дедлайн. Если план выполним, ответь {"verdict":"feasible"}. Иначе укажи операцию, которая первой пропустит собственное окно при самом раннем старте: {"verdict":"impossible","broken_step":"S<номер>"}.',
        ])
        arms.append({"task_id": "ts08_realism_audit", "seed": seed, "arm": f"{domain}_{verdict}",
                     "mode": "single", "prompt": prompt, "private": {
                         "domain": domain, "expected_verdict": verdict,
                         "broken_step": late[0] if late else None,
                     }})
    return arms


def verify(instance: dict, raw_response: str) -> dict:
    p = instance["private"]
    parsed, err = extract_json_object(raw_response)
    if err or parsed is None:
        return {"passed": False, "reason": err or "invalid_json"}
    if parsed.get("verdict") != p["expected_verdict"]:
        return {"passed": False, "reason": "wrong_verdict"}
    if parsed.get("broken_step") != p["broken_step"]:
        return {"passed": False, "reason": "wrong_broken_step"}
    return {"passed": True, "reason": "ok"}


def reference_answer(instance: dict) -> str:
    p = instance["private"]
    answer = {"verdict": p["expected_verdict"]}
    if p["broken_step"]:
        answer["broken_step"] = p["broken_step"]
    return json.dumps(answer)
