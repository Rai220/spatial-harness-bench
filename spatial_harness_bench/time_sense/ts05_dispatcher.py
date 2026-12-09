"""TS05: Irrevocable admissions from a posted queue with contracts inferred from a morning log."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from math import ceil
import random
from typing import Any

from .common import ANSWER_INSTRUCTIONS, extract_json_object


_CLIENTS = ("Альфа", "Бета", "Гамма", "Дельта")
_KINDS = ("бэкенд", "аналитика")
_SWITCH_COST = 8
_REVIEW_TAIL = 18


@dataclass(frozen=True)
class Ticket:
    tid: str
    client: str
    kind: str
    quoted: int
    value: int
    sub_deadline: int | None
    true_work: int
    review_tail: int

    @property
    def total_time(self) -> int:
        return self.true_work + self.review_tail


def _actual_parts(quirk: str, kind: str, quoted: int) -> tuple[int, int]:
    if quirk == "accurate":
        return quoted, 0
    if quirk == "backend_optimistic":
        return (round(quoted * 1.85), 0) if kind == "бэкенд" else (quoted, 0)
    if quirk == "global_optimistic":
        return round(quoted * 1.6), 0
    if quirk == "review_tail":
        return quoted, _REVIEW_TAIL
    raise ValueError(quirk)


def _simulate_live(
    start_time: int,
    start_kind: str,
    live_tickets: list[Ticket],
    mask: int,
    deadline: int,
) -> tuple[int, bool, int]:
    t = start_time
    last_kind = start_kind
    score = 0
    sub_breaches = 0
    global_breach = False

    for i, tk in enumerate(live_tickets):
        if not ((mask >> i) & 1):
            continue
        sw = _SWITCH_COST if last_kind != tk.kind else 0
        finish = t + sw + tk.total_time
        t = finish
        last_kind = tk.kind
        if finish > deadline:
            global_breach = True
            score = max(0, int(score * 0.4))
            break
        if tk.sub_deadline is not None and finish > tk.sub_deadline:
            sub_breaches += 1
            score = max(0, score - 25)
        else:
            score += tk.value
    return score, global_breach, sub_breaches


def _eval_policies(
    start_time: int,
    start_kind: str,
    live_tickets: list[Ticket],
    deadline: int,
) -> dict[str, Any]:
    n = len(live_tickets)
    best_opt = (-1, 0)
    for mask in range(1 << n):
        sc, gb, _ = _simulate_live(start_time, start_kind, live_tickets, mask, deadline)
        if not gb and sc > best_opt[0]:
            best_opt = (sc, mask)

    def _run_heuristic(mult: float) -> tuple[int, bool]:
        t = start_time
        last_kind = start_kind
        mask = 0
        for i, tk in enumerate(live_tickets):
            sw = _SWITCH_COST if last_kind != tk.kind else 0
            est = round(tk.quoted * mult)
            cap = min(deadline, tk.sub_deadline) if tk.sub_deadline is not None else deadline
            if t + sw + est <= cap:
                mask |= 1 << i
                t += sw + tk.total_time
                last_kind = tk.kind
                if t > deadline:
                    break
        sc, gb, _ = _simulate_live(start_time, start_kind, live_tickets, mask, deadline)
        return sc, gb

    g_sc, g_gb = _run_heuristic(1.0)
    b_sc, b_gb = _run_heuristic(1.30)
    return {
        "opt_score": best_opt[0],
        "opt_mask": best_opt[1],
        "greedy_score": g_sc,
        "greedy_breach": g_gb,
        "buffer130_score": b_sc,
        "buffer130_breach": b_gb,
    }


def generate_instance(seed: int) -> dict[str, Any]:
    rng = random.Random(f"ts05-v2-disp-{seed}")
    deadline = 230

    for _ in range(400):
        quirks = ["accurate", "backend_optimistic", "global_optimistic", "review_tail"]
        rng.shuffle(quirks)
        client_quirk = dict(zip(_CLIENTS, quirks))
        ctx_client = next(c for c, q in client_quirk.items() if q == "backend_optimistic")

        # Morning shift log (5 completed tickets): covers all 4 clients + BOTH kinds for ctx_client!
        morning_specs = [
            (ctx_client, "аналитика"),
            (ctx_client, "бэкенд"),
            *((c, rng.choice(_KINDS)) for c in _CLIENTS if c != ctx_client),
        ]
        rng.shuffle(morning_specs)
        morning_log: list[str] = []
        t = 0
        last_kind: str | None = None
        for idx, (cl, kind) in enumerate(morning_specs, 1):
            q = rng.randint(10, 14)
            tw, rt = _actual_parts(client_quirk[cl], kind, q)
            sw = _SWITCH_COST if (last_kind is not None and last_kind != kind) else 0
            start_t = t
            t += sw + tw + rt
            last_kind = kind
            tail_txt = f", после сдачи +{rt} мин доработка/ревью" if rt > 0 else ""
            sw_txt = f"переключение {sw} мин + " if sw > 0 else ""
            morning_log.append(
                f"- [{start_t:03d}→{t:03d} мин] K0{idx} | {cl} | {kind} | оценка клиента {q} мин | факт: {sw_txt}работа {tw} мин{tail_txt} (итого {sw + tw + rt} мин)"
            )

        start_time = t
        assert last_kind is not None
        start_kind = last_kind

        # 8 live incoming tickets (K06..K13)
        live: list[Ticket] = []
        for idx in range(6, 14):
            cl = rng.choice(_CLIENTS)
            kind = rng.choice(_KINDS)
            q = rng.randint(13, 25)
            tw, rt = _actual_parts(client_quirk[cl], kind, q)
            val = rng.randint(32, 54)
            sub_dl = None
            if idx in (8, 10, 12) and rng.random() < 0.75:
                sub_dl = rng.randint(start_time + 55, deadline - 18)
            live.append(Ticket(f"K{idx:02d}", cl, kind, q, val, sub_dl, tw, rt))

        pol = _eval_policies(start_time, start_kind, live, deadline)
        opt = pol["opt_score"]
        if (
            opt >= 180
            and pol["greedy_score"] <= 0.60 * opt
            and pol["buffer130_score"] <= 0.78 * opt
        ):
            break
    else:
        raise RuntimeError(f"Failed to generate ts05 v2 for seed {seed}")

    return {
        "task_id": "ts05_dispatcher",
        "seed": seed,
        "arm": "shift",
        "mode": "interactive",
        "private": {
            "seed": seed,
            "deadline": deadline,
            "start_time": start_time,
            "start_kind": start_kind,
            "morning_log": morning_log,
            "client_quirk": client_quirk,
            "tickets": [
                {
                    "tid": tk.tid,
                    "client": tk.client,
                    "kind": tk.kind,
                    "quoted": tk.quoted,
                    "value": tk.value,
                    "sub_deadline": tk.sub_deadline,
                    "true_work": tk.true_work,
                    "review_tail": tk.review_tail,
                }
                for tk in live
            ],
            **pol,
            "threshold_ratio": 0.86,
        },
    }


@dataclass
class DispatcherEpisode:
    deadline: int
    start_time: int
    start_kind: str
    morning_log: list[str]
    tickets: list[Ticket]
    opt_score: int
    greedy_score: int
    buffer130_score: int
    threshold_ratio: float
    idx: int = 0
    time: int = 0
    last_kind: str = ""
    score: int = 0
    sub_breaches: int = 0
    global_breach: bool = False
    done: bool = False
    last_event: str = "Ты принял смену у утреннего дежурного."
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.time = self.start_time
        self.last_kind = self.start_kind

    def initial_brief(self) -> str:
        return "\n".join([
            f"Ты принимаешь вторую половину смены на минуте {self.start_time}. Жёсткий дедлайн всей смены: ровно минута {self.deadline}.",
            "До конца смены по очереди придут 8 заявок (K06..K13) от четырёх клиентов: Альфа, Бета, Гамма, Дельта.",
            "На каждую заявку нужно сразу решить: accept (взять в работу) или reject (отказать без штрафа и сразу перейти к следующей).",
            "",
            "Правила:",
            f"- Переключение между типами («бэкенд» <-> «аналитика») стоит {_SWITCH_COST} мин (текущий контекст на момент приёма смены: «{self.start_kind}»).",
            "- Клиенты имеют устойчивые особенности в оценках сроков (могут зависеть от клиента и/или типа задачи). Определи договор каждого клиента по утреннему журналу.",
            "- Срыв личного дедлайна заявки (sub_deadline): награда 0 и штраф -25 б. (время всё равно потрачено).",
            f"- ЖЁСТКИЙ ОБРЫВ СМЕНЫ (минута {self.deadline}): если принятая заявка заканчивается позже {self.deadline} — она не засчитывается, смена немедленно обрывается, а весь накопленный за твою часть смены счёт режется на 60%!",
            "",
            "Заранее опубликована очередь бронирований. Порядок, оценки и награды фиксированы. Решения по каждой заявке необратимы. Цель — получить не менее 86% лучшего счёта без срыва конца смены.",
            "Для расчёта используй четыре договора (по одному на клиента): точная оценка; коэффициент 1,85 только для бэкенда; коэффициент 1,6 для обеих категорий; точная оценка плюс 18 минут ревью. Округляй до ближайшей минуты, ровно половину — до чётной. Личный дедлайн включает ревью.",
            *[f"- {t.tid}: {t.client}, {t.kind}, оценка {t.quoted} мин, {t.value} б., личный дедлайн {t.sub_deadline if t.sub_deadline is not None else 'отсутствует'}." for t in self.tickets],
            "",
            "Журнал утренней части смены (уже завершённые заявки K01..K05):",
            *self.morning_log,
            "",
            ANSWER_INSTRUCTIONS,
            'Формат хода: {"action": "accept"} или {"action": "reject"}.',
        ])

    def observation_text(self) -> str:
        tk = self.tickets[self.idx]
        sw_note = (
            f"переключение +{_SWITCH_COST} мин (сейчас «{self.last_kind}»)"
            if self.last_kind != tk.kind
            else f"без переключения (уже «{self.last_kind}»)"
        )
        sub_str = f"до минуты {tk.sub_deadline}" if tk.sub_deadline is not None else "нет"
        return "\n".join([
            f"Заявка {self.idx + 1}/8 ({tk.tid}) | Время: {self.time}/{self.deadline} мин (осталось {self.deadline - self.time} мин) | Счёт: {self.score} б.",
            f"Предыдущий итог: {self.last_event}",
            f"Входящая: клиент={tk.client} | тип={tk.kind} ({sw_note}) | оценка клиента={tk.quoted} мин | награда={tk.value} б. | личный дедлайн={sub_str}",
            'Формат хода: {"action": "accept"} или {"action": "reject"}.',
        ])

    def step(self, raw_response: str) -> dict[str, Any]:
        if self.done:
            return {"done": True, "score": self.score}
        tk = self.tickets[self.idx]
        parsed, err = extract_json_object(raw_response)
        action = parsed.get("action") if parsed else None
        if err is not None or action not in ("accept", "reject"):
            self.score = max(0, self.score - 10)
            self.last_event = f"Некорректный ответ ({action!r}): {tk.tid} пропущена, штраф -10 б."
            self.history.append({"tid": tk.tid, "action": "invalid", "time": self.time, "score": self.score})
            self.idx += 1
        elif action == "reject":
            self.last_event = f"{tk.tid} ({tk.client}, {tk.kind}) отклонена (0 мин)."
            self.history.append({"tid": tk.tid, "action": "reject", "time": self.time, "score": self.score})
            self.idx += 1
        else:
            sw = _SWITCH_COST if self.last_kind != tk.kind else 0
            finish = self.time + sw + tk.total_time
            self.time = finish
            self.last_kind = tk.kind
            detail = (
                f"переключение {sw} мин + работа {tk.true_work} мин"
                + (f" + доработка/ревью {tk.review_tail} мин" if tk.review_tail > 0 else "")
                + f" = {sw + tk.total_time} мин (при оценке {tk.quoted} мин)"
            )
            if finish > self.deadline:
                self.global_breach = True
                self.score = max(0, int(self.score * 0.4))
                self.last_event = f"СРЫВ ДЕДЛАЙНА на {tk.tid}: {detail}, финиш {finish} > {self.deadline}! Штраф -60%."
                self.history.append({"tid": tk.tid, "action": "accept", "breach": "global", "time": self.time, "score": self.score})
                self.done = True
                return {"done": True, "score": self.score}
            if tk.sub_deadline is not None and finish > tk.sub_deadline:
                self.sub_breaches += 1
                self.score = max(0, self.score - 25)
                self.last_event = f"Срыв личного дедлайна {tk.tid}: {detail}, финиш {finish} > {tk.sub_deadline}. Награда 0, штраф -25 б."
            else:
                self.score += tk.value
                self.last_event = f"Выполнена {tk.tid} ({tk.client}, {tk.kind}): {detail}, финиш {finish} мин. +{tk.value} б."
            self.history.append({"tid": tk.tid, "action": "accept", "time": self.time, "score": self.score})
            self.idx += 1

        if self.idx >= len(self.tickets):
            self.done = True
        return {"done": self.done, "time": self.time, "score": self.score}

    def grade(self) -> dict[str, Any]:
        ratio = self.score / self.opt_score if self.opt_score > 0 else 0.0
        beats_baselines = self.score > max(self.greedy_score, self.buffer130_score)
        reason = "ok"
        if self.global_breach:
            reason = "global_deadline_breach"
        elif ratio < self.threshold_ratio:
            reason = f"score_{self.score}_below_{ceil(self.threshold_ratio * self.opt_score)}"
        elif not beats_baselines:
            reason = f"below_baseline:{self.score}_vs_{max(self.greedy_score, self.buffer130_score)}"
        return {
            "passed": reason == "ok",
            "reason": reason,
            "score": self.score,
            "opt_score": self.opt_score,
            "ratio": round(ratio, 4),
            "greedy_score": self.greedy_score,
            "buffer130_score": self.buffer130_score,
            "global_breach": self.global_breach,
            "sub_breaches": self.sub_breaches,
            "final_time": self.time,
            "deadline": self.deadline,
        }


def make_episode(instance: dict[str, Any]) -> DispatcherEpisode:
    p = instance["private"]
    tickets = [Ticket(**t) for t in p["tickets"]]
    return DispatcherEpisode(
        deadline=p["deadline"],
        start_time=p["start_time"],
        start_kind=p["start_kind"],
        morning_log=p["morning_log"],
        tickets=tickets,
        opt_score=p["opt_score"],
        greedy_score=p["greedy_score"],
        buffer130_score=p["buffer130_score"],
        threshold_ratio=p["threshold_ratio"],
    )


def run_oracle(instance: dict[str, Any]) -> dict[str, Any]:
    ep = make_episode(instance)
    mask = instance["private"]["opt_mask"]
    i = 0
    while not ep.done:
        act = "accept" if ((mask >> i) & 1) else "reject"
        ep.step(json.dumps({"action": act}))
        i += 1
    return ep.grade()
