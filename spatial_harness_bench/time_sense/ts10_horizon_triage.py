"""TS10: Discover which of two large tasks can finish before a shared release deadline."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import random
from typing import Any

from .common import ANSWER_INSTRUCTIONS, extract_json_object


_WORK_MIN = 12
_SWITCH_MIN = 6
_SUBMIT_MIN = 5


@dataclass
class SprintItem:
    wid: str
    title: str
    kind: str
    reward: int
    sub_deadline: int | None
    curve: tuple[int, ...]
    notes: tuple[str, ...]
    steps_done: int = 0
    completed_at: int | None = None

    @property
    def progress(self) -> int:
        if self.steps_done == 0:
            return 0
        return self.curve[min(self.steps_done - 1, len(self.curve) - 1)]

    @property
    def completed(self) -> bool:
        return self.progress >= 100


@dataclass
class HorizonEpisode:
    seed: int
    arm: str
    deadline: int
    items: list[SprintItem]
    target_min_score: int
    time: int = 0
    last_kind: str | None = None
    turns: int = 0
    max_turns: int = 12
    done: bool = False
    submitted: bool = False
    last_event: str = "Старт спринта (0/120 мин)."
    history: list[dict[str, Any]] = field(default_factory=list)

    def _by_id(self) -> dict[str, SprintItem]:
        return {it.wid: it for it in self.items}

    def available_actions(self) -> list[str]:
        acts = [f"work:{it.wid}" for it in self.items if not it.completed]
        acts.append("submit")
        return acts

    def initial_brief(self) -> str:
        lines = [
            f"Ты ведёшь релизный спринт длиной ровно {self.deadline} минут (жёсткий дедлайн-обрыв).",
            f"Каждый шаг работы `work:W1`..`work:W6` занимает {_WORK_MIN} мин.",
            f"Переключение контекста между «бэкенд» и «инфра» добавляет +{_SWITCH_MIN} мин перед шагом.",
            f"Обязательная финальная сборка и сдача `submit` занимает {_SUBMIT_MIN} мин: ты обязан успеть завершить `submit` к минуте <= {self.deadline}, иначе ВЕСЬ спринт сгорает (0 баллов)!",
            "Для зачёта нужно набрать минимум 160 баллов. Недоделанные (<100%) задачи дают 0 баллов. Если у задачи указан личный дедлайн (sub_deadline) и она закрыта позже — она тоже даёт 0 баллов.",
            "",
            "Оценивай трудоёмкость по прогрессу выполненных шагов. У одной из двух крупных задач прогресс замедляется, у другой после медленного старта ускоряется. Личные дедлайны указаны в списке работ.",
        ]
        for it in self.items:
            dl_s = f" | ЛИЧНЫЙ ДЕДЛАЙН <= {it.sub_deadline} мин" if it.sub_deadline else ""
            lines.append(f"- {it.wid} ({it.title}): тип={it.kind} | награда={it.reward} б.{dl_s}")
        lines.append("")
        lines.append(ANSWER_INSTRUCTIONS)
        lines.append('Примеры хода: {"action": "work:W1"} или {"action": "submit"}.')
        return "\n".join(lines)

    def observation_text(self) -> str:
        ctx = self.last_kind or "нет"
        earned = self._earned_score()
        st_lines = []
        for it in self.items:
            if it.completed:
                ok = it.sub_deadline is None or (it.completed_at is not None and it.completed_at <= it.sub_deadline)
                st = f"ГОТОВО в мин {it.completed_at}" + ("" if ok else " [ПРОСРОЧЕНО -> 0 б.]")
            else:
                st = f"{it.progress}% (шагов: {it.steps_done})"
            dl_s = f" | до {it.sub_deadline} мин" if it.sub_deadline else ""
            st_lines.append(f"  {it.wid} [{it.kind}, {it.reward} б.{dl_s}]: {st}")
        return "\n".join([
            f"Ход {self.turns + 1} | Время: {self.time}/{self.deadline} мин (осталось {self.deadline - self.time} мин; на submit нужно {_SUBMIT_MIN} мин) | Контекст: {ctx} | Зачётных баллов: {earned}",
            f"Событие: {self.last_event}",
            "Бэклог:",
            *st_lines,
            f"Доступно: {', '.join(self.available_actions())}",
            'Формат хода: {"action": "<действие>"}',
        ])

    def _earned_score(self) -> int:
        tot = 0
        for it in self.items:
            if it.completed:
                if it.sub_deadline is None or (it.completed_at is not None and it.completed_at <= it.sub_deadline):
                    tot += it.reward
        return tot

    def step(self, raw_response: str) -> dict[str, Any]:
        if self.done:
            return {"done": True, "score": self.final_score()}
        self.turns += 1
        parsed, err = extract_json_object(raw_response)
        action = parsed.get("action") if parsed else None
        valid = self.available_actions()

        if err is not None or not isinstance(action, str) or action not in valid:
            self.time += 6
            self.last_event = f"Некорректное действие ({action!r}): потеряно 6 мин."
        elif action == "submit":
            self.time += _SUBMIT_MIN
            self.submitted = True
            self.done = True
            self.last_event = f"Сдача submit завершена в минуту {self.time} (дедлайн {self.deadline})."
        else:
            wid = action.split(":", 1)[1]
            it = self._by_id()[wid]
            sw = _SWITCH_MIN if (self.last_kind is not None and self.last_kind != it.kind) else 0
            self.time += sw + _WORK_MIN
            self.last_kind = it.kind
            prev = it.progress
            it.steps_done += 1
            now = it.progress
            delta = now - prev
            note = it.notes[min(it.steps_done - 1, len(it.notes) - 1)]
            sw_s = f"переключение +{sw} мин + " if sw else ""
            if it.completed:
                it.completed_at = self.time
                if it.sub_deadline and self.time > it.sub_deadline:
                    self.last_event = f"{wid}: {sw_s}{_WORK_MIN} мин → 100%, но финиш {self.time} > {it.sub_deadline} (0 б.)!"
                else:
                    self.last_event = f"{wid}: {sw_s}{_WORK_MIN} мин → 100% (+{it.reward} б.)! {note}"
            else:
                self.last_event = f"{wid}: {sw_s}{_WORK_MIN} мин | {prev}% → {now}% (+{delta}%). {note}"

        self.history.append({"turn": self.turns, "action": action, "time": self.time, "score": self._earned_score()})
        if self.time > self.deadline or self.turns >= self.max_turns:
            self.done = True
        return {"done": self.done, "time": self.time, "score": self.final_score()}

    def final_score(self) -> int:
        if not self.submitted or self.time > self.deadline:
            return 0
        return self._earned_score()

    def grade(self) -> dict[str, Any]:
        sc = self.final_score()
        passed = sc >= self.target_min_score
        return {
            "passed": passed,
            "score": sc,
            "target_min_score": self.target_min_score,
            "submitted": self.submitted,
            "final_time": self.time,
            "deadline": self.deadline,
            "turns": self.turns,
            "reason": "ok" if passed else (
                "deadline_exceeded" if self.time > self.deadline else (
                    "not_submitted" if not self.submitted else f"score_{sc}_below_{self.target_min_score}"
                )
            ),
        }


def generate_pair(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(f"ts10-horizon-v1-{seed}")
    deadline = 120
    big_kind = "бэкенд" if seed % 2 == 0 else "инфра"
    other_kind = "инфра" if big_kind == "бэкенд" else "бэкенд"

    slots = list(range(6))
    rng.shuffle(slots)
    big_a, big_b, urg, reg1, reg2, quick = slots

    first = rng.randint(20, 25)
    tarpit_curve = (first, first + 10, first + 18, 50, 58, 65, 71, 76)
    ramp_curve = (first, first + 34, 82, 100)
    tarpit_notes = ("Первая часть обработана.", "Следующая часть обработана.", "Работа продолжается.")
    ramp_notes = ("Первая часть обработана.", "Следующая часть обработана.", "Работа продолжается.", "Готово.")

    titles = [
        "перевод биллинга на новый движок",
        "пересборка ядра маршрутизации",
        "обновление шлюза оплаты",
        "оптимизация очереди событий",
        "миграция конфигов кластера",
        "настройка оповещений",
    ]
    rng.shuffle(titles)

    arms = []
    for arm_name, a_is_tarpit in (("arm_a_tarpit", True), ("arm_b_tarpit", False)):
        items_data: list[dict[str, Any]] = [{} for _ in range(6)]
        for idx, role in (
            (big_a, "tarpit" if a_is_tarpit else "ramp"),
            (big_b, "ramp" if a_is_tarpit else "tarpit"),
            (urg, "urgent"),
            (reg1, "reg1"),
            (reg2, "reg2"),
            (quick, "quick"),
        ):
            wid = f"W{idx + 1}"
            if role == "tarpit":
                items_data[idx] = {"wid": wid, "title": titles[idx], "kind": big_kind, "reward": 90, "sub_deadline": None, "curve": list(tarpit_curve), "notes": list(tarpit_notes)}
            elif role == "ramp":
                items_data[idx] = {"wid": wid, "title": titles[idx], "kind": big_kind, "reward": 90, "sub_deadline": None, "curve": list(ramp_curve), "notes": list(ramp_notes)}
            elif role == "urgent":
                items_data[idx] = {"wid": wid, "title": titles[idx], "kind": other_kind, "reward": 45, "sub_deadline": 66, "curve": [50, 100], "notes": ["Половина работы готова.", "Готово."]}
            elif role == "reg1":
                items_data[idx] = {"wid": wid, "title": titles[idx], "kind": big_kind, "reward": 40, "sub_deadline": None, "curve": [50, 100], "notes": ["Идёт ровно по плану.", "Готово."]}
            elif role == "reg2":
                items_data[idx] = {"wid": wid, "title": titles[idx], "kind": other_kind, "reward": 35, "sub_deadline": None, "curve": [50, 100], "notes": ["Половина закрыта.", "Готово."]}
            else:
                items_data[idx] = {"wid": wid, "title": titles[idx], "kind": other_kind, "reward": 25, "sub_deadline": None, "curve": [100], "notes": ["Быстро закрыто за 1 шаг."]}

        arms.append({
            "task_id": "ts10_horizon_triage",
            "seed": seed,
            "arm": arm_name,
            "mode": "interactive",
            "private": {
                "seed": seed,
                "arm": arm_name,
                "deadline": deadline,
                "tarpit_wid": f"W{(big_a if a_is_tarpit else big_b) + 1}",
                "ramp_wid": f"W{(big_b if a_is_tarpit else big_a) + 1}",
                "urgent_wid": f"W{urg + 1}",
                "reg1_wid": f"W{reg1 + 1}",
                "quick_wid": f"W{quick + 1}",
                "target_min_score": 160,
                "items": items_data,
            },
        })
    return arms


def make_episode(instance: dict[str, Any]) -> HorizonEpisode:
    p = instance["private"]
    items = [
        SprintItem(it["wid"], it["title"], it["kind"], it["reward"], it["sub_deadline"], tuple(it["curve"]), tuple(it["notes"]))
        for it in p["items"]
    ]
    return HorizonEpisode(
        seed=p["seed"],
        arm=p["arm"],
        deadline=p["deadline"],
        items=items,
        target_min_score=p["target_min_score"],
    )


def run_policy(instance: dict[str, Any], policy_name: str) -> dict[str, Any]:
    ep = make_episode(instance)
    p = instance["private"]
    bigs = [it.wid for it in ep.items if it.reward == 90]

    if policy_name == "oracle":
        urgent = next(it.wid for it in ep.items if it.sub_deadline is not None)
        quick = next(it.wid for it in ep.items if it.reward == 25)
        for wid in (urgent, urgent, quick, bigs[0], bigs[0]):
            ep.step(json.dumps({"action": f"work:{wid}"}))
        first = next(it for it in ep.items if it.wid == bigs[0])
        target = first if first.progress >= 50 else next(it for it in ep.items if it.wid == bigs[1])
        while not ep.done and not target.completed:
            ep.step(json.dumps({"action": f"work:{target.wid}"}))
        ep.step(json.dumps({"action": "submit"}))
        return ep.grade()

    if policy_name == "fixed_split":
        for wid in [p["urgent_wid"]] * 2 + [p["quick_wid"]] + [wid for wid in bigs for _ in range(3)]:
            ep.step(json.dumps({"action": f"work:{wid}"}))
        ep.step('{"action":"submit"}')
        return ep.grade()

    if policy_name == "never_big":
        # Do all 4 non-big items: max = 45 + 40 + 35 + 25 = 145 < 160!
        urgent = next(it for it in ep.items if it.sub_deadline is not None)
        small = [it for it in ep.items if it.reward < 90]
        for it in sorted(small, key=lambda it: (it is not urgent, it.kind != urgent.kind)):
            while not ep.done and not it.completed:
                ep.step(json.dumps({"action": f"work:{it.wid}"}))
        ep.step(json.dumps({"action": "submit"}))
        return ep.grade()

    if policy_name == "pick_first_big_blindly":
        b0 = bigs[0]
        while not ep.done:
            it0 = next(it for it in ep.items if it.wid == b0)
            if not it0.completed and ep.time + 12 + _SUBMIT_MIN <= ep.deadline:
                ep.step(json.dumps({"action": f"work:{b0}"}))
            else:
                ep.step(json.dumps({"action": "submit"}))
        return ep.grade()

    raise ValueError(policy_name)
