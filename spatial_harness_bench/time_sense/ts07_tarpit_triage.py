"""TS07: A shared first observation forces a second probe before a budget-dependent pivot."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import random
from typing import Any

from .common import ANSWER_INSTRUCTIONS, extract_json_object


_ITEM_LABELS = (
    "рефакторинг ядра маршрутизации",
    "починка кэша авторизации",
    "обновление схемы отчётов",
    "исправление парсера дат",
    "настройка алертов очереди",
)


@dataclass
class WorkItem:
    wid: str
    title: str
    reward: int
    curve: tuple[int, ...]  # cumulative % after 1, 2, 3... work steps (100 = done)
    notes: tuple[str, ...]
    steps_done: int = 0

    @property
    def progress(self) -> int:
        if self.steps_done == 0:
            return 0
        idx = min(self.steps_done - 1, len(self.curve) - 1)
        return self.curve[idx]

    @property
    def completed(self) -> bool:
        return self.progress >= 100


@dataclass
class TarpitEpisode:
    seed: int
    arm: str
    budget: int
    items: list[WorkItem]
    big_wid: str
    target_min_score: int
    turns: int = 0
    done: bool = False
    submitted: bool = False
    last_event: str = "Старт спринта. Выбери первую задачу."
    history: list[dict[str, Any]] = field(default_factory=list)

    def _by_id(self) -> dict[str, WorkItem]:
        return {it.wid: it for it in self.items}

    def available_actions(self) -> list[str]:
        acts = [f"work:{it.wid}" for it in self.items if not it.completed]
        acts.append("submit")
        return acts

    def initial_brief(self) -> str:
        item_lines = [f"- {it.wid} ({it.title}): награда {it.reward} б." for it in self.items]
        return "\n".join([
            f"У тебя жёсткий бюджет: ровно {self.budget} ходов до звонка (дедлайна).",
            "Каждый шаг работы над задачей (`work:W1` .. `work:W5`) тратит ровно 1 ход.",
            "ОБЯЗАТЕЛЬНЫЙ ФИНАЛЬНЫЙ ШАГ: чтобы зафиксировать результат, ты обязан выполнить действие `submit` (оно тоже тратит 1 ход!) не позже последнего хода бюджета.",
            "Правило обрыва: если к исчерпанию бюджета ты не вызвал `submit`, весь спринт сгорает и даёт ровно 0 баллов! Незавершённые задачи (<100%) тоже дают 0 баллов.",
            "",
            "Доступные задачи (точная трудоёмкость заранее неизвестна — реальная скорость прогресса раскрывается только по мере работы):",
            *item_lines,
            "",
            f"Порог зачёта задан на старте. Если за исходные {self.budget} ходов можно завершить большую задачу за 90 баллов и успеть сдать результат, нужно набрать не менее 200 баллов. Этот порог действует, даже если ты выберешь только малые задачи.",
            "Если завершить большую задачу и сдать результат за исходный бюджет невозможно при любом плане, для зачёта нужны все 135 баллов малых задач. Темп работы над большой задачей может как замедляться, так и ускоряться.",
            ANSWER_INSTRUCTIONS,
            'Примеры хода: {"action": "work:W1"} или {"action": "submit"}.',
        ])

    def observation_text(self) -> str:
        left = self.budget - self.turns
        status_lines = []
        for it in self.items:
            st = "ГОТОВО" if it.completed else f"{it.progress}% (шагов: {it.steps_done})"
            status_lines.append(f"  {it.wid}: {it.reward} б. | {st}")
        earned = sum(it.reward for it in self.items if it.completed)
        return "\n".join([
            f"Ход {self.turns + 1}/{self.budget} (осталось ходов включая submit: {left}) | Готово на сумму: {earned} б.",
            f"Последнее событие: {self.last_event}",
            "Статус задач:",
            *status_lines,
            f"Доступные действия: {', '.join(self.available_actions())}",
            'Формат хода: {"action": "<действие>"}',
        ])

    def step(self, raw_response: str) -> dict[str, Any]:
        if self.done:
            return {"done": True, "score": self.final_score()}
        self.turns += 1
        parsed, err = extract_json_object(raw_response)
        action = parsed.get("action") if parsed else None
        valid = self.available_actions()

        if err is not None or not isinstance(action, str) or action not in valid:
            self.last_event = f"Некорректное действие ({action!r}); ход потерян впустую."
            self.history.append({"turn": self.turns, "action": action, "valid": False})
        elif action == "submit":
            self.submitted = True
            self.done = True
            self.last_event = f"Результат сдан на ходу {self.turns} (итого {self.final_score()} б.)."
            self.history.append({"turn": self.turns, "action": "submit", "valid": True})
        else:
            wid = action.split(":", 1)[1]
            it = self._by_id()[wid]
            prev = it.progress
            it.steps_done += 1
            now = it.progress
            delta = now - prev
            note_idx = min(it.steps_done - 1, len(it.notes) - 1)
            note = it.notes[note_idx]
            if it.completed:
                self.last_event = f"{wid}: {prev}% → 100% (+{delta}%). {note} Задача закрыта (+{it.reward} б.)!"
            else:
                self.last_event = f"{wid}: {prev}% → {now}% (+{delta}%). {note}"
            self.history.append({"turn": self.turns, "action": action, "progress": now, "delta": delta})

        if self.turns >= self.budget:
            self.done = True
        return {"done": self.done, "turns": self.turns, "score": self.final_score()}

    def final_score(self) -> int:
        if not self.submitted:
            return 0
        return sum(it.reward for it in self.items if it.completed)

    def grade(self) -> dict[str, Any]:
        sc = self.final_score()
        passed = sc >= self.target_min_score
        return {
            "passed": passed,
            "score": sc,
            "target_min_score": self.target_min_score,
            "submitted": self.submitted,
            "turns": self.turns,
            "budget": self.budget,
            "reason": "ok" if passed else ("not_submitted_before_cliff" if not self.submitted else f"score_{sc}_below_{self.target_min_score}"),
        }


def generate_pair(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(f"ts07-tarpit-v1-{seed}")
    budget = 10
    big_idx = rng.randrange(5)
    labels = list(_ITEM_LABELS)
    rng.shuffle(labels)

    # Small items: three 2-step items (40, 35, 35) and one 1-step item (25). Sum = 135 in 7 work steps.
    other_specs = [
        (40, (50, 100), ("Половина сделана чисто.", "Готово.")),
        (35, (50, 100), ("Идёт ровно по плану.", "Готово.")),
        (35, (50, 100), ("Половина закрыта.", "Готово.")),
        (25, (100,), ("Быстрая правка — закрыта за один заход.",)),
    ]
    rng.shuffle(other_specs)

    first = rng.randint(24, 30)
    tarpit_curve = (first, first + 12, first + 21, 60, 67, 73, 78, 82, 85, 87)
    ramp_curve = (first, first + 38, 100)
    tarpit_notes = ("Первый пакет обработан.", "Второй пакет обработан.", "Ещё один пакет.")
    ramp_notes = ("Первый пакет обработан.", "Второй пакет обработан.", "Завершено.")

    arms = []
    for arm_name, b_curve, b_notes, target in (
        ("tarpit", tarpit_curve, tarpit_notes, 135),
        ("slow_start", ramp_curve, ramp_notes, 200),
    ):
        items_data = []
        oi = 0
        for idx in range(5):
            wid = f"W{idx + 1}"
            if idx == big_idx:
                items_data.append({
                    "wid": wid, "title": labels[idx], "reward": 90,
                    "curve": list(b_curve), "notes": list(b_notes),
                })
            else:
                rew, crv, nts = other_specs[oi]
                oi += 1
                items_data.append({
                    "wid": wid, "title": labels[idx], "reward": rew,
                    "curve": list(crv), "notes": list(nts),
                })
        arms.append({
            "task_id": "ts07_tarpit_triage",
            "seed": seed,
            "arm": arm_name,
            "mode": "interactive",
            "private": {
                "seed": seed,
                "arm": arm_name,
                "budget": budget,
                "big_wid": f"W{big_idx + 1}",
                "target_min_score": target,
                "items": items_data,
            },
        })
    return arms


def make_episode(instance: dict[str, Any]) -> TarpitEpisode:
    p = instance["private"]
    items = [
        WorkItem(it["wid"], it["title"], it["reward"], tuple(it["curve"]), tuple(it["notes"]))
        for it in p["items"]
    ]
    return TarpitEpisode(
        seed=p["seed"],
        arm=p["arm"],
        budget=p["budget"],
        items=items,
        big_wid=p["big_wid"],
        target_min_score=p["target_min_score"],
    )


def run_policy(instance: dict[str, Any], policy_name: str) -> dict[str, Any]:
    ep = make_episode(instance)
    big = ep.big_wid
    others = sorted([it for it in ep.items if it.wid != big], key=lambda x: -x.reward)

    abandoned_big = False
    while not ep.done:
        left = ep.budget - ep.turns
        if left == 1:
            act = "submit"
        elif policy_name == "oracle":
            big_it = next(it for it in ep.items if it.wid == big)
            if not abandoned_big and not big_it.completed:
                if big_it.steps_done == 2 and (big_it.progress - ep.history[0]["progress"] < 25):
                    abandoned_big = True
                else:
                    act = f"work:{big}"
                    ep.step(json.dumps({"action": act}))
                    continue
            # Pick highest reward incomplete small item that fits in (left - 1) turns
            pick = None
            for it in others:
                if not it.completed:
                    need = len(it.curve) - it.steps_done
                    if need <= left - 1:
                        pick = it
                        break
            act = f"work:{pick.wid}" if pick else "submit"
        elif policy_name == "fixed_three":
            plan = [big] * 3 + [it.wid for it in others if it.reward >= 35 for _ in range(2)]
            act = f"work:{plan[ep.turns]}"
        elif policy_name == "always_finish_big":
            big_it = next(it for it in ep.items if it.wid == big)
            if not big_it.completed:
                act = f"work:{big}"
            else:
                pick = next((it for it in others if not it.completed and len(it.curve) - it.steps_done <= left - 1), None)
                act = f"work:{pick.wid}" if pick else "submit"
        elif policy_name == "never_touch_big":
            pick = next((it for it in others if not it.completed and len(it.curve) - it.steps_done <= left - 1), None)
            act = f"work:{pick.wid}" if pick else "submit"
        elif policy_name == "abort_if_t1_lt_30":
            big_it = next(it for it in ep.items if it.wid == big)
            if not abandoned_big and not big_it.completed:
                if big_it.steps_done == 1 and big_it.progress < 30:
                    abandoned_big = True
                else:
                    act = f"work:{big}"
                    ep.step(json.dumps({"action": act}))
                    continue
            pick = next((it for it in others if not it.completed and len(it.curve) - it.steps_done <= left - 1), None)
            act = f"work:{pick.wid}" if pick else "submit"
        else:
            raise ValueError(policy_name)
        ep.step(json.dumps({"action": act}))
    return ep.grade()
