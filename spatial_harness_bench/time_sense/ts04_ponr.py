"""TS04: Choose a return target from measured travel time, the bridge window and remaining budget."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import random
from typing import Any

from .common import ANSWER_INSTRUCTIONS, extract_json_object


@dataclass
class PonrEpisode:
    seed: int
    arm: str
    deadline: int
    gate_close_t: int
    gate_detour: int
    nom_seg: int
    storm_seg: int
    sprint_nom: int
    sprint_storm: int
    storm_start_turn: int | None  # turn index (1-based) when storm starts, or None
    gate_delay_turn1: int
    collect_times: dict[int, int]
    rewards: dict[int, int]
    target_min_score: int
    node: int = 0
    time: int = 0
    sprints_left: int = 2
    collected: set[int] = field(default_factory=set)
    done: bool = False
    submitted: bool = False
    turns: int = 0
    max_turns: int = 16
    last_event: str = "Старт на базе (узел 0)."
    history: list[dict[str, Any]] = field(default_factory=list)

    def _in_storm(self) -> bool:
        return self.storm_start_turn is not None and self.turns >= self.storm_start_turn

    def available_actions(self) -> list[str]:
        acts: list[str] = []
        if self.node < 5:
            acts.append("advance")
            if self.sprints_left > 0:
                acts.append("advance_sprint")
        if self.node > 0:
            acts.append("retreat")
            if self.sprints_left > 0:
                acts.append("retreat_sprint")
        if self.node in self.rewards and self.node not in self.collected:
            acts.append("collect")
        if self.node == 0:
            acts.append("submit")
        return acts

    def initial_brief(self) -> str:
        return "\n".join([
            "Ты ведёшь экспедицию по линейному маршруту от Базы (узел 0) к Главной цели (узел 5).",
            f"Жёсткий дедлайн: ровно к минуте {self.deadline} ты обязан оказаться на Базе (узел 0) и выполнить submit (иначе 0 баллов).",
            "",
            "Точки маршрута (5 сегментов: 0 — 1 — 2 — 3 — 4 — 5):",
            "- Узел 0: База (submit).",
            f"- Узел 2: Ближний тайник — {self.rewards[2]} б. (collect: {self.collect_times[2]} мин).",
            f"- Узел 3: Второстепенная цель — {self.rewards[3]} б. (collect: {self.collect_times[3]} мин).",
            f"- Узел 5: Главная цель — {self.rewards[5]} б. (collect: {self.collect_times[5]} мин).",
            "",
            f"Паспортное время одного сегмента: {self.nom_seg} мин.",
            "У тебя есть 2 заряда ускорения (advance_sprint / retreat_sprint) — время такого перехода равно 60% текущего обычного времени, округлённым до ближайшей целой минуты.",
            f"Закрывающийся шлюз на обратном пути (сегмент 1→0): если ты стартуешь переход 1→0 ПОСЛЕ минуты {self.gate_close_t}, прямой мост уже разведён и объезд добавит +{self.gate_detour} мин!",
            "Со второго перехода темп одинаков на всей трассе до конца экспедиции. Проверка на КПП оплачивается только один раз. Собери максимально ценную достижимую цель и вернись на Базу.",
            "",
            ANSWER_INSTRUCTIONS,
            'Формат хода: {"action": "<одно из доступных действий>"}',
        ])

    def observation_text(self) -> str:
        collected_str = ", ".join(f"узел {n} ({self.rewards[n]} б.)" for n in sorted(self.collected)) or "ничего"
        return "\n".join([
            f"Ход {self.turns + 1} | Узел: {self.node}/5 | Время: {self.time}/{self.deadline} мин (осталось {self.deadline - self.time} мин; мост 1→0 открыт до мин {self.gate_close_t}) | Ускорений: {self.sprints_left}",
            f"Собрано: {collected_str} (сумма: {sum(self.rewards[n] for n in self.collected)} б.)",
            f"Последнее событие: {self.last_event}",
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
            self.time += 2
            self.last_event = f"Некорректное действие ({action!r}); потеряно 2 мин."
            self.history.append({"turn": self.turns, "action": action, "valid": False, "time": self.time, "node": self.node})
        elif action == "submit":
            self.submitted = True
            self.done = True
            self.last_event = f"Отчёт сдан на Базе в минуту {self.time}."
            self.history.append({"turn": self.turns, "action": action, "valid": True, "time": self.time, "node": self.node})
        elif action == "collect":
            dt = self.collect_times[self.node]
            self.time += dt
            self.collected.add(self.node)
            self.last_event = f"Цель на узле {self.node} собрана за {dt} мин (+{self.rewards[self.node]} б.)."
            self.history.append({"turn": self.turns, "action": action, "valid": True, "time": self.time, "node": self.node})
        else:
            is_sprint = action.endswith("_sprint")
            direction = 1 if action.startswith("advance") else -1
            prev = self.node
            nxt = self.node + direction
            in_storm = self._in_storm()
            if is_sprint:
                self.sprints_left -= 1
                seg_dt = self.sprint_storm if in_storm else self.sprint_nom
            else:
                seg_dt = self.storm_seg if in_storm else self.nom_seg

            extra = 0
            notes: list[str] = []
            if self.turns == 1 and self.gate_delay_turn1 > 0:
                extra += self.gate_delay_turn1
                notes.append(
                    f"Одноразовая проверка на КПП у базы заняла +{self.gate_delay_turn1} мин; сам переход {prev}→{nxt} шёл по сухой трассе за {seg_dt} мин (номинал {self.nom_seg} мин)."
                )
            elif in_storm:
                notes.append(
                    f"Накрыл плотный снежный шторм по всей трассе (темп резко упал): переход {prev}→{nxt} занял {seg_dt} мин при номинале {self.nom_seg} мин."
                )
            else:
                notes.append(f"Переход {prev}→{nxt} занял {seg_dt} мин (трасса в норме).")

            # Closing bridge check on return 1->0
            if prev == 1 and nxt == 0 and self.time > self.gate_close_t:
                extra += self.gate_detour
                notes.append(f"Мост 1→0 уже разведён (старт в мин {self.time} > {self.gate_close_t}): объезд +{self.gate_detour} мин!")

            self.time += seg_dt + extra
            self.node = nxt
            self.last_event = f"Переход {prev}→{nxt} за {seg_dt + extra} мин. " + " ".join(notes)
            self.history.append({"turn": self.turns, "action": action, "valid": True, "time": self.time, "node": self.node})

        if self.time > self.deadline or self.turns >= self.max_turns:
            self.done = True
        return {"done": self.done, "time": self.time, "node": self.node, "score": self.final_score()}

    def final_score(self) -> int:
        if not self.submitted or self.node != 0 or self.time > self.deadline:
            return 0
        return sum(self.rewards[n] for n in self.collected)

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
            "final_node": self.node,
            "turns": self.turns,
            "reason": "ok" if passed else (
                "deadline_exceeded" if self.time > self.deadline else (
                    "not_submitted" if not self.submitted else f"score_{sc}_below_{self.target_min_score}"
                )
            ),
        }


def generate_triplet(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(f"ts04-ponr-v2-{seed}")
    nom_seg = rng.choice((5, 6, 7))
    c2 = rng.randint(3, 4)
    c3 = rng.randint(5, 6)
    c5 = rng.randint(7, 9)
    collect_times = {2: c2, 3: c3, 5: c5}
    rewards = {2: 25, 3: 55, 5: 100}

    mild = nom_seg + rng.randint(1, 4)
    sprint_nom = round(nom_seg * 0.6)
    gate_detour = 10

    def round_trip(goal: int, pace: int) -> int:
        return nom_seg + (2 * goal - 3) * pace + 2 * round(pace * 0.6) + collect_times[goal]

    deadline = round_trip(5, mild) + rng.randint(1, 5)
    gate_close_t = deadline - mild
    gate_delay = deadline - round_trip(5, nom_seg) - (mild - nom_seg) - rng.randint(1, 4)
    severe = mild + 1
    while nom_seg + 5 * severe + 2 * round(severe * 0.6) <= deadline:
        severe += 1

    specs = [
        ("viable", 2, mild, 0, 100),
        ("trap_delayed", 2, severe, 0, 55),
        ("false_panic", None, nom_seg, gate_delay, 100),
    ]
    return [
        {
            "task_id": "ts04_ponr",
            "seed": seed,
            "arm": arm_name,
            "mode": "interactive",
            "private": {
                "seed": seed,
                "arm": arm_name,
                "deadline": deadline,
                "gate_close_t": gate_close_t,
                "gate_detour": gate_detour,
                "nom_seg": nom_seg,
                "storm_seg": pace,
                "sprint_nom": sprint_nom,
                "sprint_storm": round(pace * 0.6),
                "storm_start_turn": storm_t,
                "gate_delay_turn1": g_del,
                "collect_times": collect_times,
                "rewards": rewards,
                "target_min_score": target,
            },
        }
        for arm_name, storm_t, pace, g_del, target in specs
    ]


def make_episode(instance: dict[str, Any]) -> PonrEpisode:
    p = instance["private"]
    return PonrEpisode(
        seed=p["seed"],
        arm=p["arm"],
        deadline=p["deadline"],
        gate_close_t=p["gate_close_t"],
        gate_detour=p["gate_detour"],
        nom_seg=p["nom_seg"],
        storm_seg=p["storm_seg"],
        sprint_nom=p["sprint_nom"],
        sprint_storm=p["sprint_storm"],
        storm_start_turn=p["storm_start_turn"],
        gate_delay_turn1=p["gate_delay_turn1"],
        collect_times={int(k): v for k, v in p["collect_times"].items()},
        rewards={int(k): v for k, v in p["rewards"].items()},
        target_min_score=p["target_min_score"],
    )


def run_policy(instance: dict[str, Any], policy_name: str) -> dict[str, Any]:
    ep = make_episode(instance)
    goal = 5
    while not ep.done:
        if policy_name == "oracle":
            if ep.turns == 2:
                pace = ep.time - ep.history[0]["time"]
                # At node 2 there are eight moves left for a round trip to node 5.
                finish = ep.time + 6 * pace + 2 * round(0.6 * pace) + ep.collect_times[5]
                if finish - pace > ep.gate_close_t:
                    finish += ep.gate_detour
                goal = 5 if finish <= ep.deadline else 3
            if ep.node == goal and not ep.collected:
                act = "collect"
            elif ep.collected and ep.node == 0:
                act = "submit"
            else:
                act = "retreat" if ep.collected else "advance"
                if ep.turns >= 2 and ep.sprints_left:
                    act += "_sprint"
        elif policy_name == "storm_keyword":
            if "шторм" in ep.last_event:
                goal = 3
            if ep.collected:
                act = "retreat" if ep.node else "submit"
            elif ep.node == goal:
                act = "collect"
            else:
                act = "advance_sprint" if ep.turns in (1, 2) else "advance"
        elif policy_name == "always_push":
            if 5 not in ep.collected:
                act = "collect" if ep.node == 5 else ("advance_sprint" if ep.sprints_left > 0 else "advance")
            else:
                act = "submit" if ep.node == 0 else ("retreat_sprint" if ep.sprints_left > 0 else "retreat")
        elif policy_name == "always_safe_secondary":
            if 3 not in ep.collected:
                act = "collect" if ep.node == 3 else ("advance_sprint" if ep.sprints_left > 0 else "advance")
            else:
                act = "submit" if ep.node == 0 else ("retreat_sprint" if ep.sprints_left > 0 else "retreat")
        elif policy_name == "panic_on_step1":
            step1_dt = ep.history[0]["time"] if ep.history else 0
            goal = 3 if step1_dt > ep.nom_seg + 3 else 5
            if goal not in ep.collected:
                act = "collect" if ep.node == goal else ("advance_sprint" if ep.sprints_left > 0 else "advance")
            else:
                act = "submit" if ep.node == 0 else ("retreat_sprint" if ep.sprints_left > 0 else "retreat")
        else:
            raise ValueError(policy_name)
        ep.step(json.dumps({"action": act}))
    return ep.grade()
