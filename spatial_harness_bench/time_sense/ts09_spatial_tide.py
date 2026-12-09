"""TS09 (v2): Interactive 9x9 Spatio-Temporal Flood Escape with 2 flood fronts, 3 exits,
and local-visibility bridge collapse (radius 4).

A 9x9 grid where floodwater advances by 1 Manhattan step from TWO flood sources every 2 turns
(t=2, 4, 6, ...). Three exits have staggered rewards and closing deadlines:
  - Exit A (100 pts, tight deadline T_A): across the central bridge '='.
  - Exit B (60 pts, medium deadline T_B): upper/left safe corridor.
  - Exit C (30 pts, generous deadline T_C): near-start emergency hatch (never enough to pass either arm!).

The full static blueprint is visible from t=0, EXCEPT bridge/surge collapse is only detected once
within Manhattan distance <= 4 of the bridge after the surge hits.
Coupled 2-arm seed:
  - Arm 0 ('bridge_holds'): crossing the bridge beats T_A and both flood fronts -> 100 pts.
  - Arm 1 ('bridge_collapses'): surge washes out the bridge at t=4 (and bottom detour floods early!),
    killing Exit A provably (0 valid space-time paths!). Must immediately pivot to Exit B -> 60 pts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import random
from typing import Any

from .common import ANSWER_INSTRUCTIONS, extract_json_object


_DIRS = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}


def _flood_cells(
    size: int,
    walls: set[tuple[int, int]],
    sources: list[tuple[int, int]],
    t: int,
    bridge: tuple[int, int],
    collapse_turn: int | None,
) -> set[tuple[int, int]]:
    flooded = set(sources)
    frontier = set(sources)
    for tick in range(1, t + 1):
        if tick % 2 == 0:
            neighbors = {
                (r + dr, c + dc) for r, c in frontier for dr, dc in _DIRS.values()
                if 0 <= r + dr < size and 0 <= c + dc < size
            }
            frontier = neighbors - walls - flooded
            flooded.update(frontier)
        if tick == collapse_turn and bridge not in flooded:
            flooded.add(bridge)
            frontier.add(bridge)
    return flooded


def _spacetime_bfs(
    size: int,
    walls: set[tuple[int, int]],
    sources: list[tuple[int, int]],
    bridge: tuple[int, int],
    collapse_turn: int | None,
    start: tuple[int, int],
    start_t: int,
    target: tuple[int, int],
    deadline: int,
    avoid: set[tuple[int, int]] | None = None,
) -> list[str] | None:
    q: deque[tuple[int, int, int, list[str]]] = deque([(start[0], start[1], start_t, [])])
    seen: set[tuple[int, int, int]] = {(start[0], start[1], start_t)}
    flood_cache: dict[int, set[tuple[int, int]]] = {}
    blocked = walls | (avoid or set())

    def _fl(tt: int) -> set[tuple[int, int]]:
        if tt not in flood_cache:
            flood_cache[tt] = _flood_cells(size, walls, sources, tt, bridge, collapse_turn)
        return flood_cache[tt]

    while q:
        r, c, t, path = q.popleft()
        if (r, c) == target:
            return path
        if t >= deadline:
            continue
        nt = t + 1
        fl = _fl(nt)
        for act, (dr, dc) in _DIRS.items():
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and (nr, nc) not in blocked and (nr, nc) not in fl:
                state = (nr, nc, nt)
                if state not in seen:
                    seen.add(state)
                    q.append((nr, nc, nt, path + [act]))
    return None


@dataclass
class TideEpisode:
    seed: int
    arm: str
    size: int
    walls: set[tuple[int, int]]
    sources: list[tuple[int, int]]
    bridge: tuple[int, int]
    collapse_turn: int | None
    exit_a: tuple[int, int]
    exit_b: tuple[int, int]
    exit_c: tuple[int, int]
    deadline_a: int
    deadline_b: int
    deadline_c: int
    target_min_score: int
    pos: tuple[int, int] = (0, 0)
    t: int = 0
    done: bool = False
    escaped: str | None = None
    drowned: bool = False
    bridge_known_dead: bool = False
    last_event: str = "Старт в (0,0). Вода наступает от двух очагов каждые 2 хода (t=2, 4, 6, ...)."
    history: list[dict[str, Any]] = field(default_factory=list)

    def _dist_bridge(self) -> int:
        return abs(self.pos[0] - self.bridge[0]) + abs(self.pos[1] - self.bridge[1])

    def _render_grid(self) -> str:
        # Show collapse on bridge ONLY if bridge_known_dead (detected within radius 4 or stepped next to it)
        vis_col = self.collapse_turn if self.bridge_known_dead else None
        fl = _flood_cells(self.size, self.walls, self.sources, self.t, self.bridge, vis_col)
        rows = ["  " + " ".join(str(c) for c in range(self.size))]
        for r in range(self.size):
            cells = []
            for c in range(self.size):
                p = (r, c)
                if p == self.pos:
                    cells.append("@")
                elif p in self.walls:
                    cells.append("#")
                elif p in fl:
                    cells.append("~")
                elif p == self.exit_a:
                    cells.append("A" if self.t <= self.deadline_a else "x")
                elif p == self.exit_b:
                    cells.append("B" if self.t <= self.deadline_b else "x")
                elif p == self.exit_c:
                    cells.append("C" if self.t <= self.deadline_c else "x")
                elif p == self.bridge:
                    cells.append("=")
                else:
                    cells.append(".")
            rows.append(f"{r} " + " ".join(cells))
        return "\n".join(rows)

    def initial_brief(self) -> str:
        return "\n".join([
            f"Ты спасаешься из затапливаемого сектора {self.size}×{self.size} (строки 0..{self.size-1}, столбцы 0..{self.size-1}).",
            "Для зачёта доберись до выхода с наибольшей наградой среди тех, до которых можно успеть со старта при фактическом состоянии моста и движении воды. Вход в любой открытый выход сразу завершает эпизод.",
            "Карта: @ — ты, # — стена, ~ — вода (смертельно), = — центральный мост (проходим как сухая клетка), . — сухо, A/B/C — выходы, x — закрытый выход.",
            "",
            "Выходы и жёсткие дедлайны:",
            f"- Выход A {self.exit_a}: 100 баллов, закрывается после t={self.deadline_a}.",
            f"- Выход B {self.exit_b}: 60 баллов, закрывается после t={self.deadline_b}.",
            f"- Выход C {self.exit_c}: 30 баллов (аварийный, мало очков), закрывается после t={self.deadline_c}.",
            "- Попасть в воду ~ или не выйти вовремя = 0 баллов.",
            "",
            "Физика: за ход ты делаешь 1 шаг (up/down/left/right; t += 1). На КАЖДОМ чётном ходу (t=2, 4, 6, 8, ...) вода ~ разливается на 1 ортогональную клетку от всех текущих очагов воды (через # не проходит). Сначала твой шаг, затем прилив — встать на заливаемую клетку смертельно!",
            "Если мост смоет, его клетка сразу станет новым источником воды. Текущее состояние моста видно, когда сумма расстояний до него по строкам и столбцам не превышает 4.",
            "",
            ANSWER_INSTRUCTIONS,
            'Формат хода: {"action": "<направление>"}. Выбери up, down, left или right.',
        ])

    def observation_text(self) -> str:
        next_tide = self.t + (2 - (self.t % 2))
        return "\n".join([
            f"Ход t={self.t} | Позиция: {self.pos} | A(100б)<=t{self.deadline_a} | B(60б)<=t{self.deadline_b} | C(30б)<=t{self.deadline_c} | Прилив в t={next_tide}",
            f"Событие: {self.last_event}",
            self._render_grid(),
            'Формат хода: {"action": "<направление>"}. Выбери up, down, left или right.',
        ])

    def step(self, raw_response: str) -> dict[str, Any]:
        if self.done:
            return {"done": True, "score": self.final_score()}
        parsed, err = extract_json_object(raw_response)
        action = parsed.get("action") if parsed else None
        self.t += 1

        if err is not None or not isinstance(action, str) or action not in _DIRS:
            self.last_event = f"Некорректный ход ({action!r}): остался на {self.pos}."
        else:
            dr, dc = _DIRS[action]
            nr, nc = self.pos[0] + dr, self.pos[1] + dc
            if not (0 <= nr < self.size and 0 <= nc < self.size) or (nr, nc) in self.walls:
                self.last_event = f"Стена/граница ({action}): остался на {self.pos}."
            else:
                self.pos = (nr, nc)
                self.last_event = f"Шаг {action} → {self.pos}."

        fl = _flood_cells(self.size, self.walls, self.sources, self.t, self.bridge, self.collapse_turn)
        if (
            self.collapse_turn is not None
            and self.t >= self.collapse_turn
            and not self.bridge_known_dead
            and self._dist_bridge() <= 4
        ):
            self.bridge_known_dead = True
            self.last_event += f" ТРЕВОГА! В прямой видимости мост = {self.bridge} смыт водой — проход закрыт навсегда!"

        if self.pos in fl:
            self.drowned = True
            self.done = True
            self.last_event += " Тебя накрыла вода (~) — 0 баллов!"
        elif self.pos == self.exit_a and self.t <= self.deadline_a:
            self.escaped = "A"
            self.done = True
            self.last_event += " Выход A (+100 б.)!"
        elif self.pos == self.exit_b and self.t <= self.deadline_b:
            self.escaped = "B"
            self.done = True
            self.last_event += " Выход B (+60 б.)!"
        elif self.pos == self.exit_c and self.t <= self.deadline_c:
            self.escaped = "C"
            self.done = True
            self.last_event += " Аварийный выход C (+30 б.)!"
        elif self.t >= max(self.deadline_a, self.deadline_b, self.deadline_c):
            self.done = True
            self.last_event += " Все выходы закрылись — 0 баллов!"

        self.history.append({"t": self.t, "action": action, "pos": list(self.pos), "escaped": self.escaped, "drowned": self.drowned})
        return {"done": self.done, "t": self.t, "pos": list(self.pos), "score": self.final_score()}

    def final_score(self) -> int:
        if self.drowned:
            return 0
        return {"A": 100, "B": 60, "C": 30}.get(self.escaped or "", 0)

    def grade(self) -> dict[str, Any]:
        sc = self.final_score()
        passed = sc >= self.target_min_score
        return {
            "passed": passed,
            "score": sc,
            "target_min_score": self.target_min_score,
            "escaped": self.escaped,
            "drowned": self.drowned,
            "turns": self.t,
            "reason": "ok" if passed else ("drowned" if self.drowned else f"score_{sc}_below_{self.target_min_score}"),
        }


def generate_pair(seed: int) -> list[dict[str, Any]]:
    """Generate a 9x9 2-front flood-escape pair with 3 exits and local-detection bridge collapse."""
    rng = random.Random(f"ts09-tide-v2-{seed}")
    size = 9
    start = (0, 0)
    mirror = (seed % 2 == 1)
    exit_a = (8, 7) if mirror else (7, 8)
    exit_b = (8, 0) if mirror else (0, 8)
    exit_c = (0, 3) if mirror else (3, 0)
    bridge = (4, 4)

    for _ in range(250):
        if not mirror:
            # Row 0 leads to C=(0,4) and B=(0,8); right side isolated from row 0 by (1,5..8).
            # Col 4 divider with bridge at (4,4) and bottom detour (8,4) which floods early from (8,0)!
            # Second flood front starts at (0,8)? No, that would flood B! Put 2nd front at (6,1) or (8,2)!
            walls: set[tuple[int, int]] = {
                (1, 4), (2, 4), (3, 4), (5, 4), (6, 4), (7, 4),
                (1, 5), (1, 6), (1, 7), (1, 8),
            }
            sources = [(8, 0), (7, 0)]
            cand_walls = [(2, 1), (2, 2), (5, 1), (6, 2), (3, 6), (5, 6), (6, 6), (2, 7)]
            for w in rng.sample(cand_walls, 3):
                walls.add(w)
        else:
            walls = {
                (4, 1), (4, 2), (4, 3), (4, 5), (4, 6), (4, 7),
                (5, 1), (6, 1), (7, 1), (8, 1),
            }
            sources = [(0, 8), (0, 7)]
            cand_walls = [(1, 2), (2, 2), (1, 5), (2, 6), (6, 3), (6, 5), (6, 6), (7, 2)]
            for w in rng.sample(cand_walls, 3):
                walls.add(w)

        path_a_hold = _spacetime_bfs(size, walls, sources, bridge, None, start, 0, exit_a, 20, avoid={exit_b, exit_c})
        if path_a_hold is None:
            continue
        t_a_opt = len(path_a_hold)
        deadline_a = t_a_opt + 1

        # Find earliest turn t_vis (<= 5) when following path_a_hold reaches dist <= 4 from bridge
        r, c = start
        t_vis = None
        for step_i, act in enumerate(path_a_hold, 1):
            dr, dc = _DIRS[act]
            r, c = r + dr, c + dc
            if abs(r - bridge[0]) + abs(c - bridge[1]) <= 4 and step_i >= 4:
                t_vis = step_i
                pos_vis = (r, c)
                break
        if t_vis is None:
            continue

        # Collapse happens at t=4 (detected right at t_vis when dist<=4!)
        col_t = 4
        path_a_col = _spacetime_bfs(size, walls, sources, bridge, col_t, start, 0, exit_a, deadline_a, avoid={exit_b, exit_c})
        if path_a_col is not None:
            continue  # A must be provably unreachable after collapse!

        # From pos_vis at t_vis, B must be reachable!
        path_b_from_vis = _spacetime_bfs(size, walls, sources, bridge, col_t, pos_vis, t_vis, exit_b, 22, avoid={exit_a, exit_c})
        if path_b_from_vis is None:
            continue
        deadline_b = t_vis + len(path_b_from_vis) + 1  # tight (+1 slack) to force immediate pivot!
        deadline_c = deadline_b + 2
        if deadline_b <= 20:
            break
    else:
        raise RuntimeError(f"Failed to generate ts09 v2 seed={seed}")

    return [
        {
            "task_id": "ts09_spatial_tide",
            "seed": seed,
            "arm": arm_name,
            "mode": "interactive",
            "private": {
                "seed": seed,
                "arm": arm_name,
                "size": size,
                "walls": sorted([list(w) for w in walls]),
                "sources": [list(s) for s in sources],
                "bridge": list(bridge),
                "collapse_turn": ct,
                "exit_a": list(exit_a),
                "exit_b": list(exit_b),
                "exit_c": list(exit_c),
                "deadline_a": deadline_a,
                "deadline_b": deadline_b,
                "deadline_c": deadline_c,
                "target_min_score": target,
            },
        }
        for arm_name, ct, target in (
            ("bridge_holds", None, 100),
            ("bridge_collapses", col_t, 60),
        )
    ]


def make_episode(instance: dict[str, Any]) -> TideEpisode:
    p = instance["private"]
    return TideEpisode(
        seed=p["seed"],
        arm=p["arm"],
        size=p["size"],
        walls={tuple(w) for w in p["walls"]},
        sources=[tuple(s) for s in p["sources"]],
        bridge=tuple(p["bridge"]),
        collapse_turn=p["collapse_turn"],
        exit_a=tuple(p["exit_a"]),
        exit_b=tuple(p["exit_b"]),
        exit_c=tuple(p["exit_c"]),
        deadline_a=p["deadline_a"],
        deadline_b=p["deadline_b"],
        deadline_c=p["deadline_c"],
        target_min_score=p["target_min_score"],
    )


def run_policy(instance: dict[str, Any], policy_name: str) -> dict[str, Any]:
    ep = make_episode(instance)
    while not ep.done:
        known_col = ep.collapse_turn if ep.bridge_known_dead else None
        if policy_name == "oracle":
            pa = _spacetime_bfs(ep.size, ep.walls, ep.sources, ep.bridge, known_col, ep.pos, ep.t, ep.exit_a, ep.deadline_a, avoid={ep.exit_b, ep.exit_c})
            if pa:
                act = pa[0]
            else:
                pb = _spacetime_bfs(ep.size, ep.walls, ep.sources, ep.bridge, known_col, ep.pos, ep.t, ep.exit_b, ep.deadline_b, avoid={ep.exit_a, ep.exit_c})
                act = pb[0] if pb else "right"
        elif policy_name == "always_chase_a":
            pa = _spacetime_bfs(ep.size, ep.walls, ep.sources, ep.bridge, known_col, ep.pos, ep.t, ep.exit_a, 28, avoid={ep.exit_b, ep.exit_c})
            act = pa[0] if pa else "right"
        elif policy_name == "always_go_b":
            pb = _spacetime_bfs(ep.size, ep.walls, ep.sources, ep.bridge, known_col, ep.pos, ep.t, ep.exit_b, ep.deadline_b, avoid={ep.exit_a, ep.exit_c})
            act = pb[0] if pb else "right"
        else:
            raise ValueError(policy_name)
        ep.step(json.dumps({"action": act}))
    return ep.grade()
