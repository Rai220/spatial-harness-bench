"""Laminated master gauge cut by two opposed bayonet tools on indexed stations."""

from dataclasses import dataclass
from fractions import Fraction
from math import cos, radians, sin
from random import Random

from ..case import Case

TEETH = 120
PITCH = 360 // TEETH


@dataclass(frozen=True)
class Probe:
    top: bool
    datum: int
    lugs: tuple
    path: tuple


def specifications(seed):
    rng = Random(f"laminated-travel-v1:{seed}")
    plates = rng.choice((8, 9, 10))
    thickness = rng.choice((3, 4))
    height = plates * thickness
    pilot = rng.choice((8, 9, 10))
    probes = []
    for top in (False, True):
        sense = rng.choice((-1, 1))
        turn = sense * rng.randrange(41, 64)
        back = -sense * rng.randrange(8, 28)
        mid = thickness * (plates // 2) + rng.randrange(0, thickness)
        deep = height - rng.randrange(thickness + 1, 2 * thickness + 1)
        settle = deep - rng.randrange(3, 6)
        path = (
            (0, 0),
            (mid - 3, 0),
            (deep, turn),
            (deep, back),
            (settle, back + sense * rng.randrange(22, 43)),
        )
        # Axial distances and cutting radii differ even when sweeps overlap.
        phase = rng.randrange(0, 360)
        lugs = (
            (phase, rng.randrange(6, 11), 4, 1, rng.randrange(4, 7)),
            ((phase + rng.randrange(94, 128)) % 360, rng.randrange(9, 15), 7, 4, rng.randrange(8, 11)),
            ((phase + rng.randrange(211, 239)) % 360, rng.randrange(5, 11), 5, 7, rng.randrange(11, 14)),
        )
        probes.append(Probe(top, rng.choice((0, 90, 180, 270)), lugs, path))
    return plates, thickness, pilot, tuple(probes)


def open_time_range(start, end, low, high):
    """Time interval with strictly positive overlap. Its closure gives cut edges."""
    if end == start:
        return (Fraction(0), Fraction(1)) if low < start < high else None
    u, v = sorted((Fraction(low - start, end - start), Fraction(high - start, end - start)))
    u, v = max(0, u), min(1, v)
    return (u, v) if u < v else None


def stations(seed, *, sign_error=False, stops_only=False):
    count, thick, radius, probes = specifications(seed)
    sections = [[radius] * TEETH for _ in range(count)]
    for index, section in enumerate(sections):
        for p in probes:
            z0 = (count - index - 1 if p.top else index) * thick
            sense = 1 if p.top or sign_error else -1
            spans = [(key, key) for key in p.path] if stops_only else zip(p.path, p.path[1:])
            for (q0, a0), (q1, a1) in spans:
                for angle, half, rise, near, far in p.lugs:
                    interval = open_time_range(q0, q1, z0 + near, z0 + thick + far)
                    if interval is None:
                        continue
                    bearings = [
                        p.datum + sense * (angle + a0 + t * (a1 - a0) + edge)
                        for t in interval
                        for edge in (-half, half)
                    ]
                    lo, hi = min(bearings), max(bearings)
                    first = lo // PITCH
                    past_last = -((-hi) // PITCH)
                    for sector in range(first, past_last):
                        k = sector % TEETH
                        section[k] = max(section[k], radius + rise)
    return sections


def shape(seed, **changes):
    _, thick, _, _ = specifications(seed)
    lines = ["union() {"]
    for j, section in enumerate(stations(seed, **changes)):
        outline = []
        for k, radius in enumerate(section):
            theta = radians(k * PITCH)
            previous = section[k - 1]
            for rr in [previous, radius] if previous != radius else [radius]:
                outline.append(f"[{rr * cos(theta):.10f},{rr * sin(theta):.10f}]")
        lines.extend(
            (
                f"  translate([0,0,{j * thick}]) difference() {{",
                f"    translate([-24,-23,0]) cube([51,48,{thick}]);",
                f"    translate([0,0,-1]) linear_extrude({thick + 2}) polygon([{','.join(outline)}]);",
                "  }",
            )
        )
    return "\n".join(lines + ["}"]) + "\n"


def case(seed: int) -> Case:
    count, thick, radius, probes = specifications(seed)
    cards = []
    directions = {0: "+X", 90: "+Y", 180: "−X", 270: "−Y"}
    for name, p in zip(("А", "Б"), probes):
        rows = "\n".join(
            f"| {angle} | {half} | {gain} | {near} | {far} |" for angle, half, gain, near, far in p.lugs
        )
        positions = " → ".join(f"({q}, {a}°)" for q, a in p.path)
        cards.append(
            f"**Паспорт {name}.** Вход на {'верхнем' if p.top else 'нижнем'} торце. Нулевая риска в сторону {directions[p.datum]}.\n"
            "| Центр, ° | Полуугол, ° | Выступ, мм | Ближняя грань от носика, мм | Дальняя, мм |\n"
            "| ---: | ---: | ---: | ---: | ---: |\n"
            + rows
            + "\nХод привода (глубина носика, поворот): "
            + positions
            + "."
        )
    prompt = f"""Напечатай мастер-втулку для проверки движения двух байонетных измерительных головок. Их поочерёдно вводят с противоположных торцов. Корпус — стопка из {count} одинаковых по наружному контуру пластин толщиной {thick} мм, спечённых по всей площади соприкосновения. Низ стопки Z=0, ось калибра совпадает с мировой осью Z. Границы каждой пластины X от −24 до 27, Y от −23 до 25 мм.

В центре каждой пластины сквозное пилотное отверстие номинального радиуса {radius} мм. Стенку отверстия фрезеруют на делительной головке. Если смотреть из +Z, ячейка k начинается на луче k·{PITCH}° от +X против часовой стрелки и заканчивается на следующем луче. В пределах одной ячейки и **всей толщины одной пластины** фреза может выбрать только один наружный радиус. Оставь везде наибольшее возможное количество материала, при котором оба калибра проходят свои полные ходы. Монтажный зазор уже включён в паспортные размеры.

Каждый выступ калибра занимает круговой сектор от пилотного радиуса до пилотного радиуса плюс указанный выступ. Вдоль оси он расположен МЕЖДУ двумя паспортными гранями, отсчитанными от носика назад к своему оператору. Глубина носика измеряется от соответствующего торца внутрь пачки. Центры секторов и поворот привода отсчитываются против часовой стрелки для наблюдателя снаружи, смотрящего на **свой** входной торец. В начальном положении привода центры имеют паспортные углы от нулевой риски. Привод движется между соседними упорами по указанному порядку. В каждом переходе и глубина, и угол линейно меняются с одним параметром; знак и число градусов заданы непосредственно шкалой, без переброса через 360°.

Рез в ячейке обязателен, если в некотором положении хода выступ занимает положительную угловую ширину внутри ячейки и в том же положении занимает положительную толщину внутри пластины. Касание лишь границы не требует реза. После расчёта требуемого радиуса каждая трёхградусная дуга заменяется одной прямой хордой между точками на её граничных лучах; ступеньки между соседними радиусами соединяются по лучу. Получается постоянное сечение на всю толщину каждой пластины. Верни монолитный корпус с оставшимися перемычками и сквозной полостью. Калибры в готовую печать не входят.

{cards[0]}

{cards[1]}"""
    return Case(
        10,
        "Ламинированная мастер-втулка встречных байонетов",
        prompt,
        shape(seed),
        shape(seed, sign_error=True),
        1.2,
    )


def other_mutant(seed: int) -> str:
    return shape(seed, stops_only=True)
