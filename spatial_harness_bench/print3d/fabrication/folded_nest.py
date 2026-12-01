"""Manufacturing pilot: a pull-clear inspection nest for a single folded sheet."""

from functools import lru_cache
from math import ceil, floor
from random import Random

from ..case import Case
from ..parts.folds import rot
from ..parts.tooling import scad
from ..vectors import add, cross, dot, scale, sub, unit


def folded_parts(left, right, angles, thickness, window, ratio, wrong_axis=False, fill_window=False):
    """Convex pieces of the formed part in its three-point installation frame."""
    rotations = []

    def move(p, count):
        for axis, angle in rotations[:count]:
            p = rot(p, axis, angle)
        return p

    for j, angle in enumerate(angles, 1):
        a, b = move(left[j], j - 1), move(right[j], j - 1)
        if wrong_axis and j == 2:
            b = add(a, sub(right[j], left[j]))
        rotations.append(((a, b), angle))

    origin = left[0]
    u = unit(sub(move(right[2], 2), origin))
    n = unit(cross(u, sub(move(left[5], 4), origin)))
    v = cross(n, u)

    def register(p):
        return tuple(dot(sub(p, origin), d) for d in (u, v, n))

    def material(poly, panel):
        return [
            register(move((x, y, z + side * thickness / 2), panel)) for x, y, z in poly for side in (-1, 1)
        ]

    bodies = []
    for j in range(5):
        outer = [left[j], left[j + 1], right[j + 1], right[j]]
        if j == window and not fill_window:
            center = scale(tuple(map(sum, zip(*outer))), 0.25)
            inner = [add(center, scale(sub(p, center), ratio)) for p in outer]
            for k in range(4):
                after = (k + 1) % 4
                bodies.append(material([outer[k], outer[after], inner[after], inner[k]], j))
        else:
            bodies.append(material(outer, j))
    for j in range(1, 5):
        side = [left[j], right[j]]
        bodies.append(material(side, j - 1) + material(side, j))
    return bodies


@lru_cache(maxsize=32)
def _drawing(seed):
    rng = Random(f"folded-bracket-nest:{int(seed)}")
    left, right = [], []
    xl = [0, -2, 3, -3, 2, 0]
    xr = [1, 4, -3, 4, -4, 0]
    for i in range(6):
        left.append((13 * i + xl[i] + rng.randint(-1, 1), -rng.randint(9, 12), 0))
        right.append((13 * i + xr[i] + rng.randint(-1, 1), rng.randint(9, 12), 0))
    angles = [
        rng.choice([35, 40, 45]),
        -rng.choice([65, 71, 76]),
        rng.choice([65, 72, 79]),
        -rng.choice([34, 41, 49]),
    ]
    t = rng.choice([1.4, 1.6, 1.8])
    ratio = rng.choice([0.55, 0.60, 0.65])
    window = rng.choice([1, 2, 3])
    parts = folded_parts(left, right, angles, t, window, ratio)
    pts = [p for patch in parts for p in patch]
    h = ceil(7 - min(p[2] for p in pts))
    lo = [rng.choice([6, 7]), floor(min(p[1] for p in pts)) - 8, 0]
    hi = [
        ceil(max(p[0] for p in pts)) + 8,
        ceil(max(p[1] for p in pts)) + 8,
        ceil(h + max(p[2] for p in pts)) + 2,
    ]
    pull = [-rng.choice([3, 4, 5]), rng.choice([2, 3, 4]), 10]
    clearance = rng.choice([0.35, 0.4, 0.45])
    return left, right, angles, t, window, ratio, h, lo, hi, pull, clearance


def _source(data, wrong_axis=False, static=False, fill_window=False):
    left, right, angles, t, window, ratio, h, lo, hi, pull, gap = data
    parts = folded_parts(left, right, angles, t, window, ratio, wrong_axis, fill_window)
    corners = [[[round(x, 9), round(y, 9), round(z + h, 9)] for x, y, z in part] for part in parts]
    # At this last pose the whole bracket is above the top, including the clearance box.
    dz = hi[2] + 2
    shift = [0, 0, 0] if static else scale(pull, dz / pull[2])
    return f"""patches={scad(corners)};
shift={scad(shift)}; clearance={gap};
difference() {{
    translate({scad(lo)}) cube({scad(sub(hi, lo))});
    for (part=patches) hull() {{
        for (p=part) for (delta=[[0,0,0],shift])
            translate(p+delta-[clearance,clearance,clearance])
                cube([2,2,2]*clearance);
    }}
}}
"""


def case(seed: int) -> Case:
    data = _drawing(seed)
    left, right, angles, t, window, ratio, h, lo, hi, pull, gap = data
    left_xy = [p[:2] for p in left]
    right_xy = [p[:2] for p in right]
    prompt = f"""Изготовь печатное контрольное ложе для гнутого листового кронштейна светильника. Готовый кронштейн держит каретка. Ложе должно занимать наибольший возможный объём заготовки и пропускать деталь на всём ходе снятия с заданным запасом. Печатать нужно только ложе.

Лист до гибки лежит в плоскости Z=0 своей развёртки. Координаты даны на срединной поверхности. Левый ряд меток L0…L5 в порядке индексов: {left_xy}. Правый ряд R0…R5: {right_xy}. Обозначения «левый» и «правый» — имена рядов. Между поперечинами L0R0 и L5R5 пять четырёхугольных панелей. У панели j контур Lj, L(j+1), R(j+1), Rj, j от 0 до 4. У панели {window} сквозное окно. Контур окна получается умножением вектора из среднего арифметического четырёх вершин в каждую из вершин на {ratio}, с тем же центром. В развёртке окно прорезано перпендикулярно листу.

Толщина всех панелей {t} мм, поровну по обе стороны срединной плоскости. Кромки панели и окна нормальны к её плоскости. Панель 0 закреплена. Последовательно согни поперечины 1, 2, 3, 4 на углы в градусах {angles}. На сгибе j поворачиваются как одно целое все панели от j до 4. Ось направлена от Lj к Rj в их положении непосредственно перед этим сгибом; знак угла по правилу правой руки. После гибки форма жёсткая, дальнейших поворотов при съёме нет. Края панелей доходят до самой оси. Для расчёта наружного шва добавь на каждом сгибе выпуклую оболочку двух торцевых прямоугольников соседних панелей на линии сгиба. Каждый торец задан концами оси на двух поверхностях своей панели. Материал панелей и швов объединён; круглого радиуса гиба нет.

Монтажная база кондуктора снята уже с согнутого листа. Перенеси и поверни готовый кронштейн как одно целое в систему принтера без отражения. Срединная метка L0 устанавливается в (0,0,{h}). От L0 к срединной метке R2 направлена мировая ось +X. Срединная метка L5 имеет мировые Z={h} и Y>0. Это три материальные метки одного кронштейна.

Заготовка ложа — закрытый прямоугольный брус от {tuple(lo)} до {tuple(hi)} в координатах принтера. В базовом положении номинальный кронштейн занимает найденную позицию. Каретка извлекает его поступательно: все положения получаются добавлением λ·{tuple(pull)}, для каждого λ≥0. Сам захват касается выступа у L0 со стороны X≤3; всё его тело в базовом положении лежит при X≤3 и далее движется вместе с деталью, так что он проходит мимо бруса. Допустимый люфт задан в мировых осях: к любому положению при любом λ дополнительно прибавляется произвольный вектор (dx,dy,dz), причём каждое из трёх отклонений независимо лежит от −{gap} до +{gap} мм. Удали из бруса ровно объединение мест, занимаемых материалом кронштейна при этих перемещениях. Касание допустимо на пределе допуска; при номинальном движении контакт исключён."""
    return Case(
        6, "Контрольное ложе гнутого кронштейна", prompt, _source(data), _source(data, wrong_axis=True), 1.5
    )


def other_mutant(seed: int) -> str:
    return _source(_drawing(seed), static=True)
