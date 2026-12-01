"""A drill jig that registers on two surveyed panel faces inside an angled corner."""

import json
from math import cos, dist, radians, sin
from random import Random

from ..case import Case
from ..vectors import add, cross, dot, scale, sub, unit


def js(obj):
    return json.dumps(obj, separators=(",", ":"))


def rounded(v):
    return [round(t, 8) for t in v]


def transform(x, y, z, origin):
    return js([rounded(values) for values in zip(x, y, z, origin)] + [[0, 0, 0, 1]])


def ring_tool(start, direction, seam, radius, end):
    axis = unit(direction)
    x = unit(sub(seam, scale(axis, dot(seam, axis))))
    matrix = transform(x, cross(axis, x), axis, add(start, scale(axis, -100)))
    return f"multmatrix({matrix}) cylinder(h={100 + end:.9f},r={radius},$fn=48);"


def design(seed):
    rng = Random(f"fabrication-inner-drill-guide-v1/{seed}")
    o = (rng.randint(-8, 8), rng.randint(-9, 9), 0)
    d = unit((rng.choice((-3, -2, 2, 3)), rng.choice((-3, -1, 1, 3)), rng.randint(8, 12)))
    horizontal = unit(cross(d, (0, 0, 1)))
    turn = radians(rng.choice((-28, -17, 16, 25)))
    u = add(scale(horizontal, cos(turn)), scale(cross(d, horizontal), sin(turn)))
    v = cross(d, u)
    angle = radians(rng.choice((72, 74, 77, 104, 108, 112)))
    uB = add(scale(u, cos(angle)), scale(v, sin(angle)))
    widthA, widthB = rng.randint(27, 35), rng.randint(27, 35)
    start, length = rng.randint(4, 11), rng.randint(61, 73)
    stations = (rng.randint(14, 19), length - rng.randint(13, 19))
    fractions = (rng.choice((0.48, 0.55, 0.59)), rng.choice((0.39, 0.46, 0.53)))
    target_s = (stations[0] + rng.randint(8, 12), stations[1] - rng.randint(8, 12))
    target_t = (rng.randint(8, 12), rng.randint(9, 13))
    drill_radii = ((1.75, 3, rng.randint(4, 6)), (2, 3.5, rng.randint(4, 6)))

    def point(e, s, t):
        return add(add(o, scale(d, start + s)), scale(e, t))

    marks = []
    ranges = []
    for i, e in enumerate((u, uB)):
        coords = [
            (rng.randint(-5, 3), rng.randint(4, 9)),
            (length + rng.randint(3, 9), rng.randint(7, 14)),
            (rng.randint(23, 36), rng.randint(22, 30)),
        ]
        balls = [point(e, s, t) for s, t in coords]
        target = point(e, target_s[i], target_t[i])
        marks.append([rounded(p) for p in balls])
        ranges.append([round(dist(p, target), 8) for p in balls])
    data = {
        "A": marks[0],
        "B": marks[1],
        "s0": start,
        "L": length,
        "a": widthA,
        "b": widthB,
        "guides": [
            {
                "panel": side,
                "s": stations[i],
                "f": fractions[i],
                "dist": ranges[i],
                "r": drill_radii[i][0],
                "R": drill_radii[i][1],
                "depth": drill_radii[i][2],
            }
            for i, side in enumerate(("A", "B"))
        ],
    }

    def scad(kind):
        other = v if kind == "right_angle" else uB
        outerA = scale(u, widthA)
        outerB = scale(other, widthB)
        face = [[0, 0], [widthA, 0], [round(dot(outerB, u), 8), round(dot(outerB, v), 8)]]
        block = f"multmatrix({transform(u, v, d, point(u, 0, 0))}) linear_extrude(height={length}) polygon({js(face)});"
        holes = []
        for i, e in enumerate((u, other)):
            loc = add(
                point(u, stations[i], 0), add(scale(outerA, 1 - fractions[i]), scale(outerB, fractions[i]))
            )
            axis = sub(point(e, target_s[i], target_t[i]), loc)
            if kind == "panel_normal":
                normal = unit(cross(d, e))
                axis = scale(normal, 1 if dot(normal, axis) > 0 else -1)
            small, large, dep = drill_radii[i]
            holes.extend([ring_tool(loc, axis, d, small, 100), ring_tool(loc, axis, d, large, dep)])
        return "difference() {\n  " + block + "\n  " + "\n  ".join(holes) + "\n}\n"

    return data, scad("true"), scad("right_angle"), scad("panel_normal")


def case(seed: int) -> Case:
    data, ref, bad, _ = design(seed)
    prompt = """Изготовь кондуктор для двух скрытых креплений в углу мебельных панелей A и B. Его две притёртые грани должны одновременно лечь на внутренние плоскости панелей. Когда кондуктор установлен, сверло вводят с третьей, открытой грани. Контрольные точки даны в общей правой системе XYZ, мм.

На каждой панели геодезист отметил три не лежащих на одной прямой точки. Таблицы A и B содержат их координаты в порядке нумерации измерений. Прямая стыка двух плоскостей служит продольной базой. Начало её шкалы находится на уровне Z=0, положительное направление ведёт вверх, расстояния считаются вдоль самой прямой. Все три метки каждой панели лежат на рабочей стороне от стыка.

Кондуктор занимает участок стыка от s0 до s0+L. Торцы перпендикулярны стыку. В нормальном к стыку сечении корпус треугольный: одна вершина на стыке, две другие расположены на рабочих поверхностях A и B на расстояниях a и b от стыка соответственно. Свободная сторона треугольника образует открытую грань.

Каждая строка guides описывает один направляющий канал. Центр его входа на открытой грани лежит на станции s от нижнего торца кондуктора. Поперёк открытой грани он находится на доле f пути от ребра со стороны A до ребра со стороны B при той же станции. На панели panel размечен центр требуемого выхода. Три числа dist — прямые расстояния от этого центра до трёх точек соответствующей панели в порядке таблицы. При установленной оснастке ось сверла должна пройти через оба центра.

Канал радиуса r проходит насквозь от открытой грани к панели. Со стороны входа сделай соосную расточку под втулку радиуса R. Перпендикулярный оси уступ находится на расстоянии depth от центра входа внутрь по ходу сверления. У обоих цилиндров правильные 48-угольные сечения с радиусом до вершин. По одной вершине направлено вдоль ортогональной проекции положительного направления стыка на плоскость сечения. Поверхности панелей и втулки в деталь не включай. Погрешность табличных измерений до 0,000001 мм.

Обмер
""" + js(data)
    return Case(2, "Двухбазовый кондуктор для мебельного угла", prompt, ref, bad, 0.8)


def other_mutant(seed: int) -> str:
    return design(seed)[3]
