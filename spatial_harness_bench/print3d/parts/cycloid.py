"""Design a demonstrator wheel by the envelope of its mating rollers."""

import json
from math import cos, sin, hypot, pi
from random import Random
from ..case import Case


def cycloidal_case(seed):
    rng = Random(f"cycloidal-wheel-v1-{seed}")
    n = rng.choice([9, 10, 11])
    pitch = rng.choice([30, 32, 34, 36])
    ecc = rng.choice([1.1, 1.2, 1.4, 1.5])
    radius = rng.choice([2.5, 2.75, 3])
    h = rng.choice([9, 10, 12])
    edge = rng.choice([1.5, 2])
    swell = rng.choice([0.5, 0.75, 1])
    shaft = rng.choice([4, 4.5, 5])
    count = rng.choice([3, 4, 5])
    out_pitch = rng.choice([14, 15, 16])
    pin = rng.choice([1.75, 2, 2.25])
    phase = rng.choice([17, 22, 26, 31])
    subdivisions = 240
    levels = [(0, radius + swell), (edge, radius), (h - edge, radius), (h, radius + swell)]
    prompt = (
        f"Спроектируй рабочее колесо разборного настольного макета роликового редуктора. "
        f"В корпусе на окружности радиуса {pitch} с центром O неподвижно стоят {n} роликов с осями вдоль +Z. "
        f"Первый центр на луче +X, остальные равномерно по окружности. Эксцентрик водит ось колеса D "
        f"по кругу радиуса {ecc} вокруг O, при нуле входного угла D лежит со стороны +X. "
        f"В системе корпуса входной кривошип вращается против часовой стрелки, а само колесо — по часовой "
        f"стрелке на один оборот за {n - 1} оборотов кривошипа. Все углы наблюдаются со стороны +Z. "
        "При нулевом угле оси чертежа колеса параллельны осям корпуса. Печатай в собственной системе "
        f"колеса: центр D в (0,0), нижний торец Z=0, верхний Z={h}.\n"
        "На каждой высоте наружная кромка — внутренняя огибающая поверхностей неподвижных роликов при этом "
        "движении. Деталь заполняет пространство от ступицы до линии касания. У ролика нет бокового зазора. "
        f"Радиус сечения ролика на Z=0 и Z={h} равен {radius + swell:g}, на Z={edge} и Z={h - edge} равен "
        f"{radius:g}. Между соседними отметками изменения радиуса линейные.\n"
        f"Чертёж огранён. Проследи фиксированный ролик на +X за полный период его траектории в системе колеса "
        f"({n - 1} оборотов кривошипа). Для каждого из {subdivisions} равномерных положений, начиная с нуля, "
        "возьми физическую точку касания с внутренней огибающей семейства окружностей. Между соседними "
        "точками кромки проведи прямые хорды. Соответствующие точки соседних сечений соединяются прямыми; "
        "если полоса неплоская, её диагональ идёт от нижней точки текущей станции к верхней следующей.\n"
        f"На оси D оставь сквозную посадку радиуса {shaft}. Ещё {count} цилиндрических пальцев радиуса "
        f"{pin:g} расположены на выходном водиле вокруг O, на радиусе {out_pitch}, через равные углы. "
        f"В нулевой момент первый палец стоит под углом +{phase}° от +X. Водило поворачивается в системе "
        "корпуса с таким же углом и в ту же сторону, что само колесо, но вокруг O. Каждый палец входит "
        "в своё сквозное окно колеса на всю высоту. Окно должно вмещать все положения именно этого пальца "
        "и иметь минимальную площадь. Округлые отверстия на чертеже аппроксимированы правильными "
        "96-угольниками, вписанными в расчётные окружности с вершиной в +X собственной системы детали. "
        "Других окон, ступиц и осей в сдаваемой детали нет."
    )

    def build(radial):
        points = []
        for z, r in levels:
            for i in range(subdivisions):
                a = 2 * pi * i / subdivisions
                x = pitch * cos(a) - ecc * cos(n * a)
                y = pitch * sin(a) - ecc * sin(n * a)
                dx = -pitch * sin(a) + ecc * n * sin(n * a)
                dy = pitch * cos(a) - ecc * n * cos(n * a)
                if radial:
                    nx, ny = -x / hypot(x, y), -y / hypot(x, y)
                else:
                    nx, ny = -dy / hypot(dx, dy), dx / hypot(dx, dy)
                points.append([round(x + r * nx, 7), round(y + r * ny, 7), z])
        count_z = len(levels)
        # Each ring ordered CCW. OpenSCAD expects clockwise faces from outside.
        faces = [
            list(range(subdivisions)),
            list(reversed(range((count_z - 1) * subdivisions, count_z * subdivisions))),
        ]
        for k in range(count_z - 1):
            for i in range(subdivisions):
                a = k * subdivisions + i
                b = k * subdivisions + (i + 1) % subdivisions
                faces += [[a, a + subdivisions, b + subdivisions], [a, b + subdivisions, b]]
        encode = lambda v: json.dumps(v, separators=(",", ":"))
        return (
            f"difference(){{polyhedron(points={encode(points)},faces={encode(faces)},convexity=12);"
            f"translate([0,0,-1]) cylinder(h={h + 2},r={shaft},$fn=96);"
            f"for(j=[0:{count - 1}]) let(a={phase}+360*j/{count}) "
            f"translate([{out_pitch}*cos(a),{out_pitch}*sin(a),-1]) cylinder(h={h + 2},r={pin + ecc},$fn=96);}}"
        )

    return Case(7, "Рабочее колесо роликового редуктора", prompt, build(False), build(True), 3)
