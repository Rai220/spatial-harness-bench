"""Inverse profile of a moving inspection shoe at five locked linkage settings."""

from math import dist, sqrt
from random import Random

from ..case import Case
from ..parts.tooling import convex, scad
from ..vectors import add, cross, scale, sub, unit


def pose(pivot, end, guide, lengths, branch):
    axis = unit(sub(end, pivot))
    normal = unit(cross(axis, sub(guide, pivot)))
    side = cross(normal, axis)
    distance = dist(pivot, end)
    a, b = lengths
    foot = (a * a - b * b + distance * distance) / (2 * distance)
    joint = add(pivot, add(scale(axis, foot), scale(side, branch * sqrt(a * a - foot * foot))))
    return joint, normal


def drawing(seed):
    rng = Random(f"translating-shoe:{seed}")
    origin = (3, 0, 5)
    lengths = (rng.randint(21, 24), rng.randint(20, 22))
    branch = rng.choice((-1, 1))
    left = [
        (-7, -3, -3),
        (4, -4, -3),
        (8, 1, -3),
        (1, 5, -3),
        (-6, 3, -3),
        (-5, -2, 5),
        (3, -3, 5),
        (6, 1, 5),
        (-1, 4, 5),
        (-5, 1, 5),
    ]
    right = [
        (3, -3, -2),
        (13, -3, -2),
        (15, 1, -2),
        (8, 5, -2),
        (3, 3, -2),
        (4, -2, 6),
        (12, -2, 6),
        (13, 1, 6),
        (7, 3, 6),
        (4, 2, 6),
    ]
    settings = []
    for target, guide in zip(
        ((35, 1, 9), (28, 14, 13), (21, 20, 18), (17, 28, 11), (30, 17, 4)),
        ((4, 18, 4), (0, 19, -2), (2, 22, 14), (-4, 21, 6), (5, 18, -5)),
    ):
        end = add(target, (rng.randint(-2, 2), rng.randint(-1, 1), rng.randint(-1, 1)))
        g = add(origin, guide)
        joint, _ = pose(origin, end, g, lengths, branch)
        home = (
            round(joint[0]) + rng.randint(-7, 2),
            round(joint[1]) + rng.randint(-4, 4),
            round(joint[2]) - 2,
        )
        travel = (rng.randint(4, 9), rng.choice((-9, -6, 5, 8)), rng.choice((1, 2, 3)))
        settings.append((end, g, home, add(home, travel)))
    return origin, lengths, branch, left, right, settings


def pad_world(vertices, joint, along, normal):
    lateral = cross(normal, along)
    return [
        add(joint, add(scale(along, x), add(scale(lateral, y), scale(normal, z)))) for x, y, z in vertices
    ]


def source(seed, *, opposite_joint=False, reverse_stroke=False):
    origin, lengths, branch, left, right, settings = drawing(seed)
    cuts = []
    for end, g, home, away in settings:
        joint, normal = pose(origin, end, g, lengths, -branch if opposite_joint else branch)
        delta = sub(away, home) if reverse_stroke else sub(home, away)
        for vertices, along in ((left, unit(sub(joint, origin))), (right, unit(sub(end, joint)))):
            points = pad_world(vertices, joint, along, normal)
            closed = convex([sub(p, home) for p in points])
            cuts.append(
                f"hull(){{for (stroke=[[0,0,0],{scad(delta)}], depth=[0,-90]) "
                f"translate(stroke+[0,0,depth]) {closed}}}"
            )
    return "difference(){\n  translate([-24,-22,0]) cube([48,44,52]);\n" + "\n".join(cuts) + "\n}\n"


def case(seed: int) -> Case:
    origin, lengths, branch, left, right, settings = drawing(seed)
    e, g, _, _ = settings[0]
    joint, normal = pose(origin, e, g, lengths, branch)
    other, _ = pose(origin, e, g, lengths, -branch)
    axis = max(range(3), key=lambda i: abs(joint[i] - other[i]))
    indicator = round(joint[axis], 3)
    rows = "\n".join(
        f"| {index} | {scad(end)} | {scad(g)} | {scad(home)} | {scad(away)} |"
        for index, (end, g, home, away) in enumerate(settings, 1)
    )
    prompt = f"""Сделай сменный башмак для контрольной каретки. Его нижняя сторона должна свободно проходить над двумя фасонными кулачками рычажного механизма. Стенд выполняет пять рабочих проходов. Перед переналадкой каретку снимают целиком, поэтому между концом одного прохода и началом следующего расчистка не нужна. На каждом рабочем проходе рычаги защёлкнуты, кулачки неподвижны в стендовых координатах, а башмак непрерывно перемещается без поворота.

Чертёж башмака задан в собственной системе каретки, с осями, параллельными мировым. Заготовка занимает [−24,24] по x, [−22,22] по y и [0,52] по z. Оставь максимальный объём заготовки, обеспечивающий свободный ход возле обоих кулачков во всех положениях. Обработку ведут с нижней стороны вдоль +z. В каждой вертикальной колонке удаляемый материал должен быть доступен от z=0 до самой высокой точки пространства хода кулачков в этой колонке. Оставлять нависающие под кулачком островки материала нельзя. Рычаги и крепления вынесены из рабочей зоны; в расчёт входят только два указанных кулачка. Размеры включают монтажный зазор.

На стенде мировая точка O={scad(origin)} — начало первого рычага. На каждой настройке известны конец второго T и направляющая метка G. Их общий шарнир E лежит в плоскости OTG и удовлетворяет OE={lengths[0]}, ET={lengths[1]} мм. Упор фиксирует одну ветвь сборки на всех пяти настройках: E находится каждый раз с одной и той же стороны от прямой OT относительно G. На первой настройке индикатор показал мировую координату {"XYZ"[axis]}(E)={indicator} мм с погрешностью 0,001 мм.

Оба кулачка заданы выпуклыми оболочками своих вершин. Каждый имеет собственную ортонормированную правую систему (a,b,c) с нулём в E. Ось c одинакова у обеих и сонаправлена с (T−O)×(G−O). Для первого кулачка ось a направлена из O к E. Для второго — из E к T. Ось b=c×a. Координаты вершин первого кулачка {scad(left)}; второго {scad(right)}.

Ведомость в мировых координатах стенда. S и F — положения начала собственной системы башмака в начале и конце рабочего поступательного хода. Движение S→F прямолинейное. Возвращай единственный башмак в его собственных координатах.
| Настройка | T | G | S | F |
| --- | --- | --- | --- | --- |
{rows}"""
    return Case(
        9,
        "Башмак каретки для проверки двух кулачков",
        prompt,
        source(seed),
        source(seed, reverse_stroke=True),
        1.3,
    )


def other_mutant(seed: int) -> str:
    return source(seed, opposite_joint=True)
