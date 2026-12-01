"""Two independent production-drawing exercises. No CAD dependency during case generation."""

from itertools import combinations
from math import atan2, cos, hypot, radians, sin
import json
from random import Random

from ..case import Case
from ..vectors import add, cross, dot, scale, sub, unit


def scad(obj):
    return json.dumps(obj, separators=(",", ":"))


def poly(points, faces):
    # All geometric builders describe outward CCW faces. OpenSCAD uses opposite winding.
    return f"polyhedron(points={scad(points)},faces={scad([list(reversed(f)) for f in faces])},convexity=16);"


def convex(points):
    center = scale(tuple(map(sum, zip(*points))), 1 / len(points))
    faces = {}
    for i, j, k in combinations(range(len(points)), 3):
        a = points[i]
        n = cross(sub(points[j], a), sub(points[k], a))
        if dot(n, n) < 1e-16:
            continue
        n = unit(n)
        if dot(n, sub(center, a)) > 0:
            n = scale(n, -1)
        heights = [dot(n, sub(p, a)) for p in points]
        if max(heights) > 1e-8:
            continue
        face = tuple(t for t, h in enumerate(heights) if abs(h) < 1e-8)
        if face in faces:
            continue
        c = scale(tuple(map(sum, zip(*(points[t] for t in face)))), 1 / len(face))
        u = unit(sub(a, c))
        v = cross(n, u)
        faces[face] = sorted(
            face, key=lambda t: atan2(dot(sub(points[t], c), v), dot(sub(points[t], c), u))
        )
    return poly(points, faces.values())


def parting_plate(xs, ys, heights):
    nx, ny = len(xs), len(ys)
    bottom = [(x, y, 0) for y in ys for x in xs]
    top = [(x, y, heights[j][i]) for j, y in enumerate(ys) for i, x in enumerate(xs)]
    count = nx * ny
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b, c, d = a + 1, a + nx + 1, a + nx
            pair = [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
            for f in pair:
                faces.extend([tuple(t + count for t in f), tuple(reversed(f))])
    edge = (
        list(range(nx))
        + [nx * j + nx - 1 for j in range(1, ny)]
        + list(range(count - 2, count - nx - 1, -1))
        + [nx * j for j in range(ny - 2, 0, -1)]
    )
    for a, b in zip(edge, edge[1:] + edge[:1]):
        faces.append((a, b, b + count, a + count))
    return poly(bottom + top, faces)


def master_ring(origin, tangent, angle, width):
    axis = unit(tangent)
    across = unit(cross((0, 0, 1), axis))
    above = cross(axis, across)
    a = radians(angle)
    u = add(scale(across, cos(a)), scale(above, sin(a)))
    v = add(scale(across, -sin(a)), scale(above, cos(a)))
    profile = [(-width, -2), (width - 1, -2), (width, 1), (1, 3), (-width, 2)]
    return [add(origin, add(scale(u, i), scale(v, j))) for i, j in profile]


def removable_jaw(seed):
    rng = Random(f"packing-jaw:{seed}")
    xs, ys = [-28, -10, 9, 28], [-17, -5, 6, 17]
    heights = [[rng.randrange(13, 19) for x in xs] for y in ys]
    centers = [(-20, -5, 13), (-7, -3, 6), (7, 2, 6), (3, 0, 18), (12, 5, 21), (19, 6, 15)]
    centers = [
        add(p, (rng.randrange(-1, 2), rng.randrange(-1, 2), rng.randrange(-1, 2))) for p in centers
    ]
    angles = [rng.choice([-24, -12, 0, 15, 28]) for c in centers]
    widths = [rng.randrange(3, 6) for c in centers]
    pull = (rng.choice([3, 4, 5]), rng.choice([-4, -3]), 10)
    rings = []
    for i, c in enumerate(centers):
        tangent = sub(centers[min(i + 1, len(centers) - 1)], centers[max(0, i - 1)])
        rings.append(master_ring(c, tangent, angles[i], widths[i]))
    segments = [convex(a + b) for a, b in zip(rings, rings[1:])]
    plate = parting_plate(xs, ys, heights)

    def solid(sweep):
        shifted = scad(scale(pull, 4))
        empty = (
            "".join(f"hull(){{{s}translate({shifted}) {s}}}" for s in segments)
            if sweep
            else "".join(segments)
        )
        return "difference(){" + plate + "union(){" + empty + "}}"

    xz = [(x, z) for x, y, z in centers]
    yz = [(y, z) for x, y, z in centers]
    prompt = f"""Изготовь съёмный нижний ложемент для сборочного кондуктора фигурной ручки керамической крышки. Ручка уже жёсткая. Подъёмная каретка вынимает её только прямым поступательным ходом без поворота. Требуется наибольшая часть заданной заготовки, которая нигде не мешает ручке ни при посадке, ни на всём ходе. Саму ручку не печатай.

Заготовка ограничена снизу плоскостью Z=0, по бокам отвесна. Её верхняя разъёмная поверхность снята по сетке X={xs}, Y={ys}. Отметки Z строками в порядке перечисленных Y, столбцы в порядке X: {heights}. Номера ячеек (i,j) от нуля по возрастанию X,Y. В каждой ячейке две плоские грани. В чётной по i+j ячейке диагональ идёт из угла (меньший X, меньший Y) в противоположный, в нечётной — по другой диагонали.

Карта обмера ручки в посадочном положении. Шесть станций A…F идут вдоль неё, порядок един для обеих проекций. Вид спереди (X,Z): {xz}. Вид справа (Y,Z): {yz}. Поперечный калибр станции лежит в истинной плоскости, перпендикулярной направлению T. Внутри ряда T идёт от центра предыдущей станции к центру следующей; на A направлен A→B, на F — E→F. Тройка ортов (U,V,T) правая: до установки угла U направлен как (+Z)×T, V как T×U. Здесь × — векторное произведение, все оси нормированы. Поверни U и V вокруг положительной T по правилу правой руки на указанный угол. В этих повёрнутых осях с началом в центре станции вершины фасонного поперечника (u,v) по порядку: (−b,−2), (b−1,−2), (b,1), (1,3), (−b,2). Ширины-параметры b для A…F: {widths}; углы в градусах: {angles}. Каждый участок между соседними станциями — заполненная выпуклая оболочка именно этих двух поперечников. Все пять участков вместе составляют ручку.

Направление хода в координатах принтера задаёт вектор {pull}. Из посадочного положения ручка проходит все переносы t·{pull} при t≥0. Вынь из заготовки ровно объём, необходимый для всего движения. Номинально поверхности могут касаться. Припуск равен нулю."""
    return Case(5, "Нижний ложемент для фигурной ручки", prompt, solid(True), solid(False), 1.2)


NORMALS = [(1, 0), (1, 1), (-1, 2), (-1, 0), (-1, -1), (1, -2)]
ANCHORS = [(0, 0, 0), (30, 0, 0), (0, 30, 0), (0, 0, 40)]


def survey(p):
    return [dot(sub(p, a), sub(p, a)) for a in ANCHORS]


def duct_ring(origin, upos, vpos, limits, slope, thickness, shift):
    u = unit(sub(upos, origin))
    w = unit(cross(u, sub(vpos, origin)))
    v = cross(w, u)
    rhs = [h - thickness * hypot(*n) for n, h in zip(NORMALS, limits)]
    p = []
    for i, (c, d) in enumerate(NORMALS):
        a, b = NORMALS[i - 1]
        e, f = rhs[i - 1], rhs[i]
        det = a * d - c * b
        x, y = (e * d - b * f) / det, (a * f - e * c) / det
        z = slope[0] + (slope[1] - slope[0]) * x / 12 + (slope[2] - slope[0]) * y / 12 + shift
        p.append(add(origin, add(add(scale(u, x), scale(v, y)), scale(w, z))))
    return p


def shell(outer, inner):
    rings = outer + inner
    n = len(outer[0])
    idx = lambda r, i: r * n + (i % n)
    faces = []
    for start in [0, 4]:
        for r in range(start, start + 3):
            for i in range(n):
                a, b, c, d = idx(r, i), idx(r, i + 1), idx(r + 1, i + 1), idx(r + 1, i)
                pair = [(a, b, c), (a, c, d)]
                faces.extend(pair if start == 0 else [tuple(reversed(f)) for f in pair])
    for i in range(n):
        faces.append((idx(0, i + 1), idx(0, i), idx(4, i), idx(4, i + 1)))
        faces.append((idx(3, i), idx(3, i + 1), idx(7, i + 1), idx(7, i)))
    return poly(sum(rings, []), faces)


def oblique_coupler(seed):
    rng = Random(f"oblique-coupler:{seed}")
    origins = [(-4, rng.randrange(-3, 2), 10), (7, rng.randrange(-2, 4), 53)]
    xdirs = [(7, 1, rng.choice([-2, -1])), (6, 3, rng.choice([-2, -1]))]
    ydirs = [(-1, 6, 1), (-2, 7, 2)]
    flat = [10, 14, 19, 10, 14, 20]
    lim = [[x + rng.randrange(-1, 2) for x in flat] for f in range(2)]
    slopes = [
        [1, 1 + rng.randrange(4, 8), 1 - rng.randrange(3, 6)],
        [-1, -1 - rng.randrange(3, 6), -1 + rng.randrange(4, 7)],
    ]
    thick = [rng.choice([1.8, 2.1, 2.4]), rng.choice([1.7, 2.0, 2.3])]
    marks = [(o, add(o, x), add(o, y)) for o, x, y in zip(origins, xdirs, ydirs)]
    boreg = rng.choice([-1, 0])

    def model(ignore_miter):
        def stack(inside):
            rings = []
            for k, shift in [(0, -4), (0, 0), (1, 0), (1, 5)]:
                t = slopes[k]
                if ignore_miter:
                    t = [t[0]] * 3
                p = duct_ring(*marks[k], lim[k], t, thick[k] if inside else 0, shift)
                if k:
                    p = [p[(i + boreg) % 6] for i in range(6)]
                rings.append(p)
            return rings

        return shell(stack(False), stack(True))

    survey_lines = "\n".join(
        f"{tag}: O {survey(o)}, U {survey(u)}, V {survey(v)}; h={h}; z0,zU,zV={s}; стенка {th} мм."
        for tag, (o, u, v), h, s, th in zip(["A", "B"], marks, lim, slopes, thick)
    )
    prompt = f"""Изготовь полую стыковочную муфту для двух фигурных каналов кухонной вытяжки. Их прямые участки установлены под разными углами и обрезаны наискось. Требуется одна муфта с двумя короткими прямыми посадочными поясами и переходом между ними. Ничего из существующей вытяжки не печатай.

Общее положение восстанавливается по четырём шарикам координатного стенда {ANCHORS}, в этом порядке. У каждого канала три свои метки O,U,V. В ведомости приводятся КВАДРАТЫ расстояний от каждой метки до четырёх шариков, в мм². O — начало местной системы; +u направлено из O к U. Метка V лежит в полуплоскости положительных v на местной плоскости (u,v), но OU и OV вообще не перпендикулярны. u,v,w — правый ортонормированный базис, w=u×v, положительное w обоих каналов направлено приблизительно вверх.

{survey_lines}

Снятый в плоскости, перпендикулярной оси канала w, номинальный наружный профиль — пересечение полуплоскостей a·u+b·v≤h[i]. Пары (a,b) для граней 0…5 соответственно {NORMALS}. Стенка прямого канала имеет указанную в ведомости истинную толщину, измеренную по перпендикуляру от каждой продольной грани внутрь. Вершина с номером i — стык граней i−1 и i (номер грани по модулю 6); то же правило на внутреннем профиле. Линии рёбер прямого канала идут вдоль оси w. Плоскость косого торца найдена по трём точным замерам местной координаты w: z0 при (u,v)=(0,0), zU при (12,0), zV при (0,12). Установочный контур есть пересечение этой плоскости с настоящей прямой трубой, включая внутреннюю и наружную кромки.

Среднюю секцию муфты ограничивают эти два установочных контура. От торца A продолжи профиль прямым поясом на 4 мм вдоль −w канала A; от B продолжи пояс на 5 мм вдоль +w канала B. Свободный край пояса получается переносом своего косого контура вдоль соответствующей оси; торец открыт, между внутренней и внешней кромками остаётся материал. Номера рёбер на двух заготовках нанесены с разной базы. При сборке вершина i на A сопрягается с вершиной (i+({boreg})) mod 6 на B. Для каждого наружного ребра i→i+1 на A возьми его сопряжённое ребро на B. Средняя панель состоит из двух плоских треугольников с общей диагональю из вершины i на A в сопряжённую с i+1 вершину на B. Точно так же натяни среднюю внутреннюю поверхность на её собственные две кромки. Между внутренними и наружными поверхностями должен быть материал, а внутри канала по всей длине — пусто."""
    return Case(
        6, "Стыковочная муфта между косыми фасонными сечениями", prompt, model(False), model(True), 1.2
    )
