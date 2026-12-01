"""Two synthetic metrology fixtures with explicit finite, reproducible working geometry."""

from itertools import permutations
import json
from math import cos, dist, pi, sin, sqrt
from random import Random

from ..case import Case
from ..vectors import add, cross, dot, scale, sub, unit


def js(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def point(p):
    return [round(v, 8) for v in p]


def solid_line(a, b, count):
    # The rings are CCW in the plane looking toward their first end.
    faces = [list(range(count)), list(reversed(range(count, 2 * count)))]
    for i in range(count):
        j = (i + 1) % count
        faces.append([i, count + i, count + j, j])
    return f"polyhedron(points={js([point(p) for p in (*a, *b)])},faces={js(faces)},convexity=12);"


def ring_at(xy, z):
    return [(x, y, z) for x, y in xy]


def tool_center(pivot, endpoint, guide, upper, offset):
    delta = sub(endpoint, pivot)
    u = unit(delta)
    v = unit(sub(sub(guide, pivot), scale(u, dot(sub(guide, pivot), u))))
    normal = cross(u, v)
    a, b, along, lateral, lift = offset
    length = dist(endpoint, pivot)
    foot = (a * a + length * length - b * b) / (2 * length)
    elbow = add(pivot, add(scale(u, foot), scale(v, upper * sqrt(a * a - foot * foot))))
    outgoing = unit(sub(endpoint, elbow))
    center = add(
        elbow,
        add(scale(outgoing, along), add(scale(cross(normal, outgoing), lateral), scale(normal, lift))),
    )
    return elbow, center


def linkage(seed):
    rng = Random(seed ^ 0x271DC3)
    pivot = (17 + rng.randrange(3), 34 + rng.randrange(4), 21 + rng.randrange(2))
    t = [(47, 16, 13), (56, 20, 18), (58, 34, 23), (52, 45, 25), (43, 48, 18), (49, 33, 12), (54, 24, 16)]
    g = [(1, 18, -5), (2, 15, 2), (3, 16, 8), (-1, 17, 4), (0, 18, -7), (4, 17, -9), (0, 13, 1)]
    targets = [add(v, (rng.randint(-2, 2), rng.randint(-2, 2), rng.randint(-2, 2))) for v in t]
    guides = [add(pivot, v) for v in g]
    lengths = (
        26 + rng.randrange(3),
        25 + rng.randrange(3),
        9 + rng.randrange(3),
        3 + rng.randrange(2),
        2 + rng.randrange(2),
    )
    branch = rng.choice((-1, 1))
    height = 38 + rng.randrange(3)
    w, d = 76 + rng.randrange(4), 69 + rng.randrange(3)
    lower = [(0, 0), (w - 8, 0), (w, 8), (w, d), (0, d)]
    upper = [(2, 2), (w - 9, 2), (w - 2, 9), (w - 2, d - 3), (2, d - 3)]
    shoe = [(-3, -2), (-1, -4), (2, -4), (4, -1), (4, 1), (1, 3), (-3, 2)]
    nose = [(x * 0.5, y * 0.5) for x, y in shoe]
    blank = solid_line(ring_at(lower, 0), ring_at(upper, height), len(lower))
    contact = solid_line(ring_at(nose, 0), ring_at(shoe, 4), len(shoe))
    spindle = solid_line(ring_at(shoe, 4), ring_at(shoe, 82), len(shoe))
    paths = {}
    for sign in (-1, 1):
        paths[sign] = [
            tool_center(pivot, tgt, guide, sign, lengths) for tgt, guide in zip(targets, guides)
        ]
    stop_y = round(paths[branch][0][0][1], 2)
    assert abs(stop_y - paths[-branch][0][0][1]) > 8

    def source(sign):
        centers = [point(p) for _, p in paths[sign]]
        return f"""points={js(centers)};
module shoe() {{ union() {{ {contact} {spindle} }} }}
difference() {{
  {blank}
  for(i=[0:len(points)-2]) hull() {{
    translate(points[i]) shoe();
    translate(points[i+1]) shoe();
  }}
}}
"""

    table = "\n".join(
        f"{i}. T={js(tgt)}, G={js(guide)}" for i, (tgt, guide) in enumerate(zip(targets, guides), 1)
    )
    a, b, along, lateral, lift = lengths
    prompt = f"""Изготовь нижнюю матрицу контрольного копира. В её заготовке вырабатывается непрерывная дорожка вертикального фасонного башмака. Утрачена программа станка, но сохранились ведомость настройки двухзвенной измерительной тяги и профиль башмака. Все координаты и перемещения ниже в одних мировых осях, мм.

Нижний контур заготовки при Z=0: {js(lower)}; верхний при Z={height}: {js(upper)}. Соедини одноимённые по порядку стороны прямыми гранями. Других скосов нет.

Неподвижный шарнир O={js(pivot)}. На каждой станции известны центр концевого шарнира T и метка направляющей G. Промежуточный шарнир E лежит в плоскости O,T,G на расстояниях OE={a}, ET={b}. До разборки индикатор на первой станции показал Y(E)={stop_y:.2f} с точностью 0.02 мм. Механический упор удерживает одну ветвь на всех станциях: знак проекции E−O на направление от прямой OT к G остаётся таким же, как на станции 1. Позы между станциями для решения шарниров восстанавливать не требуется.

{table}

Ведомость крепления измерительного пальца: положительная нормаль n к плоскости тяги направлена как (T−O)×(G−O). Единичное направление u ведёт от E к T. Координата регистрируемого центра P получается от E смещением {along} по u, {lateral} по единичному перпендикуляру n×u и {lift} по единичной n. Ведомость задаёт P на станциях; на станке центр башмака проходит непрерывную ломаную по этим P в порядке строк. Следящая головка держит башмак вертикально, с неизменной мировой ориентацией. Между соседними центрами движение строго поступательное по прямой, а не вращение тяги вместе с башмаком.

В местных осях башмака, параллельных мировым, начало в P. На Z=0 его нижний контур — половинная копия следующего многоугольника по X и Y относительно (0,0). На Z=4 и на Z=82 полный контур равен {js(shoe)}. Боковые грани прямые между одноимёнными вершинами, концы закрыты. Удали из заготовки всю область, занятую башмаком хотя бы в один момент хода. Оставь только материал матрицы."""
    return Case(9, "Копирная матрица шарнирного измерителя", prompt, source(branch), source(-branch), 1.0)


def drill(start, end, radius):
    axis = unit(sub(end, start))
    z = (0, 0, 1)
    u = unit(sub(z, scale(axis, dot(z, axis))))
    v = cross(axis, u)
    ring = [
        add(scale(u, radius * cos(2 * pi * i / 32)), scale(v, radius * sin(2 * pi * i / 32)))
        for i in range(32)
    ]
    return solid_line([add(start, p) for p in ring], [add(end, p) for p in ring], len(ring))


def connector(seed):
    rng = Random(seed ^ 0x281DC3)
    shell, h = rng.randint(31, 35), rng.randint(25, 28)
    rad, floor = rng.randint(12, 15), rng.randint(4, 6)
    socket_r = rng.choice([3.5, 4, 4.5])
    offsets = rng.sample([3, 6, 9, 12], 3)
    small_r = [1.5, 1.75, 2.0]
    rng.shuffle(small_r)
    contour = [(shell * cos(i * pi / 3), shell * sin(i * pi / 3)) for i in range(6)]
    datums = [(rad * cos(i * 2 * pi / 3), rad * sin(i * 2 * pi / 3), floor) for i in range(3)]
    targets = [add(p, (0, 0, z)) for p, z in zip(datums, offsets)]
    mouths = []
    for i in range(3):
        k = (2 * i + 1) % 6
        a, b = contour[k], contour[(k + 1) % 6]
        t = rng.choice((0.20, 0.33, 0.43, 0.61, 0.74, 0.82))
        mouths.append((*add(scale(a, 1 - t), scale(b, t)), rng.randint(9, h - 4)))
    # Each channel is local to a different sector and reaches its designated socket.
    connection = (1, 2, 0)
    order = list(range(3))
    rng.shuffle(order)
    mouths = [mouths[i] for i in order]
    connection = tuple(connection[i] for i in order)
    axis_x = unit((4, rng.choice([-3, -2, 2, 3]), rng.choice([-3, -1, 2])))
    axis_z = unit(cross(axis_x, (-2, 6, rng.choice([1, 3, -4]))))
    axis_y = cross(axis_z, axis_x)
    origin = (rng.randint(-15, 20), rng.randint(-20, 12), rng.randint(29, 39))

    def measurement(p):
        delta = sub(p, origin)
        return point([dot(delta, e) for e in (axis_x, axis_y, axis_z)])

    balls = [measurement(p) for p in datums]
    rng.shuffle(balls)
    stations = [
        (measurement(m), round(dist(m, targets[k]), 7), r) for m, k, r in zip(mouths, connection, small_r)
    ]
    # The threefold datum symmetry leaves three possible registrations above the plate.
    # Reject calibration datasets where another registration and matching fit the gauge lengths.
    possibilities = []
    for spin in range(3):
        ang = spin * 2 * pi / 3

        def rotated(p):
            x, y, z = p
            return (x * cos(ang) - y * sin(ang), x * sin(ang) + y * cos(ang), z)

        for match in permutations(range(3)):
            residual = max(
                abs(dist(rotated(m), targets[q]) - rec[1]) for m, q, rec in zip(mouths, match, stations)
            )
            possibilities.append((residual, spin, match))
    possibilities.sort()
    if possibilities[1][0] < 0.06:
        # Rare symmetric port measurements; use the next independent drawing.
        return connector(seed + 0x2941)
    assert possibilities[0][1:] == (0, connection)

    def model(spin):
        ang = spin * 2 * pi / 3
        operations = []
        for q in datums:
            operations.append(
                f"translate({js(point(q))}) cylinder(h={h - floor + 2},r={socket_r},$fn=48);"
            )
        for mouth, k, r in zip(mouths, connection, small_r):
            x, y, z = mouth
            m = (x * cos(ang) - y * sin(ang), x * sin(ang) + y * cos(ang), z)
            t = targets[k]
            end = add(m, scale(unit(sub(m, t)), 6))
            operations.append(drill(t, end, r))
        return (
            f"difference() {{\n  cylinder(h={h},r={shell},$fn=6);\n  " + "\n  ".join(operations) + "\n}\n"
        )

    lines = "\n".join(
        f"{i}. M_B={js(m)}, L={l:.7f}, радиус канала={r:g}" for i, (m, l, r) in enumerate(stations, 1)
    )
    prompt = f"""Восстанови контрольный распределитель стенда для трёх измерительных патронов. Три боковых канала связывают штуцеры с отдельными гнёздами. Корпус изготовлен в двух установках. Координаты окончательной детали задай в правой системе A первой установки, мм.

Заготовка — прямая правильная шестигранная призма с осью Z_A, радиусом до вершины {shell}, от Z_A=0 до Z_A={h}; одна вершина лежит на луче +X_A. Сверху соосно Z_A расточены три цилиндрических глухих гнезда радиуса {socket_r:g} с общим уровнем плоского дна Z_A={floor}. Их оси стоят на окружности радиуса {rad} вокруг (0,0): гнёзда I, II, III имеют азимуты 0°, 120°, 240° от +X_A к +Y_A. В сечении гнезда задан радиус до вершин правильного 48-угольника, одна вершина со стороны +X_A. У каждого патрона боковой вход имеет осевую точку J на оси его гнезда, выше дна соответственно на {offsets[0]}, {offsets[1]}, {offsets[2]} мм. Эти три J принадлежат разным каналам.

Установка B имеет собственные три ортонормированные правые оси и ноль. По журналу +Z_B наклонена к +Z_A под острым углом. После расточки оператор снял в B координаты центров трёх круглых доньев, но их порядок в выгрузке утерян. Все три координаты B в мм: {js(balls)}. Из-за симметрии положения трёх точек недостаточно, чтобы прочитать разворот планшайбы.

Последующая карта B перечисляет центр M бокового штуцера на внешней грани, истинную длину по оси от M до сопряжённого J и радиус. Метки гнёзд стёрты; каждый штуцер сопряжён с одним собственным гнездом, и все три показания длины должны совпасть одновременно. Координаты и длины в обеих ведомостях округлены, погрешность до 0.00001 мм.
{lines}

Выбери фактическую установку и восстанови, с чем соединён каждый штуцер. Каждый боковой канал — прямое отверстие от середины гнезда J через M наружу. Для чистого проёма продли вычитающий инструмент за M ещё на 6 мм вдоль той же оси. Торец в J плоский, перпендикулярен оси. Сечение бокового сверла — правильный 32-угольник указанного описанного радиуса в плоскости, нормальной к JM. Одна его вершина направлена по проекции +Z_A на эту плоскость. Гнёзда и каналы оставь пустыми, верни только корпус."""
    return Case(10, "Распределитель по обмерам двух установок", prompt, model(0), model(1), 0.7)
