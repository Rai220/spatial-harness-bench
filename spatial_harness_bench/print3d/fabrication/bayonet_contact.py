"""Inverse shop drawing: reconstruct two opposed bayonet drives from witness pins."""

import json
from functools import lru_cache
from math import ceil, cos, floor, pi, sin
from random import Random

from spatial_harness_bench.print3d.case import Case


def hull(points):
    points = sorted(set(points))

    def half(seq):
        out = []
        for x, y in seq:
            while len(out) >= 2:
                a, b = out[-2:]
                if (b[0] - a[0]) * (y - a[1]) > (b[1] - a[1]) * (x - a[0]):
                    break
                out.pop()
            out.append((x, y))
        return out

    return half(points)[:-1] + half(reversed(points))[:-1]


def possible(card, row, height):
    top = card["торец"] == "верх"
    sign = 1 if top else -1
    beta, s, z = row
    candidates = set()
    for pin_angle, back in card["метки"]:
        d = (height + back - z) if top else (z + back)
        if not 0 <= d <= height:
            continue
        for a in range(0, 360, 5):
            world = card["ноль"] + sign * (a + pin_angle)
            projection = card["R"] * cos((world - beta) * pi / 180)
            if abs(projection - s) <= 0.0050000001:
                candidates.add((d, a))
    return sorted(candidates)


def allowed(index, p, q):
    dd = q[0] - p[0]
    da = (q[1] - p[1] + 180) % 360 - 180
    if index == 0:
        return da == 0 and dd > 0
    if index == 1:
        return 0 < da <= 90 and da == 5 * dd
    if index == 2:
        return dd == 0 and -90 <= da < 0
    if index == 3:
        return -90 <= da < 0 and da == -10 * dd
    return da == 0 and dd < 0


def solutions(card, height):
    states = [possible(card, r, height) for r in card["измерения"]]
    paths = [[p] for p in states[0] if p[0] == 0]
    for i, stops in enumerate(states[1:]):
        paths = [p + [q] for p in paths for q in stops if allowed(i, p[-1], q)]
    return paths


def make_card(rng, top, height):
    # Two repeated pairs of collar fasteners leave a genuine angular registration ambiguity.
    datum = rng.choice((0, 90, 180, 270))
    radius = rng.choice((24, 26, 28, 30))
    delta = rng.choice((40, 50, 55, 65, 70))
    az = rng.randrange(0, 360, 5)
    sep = rng.choice((80, 95, 110, 125))
    pins = [
        (az, 40),
        ((az + delta) % 360, 40),
        ((az + sep) % 360, 45),
        ((az + sep + delta) % 360, 45),
        ((az + 205) % 360, 52),
    ]
    faces = []
    for lo, rise in [(-115, 4), (-5, 7), (100, 6)]:
        t = lo + rng.choice((-5, 0, 5, 10))
        z = rng.randint(2, 9)
        # (local bearing, setback from nose) on the unrolled circumference; constant radial reach.
        faces.append(
            [
                rise,
                [
                    [t, z + 1],
                    [t + rng.randint(12, 19), z],
                    [t + rng.randint(22, 29), z + 4],
                    [t + 3, z + rng.randint(6, 9)],
                ],
            ]
        )
    a = rng.randrange(0, 360, 5)
    d1 = rng.randint(6, 10)
    e = rng.randint(4, 8)
    b = (a + 5 * e) % 360
    c = (b - 5 * rng.randint(5, 14)) % 360
    f = rng.randint(2, 5)
    d2 = d1 + e
    e2 = (c - 10 * f) % 360
    drive = [(0, a), (d1, a), (d2, b), (d2, c), (d2 + f, e2), (d2 + f - rng.randint(3, 7), e2)]
    sign = 1 if top else -1
    reads = []
    for i, (depth, angle) in enumerate(drive):
        k = 4 if i == 5 else rng.choice((0, 2))
        bearing, back = pins[k]
        beta = rng.choice((0, 45, 90, 135))
        world = datum + sign * (angle + bearing)
        pos = round(radius * cos((world - beta) * pi / 180), 2)
        z = height - depth + back if top else depth - back
        reads.append([beta, 0.0 if pos == 0 else pos, z])
    card = {
        "торец": "верх" if top else "низ",
        "ноль": datum,
        "R": radius,
        "метки": sorted(pins),
        "выступы": faces,
        "измерения": reads,
    }
    if any(len(possible(card, row, height)) < 2 for row in reads):
        return None
    if solutions(card, height) != [drive]:
        return None
    alternate = [(d, (v - delta) % 360) for d, v in drive]
    assert all(alt in possible(card, row, height) for alt, row in zip(alternate[:5], reads[:5]))
    assert alternate[-1] not in possible(card, reads[-1], height)
    return card, drive, alternate


def certified_card(top, height):
    # The six finite combinations (operator side and sleeve height) are independently audited.
    card = make_card(Random(4 if top else 3), top, height)
    assert card is not None
    return card


def turn_survey(survey, delta):
    card, drive, alternate = survey
    card = dict(card)
    card["ноль"] = (card["ноль"] + delta) % 360
    card["измерения"] = [[(a + delta) % 360, s, z] for a, s, z in card["измерения"]]
    return card, drive, alternate


def select_card(rng, top, height):
    for _ in range(45):
        card = make_card(rng, top, height)
        if card is not None:
            return card
    return turn_survey(certified_card(top, height), 5 * rng.randrange(72))


def mark(cuts, polygon, radius):
    # Convex polygon and a 5-degree by 3-mm cell overlap in positive area iff
    # the projections overlap strictly on all edge normals of both polygons.
    border = hull(polygon)
    low = min(y for _, y in border)
    high = max(y for _, y in border)
    if high <= 0 or low >= 3 * len(cuts):
        return
    planes = []
    for (px, py), (qx, qy) in zip(border, border[1:] + border[:1]):
        nx, ny = py - qy, qx - px
        planes.append((nx, ny, nx * px + ny * py))
    for j in range(max(0, floor(low / 3)), min(len(cuts), ceil(high / 3))):
        z0 = 3 * j
        z1 = z0 + 3
        for k in range(floor(min(x for x, _ in border) / 5), ceil(max(x for x, _ in border) / 5)):
            x0 = 5 * k
            x1 = x0 + 5
            if all(nx * (x1 if nx >= 0 else x0) + ny * (z1 if ny >= 0 else z0) > b for nx, ny, b in planes):
                cuts[j][k % 72] = max(cuts[j][k % 72], radius)


def radii(stock, cards, paths, stops_only=False):
    height = 3 * stock["слоёв"]
    pilot = stock["пилот"]
    table = [[pilot] * 72 for _ in range(stock["слоёв"])]
    for card, motion in zip(cards, paths):
        sign = 1 if card["торец"] == "верх" else -1
        # Lift the 0..359 degree dial to a continuous angle across its seam.
        unwrapped = [motion[0]]
        for d, a in motion[1:]:
            prev = unwrapped[-1][1]
            unwrapped.append((d, prev + (a - prev + 180) % 360 - 180))
        for rise, footprint in card["выступы"]:

            def at(p):
                d, a = p
                return [
                    (card["ноль"] + sign * (a + u), height - d + h if sign == 1 else d - h)
                    for u, h in footprint
                ]

            if stops_only:
                for p in unwrapped:
                    mark(table, at(p), pilot + rise)
            else:
                for p, q in zip(unwrapped, unwrapped[1:]):
                    mark(table, at(p) + at(q), pilot + rise)
    return table


def source(stock, cuts):
    a, b, c, d = stock["границы XY"]
    out = ["union() {"]
    for j, row in enumerate(cuts):
        pts = []
        for k, r in enumerate(row):
            for i in (k, k + 1):
                angle = 5 * (i % 72) * pi / 180
                pt = [round(r * cos(angle), 7), round(r * sin(angle), 7)]
                if not pts or pts[-1] != pt:
                    pts.append(pt)
        if pts[-1] == pts[0]:
            pts.pop()
        polygon = json.dumps(pts, separators=(",", ":"))
        out.append(
            f" translate([0,0,{3 * j}]) linear_extrude(3) difference() {{ translate([{a},{c}]) square([{b - a},{d - c}]); polygon({polygon}); }}"
        )
    return "\n".join(out + ["}"])


def instructions(stock, cards):
    def as_json(x):
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"))

    return f"""Изготовь наборную мастер-втулку по обмеру двух байонетных приводов. Головки входят по очереди с противоположных торцов и проходят свои ходы A–F. Сами приводы и измерительную оснастку не печатай. Нужен монолитный корпус с наибольшим количеством материала, который пропускает оба хода.

Корпус начинается при Z=0, ось отверстия — мировая Z через (0,0). Он спечён из горизонтальных пластин толщиной 3 мм, наружный прямоугольник у всех одинаковый. Паспорт заготовки в мм (границы XY перечислены как xmin,xmax,ymin,ymax; пилот — радиус круглого исходного отверстия):
{as_json(stock)}
Фреза на каждой пластине даёт один радиус на весь угловой сектор 5°, начиная на +X и далее против часовой стрелки при взгляде из +Z. Выбирай минимальный радиус, необходимый на всём секторе и на всей толщине при всех промежуточных положениях. Касание только границы не требует припуска. После выбора радиусов дугу каждой ячейки замени хордой между точками на её граничных лучах; перепады радиусов соединяй по лучу. Это окончательный профиль. Посадочный зазор уже включён.

В паспорте каждой головки «ноль» — мировой азимут её риски при нулевом повороте, отсчитанный от +X к +Y. Собственные углы головки и угол привода читаются против часовой стрелки оператором, который смотрит со своего входного торца внутрь втулки. Глубина d носика измеряется от своего торца внутрь. Осевая координата h на самой головке идёт от носика назад, к оператору. На цилиндрическом стволе радиуса пилота выступают наклонные кулачки. Для каждого даны [радиальная высота над пилотом, контур] в порядке обхода; каждая точка контура — [собственный угол от риски в градусах, h в мм]. Контур задан на цилиндрической развёртке: прямые рёбра именно в координатах угол–h; внутри контура выступ заполняет все радиусы от пилота до наружного, с радиальными боками.

За носиком установлено концентрическое измерительное кольцо. Центры его штифтов лежат на известном радиусе R. Для каждого даны [собственный угол, h]. В каждой из шести позиций компаратор зарегистрировал центр одного видимого штифта; номер в журнале отсутствует. Каждая строка «измерения» — [азимут линейки β, отсчёт s, мировая Z центра]. Линейка в плоскости XY измеряет знаковую ортогональную проекцию радиус-вектора центра от мировой оси на направление β (мировой азимут, от +X к +Y); s округлён до ближайших 0,01 мм. Высотомер даёт указанную точную Z. Строки идут от A до F. Углы приводов на упорах кратны 5° по зубчатому делителю. Положение A имеет d=0. На всех упорах 0≤d≤высоты корпуса.

Направляющая одинакова для обеих головок. Между соседними упорами привод проходит один прямолинейный отрезок в своей диаграмме глубина–поворот, без полных оборотов:
A→B: чистая подача глубже.
B→C: правый винтовой паз, на +5° собственного поворота глубина увеличивается на 1 мм.
C→D: чистый поворот в отрицательном направлении.
D→E: левый винтовой паз, на −10° собственного поворота глубина увеличивается на 1 мм.
E→F: чистый возврат по глубине.
Каждый поворот ненулевой на вращающихся участках, механический сектор рычага допускает не более 90° между соседними упорами. На чистых подачах поворот постоянен.

Паспорта колец, кулачков и журналы станочного контроля:
{as_json(cards[0])}
{as_json(cards[1])}

Сдай только втулку для движения между A и F включительно. Перенос или переворот всей детали относительно чертежа не допускается."""


@lru_cache(maxsize=16)
def design(seed):
    rng = Random("bayonet-witness-sleeve-v1/" + str(seed))
    stock = {
        "слоёв": rng.choice((9, 10, 11)),
        "пилот": rng.choice((7, 8, 9)),
        "границы XY": [
            -rng.randint(22, 26),
            rng.randint(24, 28),
            -rng.randint(22, 26),
            rng.randint(23, 28),
        ],
    }
    surveys = [select_card(rng, top, 3 * stock["слоёв"]) for top in (False, True)]
    return assemble(stock, surveys, rng)


def assemble(stock, surveys, rng):
    cards, paths, alternates = zip(*surveys)
    correct = radii(stock, cards, paths)
    # The first control matches the initial five comparator sightings on the lower
    # operator's side, including all guide motions, but misses its final sighting.
    wrong_head = radii(stock, cards, (alternates[0], paths[1]))
    wrong_stops = radii(stock, cards, paths, stops_only=True)
    distinct = all(
        sum(x != y for p, q in zip(correct, control) for x, y in zip(p, q)) >= 8
        for control in (wrong_head, wrong_stops)
    )
    if not distinct:
        assert rng is not None
        # A common index rotation cyclically shifts every radius bin, preserving the
        # certified control separations for all nine stock height/pilot combinations.
        roll = 5 * rng.randrange(72)
        fixed = [turn_survey(certified_card(t, 3 * stock["слоёв"]), roll) for t in (False, True)]
        return assemble(stock, fixed, None)
    return stock, cards, paths, correct, wrong_head, wrong_stops


def case(seed: int) -> Case:
    stock, cards, _, correct, bad, _ = design(seed)
    return Case(
        10,
        "Мастер-втулка байонета по следам измерительного кольца",
        instructions(stock, cards),
        source(stock, correct),
        source(stock, bad),
        1.5,
    )


def other_mutant(seed: int) -> str:
    stock, _, _, _, _, bad = design(seed)
    return source(stock, bad)
