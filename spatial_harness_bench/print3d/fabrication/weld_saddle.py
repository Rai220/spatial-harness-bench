"""Welding nest for two different scarf joints in a three-leg lamp stand."""

from math import hypot
from random import Random

from ..case import Case
from ..parts.tooling import convex, scad
from ..vectors import add, cross, dot, scale, sub, unit


def reflected(v, n):
    return sub(v, scale(n, 2 * dot(v, n)))


def footprint(section, halfwidth):
    """Parallel-offset a convex seam outline in its own true plane."""
    n = unit(cross(sub(section[1], section[0]), sub(section[2], section[1])))
    u = unit(sub(section[1], section[0]))
    v = cross(n, u)
    xy = [(dot(sub(p, section[0]), u), dot(sub(p, section[0]), v)) for p in section]
    edges = []
    for p, q in zip(xy, xy[1:] + xy[:1]):
        dx, dy = sub(q, p)
        length = hypot(dx, dy)
        normal = (dy / length, -dx / length)
        edges.append((normal, dot(normal, p) + halfwidth))
    expanded = []
    for i, ((c, d), q) in enumerate(edges):
        (a, b), p = edges[i - 1]
        det = a * d - b * c
        x, y = (p * d - b * q) / det, (a * q - c * p) / det
        expanded.append(add(section[0], add(scale(u, x), scale(v, y))))
    return expanded


def _spec(seed):
    r = Random(f"offset-scarf-saddle:{int(seed)}")
    stations = [(-35, -9, 22), (-13, 4, 14), (11, -6, 21), (34, 8, 32)]
    points = [tuple(a + r.randint(-2, 2) for a in p) for p in stations]
    profile = [(-6, -4), (3, -5), (7, -1), (5, 4), (-2, 6), (-7, 2)]
    k = r.choice([-1, 0, 1])
    profile[2] = (7 + k, -1)
    key = (r.choice([-2, -1, 0]), 3, r.choice([1, 2, 3]))
    stock = [(-27, -22, 0), (28, 23, 36)]
    return points, profile, key, stock, r.choice([2.4, 2.8, 3.2]), r.choice([1.7, 2.0, 2.3])


def _shapes(spec, reset=False):
    p, profile, key, stock, margin, reach = spec
    directions = [unit(sub(b, a)) for a, b in zip(p, p[1:])]
    normals = [directions[0], *[unit(add(a, b)) for a, b in zip(directions, directions[1:])], directions[2]]
    u = unit(sub(key, scale(directions[0], dot(key, directions[0]))))
    v = cross(directions[0], u)
    parts = []
    seams = []
    for j, t in enumerate(directions):
        if j:
            u, v = reflected(u, normals[j]), reflected(v, normals[j])
            if reset:
                u = unit(sub(key, scale(t, dot(key, t))))
                v = cross(t, u)
        rings = []
        for i in (j, j + 1):
            ring = []
            for x, y in profile:
                off = add(scale(u, x), scale(v, y))
                correction = scale(t, -dot(normals[i], off) / dot(normals[i], t))
                ring.append(add(p[i], add(off, correction)))
            rings.append(ring)
        parts.append(rings[0] + rings[1])
        if j < 2:
            ring = footprint(rings[1], margin)
            seams.append([add(q, scale(normals[j + 1], sign * reach)) for q in ring for sign in (-1, 1)])
    return parts, seams


def _scad(spec, reset=False, no_relief=False):
    parts, seams = _shapes(spec, reset)
    lo, hi = spec[3]
    boxes = [convex(s) for s in (parts if no_relief else parts + seams)]
    cutters = "\n".join("hull(){" + s + "translate([0,0,100]) " + s + "}" for s in boxes)
    return "difference(){translate(" + scad(lo) + ") cube(" + scad(sub(hi, lo)) + ");\n" + cutters + "\n}"


def case(seed: int) -> Case:
    spec = _spec(seed)
    p, profile, key, (lo, hi), margin, reach = spec
    plan = [(x, y) for x, y, z in p]
    elevation = [(x, z) for x, y, z in p]
    text = f"""Изготовь нижнее сварочное седло для стойки напольной лампы. Три прямых участка одной фасонной трубы образуют пространственный переход между смещёнными крайними рукавами. На двух внутренних стыках детали пилят на ус. Во время сварки вокруг каждого шва ставят съёмную защитную рамку. Детали опускают в ложе сверху в готовой взаимной ориентации. При вертикальном подъёме трубы и рамки должны свободно выходить. Заготовка седла занимает брус от {lo} до {hi}. Печатать нужно только седло.

Ломаная осевая линия A→B→C→D снята в системе принтера. План (X,Y) в порядке A…D: {plan}. Фасад (X,Z) в том же порядке: {elevation}. В точках A и D конец перпендикулярен своей оси. В B и C разделительная плоскость проходит через точку стыка и зеркально отражает луч из стыка к предыдущей осевой точке в луч к следующей. На каждом участке труба ограничена двумя соответствующими торцевыми плоскостями.

Истинное наружное сечение перпендикулярно оси трубы. На первом рукаве T — единичный вектор A→B. U — нормированная ортогональная проекция монтажного вектора {key} на плоскость поперёк T, V=T×U. Наружный контур в координатах (u,v) относительно оси: {profile} по обходу. Дальше все кромки прямой трубы параллельны её оси. На каждом усе внешняя поверхность следующей бесконечно продолженной трубы получается зеркальным отражением предыдущей через разделительную плоскость. Метка на продольной кромке переходит через шов в ту же метку; вращать следующий профиль вокруг его оси заново нельзя. Внутреннее пространство трубы для седла недоступно, так что при расчёте посадки каждый рукав считай целиком занятым до его наружных граней.

Посадочный конверт каждой защитной рамки строится по настоящему наружному контуру шва. В самой разделительной плоскости смести наружу прямую каждой стороны этого контура по перпендикуляру к стороне на {margin} мм. Пересечения смещённых прямых дают острые внешние углы. Полученный многоугольник протяни симметрично в обе стороны по нормали к разделительной плоскости на {reach} мм в каждую сторону. Вся эта короткая призма должна быть свободна для рамки.

Удали из бруса только места, необходимые трубам и двум рамкам в показанном положении и при их поступательном подъёме на любую высоту в направлении +Z. Контакт границ в установленном положении разрешён. Сохрани максимально возможный материал седла, без дополнительных зазоров."""
    return Case(
        3,
        "Сварочное седло для двух пространственных стыков на ус",
        text,
        _scad(spec),
        _scad(spec, reset=True),
        1.5,
    )


def other_mutant(seed: int) -> str:
    return _scad(_spec(seed), no_relief=True)
