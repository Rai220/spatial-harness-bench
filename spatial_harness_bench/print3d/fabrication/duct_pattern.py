"""Flat marking pattern for an oblique branch crossing the seam of a polygonal duct."""

import json
from functools import lru_cache
from itertools import pairwise
from math import acos, cos, dist, pi, sin, sqrt
from random import Random

from ..case import Case
from ..vectors import add, cross, dot, scale, sub, unit


def clip(poly, value):
    """Half-space clipping, keeping the points for which value is nonnegative."""
    out = []
    for a, b in pairwise(poly + poly[:1]):
        da, db = value(a), value(b)
        if da >= 0:
            out.append(a)
        if (da < 0) != (db < 0):
            out.append(add(a, scale(sub(b, a), da / (da - db))))
    return out


def area(poly):
    return sum(p[0] * q[1] - p[1] * q[0] for p, q in pairwise(poly + poly[:1])) / 2


def samples(rng):
    bottom = rng.randint(30, 36)
    top = bottom - rng.randint(8, 13)
    height = rng.randint(52, 64)
    dx = rng.choice((-7, -6, -5, 5, 6, 7))
    dy = rng.choice((-6, -4, 4, 6))
    direction = rng.choice((-1, 1))
    fraction = rng.choice((0.32, 0.35, 0.65, 0.68))
    side = (
        bottom + (top + dx - bottom) * fraction + rng.choice((-1, 0, 1)),
        dy * fraction + direction * rng.randint(7, 10),
        round(height * fraction),
    )
    slope = (-4, -direction, 1 if fraction < 0.5 else -1)
    outer = tuple(round(x, 3) for x in sub(side, scale(slope, 6)))
    inner = tuple(round(x, 3) for x in add(side, scale(slope, 7)))
    return dict(
        R=bottom,
        r=top,
        H=height,
        dx=dx,
        dy=dy,
        E=outer,
        F=inner,
        width=rng.choice((31, 33, 35)),
        height=rng.choice((10, 12, 14)),
    )


def cut_and_flatten(data):
    R, r, h = data["R"], data["r"], data["H"]
    dx, dy = data["dx"], data["dy"]
    directions = [(cos(i * pi / 4), sin(i * pi / 4)) for i in range(8)]
    directions.append(directions[0])
    big = [(R * x, R * y, 0) for x, y in directions]
    small = [(dx + r * x, dy + r * y, h) for x, y in directions]
    # Every generator meets the same apex. Its true angle between adjacent rays
    # is also the angle between those generators in the planar development.
    apex = scale((dx, dy, h), R / (R - r))
    radii = [dist(p, apex) for p in big]
    rays = [unit(sub(p, apex)) for p in big]
    angle = pi
    lower, upper = [], []
    for i, radius in enumerate(radii):
        if i:
            angle -= acos(max(-1.0, min(1.0, dot(rays[i - 1], rays[i]))))
        radial = (cos(angle), sin(angle))
        lower.append(add((radii[0], 0), scale(radial, radius)))
        upper.append(add((radii[0], 0), scale(radial, radius * r / R)))
    E, F = data["E"], data["F"]
    d = unit(sub(F, E))
    u = unit(cross(d, (0, 0, 1)))
    v = cross(u, d)
    length = dist(E, F)
    w, t = data["width"] / 2, data["height"] / 2
    planes = [(d, 0, length), (u, -w, w), (v, -t, t)]

    def corners(c):
        return [
            add(c, add(scale(u, i * w), scale(v, j * t))) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]

    # Both end faces clear the sheet. The internal end must lie wholly inside both rims.
    for p in corners(F):
        if not (2 < p[2] < h - 2):
            return None
        z = p[2] / h
        center = (z * dx, z * dy)
        apothem = (R + (r - R) * z) * cos(pi / 8)
        if any(
            dot(sub(p[:2], center), (cos((k + 0.5) * pi / 4), sin((k + 0.5) * pi / 4))) > apothem - 1
            for k in range(8)
        ):
            return None
    if min(p[0] for p in corners(E)) <= max(R, r + dx) + 1:
        return None
    correct, projected, reversed_end = [], [], []
    touched = []
    seam_cuts = {}
    for i in range(8):
        face = [big[i], big[i + 1], small[i + 1], small[i]]
        ex = unit(sub(small[i], big[i]))
        edge = sub(big[i + 1], big[i])
        ey = unit(sub(edge, scale(ex, dot(edge, ex))))
        fx = unit(sub(upper[i], lower[i]))
        fy = (-fx[1], fx[0])
        if dot(fy, sub(lower[i + 1], lower[i])) < 0:
            fy = scale(fy, -1)

        def flatten(p):
            rel = sub(p, big[i])
            return add(lower[i], add(scale(fx, dot(ex, rel)), scale(fy, dot(ey, rel))))

        poly = face
        for vec, lo, hi in planes:
            poly = clip(poly, lambda p: dot(sub(p, E), vec) - lo)
            poly = clip(poly, lambda p: hi - dot(sub(p, E), vec))
        if not poly:
            continue
        flat = [flatten(p) for p in poly]
        if abs(area(flat)) < 5 or min(p[2] for p in poly) < 2 or max(p[2] for p in poly) > h - 2:
            return None
        touched.append(i)
        if i in (0, 7):
            seam = big[0]
            seam_unit = unit(sub(small[0], seam))
            on_seam = [
                p
                for p in poly
                if sqrt(dot(cross(sub(p, seam), seam_unit), cross(sub(p, seam), seam_unit))) < 1e-6
            ]
            if len(on_seam) != 2:
                return None
            seam_cuts[i] = sorted(p[2] for p in on_seam)

        # Leave the cutter outside the two real sheet edges. Interior folds share
        # identical calculated endpoints. This avoids a zero-width rim at the seam.
        # Extend each incident segment along its own support (the boundary within the sheet is exact).
        def extend_outside(polygon):
            if i not in (0, 7):
                return polygon
            idx = 0 if i == 0 else 8
            base = lower[idx]
            tangent = unit(sub(upper[idx], base))
            normal = (-tangent[1], tangent[0])
            if dot(normal, sub(lower[1 if i == 0 else 7], base)) < 0:
                normal = scale(normal, -1)

            def gap(p):
                return dot(sub(p, base), normal)

            result = []
            for k, p in enumerate(polygon):
                if abs(gap(p)) < 1e-6:
                    candidates = [
                        q for q in (polygon[k - 1], polygon[(k + 1) % len(polygon)]) if gap(q) > 1e-5
                    ]
                    if candidates:
                        q = candidates[0]
                        p = add(p, scale(sub(p, q), 0.05 / gap(q)))
                result.append(p)
            return result

        correct.append(extend_outside(flat))
        # Negative control: project a section NORMAL to the pipe onto each sheet
        # facet orthogonally instead of using the oblique trace of the pipe.
        normal = unit(cross(ex, ey))
        at = dot(normal, sub(big[i], E)) / dot(normal, d)
        station = add(E, scale(d, at))
        quad = [flatten(p) for p in corners(station)]
        if area(quad) < 0:
            quad.reverse()
        a = [lower[i], lower[i + 1], upper[i + 1], upper[i]]
        for p, q in pairwise(quad + quad[:1]):
            edge = sub(q, p)
            a = clip(a, lambda v: edge[0] * (v[1] - p[1]) - edge[1] * (v[0] - p[0]))
        if a:
            projected.append(extend_outside(a))
        if i == 7:
            base = lower[8]
            tangent = unit(sub(upper[8], base))
            span = dist(upper[8], base)
            mirrored = [add(p, scale(tangent, span - 2 * dot(sub(p, base), tangent))) for p in flat]
            reversed_end.append(extend_outside(mirrored))
        else:
            reversed_end.append(extend_outside(flat))
    if len(touched) != 3 or 0 not in touched or 7 not in touched:
        return None
    lo, hi = seam_cuts[0]
    if (
        max(abs(a - b) for a, b in zip(seam_cuts[0], seam_cuts[7])) > 1e-6
        or hi - lo < 7
        or abs(h - (lo + hi)) < 10
    ):
        return None
    return lower + upper[::-1], correct, projected, reversed_end


def polygon(points):
    return (
        "polygon("
        + json.dumps([[round(x, 7), round(y, 7)] for x, y in points], separators=(",", ":"))
        + ");"
    )


def source(blank, holes):
    cuts = "\n    ".join(polygon(p) for p in holes)
    return f"linear_extrude(height=2) difference() {{\n  {polygon(blank)}\n  union() {{\n    {cuts}\n  }}\n}}\n"


@lru_cache(maxsize=64)
def drawing(seed):
    # Deterministically select a branch crossing three facets, but neither rim.
    for label in (str(seed), "fixed-recovery"):
        rng = Random("thin-sheet-duct-pattern-1/" + label)
        for _ in range(80):
            data = samples(rng)
            geometry = cut_and_flatten(data)
            if geometry is not None:
                blank, good, shadow, mirror = geometry
                return data, source(blank, good), source(blank, shadow), source(blank, mirror)
    raise RuntimeError("No admissible branch in the certified sequence")


def case(seed: int) -> Case:
    data, ref, mutant, _ = drawing(seed)
    prompt = """Изготовь плоский шаблон толщиной 2 мм для разметки бокового патрубка на восьмигранном переходе воздуховода. Размечают наружную поверхность собранного корпуса. Затем её разрезают по одному продольному шву, раскрывают все сгибы и переносят оставшийся материал на плоскую пластину. Края шаблона повторяют обе кромки корпуса и обе стороны шва. Пустое место под патрубок вырезают и в шаблоне. Разметочная поверхность идеальная, без толщины, припусков, радиуса гиба и деформации.

В сборочной системе XYZ нижняя кромка — правильный восьмиугольник с центром (0,0,0) и расстоянием R от центра до вершины. Его вершины B0…B7 идут от луча +X через +Y. Верхняя кромка — правильный восьмиугольник с центром (dx,dy,H) и расстоянием r от центра до вершины. Вершина T0 лежит со стороны +X от своего центра, порядок вершин тот же. Корпус состоит из плоских четырёхугольных граней между одноимёнными рёбрами двух кромок. Шов проходит по B0–T0.

Патрубок прямой, с постоянным прямоугольным сечением. Центры двух его плоских торцов E (снаружи) и F (внутри) заданы в сборочной системе. Торцы перпендикулярны EF. На каждом торце размер width отложен по горизонтальному направлению в плоскости торца, а размер height — по перпендикуляру к нему в той же плоскости. Место врезки занимает след всего объёма патрубка на стенках корпуса.

На плоском шаблоне нижний конец первой стороны шва B0 положи в (0,0), а верхний T0 — на положительную ось X. Грань между B0 и B1 лежит со стороны положительных Y. Остальные грани следуют сплошной полосой через их общие сгибы. Пластина занимает Z от 0 до 2 мм по нормали к раскрытой полосе. Все размеры в мм.

Обмер перехода и патрубка
""" + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return Case(1, "Разметочный шаблон косой врезки", prompt, ref, mutant, 0.6)


def other_mutant(seed: int) -> str:
    return drawing(seed)[3]
