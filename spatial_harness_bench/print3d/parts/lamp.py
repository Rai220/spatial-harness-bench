"""Reconstruct a convex faceted lamp shell from measured panels."""

from itertools import combinations
import json
from random import Random
from ..case import Case
from ..vectors import add, cross, dot, scale, sub, unit


def sc(val):
    return json.dumps(val, separators=(",", ":"))


def hull_faces(pts):
    faces = []
    for i, j, k in combinations(range(len(pts)), 3):
        normal = cross(sub(pts[j], pts[i]), sub(pts[k], pts[i]))
        signs = [dot(normal, sub(pt, pts[i])) for n, pt in enumerate(pts) if n not in (i, j, k)]
        if max(signs) <= 0 or min(signs) >= 0:
            if 0 in signs:
                return []
            faces.append((i, j, k) if max(signs) < 0 else (i, k, j))
    return faces


def geometry(seed):
    rng = Random(f"panel-metric:{seed}")
    proto = [
        (-15, -10, 0),
        (17, -9, 0),
        (-2, 18, 0),
        (-22, -12, 14),
        (7, -21, 18),
        (23, 2, 13),
        (10, 22, 15),
        (-17, 19, 14),
        (-24, 2, 26),
        (-8, -16, 34),
        (17, -12, 30),
        (20, 14, 31),
        (-4, 19, 37),
        (1, 1, 44),
    ]
    for _ in range(500):
        pts = [
            (x + rng.randint(-2, 2), y + rng.randint(-2, 2), z + rng.randint(-2, 2) if z else 0)
            for x, y, z in proto
        ]
        faces = hull_faces(pts)
        if (
            not faces
            or len(set(v for f in faces for v in f)) != len(pts)
            or len(faces) != 2 * len(pts) - 4
        ):
            continue
        if not any(set(f) == {0, 1, 2} for f in faces):
            continue
        # Renumber survey marks so labels don't encode the rings or positions.
        order = [0, 1, 2, *rng.sample(range(3, len(pts)), len(pts) - 3)]
        pts = [pts[i] for i in order]
        faces = hull_faces(pts)
        tilted = [
            f
            for f in faces
            if min(f) > 2
            and 0.1 < unit(cross(sub(pts[f[1]], pts[f[0]]), sub(pts[f[2]], pts[f[0]])))[2] < 0.9
        ]
        if tilted:
            target = max(
                tilted,
                key=lambda f: sum(
                    a * a for a in cross(sub(pts[f[1]], pts[f[0]]), sub(pts[f[2]], pts[f[0]]))
                ),
            )
            return pts, faces, target, rng.choice([1.6, 1.8, 2.0])
    raise ValueError("failed to generate convex panel set")


def model(pts, faces, target, t, wrong=False):
    cuts = []
    for f in faces:
        if set(f) == {0, 1, 2}:
            continue
        p, q, s = (pts[i] for i in f)
        u = unit(sub(q, p))
        w = unit(cross(u, sub(s, p)))
        v = cross(w, u)
        origin = sub(p, scale(w, t))
        mat = [[u[i], v[i], w[i], origin[i]] for i in range(3)] + [[0, 0, 0, 1]]
        cuts.append("multmatrix(" + sc(mat) + ") translate([-150,-150,-150]) cube([300,300,150]);")
    p, q, s = (pts[i] for i in target)
    origin = scale(add(add(p, q), s), 1 / 3)
    patch = [add(origin, scale(sub(pt, origin), 0.5)) for pt in (p, q, s)]
    n = unit(cross(sub(q, p), sub(s, p)))
    # Clockwise exterior as required by OpenSCAD's polyhedron convention.
    corners = [add(pt, scale(n, 1)) for pt in patch] + [sub(pt, scale(n, t + 1)) for pt in patch]
    hole = f"polyhedron(points={sc(corners)},faces=[[2,1,0],[3,4,5],[0,1,4,3],[1,2,5,4],[2,0,3,5]]);"
    outer = f"polyhedron(points={sc(pts)},faces={sc([f[::-1] for f in faces])},convexity=12);"
    return (
        "difference(){" + outer + "intersection(){" + "".join(cuts) + "}" + ("" if wrong else hole) + "}"
    )


def faceted_lamp(seed):
    pts, faces, window, t = geometry(seed)
    names = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lab = lambda f: "".join(names[i] for i in f)
    edges = sorted({tuple(sorted(e)) for f in faces for e in combinations(f, 2)})
    drawings = " ".join(
        f"{lab(e)}={dot(sub(pts[e[0]], pts[e[1]]), sub(pts[e[0]], pts[e[1]]))}" for e in edges
    )
    prompt = (
        f"Восстанови жёсткий гранёный плафон для светодиодного макета по карте наружных панелей. "
        "До снятия днища его наружная оболочка являлась строго выпуклым замкнутым многогранником "
        "с плоскими треугольными гранями. Буквы — метки общих вершин. Три базовые метки "
        f"A={pts[0]}, B={pts[1]}, C={pts[2]} закреплены в системе принтера. Остальные метки "
        "находятся выше стола. На исходном изделии базовая грань ABC лежала на столе. "
        "Порядок букв внутри записей описывает только соседство. Все измерения точны.\n"
        f"Наружные панели (три вершины каждой): {' '.join(sorted(lab(sorted(f)) for f in faces))}.\n"
        f"Квадраты длин общих рёбер, мм²: {drawings}.\n"
        f"Из полного наружного тела изготовь одностенную крышку с открытым треугольным основанием. "
        f"Толщина боковых панелей {t} мм, отложенная внутрь перпендикулярно плоскости каждой грани. "
        "Внутренние плоскости смежных панелей пересекаются до острого стыка. У ABC никакой "
        "стенки или горизонтального дна нет, края стенок срезаны в Z=0. "
        f"Только на панели {lab(sorted(window))} нужно треугольное вентиляционное окно. На внешней "
        "поверхности оно получается уменьшением треугольника этой панели вдвое относительно её "
        "центроида. Прорежь только эту стенку перпендикулярно её плоскости, кромки у всех панелей "
        "прямые. Подай единую полую деталь в системе трёх базовых меток."
    )
    return Case(
        2,
        "Гранёный плафон по обмерам наружных панелей",
        prompt,
        model(pts, faces, window, t),
        model(pts, faces, window, t, True),
        3,
    )
