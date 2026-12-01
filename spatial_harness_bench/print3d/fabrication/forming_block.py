"""Convex forming mandrel with compound breaks and a doubled corner lock."""

from itertools import combinations
from math import atan2, sqrt
from random import Random

from ..case import Case
from ..parts.folds import rot
from ..parts.tooling import poly
from ..vectors import add, cross, dot, scale, sub, unit


def _intersections(planes):
    vertices = []
    for (a, x), (b, y), (c, z) in combinations(planes, 3):
        bc = cross(b, c)
        det = dot(a, bc)
        if abs(det) < 1e-9:
            continue
        p = scale(add(add(scale(bc, x), scale(cross(c, a), y)), scale(cross(a, b), z)), 1 / det)
        if any(dot(n, p) > h + 1e-7 for n, h in planes):
            continue
        if not any(dot(sub(p, q), sub(p, q)) < 1e-12 for q in vertices):
            vertices.append(p)
    faces = []
    for n, h in planes:
        indices = [i for i, p in enumerate(vertices) if abs(dot(n, p) - h) < 1e-6]
        if len(indices) < 3:
            continue
        c = scale(tuple(map(sum, zip(*(vertices[i] for i in indices)))), 1 / len(indices))
        u = unit(sub(vertices[indices[0]], c))
        v = cross(n, u)
        face = sorted(
            indices, key=lambda i: atan2(dot(sub(vertices[i], c), v), dot(sub(vertices[i], c), u))
        )
        if not any(set(f) == set(face) for f in faces):
            faces.append(face)
    return vertices, faces


def _clip(planes):
    v, f = _intersections(planes)
    if len(v) < 4:
        raise ValueError("empty forming volume")
    return poly(v, f)


def _spec(seed):
    r = Random(f"compound-fold-former:{int(seed)}")
    corners = [(-31, -22), (31, -20), (28, 23), (-27, 25)]
    base = [(x + r.randint(-1, 1), y + r.randint(-1, 1), 0) for x, y in corners]
    folds = [
        (-r.choice([96, 100, 103]), -r.choice([18, 23, 27]), *vals)
        for vals in [
            (r.randint(9, 11), r.randint(15, 17)),
            (r.randint(15, 17), r.randint(9, 11)),
            (r.randint(10, 12), r.randint(15, 17)),
            (r.randint(14, 16), r.randint(9, 11)),
        ]
    ]
    top = [r.randint(28, 30), r.randint(30, 32), r.randint(25, 27)]
    return base, folds, top, r.choice([1.2, 1.4, 1.6]), r.choice([4, 4.5, 5]), r.randrange(4)


def _planes(spec, flatten=False):
    base, folds, top, t, width, target = spec
    surfaces = []
    for j, (a, first) in enumerate(zip(base, folds)):
        b = base[(j + 1) % 4]
        u = unit(sub(b, a))
        out = cross(u, (0, 0, 1))
        phi, psi, h0, h1 = first
        up = sub(rot(add(a, out), (a, b), phi), a)
        n = unit(cross(u, up))
        surfaces.append((n, dot(n, a)))
        if flatten:
            h0 = h1 = (h0 + h1) / 2
        c, d = add(a, scale(up, h0)), add(b, scale(up, h1))
        n2 = unit(sub(rot(add(c, n), (c, d), psi), c))
        surfaces.append((n2, dot(n2, c)))
    cut = (-(top[1] - top[0]) / 20, -(top[2] - top[0]) / 20, 1)
    body = [(n, h - t) for n, h in surfaces] + [((0, 0, -1), 0), (cut, top[0])]
    n, h = surfaces[2 * target + 1]
    adjacent = (target + 1) % 4
    strip = [(scale(n, -1), 2 * t - h), (n, h + 3), ((0, 0, 1), 90), ((0, 0, -1), 15)]
    for k, (a, b) in enumerate(surfaces):
        proj = sub(a, scale(n, dot(n, a)))
        mag = sqrt(dot(proj, proj))
        if mag < 1e-8:
            continue
        bound = b - dot(n, a) * h
        strip.append((scale(proj, 1 / mag), bound / mag))
        if k == 2 * adjacent + 1:
            strip.append((scale(proj, -1 / mag), width - bound / mag))
    return body, strip


def _scad(spec, flatten=False, plain=False):
    solid, strip = _planes(spec, flatten)
    main = _clip(solid)
    return main if plain else "difference(){" + main + _clip(strip) + "}"


def case(seed: int) -> Case:
    spec = _spec(seed)
    base, folds, top, t, width, j = spec
    names = ["AB", "BC", "CD", "DA"]
    schedules = "\n".join(
        f"{name}: {phi}°, ({h0},{h1}) мм, {psi}°." for name, (phi, psi, h0, h1) in zip(names, folds)
    )
    text = f"""Изготовь сплошную формующую оправку для четырёхстенного перехода вентиляционной решётки. Сначала листовые грани получают два сгиба по разметке, затем соседние грани подрезают до их настоящих пересечений. Один угловой фальц лежит внутрь вторым слоем. Оправка заполняет внутреннюю форму снизу до косого среза, оставляя место под оба слоя в этом углу. Печатать нужно только оправку.

База на Z=0 в системе принтера. Вершины A,B,C,D по обходу: {[p[:2] for p in base]} (X,Y). Для каждой стороны направленная ось идёт по буквам AB, BC, CD, DA. До гибки развёрнутая наружная поверхность её заготовки лежит на Z=0 и продолжается наружу от базового четырёхугольника. Первая ось сгиба — сама сторона. Угол поворота наружной части измерен от развёртки по правилу правой руки вокруг направленной оси. После первого поворота часть наружной плоскости от базовой стороны до следующего сгиба образует нижнюю грань.

В развёртке от начала и от конца базовой стороны отложи соответственно h0 и h1 в той же плоскости строго наружу по перпендикуляру к стороне. Направленная вторая ось соединяет полученные две метки в порядке от начала к концу. После первого сгиба эта ось уже переместилась вместе с листом. Внешнюю часть за этой осью поверни ещё на заданный второй угол вокруг её фактического положения. Ведомость в порядке «первый угол, (h0,h1), второй угол»:
{schedules}

Восемь полученных плоскостей — наружные плоскости нижних и верхних граней. Грани продолжают до острого пересечения с соседями: полный наружный переход ограничен пересечением всех восьми внутренних полупространств, содержащих центр основания при Z=0. Внутренняя поверхность одного слоя толщины {t} мм отстоит от соответствующей наружной плоскости строго по её нормали. Тело однослойной оправки ограничено всеми восемью смещёнными внутрь плоскостями. Опорное дно остаётся при Z=0, верх срезан плоскостью через точки (0,0,{top[0]}), (20,0,{top[1]}), (0,20,{top[2]}). По дну и по плоскости среза толщину листа не вычитай.

На верхней грани {names[j]} у стыка с верхней гранью {names[(j + 1) % 4]} лежит фальц. Берётся полоса на наружной плоскости верхней {names[j]} с её внутренней стороны от линии пересечения этих двух НАРУЖНЫХ верхних плоскостей. Ширина полосы {width} мм измерена в истинной плоскости верхней {names[j]} по перпендикуляру к линии стыка. Полосу обрежь по остальным наружным боковым полупространствам, включая нижнюю плоскость своей стороны. Для торцевания полосу предварительно считай продолженной до пересечения с боковыми плоскостями без ограничения по высоте. Под каждой её точкой толщину металла доведи от одного до двух слоёв, откладывая внутрь перпендикулярно верхней {names[j]}. Иными словами, свободное место под второй слой получается между одним и двумя значениями толщины под этой полосой. Вырежи его из оправки. Тот же косой верх и горизонтальное дно ограничивают всё изделие. Других канавок, припусков и скруглений нет."""
    return Case(
        5,
        "Формующая оправка перехода с двойным угловым фальцем",
        text,
        _scad(spec),
        _scad(spec, flatten=True),
        1.0,
    )


def other_mutant(seed: int) -> str:
    return _scad(_spec(seed), plain=True)
