"""A dimensioned three-view manufacturing drawing.

Only the drawing and construction-family constraints enter the independent inverse
check. Original heights, edge labels and point correspondences are never exported.
"""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
import json
from random import Random
import re
import xml.etree.ElementTree as ET

from ..case import Case
from ..vectors import cross, dot, sub

N = 5


def idx(i, j):
    return 5 * j + i


def triangles():
    rows = []
    for j in range(4):
        for i in range(4):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i, j + 1), idx(i + 1, j + 1)
            rows.extend([(a, b, d), (a, d, c)] if (i + j) % 2 == 0 else [(a, b, c), (b, d, c)])
    return rows


def grid(h, p, q):
    return [(i * p, j * q, h[j * 5 + i]) for j in range(5) for i in range(5)]


def creases(h, p=1, q=1):
    vv = grid(h, p, q)
    adj = defaultdict(list)
    for a, b, c in triangles():
        for x, y, z in [(a, b, c), (b, c, a), (c, a, b)]:
            adj[tuple(sorted((x, y)))].append(z)
    result = []
    for (a, b), cc in adj.items():
        if (
            len(cc) == 1
            or dot(cross(sub(vv[b], vv[a]), sub(vv[cc[0]], vv[a])), sub(vv[cc[1]], vv[a])) != 0
        ):
            result.append((a, b))
    return result


def line_key(a, b):
    if a[0] == b[0]:
        return (None, a[0]), sorted((a[1], b[1]))
    m = F(b[1] - a[1], b[0] - a[0])
    return (m, a[1] - m * a[0]), sorted((a[0], b[0]))


def merge(ranges):
    acc = []
    for a, b in sorted(ranges):
        if a == b:
            continue
        if acc and a <= acc[-1][1]:
            acc[-1][1] = max(acc[-1][1], b)
        else:
            acc.append([a, b])
    return acc


def normalized(segments):
    by = defaultdict(list)
    for a, b in segments:
        if a != b:
            k, span = line_key(a, b)
            by[k].append(span)
    return {k: merge(v) for k, v in by.items()}


def excluding(spans, black):
    for a, b in spans:
        for c, d in black:
            if c >= b:
                break
            if d <= a:
                continue
            if c > a:
                yield [a, c]
            a = max(a, d)
        if b > a:
            yield [a, b]


def endpoints(k, span):
    m, b = k
    return tuple((b, x) if m is None else (x, m * x + b) for x in span)


def cleanup(visible, hidden):
    vis = normalized(visible)
    hid = normalized(hidden)
    vv = [endpoints(k, span) for k, spans in vis.items() for span in spans]
    hh = [endpoints(k, span) for k, spans in hid.items() for span in excluding(spans, vis.get(k, []))]
    return sorted(vv), sorted(hh)


def rect(x0, y0, x1, y1):
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return list(zip(pts, pts[1:] + pts[:1]))


def clip_rect(a, b, bounds):
    limits = [F(0), F(1)]
    for n, (lo, hi) in enumerate(bounds):
        delta = b[n] - a[n]
        if delta == 0:
            if not lo <= a[n] <= hi:
                return None
        else:
            small, large = sorted((F(lo - a[n], delta), F(hi - a[n], delta)))
            limits = [max(limits[0], small), min(limits[1], large)]
    return limits if limits[0] < limits[1] else None


def views(h, p, q, port):
    W, D = 4 * p, 4 * q
    H = h[0]
    vv = grid(h, p, q)
    edges = creases(h, p, q)
    x0, z0, x1, z1, w, hole_h = port
    projections = [lambda p: (p[0], p[1]), lambda p: (p[0], p[2]), lambda p: (p[1], p[2])]
    rows = []
    for view, project in enumerate(projections):
        vis = rect(0, 0, W, D) if view == 0 else rect(0, 0, W if view == 1 else D, H)
        hid = []
        for i, j in edges:
            (vis if view == 0 else hid).append((project(vv[i]), project(vv[j])))
        # Rails through the lower solid. The side/top views see an intact front
        # skin. A front ray sees a point of a rail exactly while its projection
        # is still inside the near opening, by convexity of the swept box.
        near = [(x0 + u, 0, z0 + v) for u, v in [(0, 0), (w, 0), (w, hole_h), (0, hole_h)]]
        far = [(x1 + u, D, z1 + v) for u, v in [(0, 0), (w, 0), (w, hole_h), (0, hole_h)]]
        for poly, front in [(near, True), (far, False)]:
            for a, b in zip(poly, poly[1:] + poly[:1]):
                (vis if view == 1 and front else hid).append((project(a), project(b)))
        for aa, bb in zip(near, far):
            a, b = project(aa), project(bb)
            if view != 1:
                hid.append((a, b))
                continue
            kept = clip_rect(a, b, [(x0, x0 + w), (z0, z0 + hole_h)])
            if not kept:
                hid.append((a, b))
                continue

            def pos(t):
                return tuple(x + (y - x) * t for x, y in zip(a, b))

            lo, hi = kept
            vis.append((pos(lo), pos(hi)))
            hid.extend([(a, pos(lo)), (pos(hi), b)])
        rows.append(cleanup(vis, hid))
    return rows


def fmt(v):
    return str(int(v)) if v == int(v) else f"{float(v):.4f}".rstrip("0").rstrip(".")


def svg_sheet(rows):
    # Independent views share a scale bar; each origin is separately marked.
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="560" height="195" viewBox="0 0 560 195">',
        '<rect width="560" height="195" fill="white"/>',
    ]

    def txt(x, y, label, size=8):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-family="sans-serif">{label}</text>')

    for pane, ((v, h), title, axes) in enumerate(
        zip(rows, ["План · сверху", "Вид спереди", "Вид справа"], ["X / Y", "X / Z", "Y / Z"])
    ):
        ox = 22 + 181 * pane
        oy = 148
        txt(ox, 13, title, 10)
        for lines, style in [
            (h, 'stroke-width=".55" stroke-dasharray="2.8 1.5"'),
            (v, 'stroke-width="1.20"'),
        ]:
            marks = " ".join(
                f"M{fmt(ox + 2 * a[0])},{fmt(oy - 2 * a[1])}L{fmt(ox + 2 * b[0])},{fmt(oy - 2 * b[1])}"
                for a, b in lines
            )
            s.append(f'<path d="{marks}" fill="none" stroke="black" {style}/>')
        txt(ox - 4, oy + 10, "0")
        txt(ox + 79, oy + 11, axes, 8)
        s.append(
            f'<path d="M{ox},169h20m-20,-2v4m20,-4v4" fill="none" stroke="#575757" stroke-width=".7"/>'
        )
        txt(ox + 24, 172, "10 мм", 8)
    txt(22, 189, "М  ·  сплошная — видимое ребро, штриховая — скрытое. Все три вида в одном масштабе.", 8)
    return "\n".join(s + ["</svg>"])


def _extract(svg):
    # Read only drawable lines, printed origins, scale bars and pen conventions.
    e = ET.fromstring(svg)
    elements = list(e)
    results = []
    for t in [q for q in elements if q.tag.endswith("text") and q.text == "0"]:
        ox = float(t.get("x")) + 4
        oy = float(t.get("y")) - 10
        bars = [
            q for q in elements if q.get("stroke") == "#575757" and q.get("d").startswith(f"M{int(ox)},")
        ]
        assert len(bars) == 1
        scale = float(re.search(r"h([\d.]+)", bars[0].get("d")).group(1)) / 10
        ink = [[], []]
        for node in elements:
            if node.get("stroke") != "black":
                continue
            hidden = int("stroke-dasharray" in node.attrib)
            for x, y, X, Y in re.findall(r"M([.\d-]+),([.\d-]+)L([.\d-]+),([.\d-]+)", node.get("d")):
                x, y, X, Y = map(float, (x, y, X, Y))
                if not (ox - 0.01 <= x < ox + 165 and ox - 0.01 <= X < ox + 165):
                    continue

                def coord(a, b):
                    # Portal rails may break at fractional coordinates.
                    return (F(str(round((a - ox) / scale, 4))), F(str(round((oy - b) / scale, 4))))

                ink[hidden].append((coord(x, y), coord(X, Y)))
        results.append(ink)
    return results


def _covers(index, a, b):
    if a == b:
        return True
    k, (lo, hi) = line_key(a, b)
    return any(x <= lo <= hi <= y for x, y in index.get(k, ()))


def reconstruct(svg, levels):
    # Recover dimension and topology from the printed plan and two elevations.
    plan, front, side = _extract(svg)
    pi = normalized(plan[0])
    W = max(pt[0] for line in plan[0] for pt in line)
    D = max(pt[1] for line in plan[0] for pt in line)
    H = max(pt[1] for line in front[0] for pt in line)
    p, q = W / 4, D / 4

    def ink(v):
        return normalized(v[0] + v[1])

    fi, si = ink(front), ink(side)
    uv = [(i * p, j * q) for j in range(5) for i in range(5)]
    edges = [
        (i, j)
        for i in range(25)
        for j in range(i + 1, 25)
        if max(abs(i % 5 - j % 5), abs(i // 5 - j // 5)) == 1 and _covers(pi, uv[i], uv[j])
    ]
    # Constraint propagation and complete search of the nine catalogue heights.
    # Each visible plan edge must project to continuously inked segments in
    # both elevations. This is a necessary condition, so one survivor proves
    # uniqueness even without using hidden/visible classifications here.
    fixed = {i: H for i in range(25) if i % 5 in (0, 4) or i // 5 in (0, 4)}
    choices = {i: [H] if i in fixed else list(levels) for i in range(25)}
    tables = {}
    for i, j in edges:
        tables[i, j] = {
            (a, b)
            for a in choices[i]
            for b in choices[j]
            if _covers(fi, (uv[i][0], a), (uv[j][0], b)) and _covers(si, (uv[i][1], a), (uv[j][1], b))
        }
    solutions = []

    def visit(assigned):
        if len(solutions) > 1:
            return
        options = {}
        for i in range(25):
            if i in assigned:
                continue
            valid = [
                v
                for v in levels
                if all(
                    (v, assigned[k]) in table
                    for (j, k), table in tables.items()
                    if j == i and k in assigned
                )
                and all(
                    (assigned[k], v) in table
                    for (k, j), table in tables.items()
                    if j == i and k in assigned
                )
            ]
            if not valid:
                return
            options[i] = valid
        if not options:
            if all((assigned[i], assigned[j]) in t for (i, j), t in tables.items()):
                solutions.append(tuple(assigned[i] for i in range(25)))
            return
        i = min(options, key=lambda j: len(options[j]))
        for v in options[i]:
            visit({**assigned, i: v})

    visit(fixed)

    # Identify the two equal rectangular end apertures directly on the front
    # drawing. The solid outline is the near end and the dashed one the far end.
    # Exterior dimensions plus the height gap implied by the catalogue give a
    # clear vertical band containing only the broached tunnel.
    def apertures(pens, style):
        horizontal = [
            (min(a[0], b[0]), max(a[0], b[0]), a[1])
            for a, b in pens[style]
            if a[1] == b[1] and 0 < a[1] < min(levels) and a[0] != b[0]
        ]
        vertical = [
            (a[0], min(a[1], b[1]), max(a[1], b[1]))
            for a, b in pens[style]
            if a[0] == b[0] and a[1] != b[1]
        ]
        out = []
        for xl, xr, z in horizontal:
            for ll, rr, top in horizontal:
                if (ll, rr) != (xl, xr) or top <= z:
                    continue
                if all(
                    any(x == edge and bottom <= z and ceil >= top for x, bottom, ceil in vertical)
                    for edge in [xl, xr]
                ):
                    out.append((xl, z, xr - xl, top - z))
        return out

    near = apertures(front, 0)
    far = apertures(front, 1)
    if len(near) != 1 or len(far) != 1 or near[0][2:] != far[0][2:]:
        return [], None
    return solutions, tuple(int(x) for x in (*near[0][:2], *far[0][:2], *near[0][2:]))


def scad(h, p, q, port):
    vv = grid(h, p, q)
    rr = triangles()
    vv += [(x, y, 0) for x, y, z in vv]
    faces = [list(reversed(t)) for t in rr] + [[a + 25, b + 25, c + 25] for a, b, c in rr]
    boundary = (
        list(range(5))
        + [idx(4, j) for j in range(1, 5)]
        + [idx(i, 4) for i in range(3, -1, -1)]
        + [idx(0, j) for j in range(3, 0, -1)]
    )
    for a, b in zip(boundary, boundary[1:] + boundary[:1]):
        faces.append([a + 25, a, b, b + 25])
    pack = lambda v: json.dumps(v, separators=(",", ":"))
    x, z, X, Z, w, hw = port
    return f"""difference() {{
  polyhedron(points={pack(vv)},faces={pack(faces)},convexity=10);
  multmatrix([[1,{X - x}/{4 * q},0,0],[0,1,0,0],[0,{Z - z}/{4 * q},1,0],[0,0,0,1]])
    translate([{x},-1,{z}]) cube([{w},{4 * q + 2},{hw}]);
}}
"""


def reflect(h):
    return tuple(h[5 * (4 - j) + i] for j in range(5) for i in range(5))


@lru_cache(maxsize=24)
def drawing(seed):
    rng = Random(f"faceted-shop-sheet:{seed}")
    p, q = rng.choice([10, 11, 12, 13, 14]), rng.choice([9, 10, 11, 12])
    low, step = rng.choice([16, 17, 18]), rng.choice([3, 4])
    levels = tuple(low + k * step for k in range(4))
    H = levels[-1] + rng.choice([5, 7])
    generic = tuple(99 if i % 5 in (0, 4) or i // 5 in (0, 4) else 1009 ** (i + 1) for i in range(25))
    canonical = set(creases(generic))
    w, hole_h = rng.choice([4, 5, 6]), rng.choice([3, 4])
    x0 = rng.choice([5, 7, 9])
    x1 = 4 * p - rng.choice([8, 10, 12]) - w
    if rng.randrange(2):
        x0, x1 = x1, x0
    z0, z1 = (3, rng.choice([8, 9, 10]))
    if rng.randrange(2):
        z0, z1 = z1, z0
    port = (x0, z0, x1, z1, w, hole_h)
    for attempt in range(8001):
        if attempt < 8000:
            h = tuple(H if i % 5 in (0, 4) or i // 5 in (0, 4) else rng.choice(levels) for i in range(25))
        else:
            # Certified in all four catalogue-to-rim spacing combinations.
            # Also check the emitted sheet below, like every sampled candidate.
            fallback = iter([3, 1, 2, 0, 1, 3, 3, 2, 0])
            h = tuple(
                H if i % 5 in (0, 4) or i // 5 in (0, 4) else levels[next(fallback)] for i in range(25)
            )
        if len(set(h)) < 5 or set(creases(h)) != canonical or h == reflect(h):
            continue
        original = views(h, p, q, port)
        mirrored = views(reflect(h), p, q, port)
        if original[:2] != mirrored[:2] or original[2] == mirrored[2]:
            continue
        svg = svg_sheet(original)
        solutions, decoded_port = reconstruct(svg, levels)
        if solutions == [h] and decoded_port == port:
            return dict(seed=seed, p=p, q=q, levels=levels, h=h, port=port, svg=svg, attempt=attempt)
    raise ValueError("unique family member unavailable")


def mould_insert(seed):
    g = drawing(seed)
    h = g["h"]
    p = g["p"]
    q = g["q"]
    port = g["port"]
    levels = ", ".join(str(v) for v in g["levels"])
    prompt = f"""По рабочему чертежу изготовь гранёную вставку пресс-формы с нижним сквозным шпоночным каналом. Три ортогональных вида в одном масштабе приведены в SVG ниже. На каждом отсчёт от нижнего левого нуля; после него вправо и вверх идут оси, подписанные внизу данного вида. Сверху смотрят в направлении −Z; спереди — в +Y; справа — в −X. Штриховая линия — скрытое ребро. Совпадающие проекции рёбер чертятся один раз, видимое перекрывает скрытое. Полосы и серые деления под видами в геометрию детали не входят.

Низ и вертикальные наружные стороны прямоугольной вставки плоские. По верхнему периметру высота постоянна. На рабочей поверхности узлы образуют регулярную сетку 5×5. Девять внутренних узлов могут находиться на любой из четырёх высот Z = {levels} мм, независимо друг от друга. Между показанными рёбрами — плоские грани; все настоящие изломы показаны сплошной линией на плане. Там, где поверхность целиком лежит в одной плоскости, технологическая диагональ не образует ребра.

Ниже рабочей поверхности один прямой косой канал, открытый через передний и задний торцы Y=0 и Y=глубина детали. Обе торцевые прорези — одинаковые прямоугольники со сторонами вдоль X,Z. Канал образован параллельным переносом передней прорези к задней, все четыре его стенки плоские. Других полостей нет. Размеры сними по масштабным линейкам; положения основных вершин даны целым числом миллиметров.
{g["svg"]}"""
    return Case(
        1, "Гранёная вставка по трём видам", prompt, scad(h, p, q, port), scad(reflect(h), p, q, port), 2
    )
