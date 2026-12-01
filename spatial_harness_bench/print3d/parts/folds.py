"""Reconstruct a folding tool and an inspection block from their workshop drawings."""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, product, combinations
import json
import math
from random import Random

from ..case import Case
from ..vectors import add, cross, dot, scale, sub, unit


def pack(v):
    return json.dumps(v, separators=(",", ":"))


def pairs(v):
    return list(zip(v, v[1:] + v[:1]))


def fmt(v):
    return str(int(v)) if v == int(v) else f"{v:.4f}".rstrip("0").rstrip(".")


def rot(p, hinge, angle):
    o, b = hinge
    t = unit(sub(b, o))
    u = sub(p, o)
    c = math.cos(math.radians(angle))
    s = math.sin(math.radians(angle))
    return add(o, add(add(scale(u, c), scale(cross(t, u), s)), scale(t, dot(t, u) * (1 - c))))


def square_prism(points, z0, z1):
    return [[(x, y, z) for x, y in points] for z in (z0, z1)]


def prism_faces(n):
    return (
        [[0, j + 1, j + 2] for j in range(n - 2)]
        + [[n, n + j + 2, n + j + 1] for j in range(n - 2)]
        + [t for j in range(n) for t in ([j, j + n, n + (j + 1) % n], [j, n + (j + 1) % n, (j + 1) % n])]
    )


def _fold_data(seed):
    r = Random(f"double-fold-jig:{seed}")
    Y = r.choice([16, 17, 18])
    z = r.choice([48, 50, 52])
    h1 = [r.choice([-11, -9, -7]), r.choice([-1, 1, 3])]
    h2 = [r.choice([19, 21, 23]), r.choice([11, 13, 15])]
    angles = [r.choice([32, 37, 42]), r.choice([83, 88, 93])]
    tip = r.choice([40, 42, 44])
    xmin = -28
    pad = 2
    leaves = [
        [(xmin, -Y), (h1[0] - pad, -Y), (h1[1] - pad, Y), (xmin, Y)],
        [(h1[0] + pad, -Y), (h2[0] - pad, -Y), (h2[1] - pad, Y), (h1[1] + pad, Y)],
        [(h2[0] + pad, -Y), (tip, -Y), (tip, Y), (h2[1] + pad, Y)],
    ]
    notch = [(tip - 10, -6), (tip - 3, -8), (tip - 2, 1), (tip - 7, 5)]
    foot = [(3, -5), (8, -5), (8, 1), (3, 1)]
    d = r.choice([3, 4, 5])
    plates = [(j, square_prism(g, -0.5, 0.5)) for j, g in enumerate(leaves)]
    plates += [(1, square_prism(foot, -3.5, -0.5)), (2, square_prism(notch, 0.5, 0.5 + d))]
    hinges = [[(a, -Y, 0), (b, Y, 0)] for a, b in (h1, h2)]
    return dict(
        Y=Y,
        z=z,
        h1=h1,
        h2=h2,
        angles=angles,
        tip=tip,
        notch=notch,
        foot=foot,
        d=d,
        plates=plates,
        hinges=hinges,
        stock=(-27, tip + 1, -Y + 2, Y - 2, z + 6),
    )


def _fold_shapes(c, wrong=False, make=None):
    h1, h2 = c["hinges"]
    a, b = c["angles"]
    lift = (0, 0, c["z"])
    if make is None:

        def make(p, leaf, stage):
            if not leaf:
                return p
            first = rot(p, h1, a)
            if leaf != 2 or stage == 1:
                return first
            if wrong:
                return rot(first, h2, b)
            axis = [rot(v, h1, a) for v in h2]
            return rot(first, axis, b)

    result = []
    for stage in (1, 2):
        for k, (leaf, prism) in enumerate(c["plates"]):
            if stage == 2 and leaf < 2:
                continue
            result.append((stage, k, [add(make(p, leaf, stage), lift) for row in prism for p in row]))
    return result


def _fold_model(c, wrong):
    shapes = _fold_shapes(c, wrong)
    bounds = c["stock"]
    xl, xr, yl, yr, z = bounds
    verts = [[[round(t, 9) for t in p] for p in verts] for _, _, verts in shapes]
    return f"""faces={pack(prism_faces(4))};
shoes={pack(verts)};
module body(v) {{ polyhedron(points=v,faces=faces,convexity=4); }}
difference() {{
  translate([{xl},{yl},0]) cube([{xr - xl},{yr - yl},{z}]);
  for(v=shoes) hull() {{
    body(v);
    translate([0,0,180]) body(v);
  }}
}}
"""


def fold_case(seed):
    c = _fold_data(seed)
    y = c["Y"]
    t = c["tip"]
    x0, x1, y0, y1, top = c["stock"]
    a, b = c["angles"]
    d = c["d"]
    prompt = f"""Изготовь сменную опору для двух последовательных установок шарнирного сборочного шаблона. Обе установки выполняются в одном гнезде. Перед сменой положения шаблон целиком поднимают и переставляют; складывание происходит вне опоры. Нужна наиболее полная опора, допускающая оба вертикальных опускания сверху до заданного положения. Заготовка X от {x0} до {x1}, Y от {y0} до {y1}, Z от 0 до {top}. В каждой вертикальной колонке оставляют весь материал ниже самого низкого места шаблона в любом из двух установов. Там, где ничто не проходит, сохраняется вся высота заготовки. Координаты и размеры в мм.

Рабочий чертёж развёртки — вид с лицевой стороны A, +X вправо, +Y вверх. При раскладке середина всех накладок находится на Z={c["z"]}, сторона A смотрит в +Z, B — в −Z. Геометрия всего, что может войти в гнездо, — три плоские жёсткие накладки толщиной 1 и две бобышки. Рамка и торцевые шарниры проходят вне гнезда. На каждой из двух крайних линий Y приведены X внешних краёв и осей:
Y=−{y}: левый край −28, ось I {c["h1"][0]}, ось II {c["h2"][0]}, правый край {t}.
Y=+{y}: левый край −28, ось I {c["h1"][1]}, ось II {c["h2"][1]}, правый край {t}.
Между этими линиями края и оси прямолинейны. Оси проходят через срединную плоскость. По обе стороны каждой оси оставлен свободный зазор по 2 мм, отмеренных по X на каждой строке Y; накладки кончаются у краёв зазора. Вся указанная ширина по Y участвует. Левая накладка закреплена в позиции чертежа.

У средней накладки на стороне B выступает прямоугольная бобышка на 3 мм от поверхности; её основание в развёртке X=3…8, Y=−5…1. У правой накладки на стороне A выступает на {d} мм четырёхугольная бобышка с вершинами основания (X,Y) по контуру {c["notch"]}. Стенки обеих нормальны к своей накладке. Плоские крышки параллельны основаниям.

Оси направлены от Y=−{y} к Y=+{y}. Углы положительны по правилу правой руки вокруг направленной оси. Установ 1: средняя и правая накладки вместе повёрнуты на +{a}° вокруг I. Установ 2: средняя остаётся на месте, а правая поворачивается ещё на +{b}° вокруг материальной оси II в её новом положении. Точки X,Y,Z закрепления левой накладки в обоих установах одни и те же. В плане некоторые рабочие поверхности перекрываются: опору ограничивает первая поверхность, встреченная снизу. Моделируй только готовую опору."""
    return Case(
        3,
        "Двухустановочная опора складного шаблона",
        prompt,
        _fold_model(c, False),
        _fold_model(c, True),
        4,
    )


PORTS = tuple(product((0, 1), repeat=2))
P4 = tuple(permutations(range(4)))


def _passage_data(r):
    yy = [0]
    for _ in range(3):
        yy.append(yy[-1] + r.choice([16, 18, 21, 23]))
    stations = []
    for y in yy:
        xl, zl, d = r.choice([8, 10, 12]), r.choice([7, 9, 11]), r.choice([21, 23, 25])
        wx = [r.choice([3, 4]), r.choice([5, 6])]
        hz = [r.choice([3, 4]), r.choice([4, 5])]
        # All four local rectangles differ; centre spacing is square (the
        # intermediate pair coincides on the 45° view of its centre lines).
        if hz[0] == hz[1]:
            hz[1] += 1
        if r.randrange(2):
            wx.reverse()
        if r.randrange(2):
            hz.reverse()
        ports = [(xl + i * d, zl + j * d, wx[i], hz[j]) for i, j in PORTS]
        stations.append((y, ports))
    return stations


def _span(a, b):
    """Closed time interval when the linear quantity reaches a nonnegative value."""
    if a == b == 0:
        return (F(2), F(-1))
    if a >= 0 and b >= 0:
        return (F(0), F(1))
    if a < 0 and b < 0:
        return (F(2), F(-1))
    zero = F(-a, b - a)
    return (zero, F(1)) if a < 0 else (F(0), zero)


def _legal(left, right, perm):
    # In every transverse section one of X/Z must give a separating web >= 1.
    for i, j in combinations(range(4), 2):
        feasible = []
        for axis in (0, 1):
            for flip in (-1, 1):
                values = []
                for a, b in [(left[i], left[j]), (right[perm[i]], right[perm[j]])]:
                    values.append(a[axis + 2] + b[axis + 2] + 2 - 2 * flip * (a[axis] - b[axis]))
                feasible.append(_span(*values))
        if max(v[0] for v in feasible) < min(v[1] for v in feasible):
            return False
    return True


def _ord(p, view):
    return p[view] if view < 2 else p[0] + p[1]


def _sig(a, b, perm):
    return tuple(
        tuple(sorted(set((_ord(a[i], k), _ord(b[j], k)) for i, j in enumerate(perm)))) for k in range(3)
    )


def _terminal(routes):
    result = tuple(range(4))
    for stage in routes:
        result = tuple(stage[q] for q in result)
    return result


@lru_cache(maxsize=32)
def channels(seed):
    r = Random(f"three-view-core:{seed}")
    stations = _passage_data(r)
    groups = []
    for (_, left), (_, right) in zip(stations, stations[1:]):
        by = defaultdict(list)
        for perm in P4:
            if _legal(left, right, perm):
                by[_sig(left, right, perm)].append(perm)
        local = [v for v in by.values() if len(v) == 2]
        if not local:
            raise AssertionError("no local drawing ambiguity")
        groups.append(local)
    designs = []
    for cases in product(*groups):
        by = defaultdict(list)
        for seq in product(*cases):
            by[_terminal(seq)].append(seq)
        for seqs in by.values():
            if len(seqs) == 1:
                sequence = seqs[0]
                # The genuine and alternate bodies have the same three traces
                # and pass exactly the same local manufacturing clearances.
                other = list(sequence)
                other[1] = next(q for q in cases[1] if q != sequence[1])
                designs.append((sequence, tuple(other)))
    seq, wrong = r.choice(designs)
    tags = list("ABCD")
    r.shuffle(tags)
    return dict(st=stations, route=seq, wrong=wrong, tags=tags)


def _channel_scad(st, route):
    allrings = []
    for port in range(4):
        rings = []
        for i, (y, ports) in enumerate(st):
            x, z, w, h = ports[port]
            ring = [
                (x + dx * w * 0.5, y, z + dz * h * 0.5) for dx, dz in [(-1, -1), (-1, 1), (1, 1), (1, -1)]
            ]
            rings.append(ring)
            if i < len(route):
                port = route[i][port]
        first = [(x, -1, z) for x, y, z in rings[0]]
        last = [(x, y + 1, z) for x, y, z in rings[-1]]
        allrings.append([first, *rings, last])
    return f"""cores={pack(allrings)};
module passage(rs) {{
  k=len(rs)-1; edges=[for(j=[0:k-1],i=[0:3])
    let(a=4*j+i,b=4*j+(i+1)%4) each [[a,a+4,b+4],[a,b+4,b]]];
  polyhedron(points=[for(r=rs,p=r) p],faces=concat([[0,1,2],[0,2,3]],edges,
    [[4*k+2,4*k+1,4*k],[4*k+3,4*k+2,4*k]]),convexity=10);
}}
difference() {{
  cube([48,{st[-1][0]},46]);
  for(shape=cores) passage(shape);
}}
"""


def _channel_drawing(c):
    st, route, tags = c["st"], c["route"], c["tags"]
    D = st[-1][0]
    final = [""] * 4
    for i, j in enumerate(_terminal(route)):
        final[j] = tags[i]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="250" viewBox="0 0 600 250">',
        '<rect width="600" height="250" fill="white"/>',
    ]

    def txt(x, y, t, size=9):
        parts.append(
            f'<text x="{fmt(x)}" y="{fmt(y)}" font-family="sans-serif" font-size="{size}">{t}</text>'
        )

    for view, title in enumerate(["План осей · Y,X", "Вид сбоку · Y,Z", "Косой вид осей · Y,S"]):
        ox = 18 + 197 * view
        oy = 119
        s = 1.8
        txt(ox, 16, title, 12)
        for k, (y, _) in enumerate(st):
            u = ox + y * s
            parts.append(
                f'<path d="M{fmt(u)},22V119" stroke="#aaa" stroke-width=".55" stroke-dasharray="5 2 1 2"/>'
            )
            txt(u - 1, 131, str(k), 8)
        # Millimetre scale ticks; stations are registered by their printed
        # numbers, never by line identifiers or object membership.
        parts.append(f'<path d="M{ox},119h{fmt(D * s)}" stroke="#555" stroke-width=".6"/>')
        for mm in (0, 10):
            parts.append(f'<path d="M{ox - 3},{fmt(oy - mm * s)}h6" stroke="#555" stroke-width=".7"/>')
            txt(ox - 14, oy - mm * s + 2, str(mm), 7)
        ink = []
        for span, ((y, a), (Y, b)) in enumerate(zip(st, st[1:])):
            sig = _sig(a, b, route[span])[view]
            for u, v in sig:
                scale = s if view < 2 else s / math.sqrt(2)
                ink.append(
                    f"M{fmt(ox + s * y)},{fmt(oy - scale * u)}L{fmt(ox + s * Y)},{fmt(oy - scale * v)}"
                )
        parts.append(f'<path d="{" ".join(ink)}" fill="none" stroke="#151515" stroke-width="1.1"/>')
    for side, (y, ports), order, origin in [("вход", st[0], tags, 25), ("выход", st[-1], final, 218)]:
        txt(origin, 152, "Маркировка · " + side, 10)
        parts.append(
            f'<rect x="{origin}" y="159" width="84" height="80.5" fill="none" stroke="#555" stroke-width=".6"/>'
        )
        for (x, z, w, h), tag in zip(ports, order):
            if side == "выход":
                x = 48 - x
            cx = origin + x * 1.75
            cy = 239.5 - z * 1.75
            parts.append(
                f'<rect x="{fmt(cx - w * 0.875)}" y="{fmt(cy - h * 0.875)}" width="{fmt(w * 1.75)}" height="{fmt(h * 1.75)}" fill="white" stroke="#333" stroke-width=".7"/>'
            )
            txt(cx + 6, cy + 2, tag, 8)
    txt(410, 169, "Центровые линии в трёх видах.", 9)
    txt(410, 185, "Сечения 0 → 3 вдоль +Y.", 9)
    txt(410, 201, "Торцы смотрят друг на друга.", 9)
    return "\n".join(parts + ["</svg>"])


def channel_case(seed):
    c = channels(seed)
    st = c["st"]
    rows = []
    for j, (y, ps) in enumerate(st):
        xlo, zlo = ps[0][:2]
        xhi, zhi = ps[3][:2]
        rows.append(
            f"{j} / {y} / {xlo},{xhi} / {zlo},{zhi} / {ps[0][2]},{ps[2][2]} / {ps[0][3]},{ps[1][3]}"
        )
    desc = "\n".join(rows)
    prompt = f"""Изготовь монолитную переходную колодку четырёх независимых пневмолиний. Габарит X=0…48, Y=0…{st[-1][0]}, Z=0…46 мм. На обоих торцах видны обозначения цепей. Порт A должен сообщаться только с A другого торца, B с B и т. д. Вид входа снят со стороны −Y (вправо +X), вид выхода с +Y (вправо −X); вверх на обоих +Z. Внутри соединений между цепями нет.

На каждой из четырёх плоскостей сечения, перпендикулярных Y, стоят четыре прямоугольника со сторонами вдоль X,Z: по одному в каждой комбинации двух абсцисс и двух высот. В таблице строки расположены по Y. Столбцы: номер / Y / меньший,больший X / меньший,больший Z / ширины по X в порядке меньший,больший X / размеры по Z в порядке меньший,больший Z.
{desc}

В каждом пролёте каждый прямоугольник соединён прямыми образующими ровно с одним прямоугольником следующего сечения. Левая нижняя вершина переходит в левую нижнюю и так далее в неподвижных осях X,Z; центр и оба размера меняются линейно по Y. Переходы сплошь пустотелые, весь материал за их пределами сохраняется. Прямоугольники разных каналов в каждом поперечном сечении разделяет перемычка: хотя бы в одном из направлений X или Z между крайними сторонами есть зазор не менее 1 мм.

На чертеже даны три наложенных на оси сечений продольных вида центровых линий. Вправо всегда +Y. Вертикальная координата первого вида X, второго Z, косого вида S=(X+Z)/√2. У каждого вида собственный нуль и масштаб, отмеченный делением 10 мм. Совпавшие в проекции линии изображены одним штрихом, пересечение проекций не является ответвлением. Соответствие в промежуточных сечениях восстанови по всем видам и маркировке двух торцов.
{_channel_drawing(c)}"""
    return Case(
        4,
        "Четырёхконтурный переход по монтажным видам",
        prompt,
        _channel_scad(st, c["route"]),
        _channel_scad(st, c["wrong"]),
        3,
    )
