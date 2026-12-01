"""Two sequential saw setups for dissimilar extrusions with matching, oblique cut ends."""

import json
from functools import lru_cache
from random import Random

from ..case import Case
from ..vectors import add, cross, dot, scale, sub, unit


def js(obj):
    return json.dumps(obj, separators=(",", ":"))


def rnd(v):
    return [round(x, 8) for x in v]


def frame(x, y, z, o):
    return js([rnd(col) for col in zip(x, y, z, o)] + [[0, 0, 0, 1]])


def cut_box(normal, point, zlo, zhi):
    x = unit(cross((0, 0, 1), normal))
    y = cross(normal, x)
    return (
        f"multmatrix({frame(x, y, normal, point)}) "
        f"translate([-200,-200,{zlo:.9f}]) cube([400,400,{zhi - zlo:.9f}]);"
    )


def profile_frame(direction):
    d = unit(direction)
    horizontal = unit(cross((0, 0, 1), d))
    return horizontal, cross(d, horizontal), d


def attempt(rng):
    sx = rng.choice((-1, 1))
    sz = rng.choice((-1, 1))
    da = (rng.randint(9, 12), sx * rng.randint(2, 4), sz * rng.randint(1, 2))
    db = (rng.randint(9, 12), -sx * rng.randint(2, 4), -sz * rng.randint(1, 2))
    axes = (profile_frame(da), profile_frame(db))
    J = (rng.randint(-2, 2), rng.randint(-2, 2), rng.randint(18, 20))
    b = rng.choice((-0.47, -0.38, 0.32, 0.44))
    c = rng.choice((-0.58, -0.45, 0.47, 0.56))
    normal = unit((1, -b, -c))
    w, v = rng.randint(8, 11), rng.randint(7, 9)
    # A keyed extrusion with two distinct shoulders, defined here on the common cut plane.
    contour = [
        (-w, -v),
        (w - 2, -v),
        (w - 2, -v + 4),
        (w, -v + 4),
        (w, 1),
        (w - 4, 1),
        (w - 4, v),
        (-w + 2, v),
        (-w + 2, 3),
        (-w, 3),
    ]
    points = [add(J, (b * y + c * z, y, z)) for y, z in contour]
    across = unit(cross(axes[0][2], axes[1][2]))
    labels = sorted(dot(across, p) for p in points)
    if min(v - u for u, v in zip(labels, labels[1:])) < 0.12:
        return None
    block_lo = (-rng.randint(31, 34), -31, 0)
    block_hi = (rng.randint(31, 34), 31, 39)
    floor = rng.randint(3, 5)
    kerf = rng.choice((1.4, 1.6, 1.8))
    over = rng.choice((3, 3.5, 4))
    origins = []
    profiles = []
    for i, (x, y, d) in enumerate(axes):
        origin = add(J, scale(d, (-1 if i == 0 else 1) * rng.randint(42, 48)))
        origins.append(origin)
        coords = [(dot(sub(p, origin), x), dot(sub(p, origin), y)) for p in points]
        profiles.append(coords)
        end = block_lo[0] if i == 0 else block_hi[0]
        for q in points:
            tip = add(q, scale(d, (end - q[0]) / d[0]))
            if not (block_lo[1] + 2 < tip[1] < block_hi[1] - 2 and floor + 1 < tip[2] < block_hi[2] - 2):
                return None
    # Store the original inspection order, with neither common row labels nor traversal handedness.
    tables = []
    for origin, direction, coords in zip(origins, (da, db), profiles):
        turn = rng.randrange(len(coords))
        ordered = coords[turn:] + coords[:turn]
        if rng.randrange(2):
            ordered = ordered[::-1]
        tables.append(dict(O=rnd(origin), d=direction, uv=[rnd(pt) for pt in ordered]))
    data = dict(
        lower=block_lo, upper=block_hi, A=tables[0], B=tables[1], overrun=over, kerf=kerf, floor=floor
    )

    def scad(kind):
        operations = []
        stock = f"translate({js(block_lo)}) cube({js(sub(block_hi, block_lo))});"
        for i, (x, y, d) in enumerate(axes):
            shape = profiles[0] if kind == "copied_profile" and i == 1 else profiles[i]
            matrix = frame(x, y, d, sub(origins[i], scale(d, 100)))
            tube = (
                f"multmatrix({matrix}) linear_extrude(height=200) polygon({js([rnd(pt) for pt in shape])});"
            )
            limit = add(J, scale(normal, over if i == 0 else -over))
            half = cut_box(normal, limit, -200, 0) if i == 0 else cut_box(normal, limit, 0, 200)
            operations.append(f"intersection() {{ {tube} {half} }}")
        n = unit(add(axes[0][2], axes[1][2])) if kind == "equal_mitre" else normal
        blade = cut_box(n, J, -kerf / 2, kerf / 2)
        operations.append(f"intersection() {{ {blade} translate([-200,-200,{floor}]) cube(400); }}")
        return "difference() {\n  " + stock + "\n  " + "\n  ".join(operations) + "\n}\n"

    return data, scad("true"), scad("equal_mitre"), scad("copied_profile")


@lru_cache(maxsize=64)
def design(seed):
    for label in (str(seed), "certified-backup"):
        rng = Random("fabrication-skew-trim-guide-v1/" + label)
        for _ in range(80):
            found = attempt(rng)
            if found is not None:
                return found
    raise RuntimeError("No usable profile pair")


def case(seed: int) -> Case:
    data, reference, mutant, _ = design(seed)
    prompt = """Изготовь настольную направляющую для последовательной подрезки двух разных фасонных реек. Реечные профили A и B прямые и постоянны по своей длине. После чистового косого распила их торцы должны прилегать друг к другу всей площадью. В координатах оснастки оба профиля занимают свои измеренные положения. Между установками меняют только заготовку. Плоскость пилы одна и та же.

Для каждой рейки измерили нормальное сечение. В таблице O — мировой центр системы обмера, d — продольное направление с положительным X. Плоскость обмера проходит через O и перпендикулярна d. Её положительная горизонтальная ось u направлена вдоль (+Z)×d. Положительная ось v направлена вдоль d×u. Сечения uv перечисляют вершины границы сплошного профиля в миллиметрах по этим единичным осям от O. Каждая таблица обходит собственный периметр. Начала списков и направления обхода не привязаны друг к другу.

Метка A находится слева от стыка, B — справа. Проектное положение косого стыка задаётся полным совпадением контуров обоих профилей в общей секущей плоскости. Продольные рёбра продолжаются прямолинейно от своих обмерных сечений. Пила центрируется на этой плоскости. При сборке торцы доводят до неё продольным сдвигом каждой рейки с учётом половины пропила. Координаты округлены с погрешностью до 0,000001 мм.

Наружная заготовка направляющей — прямоугольный блок между противоположными углами lower и upper. Для каждой рейки в блоке оставляют собственное пустое проходное гнездо точной формы измеренного сплошного профиля. Гнездо A открыто со стороны меньших X и заходит за косой стык в сторону B на overrun. Гнездо B открыто со стороны больших X и заходит за стык в сторону A на ту же величину. Дно каждого гнезда параллельно стыку; overrun измеряется по нормали между плоскостями. Эти заходы принимают небольшой остаток припуска на грубо подрезанном торце. В зоне перекрытия оба положения заготовок должны иметь свободное место.

Между двумя параллельными направляющими поверхностями под пилу оставь паз толщины kerf, измеренной по нормали симметрично относительно стыка. Паз проходит поперёк всей ширины блока от верха до горизонтального уровня Z=floor. Материал опоры ниже этого уровня сохраняется. Представить нужно саму направляющую без реек и пилы. Все размеры — миллиметры.

Обмер
""" + js(data)
    return Case(7, "Направляющая подрезки двух фасонных реек", prompt, reference, mutant, 1.0)


def other_mutant(seed: int) -> str:
    return design(seed)[3]
