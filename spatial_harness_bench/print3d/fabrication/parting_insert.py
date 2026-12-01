"""Lower mould insert for a casting held on a keyed side core."""

from math import atan2, degrees
from random import Random

from ..case import Case
from ..parts.tooling import convex, scad


def drawing(seed):
    rng = Random(f"parted-clevis:{seed}")
    center = (rng.randint(-3, 3), rng.randint(13, 16))
    rim = [(-12, -6), (-3, -10), (10, -7), (14, 1), (7, 9), (-5, 11), (-14, 3)]
    core = [(-5, -2), (-1, -5), (4, -3), (6, 0), (3, 4), (-2, 5), (-6, 1)]
    bands = [(-13, -7, -2, 1, 1.12), (-7, 5, 0, 0, 1.00), (5, 11, 2, -1, 1.21)]
    offset = rng.choice((-2, -1, 1, 2))
    rings = [
        [(round(center[0] + du + x * k, 3), round(center[1] + dz + z * k, 3)) for x, z in rim]
        for a, b, du, dz, k in bands
    ]
    bore = [(center[0] + x, center[1] + z) for x, z in core]
    collar = [(center[0] + offset + 1.55 * x, center[1] - 1 + 1.35 * z) for x, z in core]
    origin = (rng.randint(6, 15), rng.randint(-9, 8))
    bearing = rng.choice(((3, 4), (-4, 3), (4, -3), (-3, -4)))
    marks = (rng.randint(17, 21), rng.randint(20, 24), rng.randint(14, 17))
    return bands, rings, bore, collar, origin, bearing, marks


def prism(loop, lo, hi):
    return convex([(u, v, z) for v in (lo, hi) for u, z in loop])


def source(seed, *, handed=False, omit_release=False):
    bands, rings, bore, collar, origin, bearing, marks = drawing(seed)
    w, h = 30, 25

    def height(u, v):
        return marks[0] + (marks[1] - marks[0]) * u / 20 + (marks[2] - marks[0]) * v / 20

    blank = convex([(u, v, z) for u, v in [(-w, -h), (w, -h), (w, h), (-w, h)] for z in (0, height(u, v))])
    air = []
    for (ya, yb, du, dz, k), ring in zip(bands, rings):
        for i in range(len(ring)):
            j = (i + 1) % len(ring)
            wall = prism([ring[i], ring[j], bore[j], bore[i]], ya, yb)
            air.append(wall if omit_release else f"hull(){{{wall} translate([0,0,60]) {wall}}}")
    sign = -1 if handed else 1
    for start, end, section in ((-16, 14, bore), (14, 26, collar)):
        a, b = sorted((sign * start, sign * (end + 65)))
        air.append(prism(section, a, b))
    angle = degrees(atan2(bearing[1], bearing[0]))
    return (
        f"translate({scad([*origin, 0])}) rotate([0,0,{angle:.12f}]) difference(){{\n"
        + blank
        + "\n"
        + "\n".join(air)
        + "\n}\n"
    )


def case(seed: int) -> Case:
    bands, rings, bore, collar, origin, bearing, marks = drawing(seed)
    survey = chr(10).join(f"v={a}…{b}: {scad(loop)}" for (a, b, *rest), loop in zip(bands, rings))
    mark = [a + b for a, b in zip(origin, bearing)]
    prompt = f"""Изготовь нижний вкладыш разъёмной формы для литой петли. В петле есть сквозное фигурное окно. Сначала боковой стержень выходит из окна при неподвижной отливке. Затем выталкиватель поднимает отливку, а нижний вкладыш остаётся на столе. Требуется наибольший остаток заданной заготовки, обеспечивающий оба полных хода. Вся геометрия номинальная, технологический зазор уже учтён.

Система вкладыша u,v,z правая, z совпадает с мировой Z. Начало u,v в плане имеет мировые координаты {scad(origin)}. Положительное u смотрит на риску с мировыми координатами {scad(mark)}. Нижняя грань вкладыша горизонтальная при z=0, боковые грани вертикальны при u=−30,+30 и v=−25,+25. Верхняя плоскость разъёма проходит через три точки местного обмера (u,v,z): (0,0,{marks[0]}), (20,0,{marks[1]}), (0,20,{marks[2]}).

Петля в положении заливки состоит из трёх смежных по v призматических поясов. Торцы между поясами плоские, без плавного перехода. Ниже для каждого пояса даны границы v и внешний замкнутый многоугольник в координатах (u,z), вершины перечислены в обход. Через все три пояса вдоль v проходит одно открытое насквозь окно с постоянным контуром {scad(bore)} в тех же (u,z).
{survey}

Перед заливкой в окно введён стержень. Рабочий носик стержня занимает призму с контуром окна от v=−16 до v=+14. От v=+14 до v=+26 находится более широкая асимметричная пятка с контуром {scad(collar)} в (u,z). Засов выдвигает весь стержень на 65 мм вдоль +v; отливка в это время неподвижна. После этого отливка движется без поворота на 60 мм вдоль +z. Верхняя половина формы к этому моменту открыта. Полость и выход стержня должны пропустить движущиеся тела во всех промежуточных положениях; где они никогда не оказываются, материал вкладыша остаётся. Напечатай только нижний вкладыш в мировых координатах."""
    return Case(
        4,
        "Вкладыш формы петли с боковым поднутрением",
        prompt,
        source(seed),
        source(seed, handed=True),
        1.5,
    )


def other_mutant(seed: int) -> str:
    return source(seed, omit_release=True)
