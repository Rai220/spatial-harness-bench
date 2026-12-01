"""Removable assembly comb under three keyed slides with backlash."""

import json
from random import Random

from ..case import Case


def drawing(seed):
    rng = Random(f"keyed-comb-v1:{int(seed)}")
    rows = [-24, 0, 24]
    rails = []
    for i, y in enumerate(rows):
        delta = [rng.choice((-3, -2, 2, 3)), (1, -1, 1)[i] * rng.choice((5, 6)), rng.choice((-3, -2, 2, 3))]
        arr = []
        for x in (rng.randrange(9, 17), rng.randrange(32, 46)):
            arr.append([x, y + rng.randrange(-2, 3), rng.randrange(8, 11), rng.randrange(4)])
        rails.append(
            {
                "pin_per_4": (1, -1, 1)[i] * rng.choice((3, 4, 5)),
                "slot": [-rng.randrange(2, 5), rng.randrange(2, 5)],
                "rail_per_10": delta,
                "shoes": arr,
            }
        )
    steps = [
        [0, rng.randrange(12, 16)],
        [rng.randrange(7, 10), -rng.randrange(17, 20)],
        [-rng.randrange(4, 7), rng.randrange(10, 14)],
        [rng.randrange(11, 14), -rng.randrange(13, 17)],
        [rng.randrange(7, 10), rng.randrange(6, 11)],
        [65, 0],
    ]
    return {
        "length": rng.randrange(53, 59),
        "height": rng.randrange(18, 21),
        "rows": rows,
        "rails": rails,
        "steps": steps,
    }


def path(rail, steps):
    q = p = v = 0.0
    low, high = rail["slot"]
    for dq, dc in steps:
        dp = dc * rail["pin_per_4"] / 4
        end = max(p + dp - high, min(v, p + dp - low))
        begin = (q, v)
        if end != v:
            contact = (v + (high if dp > 0 else low) - p) / dp
            if 0 < contact < 1:
                corner = (q + dq * contact, v)
                yield begin, corner
                begin = corner
        yield begin, (q + dq, end)
        p, q, v = p + dp, q + dq, end


def ring(shoe, height, rect):
    x, y, z, index = shoe
    a, b = ((1, 0), (0, 1), (-1, 0), (0, -1))[index]
    left, right, low, high = rect
    return [
        [x + a * u - b * v, y + b * u + a * v, z + height]
        for u, v in ((left, low), (right, low), (right, high), (left, high))
    ]


def compact(data):
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


def shifted(points, motion, delta):
    q, v = motion
    dx, dy, dz = [n * v / 10 for n in delta]
    return [[round(x + dx + q, 8), round(y + dy, 8), round(z + dz, 8)] for x, y, z in points]


FACES = "[[0,1,2,3],[7,6,5,4],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]]"
RINGS = ((0, (-1, 2, -1, 1)), (3, (-2, 3, -2, 2)), (8, (-5, 4, -3, 4)), (30, (-5, 4, -3, 4)))


def source(d, variant=None):
    h, length = d["height"], d["length"]
    solids = [f"translate([-10,-31,0]) cube([10,62,{h}]);"]
    for y in d["rows"]:
        solids.append(f"translate([0,{y - 7},0]) cube([{length},14,{h}]);")
    lines = ["difference(){", "  union(){" + "".join(solids) + "}"]
    steps = list(d["steps"])
    if variant == "order":
        steps[0], steps[1] = steps[1], steps[0]
    if variant == "reverse":
        steps = [(q, -c) for q, c in steps]
    for rail in d["rails"]:
        for shoe in rail["shoes"]:
            sections = [ring(shoe, z, rect) for z, rect in RINGS]
            for lower, upper in zip(sections, sections[1:]):
                for start, end in path(rail, steps):
                    lines.append("  hull(){")
                    for pose in (start, end):
                        vertices = shifted(lower + upper, pose, rail["rail_per_10"])
                        lines.append(f"    polyhedron(points={compact(vertices)},faces={FACES});")
                    lines.append("  }")
    return "\n".join([*lines, "}"]) + "\n"


def case(seed: int) -> Case:
    d = drawing(seed)
    prompt = f"""Изготовь съёмную установочную гребёнку для закрытого сборочного кондуктора. Её вводят с запада под шесть фигурных прижимов. Прижимы и гребёнку ведут по монтажной карте до полного извлечения. Требуется одна напечатанная деталь, максимальная по включению материала: из исходной гребёнки выбери ровно те полости, которые нужны при всём ходе. Нулевой зазор номинальный, касание поверхностей допускается. Размеры в миллиметрах.

Чертёж дан при закрытом кондукторе, в правых осях X на восток, Y на север, Z вверх. При q=0 система координат печатаемой детали совпадает с системой кондуктора. У гребёнки общая прямоугольная спинка от X=−10 до 0, от Y=−31 до 31. Три прямоугольных зуба идут от X=0 до length; ширина каждого 14, оси Y даны в rows. Спинка и зубья занимают высоту от Z=0 до height. В процессе величина q сдвигает гребёнку на (−q,0,0), без вращения. Сдай её в исходной системе, при q=0.

Прижимы установлены на трёх независимых ползунах. Для каждого ползуна v=0 в начале. Изменение показания v на +10 перемещает ползун и обе его головки на мировой вектор rail_per_10. Поворота нет. Вторая общая рукоять имеет показание c. Вдоль шкалы соответствующего ползуна координата поводкового пальца p равна c·pin_per_4/4. В каретке длина продольного паза задана границами slot относительно её текущего v: палец всегда находится между v+slot[0] и v+slot[1]. При монотонном ходе пальца каретка сохраняет своё v, пока палец свободно идёт в пазу. Достигнув щеки, палец толкает её и далее перемещает каретку вместе с собой. При реверсе каретка остаётся на месте, пока палец не выберет зазор до противоположной щеки. Движение гребёнки q к этой передаче не подключено.

Каждая строка [x,y,z,k] в списке shoes описывает одну головку в положении v=0. Её местный ноль в (x,y,z), ось U направлена по +X,+Y,−X,−Y при k=0,1,2,3 соответственно. Ось V получена из U поворотом на +90° при взгляде из +Z. Ось W смотрит вверх. Карта поперечных сечений каждой головки в порядке [W, Umin, Umax, Vmin, Vmax] одинакова:
[[0,-1,2,-1,1],[3,-2,3,-2,2],[8,-5,4,-3,4],[30,-5,4,-3,4]].
В каждом сечении прямоугольник целиком заполнен; между соседними сечениями одноимённые углы соединены прямыми. Торцы плоские. Остальная оснастка находится над рабочей зоной. Размеры головок уже включают монтажный припуск.

В начале q=c=0. Каждая строка steps=[Δq,Δc] задаёт ПРИРАЩЕНИЯ обеих рукоятей от предыдущего упора; в пределах этого перехода оба показания меняются линейно с одним параметром. Переходы выполняются строго по порядку. В последнем положении все зубья выведены из-под головок; при обратной сборке пальцы рукояти отсоединены, а монтажник отдельными тягами проводит каретки и гребёнку через те же положения в обратном порядке. Форму вычисли для непрерывного пути извлечения. В готовом файле оставь только гребёнку.

Ведомость кондуктора (JSON):
{compact(d)}"""
    return Case(8, "Съёмная гребёнка закрытого кондуктора", prompt, source(d), source(d, "order"), 0.7)


def other_mutant(seed: int) -> str:
    return source(drawing(seed), "reverse")
