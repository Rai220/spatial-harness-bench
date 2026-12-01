"""Five seeded workshop drawings. Coordinates are in the installed part's frame."""
import random

from .case import Case


def box(x, y, z, w, d, h):
    return f"translate([{x},{y},{z}]) cube([{w},{d},{h}]);"


def cut(blank, tools):
    return "difference(){\n" + blank + "\n" + "\n".join(tools) + "\n}"


def stop(r):
    w, d, h = r.randrange(42, 51), r.randrange(27, 34), r.randrange(15, 21)
    a, b, c = r.randrange(7, 12), r.randrange(6, 10), r.randrange(3, 6)
    k, m, n = r.randrange(12, 17), r.randrange(7, 11), r.randrange(6, 10)
    blank = box(0, 0, 0, w, d, h)
    rebate = box(w-a, -1, h-c, a+1, d+2, c+1)
    def model(y):
        return cut(blank, [rebate, box(w-k-m, y, h-n, m, b, n+1)])
    prompt = (f"Упор для сборочного угольника вырезан из бруска [0,{w}]×[0,{d}]×[0,{h}]. "
              f"На правом краю (+X) сверху выбрана четверть шириной {a} по X, глубиной {c} "
              f"вниз от верха и длиной во весь Y. На заднем краю (+Y) сверху нужен прямоугольный "
              f"карман, открытый назад. Ближняя к правому торцу стенка кармана находится в {k} мм "
              f"от плоскости X={w}. Ширина кармана по X — {m}, длина внутрь от заднего края — "
              f"{b}, дно на {n} мм ниже исходного верха. Других выемок нет.")
    return Case(1, "Упор для угольника", prompt, model(d-b), model(0))


def tray(r):
    cols, rows = 3, 2
    widths = r.sample([9, 12, 14, 16, 18], cols)
    depths = r.sample([11, 14, 17, 20], rows)
    floors = r.sample([2, 3, 4, 5, 6, 7], 6)
    rim, web, top = r.choice([2, 3]), r.choice([3, 4]), 13
    w = sum(widths) + 2*rim + (cols-1)*web
    d = sum(depths) + 2*rim + (rows-1)*web
    def model(reverse):
        tools = []
        y = rim
        for j, dy in enumerate(depths):
            x = w - rim
            for i, dx in enumerate(widths):
                x -= dx
                z = floors[3*j+(2-i if reverse else i)]
                tools.append(box(x, y, z, dx, dy, top+1-z))
                x -= web
            y += dy + web
        return cut(box(0, 0, 0, w, d, top), tools)
    prompt = (f"Карманный лоток занимает [0,{w}]×[0,{d}]×[0,{top}]. В нём два ряда по три "
              f"открытых сверху прямоугольных гнезда. Вертикальные стенки по периметру толщиной "
              f"{rim}, внутренние перегородки толщиной {web}, все доходят до верха. В паспорте "
              "лоток нарисован сверху, при этом в правую сторону листа направлена ось −X, "
              "а вниз по листу +Y. Слева направо ширины свободных гнёзд по рядам одинаковы "
              f"и равны {widths}. Высоты свободных гнёзд на листе сверху вниз равны {depths}. "
              f"Толщина оставшегося дна каждого гнезда в том же порядке строк: {floors[:3]}, "
              f"затем {floors[3:]}. Начало отсчёта высоты — плоская подошва лотка Z=0.")
    return Case(2, "Лоток по паспорту секций", prompt, model(False), model(True))


def relief(r):
    pitch = r.choice([4, 5, 6])
    heights = [[r.randint(2, 10) for _ in range(5)] for _ in range(4)]
    heights[-1] = r.sample(range(2, 11), 5)
    rises = [[b-a for a, b in zip(row, row[1:])] for row in heights]
    heads = [row[0] for row in heights]
    jumps = [b-a for a, b in zip(heads, heads[1:])]
    def model(reverse):
        blocks = [box(i*pitch, (j if reverse else 3-j)*pitch, 0, pitch, pitch, z)
                  for j, row in enumerate(heights) for i, z in enumerate(row)]
        return "union(){\n" + "\n".join(blocks) + "\n}"
    prompt = (f"Восстанови тактильную карту рельефа по разностным показаниям щупа. Поле "
              f"[0,{5*pitch}]×[0,{4*pitch}] разбито на 5×4 квадрата стороной {pitch}. "
              "Каждый квадрат целиком заполнен от Z=0 до своей плоской горизонтальной вершины. "
              "Ряды пронумерованы от +Y к −Y, столбцы от −X к +X. В первом квадрате первого "
              f"ряда высота {heads[0]}. При переходах вдоль первого столбца в следующий ряд "
              f"изменения высоты равны {jumps}. При движении от первого квадрата каждого ряда "
              f"по остальным четырём щуп зарегистрировал изменения в мм:\n"
              + "\n".join(f"ряд {j+1}: {v}" for j, v in enumerate(rises))
              + "\nКаждая запись равна новой высоте минус прежняя. Между клетками вертикальные уступы.")
    return Case(3, "Тактильная карта по разностным обмерам", prompt, model(False), model(True))


def fixture(r):
    # Two pin surveys are on opposite faces. Choose a signed orthogonal transformation.
    a, b = r.choice([(0, 1), (1, 0), (-1, 0), (0, -1)])
    c, d = b, -a
    ox, oy = r.randint(27, 32), r.randint(26, 31)
    def world(u, v):
        return (ox + a*u + c*v, oy + b*u + d*v)
    pins = [(0, 0), (10, 0), (0, 10)]
    points = [(u+r.randint(-2, 2), v+r.randint(-2, 2)) for u, v in [(-14,-12),(10,-9),(-5,13)]]
    diam = r.sample([4, 6, 8], 3)
    depths = r.sample([2, 4, 6], 3)
    def model(flip):
        holes = []
        for (u,v), bore, depth in zip(points, diam, depths):
            x, y = world(u, -v if flip else v)
            holes += [f"translate([{x},{y},-1]) cylinder(h=14,d={bore},$fn=64);",
                      f"translate([{x},{y},{12-depth}]) cylinder(h={depth+1},d={bore+4},$fn=64);"]
        return cut(box(0, 0, 0, 60, 58, 12), holes)
    survey = ", ".join(f"{p} → {world(*p)}" for p in pins)
    rows = "\n".join(f"{p}: {dia}, {dia+4}, {dep}" for p, dia, dep in zip(points, diam, depths))
    prompt = ("Сделай ответную плиту для переставной оснастки: [0,60]×[0,58]×[0,12]. "
              "На прозрачном шаблоне размечены центры в его локальной ортонормированной "
              "системе (u,v). В установленном положении три репера имеют следующие пары "
              f"координат (u,v) → (X,Y): {survey}. Реперы только для совмещения. "
              "У каждого рабочего центра сделай сквозное вертикальное отверстие с плоской "
              "цилиндрической расточкой с верхней стороны. Ниже после центра указаны диаметр "
              "сквозной части, диаметр расточки, её глубина от верхней поверхности, всё в мм.\n"
              + rows + "\nОба диаметра заданы по вершинам правильного 64-угольника с одной вершиной "
              "на луче +X от центра отверстия в мировой системе.")
    return Case(4, "Ответная плита по паре систем координат", prompt, model(False), model(True))


def sled(r):
    unit = r.choice([3, 4])
    start = (r.randint(9, 12), r.randint(8, 11))
    moves = [(r.randint(6, 9), r.randint(3, 6)), (-r.randint(2, 4), r.randint(7, 10)),
             (r.randint(7, 9), -r.randint(2, 4))]
    path = [start]
    for dx, dy in moves:
        x, y = path[-1]
        path.append((x+dx, y+dy))
    upper = [(0,0), (1,0), (2,0), (0,1), (0,2)]
    lower = [(0,0), (1,0), (0,1)]
    def model(overcut):
        tools = []
        for cells, z, h in [(lower, 2, 4), (upper, 6, 7)]:
            groups = [cells] if overcut else [[p] for p in cells]
            for p, q in zip(path, path[1:]):
                for group in groups:
                    ends = [box(x+i*unit, y+j*unit, z, unit, unit, h)
                            for x,y in (p,q) for i,j in group]
                    tools.append("hull(){" + "".join(ends) + "}")
        return cut(box(0, 0, 0, 54, 48, 12), tools)
    prompt = (f"Спроектируй испытательное ложе [0,54]×[0,48]×[0,12] для движущегося ползуна. "
              "Ложе должно содержать весь исходный материал, кроме точного объёма, который "
              "занимает ползун хотя бы в одном положении при прохождении заданной ломаной. "
              f"Ползун не поворачивается. Его сечение собрано из клеток со стороной {unit}: "
              f"клетка (i,j) занимает [i·{unit},(i+1)·{unit}]×[j·{unit},(j+1)·{unit}] от "
              f"текущего начала ползуна. В слое Z от 2 до 6 заняты {lower}, от 6 до верха "
              f"ложа заняты {upper}. Начало ползуна в XY стартует в {start}. Далее оно непрерывно "
              f"движется по прямым последовательно на векторы {moves} в неподвижных осях ложа. "
              "Подошва ложа лежит в Z=0. За пределами следа оставь плоский верх.")
    return Case(5, "Испытательное ложе по ходу ползуна", prompt, model(False), model(True))


def basic_cases(seed: int) -> list[Case]:
    return [make(random.Random(f"print3d-v1/{seed}/{i}"))
            for i, make in enumerate((stop, tray, relief, fixture, sled), 1)]
