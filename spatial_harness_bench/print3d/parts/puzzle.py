"""A replacement for a missing interlocking voxel sculpture component, verified by exact cover."""

from collections import defaultdict
from itertools import permutations, product
from random import Random
from functools import lru_cache
from ..case import Case

D = (5, 4, 4)
CELLS = tuple(product(*(range(n) for n in D)))
BITS = {p: 1 << i for i, p in enumerate(CELLS)}
ALL = (1 << len(CELLS)) - 1
ADJ = {p: [q for q in CELLS if sum(abs(x - y) for x, y in zip(p, q)) == 1] for p in CELLS}
DIR = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def mask(points):
    return sum(BITS[p] for p in points)


def cells(m):
    return [p for p in CELLS if m & BITS[p]]


def unit(shape):
    small = list(map(min, zip(*shape)))
    return tuple(sorted(tuple(x - y for x, y in zip(p, small)) for p in shape))


def orientations(shape):
    out = set()
    for perm in permutations(range(3)):
        inversions = sum(perm[i] > perm[j] for i in range(3) for j in range(i + 1, 3))
        for sign in product((-1, 1), repeat=3):
            if sign[0] * sign[1] * sign[2] * ((-1) ** inversions) < 0:
                continue
            out.add(unit([tuple(sign[i] * p[perm[i]] for i in range(3)) for p in shape]))
    return sorted(out)


def connected(m):
    seed = (m & -m).bit_length() - 1
    seen = {CELLS[seed]}
    todo = list(seen)
    while todo:
        for q in ADJ[todo.pop()]:
            if q not in seen and m & BITS[q]:
                seen.add(q)
                todo.append(q)
    return len(seen) == m.bit_count()


@lru_cache(maxsize=16384)
def sweeps(m):
    shape = cells(m)
    paths = []
    for delta in DIR:
        swept = 0
        for x, y, z in shape:
            while True:
                x += delta[0]
                y += delta[1]
                z += delta[2]
                if (x, y, z) not in BITS:
                    break
                swept |= BITS[x, y, z]
        paths.append(swept & ~m)
    return paths


def unpacks(items):
    present = list(items)
    obstacles = ALL
    while present:
        removable = next((p for p in present if any((ray & obstacles) == 0 for ray in sweeps(p))), None)
        if removable is None:
            return False
        present.remove(removable)
        obstacles ^= removable
    return True


def printable(shape):
    # At each boundary vertex the exposed quads must have a single cyclic link.
    links = defaultdict(lambda: defaultdict(list))
    for cube in shape:
        for axis in range(3):
            u, v = [k for k in range(3) if k != axis]
            for step in (-1, 1):
                n = list(cube)
                n[axis] += step
                if tuple(n) in shape:
                    continue
                corners = []
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    q = list(cube)
                    q[axis] += int(step > 0)
                    q[u] += a
                    q[v] += b
                    corners.append(tuple(q))
                for j, w in enumerate(corners):
                    left, right = corners[j - 1], corners[(j + 1) % 4]
                    links[w][left].append(right)
                    links[w][right].append(left)
    for link in links.values():
        if any(len(v) != 2 for v in link.values()):
            return False
        first = next(iter(link))
        seen = {first}
        todo = [first]
        while todo:
            for v in link[todo.pop()]:
                if v not in seen:
                    seen.add(v)
                    todo.append(v)
        if len(seen) != len(link):
            return False
    return bool(shape)


def wrong_piece(original, windows):
    for a in sorted(original - windows):
        for b in sorted(set(CELLS) - original - windows):
            candidate = (original - {a}) | {b}
            if connected(mask(candidate)) and printable(candidate):
                return candidate
    return None


def partition(rng):
    seeds = rng.sample(CELLS, 6)
    parts = [{p} for p in seeds]
    seen = set(seeds)
    # Compact region growth, occasionally favoring a thin tongue.
    while len(seen) < len(CELLS):
        options = []
        for i, part in enumerate(parts):
            open_cells = {q for p in part for q in ADJ[p]} - seen
            if open_cells:
                options.append((len(part) + rng.randrange(5), i, open_cells))
        _, i, available = min(options, key=lambda x: (x[0], x[1]))
        pick = rng.choice(sorted(available))
        parts[i].add(pick)
        seen.add(pick)
    return parts


def place(options, wanted, forbidden):
    ans = set()
    for shape in options:
        dims = [max(a) + 1 for a in zip(*shape)]
        for dx, dy, dz in product(*(range(n - k + 1) for n, k in zip(D, dims))):
            m = mask((x + dx, y + dy, z + dz) for x, y, z in shape)
            if not forbidden & m and m & wanted == wanted:
                ans.add(m)
    return sorted(ans)


def solve(catalog):
    ordered = sorted(catalog, key=len)
    results = set()
    visits = 0

    def dfs(j, placed, union):
        nonlocal visits
        if visits >= 20000 or len(results) > 1:
            return
        visits += 1
        if j == len(ordered):
            m = ALL ^ union
            if not connected(m):
                return
            if unpacks((*placed, m)):
                results.add(m)
            return
        for m in ordered[j]:
            if not m & union:
                dfs(j + 1, placed + [m], union | m)

    dfs(0, [], 0)
    return results, visits


def _assembly_candidates(r):
    for _ in range(1200):
        yield partition(r), None

    # Certified assembly and viewing windows from seed 17. Layers run in +Z,
    # rows in +Y, columns in +X. Capitals mark the observed surface voxels.
    layers = (
        ("cFFcC", "ffffF", "affff", "afaaf"),
        ("cCcCc", "acfbC", "aabbC", "aaaaa"),
        ("eCBbC", "eebbb", "abbbb", "edddb"),
        ("eddBd", "eeddd", "eeddd", "EddDb"),
    )
    parts = [set() for _ in range(6)]
    ports = set()
    for z, layer in enumerate(layers):
        for y, row in enumerate(layer):
            for x, label in enumerate(row):
                parts["ABCDEF".index(label.upper())].add((x, y, z))
                if label.isupper():
                    ports.add((x, y, z))
    yield parts, ports


def design(seed):
    r = Random(f"nesting-sculpture/{seed}")
    for parts, ports in _assembly_candidates(r):
        known = [mask(p) for p in parts]
        if (
            min(q.bit_count() for q in known) < 7
            or min(q[2] for q in parts[5]) != 0
            or not unpacks(known)
        ):
            continue
        if not all(printable(part) for part in parts):
            continue
        # Two sighting directions, of which some samples are covered by the transport frame.
        front = [(x, 0, z) for z in reversed(range(D[2])) for x in range(D[0])]
        right = [(D[0] - 1, y, z) for z in reversed(range(D[2])) for y in range(D[1])]
        upper = [(x, y, D[2] - 1) for y in reversed(range(D[1])) for x in range(D[0])]
        if ports is None:
            ports = set(r.sample(sorted(set(front + right + upper)), r.randint(13, 18)))
        exposed = mask(ports)
        tabs = [
            place(orientations(parts[i]), known[i] & exposed, (ALL ^ known[i]) & exposed)
            for i in range(5)
        ]
        if sum(len(t) > 1 for t in tabs) < 3 or max(map(len, tabs)) > 650:
            continue
        results, count = solve(tabs)
        if results == {known[5]} and 8 < count < 20000 and wrong_piece(parts[5], ports) is not None:
            return parts, ports, (front, right, upper), r, count
    raise AssertionError("the certified fallback assembly failed validation")


def nesting_case(seed):
    parts, ports, views, r, visits = design(seed)
    pitch = r.choice([4, 5, 6])
    letters = "ABCDEF"
    lines = []
    for number, face in enumerate(views):
        marks = "".join(
            next(letters[i] for i, p in enumerate(parts) if xyz in p) if xyz in ports else "."
            for xyz in face
        )
        width = (5, 4, 5)[number]
        lines.append("\n".join(marks[i : i + width] for i in range(0, len(marks), width)))
    descriptions = []
    for i in range(5):
        shape = r.choice(orientations(parts[i]))
        descriptions.append(letters[i] + " = " + " ".join(f"{x}{y}{z}" for x, y, z in shape))
    prompt = (
        f"Для настольной разборной скульптуры нужно заново напечатать утраченную деталь F. В собранном виде "
        f"шесть одноцветных деталей A–F без зазоров заполняют прямоугольный блок 5×4×4 кубиков, шаг {pitch} мм. "
        "Оси сборки X (5), Y (4), Z (4), нулевые индексы у меньших координат. Каждая деталь — жёсткая связная "
        "по граням совокупность целых одинаковых кубиков. Внешнего футляра в готовой модели нет. Пять уцелевших "
        "деталей измерены по отдельности. Каждая запись ijk обозначает занятый кубик с индексами i,j,k в "
        "собственных ортогональных осях конкретного обмера. После снятия деталей оси и нули обмеров между собой "
        "не совмещались. Разрешены переносы и любые повороты кубической решётки без отражения.\n"
        + "\n".join(descriptions)
        + "\nСтарый паспорт даёт цвета нескольких наружных кубиков в смотровых окнах. "
        "Точка означает, что цвет через раму не наблюдали. Каждая буква относится к кубику самой наружной "
        "плоскости, а не к глубине за ним.\nСпереди (Y=0): столбцы в +X, строки в −Z:\n"
        + lines[0]
        + "\nСправа (X=4): столбцы в +Y, строки в −Z:\n"
        + lines[1]
        + "\nСверху (Z=3): столбцы в +X, строки в −Y:\n"
        + lines[2]
        + "\nПри паспортной разборке все шесть деталей были вынуты по одной. Каждый раз деталь только сдвигали "
        "по одной из шести осевых стрелок до полного выхода из блока, остальные оставшиеся детали были "
        "неподвижны; касание плоских граней при скольжении допустимо. Для этих обмеров объём F в координатах "
        "сборки определяется однозначно. Изготовь только F в её восстановленном положении внутри блока: у "
        f"кубика ijk меньший угол находится в ({pitch}i,{pitch}j,{pitch}k) мм. Технологические подставки не нужны."
    )

    def model(shape):
        cubes = "".join(
            f"translate([{x * pitch},{y * pitch},{z * pitch}]) cube({pitch});"
            for x, y, z in sorted(shape)
        )
        return "union(){" + cubes + "}"

    shifted = wrong_piece(parts[5], ports)
    return Case(8, "Потерянная деталь разборной скульптуры", prompt, model(parts[5]), model(shifted), 0.4)
