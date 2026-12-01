"""Five drawings for single-piece printable parts, with known spatial mistakes."""

import json
from random import Random

from .case import Case


def _coords(rows):
    return " → ".join("(" + ", ".join(str(n) for n in row) + ")" for row in rows)


def _scad(value):
    return json.dumps(value, separators=(",", ":"))


def _silhouettes(rng):
    pitch = rng.choice([3, 4, 5])
    high = rng.choice([7, 8, 9])
    step = rng.choice([1, 2])
    front_eave = rng.choice([3, 4])
    top = [(0, 0), (7, 0), (7, step), (8, step), (8, 4), (6, 4),
           (6, 6), (step, 6), (step, 5), (0, 5)]
    front = [(0, 0), (8, 0), (8, 2), (6, 2), (6, front_eave), (5, high),
             (3, high), (1, 5), (0, 5)]
    left = [(0, 0), (6, 0), (6, 3), (5, 3), (5, 5), (3, high),
            (2, high), (2, 5), (0, 5)]
    prompt = f"""Изготовь настольную игрушку «Три тени». Её кладут основанием на Z=0 и поочерёдно освещают с трёх сторон. В трёх ортогональных проекциях тени в точности заполняют заданные многоугольники. Игрушка должна содержать весь материал, совместимый одновременно с этими контурами: любой луч, выходящий за силуэт хотя бы на одном виде, должен пройти мимо игрушки.

У всех трёх чертежей квадратная сетка с шагом {pitch} мм. Далее координаты вершин в шагах сетки, стороны прямые, последний отрезок идёт к первой вершине. Первый вид сверху: вправо +X, вверх +Y, начало в (X=0,Y=0).
{_coords(top)}
Вид спереди: вправо +X, вверх +Z, начало в (X=0,Z=0).
{_coords(front)}
Вид с левого торца, наблюдатель находится со стороны −X: вправо на листе направлено −Y, вверх +Z. Начало на задней кромке заготовки, при Y={6 * pitch} мм, Z=0.
{_coords(left)}
Все грани плоские. Заполни полученный объём целиком."""
    reference = f"""scale([{pitch},{pitch},{pitch}]) intersection() {{
  linear_extrude({high}) polygon({_scad(top)});
  multmatrix([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]])
    linear_extrude(6) polygon({_scad(front)});
  multmatrix([[0,0,1,0],[-1,0,0,6],[0,1,0,0],[0,0,0,1]])
    linear_extrude(8) polygon({_scad(left)});
}}
"""
    return Case(6, "Игрушка трёх теней", prompt, reference,
                reference.replace("[-1,0,0,6]", "[1,0,0,0]"))


# Rings list equally many corners, counterclockwise when looking down the local
# extrusion axis. Use the lower-to-next-upper diagonal on every side patch.
_LOFT = """module loft(rings) {
  n=len(rings[0]); last=len(rings)-1;
  points=[for (row=rings, p=row) p];
  bottom=[for (j=[0:n-1]) j];
  top=[for (j=[n-1:-1:0]) last*n+j];
  sides=[for (k=[0:last-1], j=[0:n-1])
    let(a=k*n+j, b=k*n+(j+1)%n)
    each [[a,a+n,b+n], [a,b+n,b]]];
  polyhedron(points=points, faces=concat([bottom,top],sides), convexity=12);
}
"""


def _hopper(rng):
    w, d = rng.choice([28, 30, 34]), rng.choice([22, 24, 26])
    top_w, top_d = w+rng.choice([16, 20, 24]), d+rng.choice([12, 16, 20])
    h, t, floor = rng.choice([23, 26, 29]), rng.choice([2, 2.5, 3]), rng.choice([3, 4])
    dx, dy = rng.choice([-1, 1])*rng.choice([5, 7, 9]), rng.choice([-1, 1])*rng.choice([3, 5])
    sx, sy = rng.choice([-4, 4]), rng.choice([-2, 2])
    prompt = f"""Сделай сменный лоток для отмеривания гранул. Наружное дно лежит в Z=0. Его прямоугольник {w} по X на {d} по Y имеет центр в (0,0). На отметке Z={h} наружная прямоугольная кромка размером {top_w} по X на {top_d} по Y имеет центр в ({dx},{dy}). Между одноимёнными сторонами двух прямоугольников натянуты четыре плоские стенки. Их наружные углы острые. Размеры в миллиметрах.

Лоток открыт сверху до внутренней поверхности стенок. На технологическом разрезе кратчайшее расстояние от внутренней плоскости каждой боковой стенки до её наружной плоскости равно {t} мм. Смежные внутренние плоскости пересекаются острым ребром. Внутренняя поверхность дна горизонтальна на Z={floor}. В дне прямоугольное сквозное дозирующее окно 6 по X на 4 по Y, центр ({sx},{sy}), стенки окна отвесны. Сверху полость доходит до самого края, без бортика, скруглений и дополнительных деталей."""
    ref = _LOFT + f"""
h={h}; t={t}; floor_z={floor};
base=[{-w/2},{w/2},{-d/2},{d/2}];
rim=[{dx-top_w/2},{dx+top_w/2},{dy-top_d/2},{dy+top_d/2}];
function side(i,z,inner)=let(m=(rim[i]-base[i])/h)
  base[i]+m*z+(inner ? (i%2==0 ? 1 : -1)*t*sqrt(1+m*m) : 0);
function ring(z,inner)=[
  for (ij=[[0,2],[1,2],[1,3],[0,3]]) [side(ij[0],z,inner),side(ij[1],z,inner),z]
];
difference() {{
  loft([ring(0,false),ring(h,false)]);
  loft([ring(floor_z,true),ring(h+1,true)]);
  translate([{sx-3},{sy-2},-1]) cube([6,4,floor_z+2]);
}}
"""
    return Case(7, "Эксцентричный дозировочный лоток", prompt, ref,
                ref.replace("*sqrt(1+m*m)", ""))


def _rotor(rng):
    blades = rng.choice([4, 5, 6])
    hub, radius = rng.choice([8, 9]), rng.choice([22, 25, 28])
    h = rng.choice([18, 20, 24])
    mid = h//2+rng.choice([-2, 1])
    base = rng.choice([7, 13, 21])
    sign = rng.choice([-1, 1])
    turn1, turn2 = sign*rng.choice([9, 12, 15]), sign*rng.choice([22, 25, 28])
    c = rng.choice([3, 4, 5])
    prompt = f"""Изготовь игрушечную вертушку с насадкой на вал. Ось вала — Z, центр (0,0), низ Z=0, высота {h} мм. Положительные углы отсчитывай от +X к +Y, глядя с +Z. Ступица радиусом {hub} мм занимает всю высоту. По всей высоте в ступице D-образное отверстие: его сечение — часть круга радиуса 3.5 с центром на оси, лежащая на стороне X≤2. В остальной части ступицы остаётся материал. Окружности на чертеже вписанные правильные 96-угольники с вершиной на +X.

Вокруг ступицы расположено {blades} одинаковых лопастей с равным угловым шагом. Три горизонтальных шаблона первой лопасти заданы в собственных координатах (r,t). +r направлено по лучу под указанным углом, +t — на 90° против часовой стрелки от +r. Общее начало обоих направлений — ось вала. Положения шаблонов:
Z=0, угол {base}°; Z={mid}, угол {base+turn1}°; Z={h}, угол {base+turn2}°.
На каждом из трёх шаблонов контур A→B→C→D замыкается в A. Координаты A=({hub-2},−2), B=({radius},−{c}), D=({hub-2},2) постоянны. У C радиальная координата {radius}, а t по высоте последовательно {c+1}, {c+3}, {c+1} мм.

Боковая обшивка между соседними шаблонами состоит из плоских треугольников. На полосе каждой стороны PQ (AB, BC, CD, DA) проведи диагональ от нижней P до верхней Q. Низ и верх горизонтальны. Лопасти сплошные, корни срастаются со ступицей."""
    ref = _LOFT + f"""
$fn=96;
angles=[{base},{base+turn1},{base+turn2}]; levels=[0,{mid},{h}];
tips=[{c+1},{c+3},{c+1}]; count={blades};
function ring(k,shift)=let(a=angles[k]+shift)
  [for(p=[[{hub-2},-2],[{radius},-{c}],[{radius},tips[k]],[{hub-2},2]])
    [p[0]*cos(a)-p[1]*sin(a),p[0]*sin(a)+p[1]*cos(a),levels[k]]];
difference() {{
  union() {{
    cylinder(h={h},r={hub});
    for(j=[0:count-1]) loft([for(k=[0:2]) ring(k,360*j/count)]);
  }}
  intersection() {{
    translate([0,0,-1]) cylinder(h={h+2},r=3.5);
    translate([-8,-8,-1]) cube([10,16,{h+2}]);
  }}
}}
"""
    mutant = ref.replace(f"angles=[{base},{base+turn1},{base+turn2}]",
                         f"angles=[{base},{base-turn1},{base-turn2}]")
    return Case(8, "Трёхсекционная вертушка", prompt, ref, mutant, tolerance=10)


def _cam(rng):
    sectors = 60
    r, depth = rng.choice([16, 18, 20]), rng.choice([3, 4])
    h, bore, width = rng.choice([30, 32, 34]), rng.choice([3, 4]), rng.choice([4, 5])
    phase = rng.choice([12, 36, 54, 84])
    indices = [0, 6, rng.choice([14, 16, 18]), 24, rng.choice([32, 34, 36]), 45, 52, sectors]
    z1, z2, z3 = rng.choice([7, 8]), rng.choice([20, 22]), rng.choice([12, 14])
    levels = [z1,z1,z2,z2,z3,z3,z1+3,z1]
    stations = _coords([(i*6,z) for i,z in zip(indices,levels)])
    prompt = f"""Нужен кулачковый барабан для игрушечного театра. Продольная ось — Z; ось проходит через (0,0); торцы Z=0 и Z={h}. Через центр проходит сквозной осевой канал радиуса {bore}. Наружный радиус барабана {r} мм. В его боковой поверхности одна непрерывная замкнутая канавка, которая двигает толкатель вверх и вниз.

Развёртку читают, глядя с +Z: первый образующий луч отклонён на {phase}° от +X к +Y, обход от него также идёт к возрастающему углу против часовой стрелки. В парах ниже первое число — пройденный угол в градусах, второе — отметка середины канавки Z в мм. На развёртке соседние отметки соединены прямыми:
{stations}

Чертёж гранёный. Через каждые 6° есть радиальная плоскость, начиная с первого луча. В каждой такой плоскости вертикальная ширина канавки {width} мм, глубина от наружного радиуса внутрь {depth} мм. В радиальном разрезе уступы прямоугольные; наружная поверхность остальной части барабана полная. Контуры канала вала и наружного цилиндра на торцах — вписанные правильные 60-угольники с вершинами на этих лучах.

Между соседними радиальными плоскостями соедини одноимённые вершины прямыми. Для однозначной огранки двух наклонных полок канавки при обходе к возрастающему углу у нижней полки диагональ идёт с наружного радиуса первой плоскости на внутренний радиус канавки следующей, у верхней полки — с внутреннего радиуса первой на наружный следующей. Все такие грани плоские. Обе полки сходятся сами с собой на шве развёртки."""
    ref = f"""N={sectors}; R={r}; depth={depth}; height={h}; bore={bore}; width={width}; phase={phase};
stations={_scad(indices)}; levels={_scad(levels)};
function elevation(i,k=0)=i<=stations[k+1]
  ? levels[k]+(levels[k+1]-levels[k])*(i-stations[k])/(stations[k+1]-stations[k])
  : elevation(i,k+1);
function section(i)=let(lo=elevation(i)-width/2,hi=lo+width)
  [[bore,0],[R,0],[R,lo],[R-depth,lo],[R-depth,hi],[R,hi],[R,height],[bore,height]];
points=[for(i=[0:N-1],p=section(i)) let(a=phase+360*i/N) [p[0]*cos(a),p[0]*sin(a),p[1]]];
faces=[for(i=[0:N-1],j=[0:7])
  let(a=8*i+j, b=8*i+(j+1)%8, c=8*((i+1)%N)+(j+1)%8, d=8*((i+1)%N)+j)
  each [[a,b,c],[a,c,d]]];
polyhedron(points=points,faces=faces,convexity=12);
"""
    mutant = f"rotate([0,0,{phase}]) mirror([0,1,0]) rotate([0,0,{-phase}]) " + ref[ref.index("polyhedron"):]
    mutant = ref[:ref.index("polyhedron")] + mutant
    return Case(9, "Барабан механического театра", prompt, ref, mutant, tolerance=2)


def _add(*vecs):
    return tuple(map(sum, zip(*vecs)))


def _mul(vector, scale):
    return tuple(v*scale for v in vector)


def _dot(a, b):
    return sum(x*y for x,y in zip(a,b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _quarter_turn(vector, previous, following):
    axis = _cross(previous, following)
    return _add(_cross(axis, vector), _mul(axis, _dot(axis,vector)))


def _airduct(rng):
    a, b = rng.choice([8, 9, 10]), rng.choice([5, 6, 7])
    t = rng.choice([2, 2.5])
    dy, dx = rng.choice([-1, 1]), rng.choice([-1, 1])
    distances = [rng.choice([33, 37, 41]), rng.choice([32, 36, 40]),
                 rng.choice([34, 38, 42]), rng.choice([26, 30, 34])]
    tangents = [(1,0,0),(0,dy,0),(0,0,1),(dx,0,0)]
    points = [(0,0,b)]
    u_axes, v_axes = [(0,1,0)], [(0,0,1)]
    for n,(tan,dist) in enumerate(zip(tangents,distances)):
        points.append(_add(points[-1],_mul(tan,dist)))
        if n:
            u_axes.append(_quarter_turn(u_axes[-1],tangents[n-1],tan))
            v_axes.append(_quarter_turn(v_axes[-1],tangents[n-1],tan))

    def rings(width, height, overrun):
        result = []
        for i, p in enumerate(points):
            j = max(0,i-1)
            plane = []
            for us,vs in [(-1,-1),(1,-1),(1,1),(-1,1)]:
                q = _add(_mul(u_axes[j],us*width),_mul(v_axes[j],vs*height))
                if 0<i<len(points)-1:
                    travel = -_dot(q,tangents[i])
                else:
                    travel = -overrun if i==0 else overrun
                plane.append(_add(p,q,_mul(tangents[j],travel)))
            result.append(plane)
        return result

    def matrix(u,v,tan,p):
        return [[u[i],v[i],tan[i],p[i]] for i in range(3)]+[[0,0,0,1]]

    outer = rings(a,b,0)
    inner = rings(a-t,b-t,1)
    end_matrix = matrix(u_axes[-1],v_axes[-1],tangents[-1],points[-1])
    holes = [(a+4,3),(-a-4,-2)]
    prompt = f"""Сделай макет прямоугольного вентиляционного отвода с тремя поворотами, открытый на обоих торцах. Центровая линия последовательно проходит точки (X,Y,Z) в мм:
{_coords(points)}
Все пролёты прямые. Наружное сечение перпендикулярно оси каждого пролёта. На входе оно {2*a} мм по локальному U и {2*b} мм по V, симметрично относительно оси. Исходно +U смотрит в +Y, +V в +Z. При каждом повороте перенеси шаблон с предыдущего пролёта на следующий кратчайшим поворотом на 90°, который совмещает направления хода, без дополнительного вращения вокруг оси воздуховода. Просвет также прямоугольный, четыре стенки толщиной {t} мм по нормали. Сечение постоянно во всех пролётах.

Стыки выполняются «на ус». В колене два прямых участка продлевают до одной плоскости через вершину центровой линии. Нормаль этой плоскости направлена по сумме единичных векторов хода до и после колена. Здесь сходятся одни и те же стенки с обеих сторон, в том числе внутренние. У торцов срез перпендикулярен ходу. Изгибы острые, без закруглений.

На последних 3 мм выходного пролёта стенка снаружи расширена в прямоугольный фланец, заподлицо с выходным торцом. Его края выступают за обычное сечение по 8 мм по U и V с каждой стороны, просвет постоянен. В выходном шаблоне два сквозных монтажных отверстия вдоль оси последнего пролёта. Центры (U,V) относительно оси: {_coords(holes)}, диаметр 4 мм. Для отверстия используй вписанный правильный 48-угольник с вершиной со стороны +U. Начало координат и высоты детали соответствуют приведённой центровой линии."""
    ref = _LOFT + f"""
module end_frame() {{ multmatrix({_scad(end_matrix)}) children(); }}
difference() {{
  union() {{
    loft({_scad(outer)});
    end_frame() translate([{-a-8},{-b-8},-3]) cube([{2*a+16},{2*b+16},3]);
  }}
  loft({_scad(inner)});
  end_frame() for(p={_scad(holes)})
    translate([p[0],p[1],-4]) cylinder(r=2,h=5,$fn=48);
}}
"""
    # Mounting coordinates misread when looking into the exit, which mirrors U.
    wrong = [(-x,y) for x,y in holes]
    return Case(10, "Пространственный воздуховод", prompt, ref,
                ref.replace("for(p="+_scad(holes)+")","for(p="+_scad(wrong)+")"), tolerance=2)


def advanced_cases(seed: int) -> list[Case]:
    return [build(Random(f"print3d:{seed}:{level}")) for level,build in
            enumerate((_silhouettes, _hopper, _rotor, _cam, _airduct), start=6)]
