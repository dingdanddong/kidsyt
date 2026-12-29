"""공룡 3D 모델 (기준: library/<이름>/image.png 와 training 그림).

Blender -b --factory-startup --python build.py -- 티라노 --out still.png [선택 항목은 퐁퐁이/build.py 와 같다]
좌표: x 오른쪽, f 앞(= -y), z 위, 바닥 z=0. --density 는 표면의 촘촘함 (1 = 최종).
몸은 둥근 덩어리들을 부드럽게 이어 붙인 거리장(음수 = 안쪽)을 한 겹 표면으로 바꾼 것이라 관절에 접힌 데가 없다.
"""
import os
import sys

import openvdb

NAME = sys.argv.pop(sys.argv.index("--") + 1)
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "../퐁퐁이/build.py")
PARTS, ASSEMBLE = open(SRC).read().split("# ---------- 조립 ----------")
exec(compile(PARTS, SRC, "exec"))
STEP = 0.009 / A.density ** 0.6


# ---------- 덩어리 ----------
def join(k, *ds):
    """부드럽게 이어 붙이기: k = 이음매가 둥글어지는 폭"""
    d = ds[0]
    for e in ds[1:]:
        h = np.maximum(k - np.abs(d - e), 0) / k
        d = np.minimum(d, e) - h * h * k / 4
    return d


def cut(k, d, e):
    return -join(k, -d, e)


def ball(p, at, r, tilt=0, n=2):
    """타원체. tilt = 옆에서 볼 때 앞이 들리는 각도(도), n > 2 면 네모난 느낌"""
    x, f, z = (p[i] - at[i] for i in range(3))
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    q = np.abs(x) / r[0], np.abs(f * c + z * s) / r[1], np.abs(z * c - f * s) / r[2]
    a = (q[0] ** n + q[1] ** n + q[2] ** n) ** (1 / n)
    g = np.sqrt((q[0] / r[0]) ** 2 + (q[1] / r[1]) ** 2 + (q[2] / r[2]) ** 2) + 1e-6
    return np.maximum(a * (a - 1) / g, (a - 1) * min(r)) if n == 2 else (a - 1) * min(r)


def curve(pts, n=6):
    """점들을 지나는 매끈한 곡선 (열마다 Catmull-Rom)"""
    q = np.asarray(pts, float)
    q = np.concatenate([[2 * q[0] - q[1]], q, [2 * q[-1] - q[-2]]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(q, q[1:], q[2:], q[3:])]
    return np.concatenate(out + [q[-2:-1]])


def bite(d, p, half, deep):
    """머리 d 를 입선을 따라 deep 만큼 갈라 윗턱과 아래턱으로 나눈다. gap(p) = 입선 면에서의 높이(음수 = 아래턱), corner(p) = 입꼬리를 지난 거리 (캐릭터 파일이 정한다)"""
    return cut(.02, d, np.maximum(np.maximum(np.abs(gap(p)) - half, corner(p)), -d - deep))


def tube(p, pts, n=6, full=False):
    """굽은 관. pts = (x, f, z, 반폭, 반두께). full 이면 (거리, 자리 0~1, 옆, 등쪽)"""
    c, best = curve(pts, n), None
    for i, (a, b) in enumerate(zip(c, c[1:])):
        ax = b[:3] - a[:3]
        L = np.linalg.norm(ax)
        T = ax / L
        S = unit(np.array([1.0, 0, 0]) - T[0] * T)
        U = np.cross(T, S)
        q = [p[j] - a[j] for j in range(3)]
        t = np.clip((q[0] * T[0] + q[1] * T[1] + q[2] * T[2]) / L, 0, 1)
        w, h = a[3] + (b[3] - a[3]) * t, a[4] + (b[4] - a[4]) * t
        e = q[0] * T[0] + q[1] * T[1] + q[2] * T[2] - t * L
        u, v = (q[0] * S[0] + q[1] * S[1] + q[2] * S[2]) / w, (q[0] * U[0] + q[1] * U[1] + q[2] * U[2]) / h
        m = np.minimum(w, h)
        d = (np.sqrt(u * u + v * v + (e / m) ** 2) - 1) * m
        if not full:
            best = d if best is None else np.minimum(best, d)
        else:
            new = d, (i + t) / (len(c) - 1), u, v
            best = new if best is None else tuple(np.where(d < best[0], n_, o_) for n_, o_ in zip(new, best))
    return best


def solid(name, field, lo, hi, step, mat, color):
    """거리장 field(p) 의 겉면을 메시로. color(p, 원래 좌표) 는 점마다 색"""
    ax = [np.arange(a, b, step, "f4") for a, b in zip(lo, hi)]
    p = ax[0][:, None, None], ax[1][None, :, None], ax[2][None, None, :]
    d = np.clip(field(p), -4 * step, 4 * step).astype("f4")
    g = openvdb.FloatGrid(4 * step)
    g.copyFromArray(np.ascontiguousarray(d))
    v, q = g.convertToQuads(0.0)
    v = v * step + np.array(lo)
    v, q = v * [1, -1, 1], q.astype(int)
    c = v[q[:, 0]] - v[q[:, 2]], v[q[:, 1]] - v[q[:, 3]]
    n = np.cross(*c)
    eps = 2 * step
    mid = v[q].mean(1)
    o = mid + unit(n) * eps
    k = field(tuple((o * [1, -1, 1]).T)) < field(tuple((mid * [1, -1, 1]).T))
    if k.mean() > 0.5:  # 면이 안쪽을 보면 뒤집는다
        q = q[:, ::-1]
    global QUADS
    QUADS = q
    return mesh_obj(name, v, q, mat, color(tuple((v * [1, -1, 1]).T), v))


def skin_material(name, rough=0.55, grain=0.35, scale=42):
    """오돌토돌한 피부: 자잘한 비늘 무늬는 요철로만 넣는다"""
    m = material(name, rough, Subsurface_Weight=0.12, Subsurface_Scale=0.05, Sheen_Weight=0.15)
    n, l = m.node_tree.nodes, m.node_tree.links
    co, vo, no, b1, b2 = (n.new("ShaderNode" + t) for t in ("TexCoord", "TexVoronoi", "TexNoise", "Bump", "Bump"))
    vo.feature, vo.inputs["Scale"].default_value = "SMOOTH_F1", scale
    no.inputs["Scale"].default_value = 9
    b1.inputs["Strength"].default_value, b1.inputs["Distance"].default_value, b1.invert = grain, 0.006, True
    b2.inputs["Strength"].default_value, b2.inputs["Distance"].default_value = 0.25, 0.02
    for t in (vo, no):
        l.new(co.outputs["Object"], t.inputs["Vector"])
    l.new(vo.outputs["Distance"], b1.inputs["Height"])
    l.new(no.outputs[0], b2.inputs["Height"])
    l.new(b2.outputs["Normal"], b1.inputs["Normal"])
    l.new(b1.outputs["Normal"], n["Principled BSDF"].inputs["Normal"])
    return m


HIDE = skin_material("hide")
HORN = material("horn", 0.42, Coat_Weight=0.15, Subsurface_Weight=0.1, Subsurface_Scale=0.03)


def paint(c, color, t):
    return mix(c, np.asarray(color), np.clip(t, 0, 1))


def patch(ang, lim, limb, gap=.024):
    """배 색이 칠해질 자리: 등뼈 둘레 각도 ang 이 lim 보다 작고 다리·팔에서 떨어진 곳. 두 경계가 만나는 모서리는 둥글게"""
    m = -join(.10, (lim - ang) * .007, limb - gap)
    n = np.bincount(QUADS.ravel(), minlength=len(m))
    for _ in range(80):  # 등뼈가 굽은 곳에서 각도가 튀어 생기는 톱니를 표면을 따라 고르게 편다
        m = np.bincount(QUADS.ravel(), np.repeat(m[QUADS].mean(1), 4), len(m)) / n
    return smooth(.008, -.008, m)


def mouth_color(c, p, head, ink):
    """갈라진 입 안: 입술 테두리는 먹색, 입천장은 짙은 적갈색, 아래턱 안은 분홍 혀"""
    g = gap(p)
    e = smooth(.036, .024, np.abs(g)) * smooth(.012, .0, corner(p))
    c = paint(c, lin(122, 44, 50), e * smooth(-.004, -.012, head))
    c = paint(c, lin(228, 124, 122), e * smooth(-.003, -.007, g) * smooth(-.035, -.050, head))
    return paint(c, ink, e * smooth(-.004, -.012, head) * smooth(-.028, -.018, head))


def dots(c, p, v, line, spots, col, on):
    """등 점무늬. line = 등뼈 곡선, spots = (등뼈 자리, 등 한가운데에서 옆으로 내려온 각도, 크기) 목록"""
    P = np.stack(p, 1)
    for t, a, r in spots:
        i, k = int(t * (len(line) - 1)), math.radians(a)
        T = unit(line[i + 1, :3] - line[i, :3])
        S = unit(np.array([1.0, 0, 0]) - T[0] * T)
        U = np.cross(T, S)
        for sx in (-1, 1):
            N = S * sx * math.sin(k) + U * math.cos(k)
            g = P - (line[i, :3] + S * sx * math.sin(k) * line[i, 3] + U * math.cos(k) * line[i, 4])
            flat = np.sqrt(np.maximum((g ** 2).sum(1) - (g @ N) ** 2, 0)) + .10 * r * noise(v, 9, i)  # 표면을 따라 잰 거리
            c = paint(c, col, smooth(r + .006, r - .006, flat) * (np.abs(g @ N) < .2) * on)
    return c


def cones(name, items, col0, col1, sharp=0):
    """발톱·이빨·뿔: (뿌리, 끝, 뿌리 반지름, 휨) 목록. col0 뿌리색 → col1 끝색, sharp > 0 이면 뾰족한 뿔"""
    V, F, C, k = [], [], [], 0
    s, f = sphere(4)
    for a, b, r, bend in items:
        a, b = np.array(a, float) * [1, -1, 1], np.array(b, float) * [1, -1, 1]
        L = np.linalg.norm(b - a)
        T = (b - a) / L
        S = unit(np.cross(T, [0.3, 0.2, 1.0] if abs(T[2]) < 0.9 else [0, 1.0, 0]))
        U = np.cross(S, T)
        t = (s[:, 2] + 1) / 2
        w = r * np.sqrt(np.maximum(1 - s[:, 2] ** 2, 0)) * (1.30 - 0.62 * t)  # 끝으로 갈수록 가늘고 둥근 끝
        if sharp:
            w = r * np.minimum(np.sqrt(np.maximum(1 - t, 0)) * 1.1, 1.08 - t ** sharp) * smooth(-0.05, 0.16, t)
        V.append(a + np.outer(t * L, T) + np.outer(s[:, 0] / np.maximum(np.hypot(s[:, 0], s[:, 1]), 1e-6) * w, S)
                 + np.outer(s[:, 1] / np.maximum(np.hypot(s[:, 0], s[:, 1]), 1e-6) * w, U) + np.outer(4 * t * (1 - t), np.array(bend) * [1, -1, 1]))
        F.append(f + k)
        C.append(mix(np.tile(col0, (len(s), 1)), col1, smooth(0.25, 0.9, t)))
        k += len(s)
    return mesh_obj(name, np.concatenate(V), np.concatenate(F), HORN, np.concatenate(C))


def surface(o):
    """o 표면에 점 찍기: at(출발점, 방향) → (자리, 바깥 방향), 둘 다 (x, f, z)"""
    bvh = BVHTree.FromObject(o, bpy.context.evaluated_depsgraph_get())

    def at(p, d):
        hit, n, *_ = bvh.ray_cast(Vector((p[0], -p[1], p[2])), Vector((d[0], -d[1], d[2])).normalized())
        return np.array(hit) * [1, -1, 1], np.array(n) * [1, -1, 1]
    return at


def line(name, at, x, z, col, radius, side=0):
    """얼굴 앞면을 따라가는 매끈한 선 (입, 눈썹). side = ±1 이면 옆면을 따라가고 x 자리에 앞뒤 위치 f 를 준다"""
    P = np.array([at((side * 3, a, b) if side else (a, 3, b), (-side, 0, 0) if side else (0, -1, 0))[0] * [1, -1, 1] for a, b in zip(x, z)])
    ker = np.hanning(7) / np.hanning(7).sum()
    P = np.stack([np.convolve(np.pad(P[:, j], 3, "reflect", reflect_type="odd"), ker, "valid") for j in range(3)], 1)
    tube_curves(name, [P], [col], np.asarray(radius, float), SOFT).parent = body


def freckles(at, items, col):
    """얼굴 점: 살 위에 얇게 얹은 동그라미. items = 정면에서 본 (x, z, 크기) 목록"""
    k = np.radians(np.arange(24) * 15)
    ring = np.concatenate([[[0, 0]]] + [np.stack([np.cos(k), np.sin(k)], 1) * r for r in (.35, .7, 1)])
    tri = [(0, 1 + i, 1 + (i + 1) % 24) for i in range(24)]
    tri += [t for j in (1, 25) for i in range(24) for t in ((j + i, j + 24 + i, j + 24 + (i + 1) % 24), (j + i, j + 24 + (i + 1) % 24, j + (i + 1) % 24))]
    V = []
    for X, Z, r in items:
        o, n = at((X, 3, Z), (0, -1, 0))
        S = unit(np.cross([0, 0, 1.0], n))
        V += [at(o + r * (u * S + w * np.cross(n, S)) + n * .04, -n)[0] + n * (.0012 if j < 73 - 24 else -.0004) for j, (u, w) in enumerate(ring)]
    F = np.concatenate([np.array(tri) + 73 * i for i in range(len(items))])
    mesh_obj("freckles", np.array(V) * [1, -1, 1], F, HIDE, np.tile(col, (len(V), 1))).parent = body


def eye(at, sx, mid, fw, a, b, look=(0.12, 0.0), size=(0.80, 0.97), iris=((70, 36, 28), (128, 74, 48)), white=(250, 244, 238), rim=(70, 38, 34), lid=1.0, cover=None, pupil=0.66, glint=0.30):
    """얼굴 면에 꼭 맞게 얹은 눈: 흰자·눈동자·반짝임을 그리고 윗눈꺼풀 선을 두른다. mid = 눈 가운데, look = 눈동자가 앞쪽·위로 쏠린 만큼, cover = 비스듬히 내려온 눈꺼풀 (높이, 안쪽으로 처진 기울기)"""
    side = unit(np.cross(fw, [0, 0, 1.0])) * [1, 1, 1]
    side = side * np.sign(side[0])
    up = np.cross(side, fw)
    up = up * np.sign(up[2])

    def on(u, w, h):
        return np.array([at(mid + side * i * a + up * j * b + fw * 0.5, -fw)[0] + fw * k for i, j, k in zip(u, w, h)]) * [1, -1, 1]

    s, f = sphere(6)
    u, w = s[:, 0] * sx, s[:, 2]  # u = 바깥쪽
    r, X = np.hypot((u + look[0]) / size[0], (w - look[1]) / size[1]), -look[0] * sx
    c = np.tile(lin(*white), (len(s), 1))
    c = paint(c, lin(200, 178, 172), 0.55 * smooth(0.35, 1.0, w))
    ir = mix(np.tile(lin(*iris[0]), (len(s), 1)), lin(*iris[1]), smooth(0.2, -0.8, w))
    c = mix(c, ir, smooth(1.03, 0.98, r))
    c = paint(c, lin(30, 18, 16), smooth(pupil + 0.04, pupil - 0.04, r))
    c = paint(c, lin(255, 252, 248), smooth(glint, glint - 0.05, np.hypot((s[:, 0] - X + 0.40 * size[0]) * a / b, w - look[1] - 0.36 * size[1])))
    c = paint(c, lin(240, 214, 196), smooth(0.45 * glint, 0.45 * glint - 0.04, np.hypot((s[:, 0] - X - 0.32 * size[0]) * a / b, w - look[1] + 0.40 * size[1])))
    c = paint(c, lin(*rim), smooth(0.91, 0.95, np.hypot(u, w)))
    deep = np.where(s[:, 1] < 0, 0.003 - 0.10 * a * s[:, 1], -0.012)
    t = np.radians(np.linspace(-20, 200, 60))
    U, H = np.cos(t), np.sin(t)
    if cover:  # 눈꺼풀 위쪽은 살 속으로 넣고, 그 경계를 따라 눈꺼풀 선을 두른다
        deep = np.where(w > cover[0] + cover[1] * u - 0.03, -0.03, deep)
        U = np.linspace(-1, 1, 400)
        H = cover[0] + cover[1] * U
        U = np.linspace(U[np.hypot(U, H) < 0.97].min(), U[np.hypot(U, H) < 0.97].max() + 0.10, 60)
        H = cover[0] + cover[1] * U
    mesh_obj("eye_L" if sx < 0 else "eye_R", on(s[:, 0], w, deep), f, GLOSS, c).parent = body
    tube_curves(f"lid_{sx}", [on(U * sx, H, np.full(60, 0.003))], [lin(*rim)], np.array([0.001, 0.008, 0.012, 0.013, 0.012, 0.008, 0.001]) * lid, GLOSS).parent = body


def four(q, legs):
    """네 다리. legs = 다리마다 굽은 관의 점들, 마지막 점이 발목 아래 (반지름보다 조금 넓은 발을 붙인다)"""
    return np.minimum(*[join(.07, tube(q, L), ball(q, (L[-1][0], L[-1][1] + .25 * L[-1][3], .10), (L[-1][3] * 1.05, L[-1][3] * 1.15, .11))) for L in legs])


def hooves(legs, r, col0, col1):
    """발마다 앞쪽에 둥근 발톱 셋"""
    out = []
    for L in legs:
        X0, F0, w = L[-1][0], L[-1][1] + .25 * L[-1][3], L[-1][3]
        for sx in (-1, 1):
            for a in (-38, 0, 38):
                k = math.radians(a)
                X, F = sx * X0 + w * math.sin(k), F0 + 1.10 * w * math.cos(k)
                out.append(((X, F - r, .115), (X + .02 * math.sin(k), F + .55 * r, .015), r, (0, .02, .01)))
    cones("claws", out, col0, col1)


exec(compile(open(os.path.join(HERE, NAME + ".py")).read(), NAME + ".py", "exec"))
print(f"[build] {time.time() - T0:.1f}s", flush=True)
STAGE = ASSEMBLE.split("# ---------- 무대 ----------")
DIM = 'stage()\nfor q in ("top", "rim_l", "rim_r"): bpy.data.lights[q].energy *= 0.55\n'  # 털이 없는 매끈한 등은 빛을 더 받아 바래 보인다
exec(compile("\n" * (PARTS + STAGE[0]).count("\n") + STAGE[1].replace("\nstage()\n", "\n" + DIM), SRC, "exec"))
