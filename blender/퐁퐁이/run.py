"""퐁퐁이가 눈 내린 하얀 숲길을 뛰어가는 4초 장면.

Blender -b pongpong_anim.blend --python run.py -- --out frames/ [--res 1080] [--samples 64] [--frames 1 96 | --only 1 20] [--save pongpong_run.blend]
뼈대와 눈꺼풀은 anim.py --save 로 만든 pongpong_anim.blend 것을 쓴다. 퐁퐁이는 -y 쪽으로 달리고 카메라가 같이 간다.
"""
import argparse
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig  # 온몸 뼈대

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--save")
ap.add_argument("--res", type=int, default=1080)
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--frames", type=int, nargs=2, default=(1, 96))
ap.add_argument("--only", type=int, nargs="+")
A = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
FPS, N = 24, 96
V, T = 3.1, 0.5  # 달리는 속도, 두 걸음에 걸리는 시간
scene = bpy.context.scene
O, M = bpy.data.objects, bpy.data.materials
rng = np.random.default_rng(11)
scene.frame_set(1)
for o in O:
    o.animation_data_clear()
for o in [o for o in O if o.name == "stage_root" or (o.parent and o.parent.name == "stage_root")]:
    O.remove(o)
hero = bpy.data.collections.new("hero")
for o in O:
    hero.objects.link(o)


# ---------- 공통 ----------
def lin(r, g, b):
    return ((np.array([r, g, b]) / 255 + 0.055) / 1.055) ** 2.4


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def noise(p, f, seed=0):
    r = np.random.default_rng(seed)
    return sum(np.sin(p @ (unit(r.normal(size=p.shape[-1])) * f * r.uniform(0.6, 1.6)) + r.uniform(0, 6.28)) for _ in range(6)) / 3


def link(name, data, parent=None):
    o = O.new(name, data)
    scene.collection.objects.link(o)
    o.parent = parent
    return o


def mesh(name, v, f, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(v).tolist(), [], np.asarray(f).tolist())
    me.shade_smooth()
    me.materials.append(mat)
    return me


def attr(data, name, val, kind="FLOAT"):
    a = data.attributes.new(name, kind, "POINT")
    a.data.foreach_set({"FLOAT": "value", "FLOAT_VECTOR": "vector"}[kind], np.asarray(val, "f4").ravel())


FOG = lin(236, 243, 250)


def fogged(name, build):
    """build(nodes, links) 가 돌려준 셰이더를 거리에 따라 하늘색 안개에 섞는다"""
    m = M.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    n.clear()
    cam, e, mx, out = n.new("ShaderNodeCameraData"), n.new("ShaderNodeEmission"), n.new("ShaderNodeMixShader"), n.new("ShaderNodeOutputMaterial")
    r = n.new("ShaderNodeMapRange")
    r.interpolation_type = "SMOOTHSTEP"
    for i, x in enumerate((11, 58, 0, 0.93), 1):
        r.inputs[i].default_value = x
    e.inputs[0].default_value = (*FOG, 1)
    l.new(cam.outputs["View Distance"], r.inputs[0])
    l.new(r.outputs[0], mx.inputs[0])
    l.new(build(n, l), mx.inputs[1])
    l.new(e.outputs[0], mx.inputs[2])
    l.new(mx.outputs[0], out.inputs[0])
    return m


def snow_shader(n, l):
    b, bump, a, c = n.new("ShaderNodeBsdfPrincipled"), n.new("ShaderNodeBump"), n.new("ShaderNodeTexNoise"), n.new("ShaderNodeTexCoord")
    b.inputs["Base Color"].default_value = (0.80, 0.84, 0.90, 1)
    b.inputs["Roughness"].default_value = 0.75
    b.inputs["Specular IOR Level"].default_value = 0.25
    a.inputs["Scale"].default_value, a.inputs["Detail"].default_value = 9, 6
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.35, 0.05
    l.new(c.outputs["Object"], a.inputs["Vector"])
    l.new(a.outputs[0], bump.inputs["Height"])
    l.new(bump.outputs[0], b.inputs["Normal"])
    return b.outputs[0]


def bark_shader(n, l):
    b, a, c, r = n.new("ShaderNodeBsdfDiffuse"), n.new("ShaderNodeTexNoise"), n.new("ShaderNodeTexCoord"), n.new("ShaderNodeValToRGB")
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (6, 6, 1.2)
    a.inputs["Scale"].default_value, a.inputs["Detail"].default_value = 2, 5
    r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.38, 0.62
    r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = (*lin(98, 78, 72), 1), (*lin(168, 146, 136), 1)
    for x, y in ((c.outputs["Object"], mp.inputs[0]), (mp.outputs[0], a.inputs[0]), (a.outputs[0], r.inputs[0]), (r.outputs[0], b.inputs[0])):
        l.new(x, y)
    return b.outputs[0]


def needle_shader(n, l):
    b, a, r = n.new("ShaderNodeBsdfDiffuse"), n.new("ShaderNodeHairInfo"), n.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = (*lin(104, 142, 134), 1), (*lin(232, 242, 244), 1)  # 끝에 서리
    l.new(a.outputs["Intercept"], r.inputs[0])
    l.new(r.outputs[0], b.inputs[0])
    return b.outputs[0]


def powder_shader(n, l):
    b = n.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = (0.8, 0.84, 0.9, 1)
    b.inputs["Emission Color"].default_value = (*FOG, 1)
    b.inputs["Emission Strength"].default_value = 0.5  # 작은 알갱이의 그늘이 흙처럼 보이지 않게
    return b.outputs[0]


POWDER = fogged("powder", powder_shader)
SNOW, BARK, NEEDLE = fogged("snow", snow_shader), fogged("bark", bark_shader), fogged("needle", needle_shader)


# ---------- 나무 ----------
def grid_faces(a, b, wrap=False):
    i, k = np.arange(a - 1)[:, None], np.arange(b if wrap else b - 1)[None]
    return np.stack([i * b + k, i * b + (k + 1) % b, (i + 1) * b + (k + 1) % b, (i + 1) * b + k], -1).reshape(-1, 4)


def tubes(lines, K=8):
    """(점들, 반지름들) 목록 → 튜브 메시"""
    V_, F, off = [], [], 0
    a = np.linspace(0, 2 * math.pi, K, endpoint=False)
    for P, r in lines:
        t = unit(np.gradient(P, axis=0))
        x = unit(np.cross(t, [0.31, 0.92, 0.23]))
        y = np.cross(t, x)
        V_.append((P[:, None] + np.asarray(r)[:, None, None] * (np.cos(a)[None, :, None] * x[:, None] + np.sin(a)[None, :, None] * y[:, None])).reshape(-1, 3))
        F.append(grid_faces(len(P), K, True) + off)
        off += len(P) * K
    return np.concatenate(V_), np.concatenate(F)


def fir(seed, h=7.0):
    """층층이 처진 가지에 눈이 소복한 전나무: (줄기, 눈, 잎) 데이터"""
    r = np.random.default_rng(seed)
    SV, SF, ND, off = [], [], [], 0
    s, c = np.linspace(0, 1, 18), np.linspace(-1, 1, 13)
    for u in np.linspace(0.10, 0.965, 15):
        R = 0.30 * h * (1 - u) ** 0.8 + 0.10
        cnt = max(5, int(11 * (1 - u) + 4))
        for a in np.arange(cnt) * 2 * math.pi / cnt + r.uniform(0, 6):
            L, a = R * r.uniform(0.82, 1.12), a + r.normal(0, 0.1)
            d, w = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
            z0 = u * h + r.normal(0, 0.05)

            def at(q, side):
                """가지 면 위의 점: q 길이 방향, side 옆 방향(-1~1)"""
                half = 0.42 * L * np.sin(np.pi * np.clip(q, 0, 1) ** 0.75) ** 0.7 + 0.02
                z = z0 - 0.30 * L * q - 0.22 * L * q ** 2 + 0.12 * L * q ** 4 - 0.35 * half * side ** 2
                return d * (q * L)[..., None] + w * (side * half)[..., None] + np.stack([0 * q, 0 * q, z], -1)

            Q, C = np.meshgrid(s, c, indexing="ij")
            ed = 0.90 + 0.14 * noise(np.stack([Q * 9, C * 3 + a * 5], -1), 1.6, seed)
            P = at(0.03 + Q * 0.93, C * ed)
            th = (0.05 + 0.075 * L) * np.sqrt(np.clip(1 - C ** 2, 0, 1)) * np.sqrt(np.clip(np.sin(np.pi * np.clip(Q * 0.94 + 0.05, 0, 1)), 0, 1))
            th = th * (1 + 0.35 * noise(P, 7, seed + 1))
            top, bot = P + np.stack([0 * th, 0 * th, th + 0.015], -1), P - np.stack([0 * th, 0 * th, 0.2 * th], -1)
            f = grid_faces(18, 13)
            SV += [top.reshape(-1, 3), bot.reshape(-1, 3)]
            SF += [f + off, f[:, ::-1] + off + 18 * 13]
            off += 2 * 18 * 13
            n = int(330 * L)
            q, side = r.uniform(0.05, 1.0, n), r.uniform(-1, 1, n)
            p = at(q, side)
            out = unit(d * 0.8 + w * (side * 0.9)[:, None] + np.array([0, 0, -0.45]) + r.normal(0, 0.28, (n, 3)))
            k = (r.uniform(0.10, 0.19, n) * (0.7 + 0.3 * L))[:, None]
            ND.append(np.stack([p, p + out * k * 0.55, p + out * k - [0, 0, 0.02]], 1))
    nd = np.concatenate(ND)
    cu = bpy.data.hair_curves.new("needles")
    cu.add_curves([3] * len(nd))
    cu.attributes["position"].data.foreach_set("vector", nd.astype("f4").ravel())
    ra = cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")
    ra.data.foreach_set("value", np.tile([0.010, 0.009, 0.003], len(nd)).astype("f4"))
    cu.materials.append(NEEDLE)
    z = np.linspace(-0.3, h * 0.99, 12)
    trunk = tubes([(np.c_[0 * z, 0 * z, z], np.interp(z, [-0.3, 0.3, h], [0.26, 0.19, 0.02]))], 12)
    return mesh("trunk", *trunk, BARK), mesh("firsnow", np.concatenate(SV), np.concatenate(SF), SNOW), cu


def bare(seed, h=8.0):
    """잎 없는 나무: 가지 위쪽에 눈이 얹힌다"""
    r = np.random.default_rng(seed)
    wood, cap = [], []

    def grow(p, d, L, rad, lev):
        n = 12
        P = [np.array(p, float)]
        for _ in range(n - 1):
            d = unit(d + r.normal(0, 0.07 + 0.05 * lev, 3) + np.array([0, 0, 0.05]))
            P.append(P[-1] + d * L / (n - 1))
        P = np.array(P)
        R = rad * np.linspace(1, 0.45 if lev == 0 else 0.25, n)
        wood.append((P, R))
        if lev:
            k = np.sin(np.linspace(0.12, 1, n) * math.pi) ** 0.4
            cap.append((P + np.array([0, 0, 1]) * (R * 0.75)[:, None], (R * 0.85 + 0.018) * k + 0.001))
        if lev < 3:
            for q in r.uniform(0.35 if lev == 0 else 0.25, 0.98, (9, 5, 4)[lev]):
                i = int(q * (n - 1))
                a = r.uniform(0, 6.28)
                nd = unit(unit(P[min(i + 1, n - 1)] - P[max(i - 1, 0)]) * 0.55 + np.array([math.cos(a), math.sin(a), 0.25]) * 0.8)
                grow(P[i], nd, L * r.uniform(0.32, 0.5) * (1.15 - 0.4 * q), R[i] * 0.55, lev + 1)

    grow((0, 0, -0.3), np.array([0, 0, 1.0]), h, 0.17, 0)
    return mesh("wood", *tubes(wood), BARK), mesh("cap", *tubes(cap), SNOW)


forest = link("forest", None)
FIRS, BARES = [fir(s) for s in range(4)], [bare(s) for s in (21, 22, 23)]
spots = []
for _ in range(6000):  # 카메라가 보는 쪽(+x)에만, 서로 겹치지 않게
    x, y = rng.uniform(2.7, 44), rng.uniform(-17, 52)
    s = rng.uniform(0.34, 0.6) if x < 4.6 else rng.uniform(0.75, 1.3)
    if all((x - a) ** 2 + (y - b) ** 2 > (1.75 * (s + c)) ** 2 for a, b, c in spots):
        spots.append((x, y, s))
for x, y, s in spots:
    kind = BARES[rng.integers(3)] if x > 4.6 and rng.random() < 0.28 else FIRS[rng.integers(4)]
    rz = rng.uniform(0, 6.28)
    for d in kind:
        o = link("tree", d, forest)
        o.location, o.rotation_euler.z, o.scale = (x, y, 0), rz, (s, s, s * rng.uniform(0.98, 1.02))
print(f"[forest] {len(spots)} trees", flush=True)


# ---------- 지오메트리 노드 ----------
class Geo:
    """입력 geometry 를 바꾸는 노드 묶음을 짧게 쓰기 위한 도우미"""

    def __init__(s, name):
        s.g = bpy.data.node_groups.new(name, "GeometryNodeTree")
        s.g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        s.g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        s.inp, s.out = s.add("NodeGroupInput").outputs[0], s.add("NodeGroupOutput").inputs[0]

    def add(s, kind, *ins, **props):
        n = s.g.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        for i, v in enumerate(ins):
            s.put(n.inputs[i], v)
        return n

    def put(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            s.g.links.new(v, sock)
        elif v is not None:
            sock.default_value = v

    def math(s, op, *ins):
        return s.add("ShaderNodeMath", *ins, operation=op).outputs[0]

    def attr(s, name, kind="FLOAT"):
        return s.add("GeometryNodeInputNamedAttribute", name, data_type=kind).outputs[0]

    def xyz(s, x, y, z):
        return s.add("ShaderNodeCombineXYZ", x, y, z).outputs[0]

    def move(s, geo, offset, position=None):
        n = s.add("GeometryNodeSetPosition")
        s.put(n.inputs["Geometry"], geo)
        s.put(n.inputs["Offset"], offset)
        s.put(n.inputs["Position"], position)
        return n.outputs[0]

    def use(s, o):
        o.modifiers.new("geo", "NODES").node_group = s.g


# ---------- 달리기 ----------
def track(t, *pts):
    x, y = zip(*pts)
    if t <= x[0] or t >= x[-1]:
        return y[0] if t <= x[0] else y[-1]
    i = np.searchsorted(x, t, "right") - 1
    u = (t - x[i]) / (x[i + 1] - x[i])
    return y[i] + (y[i + 1] - y[i]) * u * u * (3 - 2 * u)


def phase(t, sx):
    """0 = 다리가 맨 앞, 0~π 땅을 밀고, π~2π 들어서 앞으로"""
    return 2 * math.pi * t / T + (0 if sx > 0 else math.pi)


def bounce(t):
    return 0.14 * (0.5 + 0.5 * math.cos(2 * phase(t, 1)))


def spring(target, k, c):
    x = v = 0.0
    out, sub = [], 20
    for f in range(-48, N):  # 2초 먼저 달리게 해 첫 장면부터 출렁인다
        if f >= 0:
            out.append(x)
        for j in range(sub):
            t, dt = (f + j / sub) / FPS, 1 / FPS / sub
            v += (k * (target(t) - x) - c * v) * dt
            x += v * dt
    return out


def vel(t):
    return (bounce(t + 0.01) - bounce(t - 0.01)) / 0.02


flap = spring(lambda t: 0.13 - 0.16 * vel(t), 260, 12)
back = spring(lambda t: 0.16 - 0.06 * vel(t), 200, 12)
swing = spring(lambda t: 0.16 - 0.14 * vel(t), 220, 12)
root = O["root"]
rig.reset()
STEPS = 8  # anim.py 의 눈 감는 단계 수
follow = link("follow", None)
rad = math.radians

def set_eyes(blink, smile, fr):
    """감은 정도(0~1)에 맞는 단계만 보이게 한다"""
    kind, c = ("blink", blink) if blink > smile else ("smile", smile)
    step = round(c * STEPS)
    for o in O:
        if o.name.startswith(("lid_", "lash_", "eye_")):
            on = o.name.split(".")[0] == f"lid_{kind}{step}" if o.name.startswith("lid_") else step == 0
            o.hide_render = o.hide_viewport = not on
            o.keyframe_insert("hide_render", frame=fr)
            o.keyframe_insert("hide_viewport", frame=fr)


GAIT = 0.26, 0.20, rad(48), rad(10), -0.10, -0.06  # 디딘 비율, 발 높이, 뒤꿈치 떼기, 발끝 들기, 디딘 자리, 눈에 빠지는 깊이
for f in range(N):
    t, fr = f / FPS, f + 1
    a = phase(t, 1)
    sq = 1 - 0.05 * math.sin(a) ** 2 + 0.02
    root.location = (0, -V * t, bounce(t) - 0.06)  # 무릎을 굽혀 몸을 낮춘다
    root.rotation_euler = (rad(11), rad(3.5) * math.sin(a), rad(4) * math.cos(a))
    root.scale = (sq ** -0.5, sq ** -0.5, sq)
    rig.turn("hips", (0, 0, rad(5) * math.cos(a)))
    for sx in (-1, 1):
        p = phase(t, sx)
        rig.gait(sx, t, V, T, *GAIT)
        q = rad(8) - rad(46) * math.cos(p)  # 위팔이 앞으로 나간 각도
        e = q + rad(82) - rad(16) * math.cos(p - 0.5)  # 굽힌 아래팔은 앞으로 나올 때 더 접힌다
        rig.pose(sx, [(0.42, -math.sin(q), -math.cos(q)), (0.02, -math.sin(e), -math.cos(e)), (0.0, -math.sin(e + 0.25), -math.cos(e + 0.25))])
        rig.fingers(sx, 0.35, 0.45, 0.55)  # 가볍게 쥔 손
        rig.ear(sx, (max(back[f], 0), -sx * max(flap[f], -0.03), 0), 0.6 * flap[max(f - 2, 0)])
    rig.turn("chest", (rad(2) * math.cos(2 * a), 0, -rad(10) * math.cos(a)))  # 골반과 가슴이 반대로 비튼다
    rig.turn("head", (rad(-8) + rad(2.5) * math.cos(2 * a + 0.9), rad(-3) * math.sin(a - 0.5) + rad(track(t, (2.2, 0), (2.7, 5), (3.5, 5), (4, 2))), rad(-13) + rad(1) * math.cos(a)))
    rig.turn("star", (-max(swing[f], 0), 0, 0))
    follow.location.y = -V * t
    follow.rotation_euler.z = rad(-48 + 13 * smooth(-0.6, 4.6, t))
    set_eyes(track(t, (1.05, 0), (1.15, 1), (1.20, 1), (1.35, 0)), track(t, (2.35, 0), (2.52, 1), (3.42, 1), (3.60, 0)), fr)
    for o in (root, follow):
        for p in ("location", "rotation_euler", "scale"):
            o.keyframe_insert(p, frame=fr)
    rig.key(fr)

# 발이 닿는 순간과 자리 (화면에 나오기 전 걸음은 발자국만)
steps = [(t, sx * 0.485, -V * t + GAIT[4] - V * T * GAIT[0] / 2 - 0.14) for sx in (-1, 1) for k in range(-6, 9) for t in [T * (k + 0.25 - GAIT[0] / 2 + (0 if sx > 0 else 0.5))]]

# ---------- 눈밭: 길은 촘촘히, 나머지는 성기게 ----------
gx = np.r_[-60, -40, np.arange(-28, -1.1, 0.35), np.arange(-1.0, 1.0, 0.034), np.arange(1.1, 14, 0.25), np.arange(14, 60, 1.5)]
gy = np.r_[np.arange(-60, -18, 1.5), np.arange(-17, 11, 0.036), np.arange(11.2, 30, 0.35), np.arange(30, 90, 2)]
P = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
ax = np.abs(P[:, 0])
off = smooth(1.0, 3.6, ax)
z = 0.045 + 0.016 * noise(P, 5, 1) + 0.008 * noise(P, 14, 2) + off * (0.17 + 0.16 * noise(P, 0.9, 3) + 0.05 * noise(P, 2.6, 4)) + 0.9 * smooth(9, 45, P[:, 0]) * (1 + 0.5 * noise(P, 0.15, 5))
for x, y, s in spots:
    z += 0.20 * s * np.exp(-((P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2) / (0.75 * s) ** 2)  # 나무 밑에 쌓인 눈
dent, t0 = np.zeros(len(P)), np.full(len(P), -9.0)
for t, x, y in steps:
    d = np.hypot((P[:, 0] - x) / 0.21, (P[:, 1] - y) / 0.29)
    h = 0.12 * (1 - smooth(0.75, 1.05, d)) - 0.030 * np.exp(-((d - 1.22) / 0.16) ** 2)  # 눌린 자국과 밀려난 테두리
    m = d < 1.8
    t0[m] = np.where(np.abs(h[m]) > np.abs(dent[m]), t, t0[m])
    dent[m] = np.where(np.abs(h[m]) > np.abs(dent[m]), h[m], dent[m])
ground = link("ground", mesh("ground", np.c_[P, z], grid_faces(len(gx), len(gy))[:, ::-1], SNOW))
attr(ground.data, "dent", dent)
attr(ground.data, "t0", t0)
g = Geo("footprints")
now = g.add("GeometryNodeInputSceneTime").outputs["Seconds"]
k = g.add("ShaderNodeClamp", g.math("DIVIDE", g.math("SUBTRACT", now, g.attr("t0")), 0.05)).outputs[0]
g.put(g.out, g.move(g.inp, g.xyz(0, 0, g.math("MULTIPLY", g.math("MULTIPLY", k, g.attr("dent")), -1.0))))
g.use(ground)

# ---------- 발에 차여 튀는 눈 ----------
n = 420
p0 = np.concatenate([np.c_[x + rng.normal(0, 0.13, n), y + rng.normal(0, 0.18, n), np.full(n, 0.03)] for _, x, y in steps])
sd = np.concatenate([np.full(n, np.sign(x)) for _, x, _ in steps])
vel0 = np.c_[sd * rng.uniform(-0.3, 1.1, len(p0)), rng.uniform(-1.9, 0.9, len(p0)), rng.uniform(0.6, 2.9, len(p0)) * rng.uniform(0.3, 1, len(p0))]
puff = link("puff", mesh("puff", p0, np.empty((0, 3), int), POWDER))
attr(puff.data, "vel", vel0, "FLOAT_VECTOR")
attr(puff.data, "t0", np.repeat([s[0] for s in steps], n) + rng.uniform(0, 0.07, len(p0)) + 1 / FPS)
attr(puff.data, "size", 0.005 + 0.020 * rng.random(len(p0)) ** 4)
g = Geo("puff")
tau = g.math("SUBTRACT", g.add("GeometryNodeInputSceneTime").outputs["Seconds"], g.attr("t0"))
sc = g.add("ShaderNodeVectorMath", g.attr("vel", "FLOAT_VECTOR"), operation="SCALE")
g.put(sc.inputs["Scale"], tau)
fall = g.xyz(0, 0, g.math("MULTIPLY", g.math("MULTIPLY", tau, tau), -2.9))
pts = g.move(g.inp, g.add("ShaderNodeVectorMath", sc.outputs[0], fall, operation="ADD").outputs[0])
ball = g.add("GeometryNodeMeshIcoSphere", 1.0, 2).outputs[0]
vz = g.add("ShaderNodeSeparateXYZ", g.attr("vel", "FLOAT_VECTOR")).outputs[2]  # 땅에 떨어지면 사라진다
size = g.math("MULTIPLY", g.attr("size"), g.math("MULTIPLY", g.math("GREATER_THAN", tau, 0.0), g.math("LESS_THAN", tau, g.math("DIVIDE", vz, 2.9))))
ins = g.add("GeometryNodeInstanceOnPoints")
for name, v_ in (("Points", pts), ("Instance", ball), ("Scale", size)):
    g.put(ins.inputs[name], v_)
g.put(g.out, g.add("GeometryNodeSetMaterial", ins.outputs[0], None, POWDER).outputs[0])
g.use(puff)

# ---------- 내리는 눈 ----------
import bmesh
bm = bmesh.new()
bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1)
iv, jf = np.array([v.co[:] for v in bm.verts]), np.array([[v.index for v in f.verts] for f in bm.faces])
bm.free()
for i in range(3):
    c = np.c_[rng.uniform(-3.2, 16, 2800), rng.uniform(-24, 16, 2800), rng.uniform(0, 13, 2800)]
    rr = rng.uniform(0.010, 0.024, (len(c), 1, 1))
    me = mesh("flakes", (c[:, None] + iv[None] * rr).reshape(-1, 3), (jf[None] + np.arange(len(c))[:, None, None] * len(iv)).reshape(-1, 3), POWDER)
    o = link(f"flakes{i}", me)
    for fr in range(1, N + 2, 6):
        t = fr / FPS
        o.location = (0.25 * math.sin(1.7 * t + i * 2), 0.3 * t + 0.2 * math.sin(1.3 * t + i), -(0.75 + 0.2 * i) * t)
        o.keyframe_insert("location", frame=fr)

# ---------- 빛과 카메라 ----------
n = scene.world.node_tree.nodes
n["Background"].inputs[0].default_value = (*FOG, 1)
n["Background"].inputs[1].default_value = 0.78
l = scene.world.node_tree.links  # 화면에 보이는 하늘은 안개와 같은 흰색, 빛의 세기는 따로
lp, seen, mx = n.new("ShaderNodeLightPath"), n.new("ShaderNodeBackground"), n.new("ShaderNodeMixShader")
seen.inputs[0].default_value = (*FOG, 1)
l.new(lp.outputs["Is Camera Ray"], mx.inputs[0])
l.new(n["Background"].outputs[0], mx.inputs[1])
l.new(seen.outputs[0], mx.inputs[2])
l.new(mx.outputs[0], next(x for x in n if x.type == "OUTPUT_WORLD").inputs[0])


def light(name, kind, loc, target, power, color, size, parent=None, only_hero=False):
    d = bpy.data.lights.new(name, kind)
    d.energy, d.color = power, color
    if kind == "SUN":
        d.angle = size
    else:
        d.shape, d.size = "DISK", size
    o = link(name, d, parent)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    if only_hero:
        o.light_linking.receiver_collection = hero
    return o


light("sun", "SUN", (-7.8, -1.5, 6.6), (0, 0, 0), 2.6, (1.0, 0.93, 0.84), rad(4))
light("face", "AREA", (1.5, -6, 3.0), (0, 0, 1.7), 170, (1, 0.97, 0.94), 4.0, follow, True)
light("rim", "AREA", (3.0, 4.0, 4.2), (0, 0, 1.8), 330, (0.92, 0.96, 1.0), 2.5, follow, True)
c = bpy.data.cameras.new("runcam")
c.lens = 47
cam = link("runcam", c, follow)
cam.location = (0.45, -10.5, 1.55)
cam.rotation_euler = (Vector((0.45, 0, 1.62)) - cam.location).to_track_quat("-Z", "Y").to_euler()
c.dof.use_dof, c.dof.focus_distance, c.dof.aperture_fstop = True, 10.0, 0.6
scene.camera = cam

# ---------- 렌더 ----------
r = scene.render
r.fps, scene.frame_start, scene.frame_end = FPS, 1, N
r.resolution_x, r.resolution_y = A.res * 16 // 9, A.res
r.use_persistent_data = True
r.use_motion_blur, r.motion_blur_shutter = True, 0.25
r.image_settings.file_format = "PNG"
scene.cycles.samples = A.samples
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
if A.save:
    bpy.ops.wm.save_as_mainfile(filepath=A.save, compress=True)
print("[ready]", flush=True)
for fr in A.only or range(A.frames[0], A.frames[1] + 1):
    t1 = time.time()
    scene.frame_set(fr)
    r.filepath = f"{A.out.rstrip('/')}/{fr:04d}.png"
    bpy.ops.render.render(write_still=True)
    print(f"[frame] {fr} {time.time() - t1:.1f}s", flush=True)
