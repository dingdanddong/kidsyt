"""퐁퐁이 4초 애니메이션: 숨쉬기 → 깜빡임 → 갸웃 → 폴짝 뛰며 눈웃음 (처음과 끝 자세가 같아 반복 재생된다).

Blender -b pongpong.blend --python anim.py -- --out frames/ [--res 1080] [--samples 64] [--frames 1 96 | --only 1 20 40] [--save pongpong_anim.blend]
모델은 build.py --save 로 만든 pongpong.blend 를 그대로 쓴다.
"""
import argparse
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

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
scene = bpy.context.scene
O, M = bpy.data.objects, bpy.data.materials
EX, EZ, EA, EB = O["head"].get("eye", (0.349, 2.170, 0.141, 0.137))  # build.py 눈의 중심과 반지름
LASHES = np.reshape(O["head"].get("lash", (6, 0.052, 24, 0.045)), (-1, 2))
ED = 0.020  # 눈의 깊이


def link(name, data, parent=None):
    o = O.new(name, data)
    scene.collection.objects.link(o)
    o.parent = parent
    return o


def pivot(name, loc, parent, kids):
    """loc 를 축으로 도는 빈 물체 (쉬는 자세에서는 모두 이동만 있다)"""
    e = link(name, None, parent)
    base = Vector((0, 0, 0))
    p = parent
    while p:
        base += p.location
        p = p.parent
    e.location = Vector(loc) - base
    for k in kids:
        O[k].parent = e
        O[k].location -= Vector(loc)
    return e


# ---------- 뼈대 ----------
root = pivot("root", (0, 0, 0), None, [])
chest = pivot("chest", (0, 0, 0), root, [])
bones = rig.build(chest)
rig.hang(bones, O["scarf"], "chest")
rig.hang(bones, O["star"], "star")
head = pivot("head_piv", (0, 0.05, 1.50), None, ["head", *[o.name for o in O if o.parent is None and o.name.startswith("head_")and o.name != "head_piv"]])
rig.hang(bones, head, "head")


# ---------- 감은 눈: 얼굴 피부와 얼굴 털(lid_fur)을 눈 위로 펼친다. 단계마다 물체 하나씩 만들어 두고 바꿔 보인다 ----------
def lin(r, g, b):
    c = np.array([r, g, b]) / 255
    return ((c + 0.055) / 1.055) ** 2.4


def tube(P, bev, K=8):
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    ref = np.cross(T, [0.0, 1.0, 0.0])
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    b = np.cross(T, ref)
    a = np.linspace(0, 2 * math.pi, K, endpoint=False)
    r = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(bev)), bev)[:, None, None]
    return (P[:, None] + r * (np.cos(a)[None, :, None] * ref[:, None] + np.sin(a)[None, :, None] * b[:, None])).reshape(-1, 3)


def read(data, kind, k):
    x = np.empty(len(data) * k, "f4")
    data.foreach_get(kind, x)
    return x.reshape(-1, k).astype(float)


STEPS = 8  # 눈을 감는 단계 수 (run.py 와 같다)
CLOSED = {"blink": math.radians(-22), "smile": math.radians(38)}  # 감은 선의 높이각
FUR = O["lid_fur"]
STRANDS = read(FUR.data.attributes["position"].data, "vector", 3).reshape(len(FUR.data.curves), -1, 3)
RADIUS = read(FUR.data.attributes["radius"].data, "value", 1).reshape(len(STRANDS), -1)
COLOR = read(FUR.data.attributes["col"].data, "color", 4)
me = O["head"].data
P0 = read(me.vertices, "co", 3)
q = np.clip((1.0 - np.hypot((np.abs(P0[:, 0]) - EX) / EA, (P0[:, 2] - EZ) / EB)) / 0.08, 0, 1)
P0[:, 1] -= (P0[:, 1] < 0) * 0.05 * q * q * (3 - 2 * q)  # build.py 가 눈 밑에 판 자리를 도로 메운 얼굴 면
BVH = BVHTree.FromPolygons(P0.tolist(), [p.vertices[:] for p in me.polygons])
SKIN = read(me.attributes["lid"].data, "color", 4)
TREE = KDTree(len(P0))
for i, p in enumerate(P0):
    TREE.insert(p, i)
TREE.balance()


def lid_state(sx, eye, kind, step):
    c = step / STEPS
    end = math.sin(CLOSED[kind])
    top = math.sin(math.pi / 2 + (CLOSED[kind] - math.pi / 2) * c)
    low = math.sin(-math.pi / 2 + (CLOSED[kind] + math.pi / 2) * (c ** 3 if kind == "blink" else c))
    R, loc, sc = np.array(eye.rotation_quaternion.to_matrix()), np.array(eye.location), eye.scale.x
    out = Vector(R @ [0, -1, 0])

    def world(a, d, b):
        return loc + np.stack([a * sc, -d, b], -1) @ R.T

    def height(a, b):
        """눈 평면에서 잰 눈꺼풀 높이: 얼굴 면을 따르되 눈알이 있는 만큼만 부드럽게 올라온다"""
        face = np.array([3 - (BVH.ray_cast(Vector(p) + out * 3, -out)[3]) for p in world(a, 0 * a, b)])
        r2 = np.clip(1 - (a / EA) ** 2 - (b / EB) ** 2, 0, 1)
        ball = ED * (1 - 0.85 * c) * np.sqrt(r2) + 0.008 if step < STEPS else face  # 다 감으면 얼굴 면 그대로
        return np.maximum(face, ball)

    def slide(a, b):
        """감은 자리 b 를 이 단계의 자리로 옮긴다: 윗눈꺼풀은 위로, 아랫눈꺼풀은 아래로 접힌다"""
        rim = EB * np.sqrt(np.clip(1 - (a / EA) ** 2, 1e-6, 1))
        up = b > rim * end
        q = np.where(up, (b - rim * end) / (rim * (1 - end)), (rim * end - b) / (rim * (1 + end)))
        return np.where(up, rim * (top + (1 - top) * q), rim * (low - (1 + low) * q))

    # 털
    m = STRANDS[:, 0, 0] * sx > 0
    P = STRANDS[m]
    q = (P[:, 0] - loc) @ R
    a, b = q[:, 0] / sc, q[:, 2]
    b2 = np.where(np.hypot(a / EA, b / EB) > 0.97, b, slide(a, b))  # 경계의 털은 얼굴에 붙어 있다
    P = P + (world(a, height(a, b2) - 0.004, b2) - world(a, -q[:, 1], b))[:, None]
    cu = bpy.data.hair_curves.new("lid")
    cu.add_curves([P.shape[1]] * len(P))
    cu.attributes["position"].data.foreach_set("vector", P.astype("f4").ravel())
    (cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")).data.foreach_set("value", RADIUS[m].astype("f4").ravel())
    cu.attributes.new("col", "FLOAT_COLOR", "CURVE").data.foreach_set("color", COLOR[m].astype("f4").ravel())
    cu.materials.append(M["fur"])
    # 피부 두 장(윗눈꺼풀, 아랫눈꺼풀)과 눈꺼풀 선, 속눈썹
    V, F, mat, off = [], [], [], 0

    def add(v, n, k, wrap, slot):
        nonlocal off
        i, j = np.arange(n - 1)[:, None], np.arange(k if wrap else k - 1)[None]
        V.append(v)
        F.append(np.stack([i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j], -1).reshape(-1, 4) + off)
        mat.extend([slot] * len(F[-1]))
        off += len(v)

    t, k = (x.ravel() for x in np.meshgrid(np.linspace(0, math.pi, 49), np.linspace(0, 1, 17), indexing="ij"))
    a, rim = 1.35 * EA * np.cos(t), EB * np.sin(t)  # 눈보다 조금 넓게, 가장자리는 얼굴 밑으로 넣어 테두리가 안 보이게
    lip = EB * np.sqrt(np.clip(1 - (a / EA) ** 2, 0, 1))
    for e0, e1 in ((top, 1.35), (low, -1.35)):
        b = lip * e0 * (1 - k) + rim * e1 * k
        h = height(a, b)
        p = world(a, h, b)
        add(world(a, h - 0.05 * np.clip(np.hypot((np.abs(p[:, 0]) - EX) / EA, (p[:, 2] - EZ) / EB) - 1, 0, 1), b), 49, 17, False, 0)

    skin = off

    def edge(t, k):
        a, b = np.cos(t) * sx * EA * k, np.sin(t) * top * EB * k
        return np.stack([a, -height(a, b) - 0.018, b], -1)

    def put(line, bev):
        add(world(*(tube(line, bev) * [1, -1, 1]).T), len(line), 8, True, 1)

    shut = 1 - max(top, 0)
    put(edge(np.radians(np.linspace(12 - 6 * shut, 172, 60)), 1.0), [0.005, 0.013, 0.014, 0.012, 0.004])
    for deg, ln in LASHES:
        g, k = math.radians(deg), np.linspace(0, 1, 12)[:, None]
        d = np.array([math.cos(g) * sx, -0.15, math.sin(g) * 0.35 - 0.1 - 0.25 * shut])
        put(edge(np.array([g]), 0.985) + d * ln * k + np.array([0, 0, 0.05]) * k ** 2, [0.011, 0.010, 0.002])
    me = bpy.data.meshes.new("lid")
    me.from_pydata(np.concatenate(V).tolist(), [], np.concatenate(F).tolist())
    me.shade_smooth()
    me.materials.append(M["skin"])
    me.materials.append(M["eye"])
    me.polygons.foreach_set("material_index", mat)
    col = np.concatenate([SKIN[[TREE.find(p)[1] for p in np.concatenate(V)[:skin]]], np.tile([*lin(74, 50, 45), 1], (off - skin, 1))])
    me.attributes.new("col", "FLOAT_COLOR", "POINT").data.foreach_set("color", col.astype("f4").ravel())
    for data in (me, cu):
        link(f"lid_{kind}{step}", data, O["head"])
    if step < STEPS:  # 감는 만큼 납작해진 눈알
        o = link(f"lid_{kind}{step}", eye.data, O["head"])
        o.matrix_local = eye.matrix_local @ Matrix.Diagonal((1, 1 - 0.85 * c, 1, 1))


for sx in (-1, 1):
    for kind in CLOSED:
        for step in range(1, STEPS + 1):
            lid_state(sx, O["eye_L" if sx < 0 else "eye_R"], kind, step)
O.remove(FUR)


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


# ---------- 움직임 (초 단위) ----------
def track(t, *pts):
    """(시각, 값) 사이를 부드럽게 잇는다"""
    x, y = zip(*pts)
    if t <= x[0] or t >= x[-1]:
        return y[0] if t <= x[0] else y[-1]
    i = np.searchsorted(x, t, "right") - 1
    u = (t - x[i]) / (x[i + 1] - x[i])
    return y[i] + (y[i + 1] - y[i]) * u * u * (3 - 2 * u)


UP, DOWN, H = 2.54, 3.00, 0.42  # 발이 떨어지는 때, 닿는 때, 뛰는 높이


def hop(t):
    u = (t - UP) / (DOWN - UP)
    return 4 * H * u * (1 - u) if 0 < u < 1 else 0.0


def tilt(t):
    return math.radians(track(t, (0.95, 0), (1.07, -1.5), (1.38, 10), (1.90, 9), (2.25, 0)))


def spring(target, k, c):
    """목표를 늦게 따라가며 출렁이는 값 (프레임마다)"""
    x = v = 0.0
    out = []
    sub = 20
    for f in range(N):
        out.append(x)
        for j in range(sub):
            t, dt = (f + j / sub) / FPS, 1 / FPS / sub
            v += (k * (target(t) - x) - c * v) * dt
            x += v * dt
    return np.array(out)


def vel(t):
    return (hop(t + 0.01) - hop(t - 0.01)) / 0.02


flap = np.maximum(spring(lambda t: -0.11 * vel(t) if vel(t) < 0 else -0.02 * vel(t), 220, 13), -0.05)  # 귀가 들리는 각도
sway = spring(lambda t: -0.55 * tilt(t), 130, 10)  # 갸웃할 때 귀는 아래로 처진다
swing = np.maximum(spring(lambda t: 0.10 * abs(vel(t)), 160, 10), 0)  # 별은 앞으로만 들린다
assert abs(flap[-1]) < 0.03 and abs(sway[-1]) < 0.02 and abs(swing[-1]) < 0.03, "끝 자세가 처음과 이어지지 않음"

# 팔 자세 (위팔, 아래팔, 손 방향): 뒤로 젖혀 준비, 뛰며 벌림, 내려앉으며 굽힘
BACK = np.array([(0.40, 0.25, -0.88), (0.30, -0.10, -0.95), (0.25, -0.05, -0.97)])
JUMP = np.array([(0.85, -0.25, -0.20), (0.70, -0.40, 0.55), (0.45, -0.35, 0.82)])
LAND = np.array([(0.45, -0.20, -0.85), (0.20, -0.75, -0.60), (0.20, -0.80, -0.35)])
for f in range(N):
    t, fr = f / FPS, f + 1
    b = (1 - math.cos(math.pi * t)) / 2  # 숨: 2초에 한 번
    rig.size(("spine", "chest"), 1 + 0.022 * b, 1 + 0.030 * b, 1 + 0.020 * b)
    sq = track(t, (2.24, 1), (2.44, 0.90), (UP + 0.03, 1.05), (2.77, 1.0), (DOWN - 0.03, 1.04), (DOWN + 0.09, 0.89), (3.28, 1.025), (3.44, 0.995), (3.6, 1))
    root.scale = (sq ** -0.5, sq ** -0.5, sq)
    root.location.z = hop(t)
    nod = track(t, (2.24, 0), (2.44, 5), (2.62, -5), (2.9, -2), (DOWN + 0.10, 6), (3.34, -1), (3.55, 0))
    rig.turn("head", (math.radians(nod), tilt(t), 0))
    rig.turn("spine", (math.radians(0.8 * nod), -0.25 * tilt(t), 0))
    air = track(t, (UP - 0.02, 0), (2.70, 1), (2.90, 1), (DOWN, 0))
    spread = track(t, (2.44, 0), (2.70, 0.30), (2.95, 0.30), (3.3, 0))
    arm = track(t, (2.26, rig.REST), (2.44, BACK), (2.72, JUMP), (2.90, JUMP), (3.16, LAND), (3.45, rig.REST))
    for sx in (-1, 1):
        rig.pose(sx, arm)
        rig.fingers(sx, spread=spread)
        rig.leg(sx, -0.35 * air, 0.60 * air, 0.45 * air, 0.3 * air)
        rig.ear(sx, (0, -sx * flap[f] + max(sx * sway[f], -0.03) * sx, 0), 0.7 * flap[max(f - 2, 0)])
    rig.turn("star", (-swing[f], 0, 0))
    set_eyes(track(t, (0.50, 0), (0.60, 1), (0.66, 1), (0.82, 0)), track(t, (2.40, 0), (2.56, 1), (3.38, 1), (3.56, 0)), fr)
    for p in ("location", "rotation_euler", "scale"):
        root.keyframe_insert(p, frame=fr)
    rig.key(fr)

# ---------- 렌더 ----------
cam = scene.camera
cam.data.lens = 78  # 뛰어도 화면 안에 들게 조금 넓게
cam.rotation_euler = (Vector((0, 0, 1.62)) - cam.location).to_track_quat("-Z", "Y").to_euler()
r = scene.render
r.fps, scene.frame_start, scene.frame_end = FPS, 1, N
cam.data.sensor_fit, cam.data.sensor_height = "VERTICAL", 36
r.resolution_x, r.resolution_y = A.res * 16 // 9, A.res
r.use_persistent_data = True
r.use_motion_blur, r.motion_blur_shutter = True, 0.2
r.image_settings.file_format = "PNG"
scene.cycles.samples = A.samples
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
if A.save:
    bpy.ops.wm.save_as_mainfile(filepath=A.save, compress=True)
for fr in A.only or range(A.frames[0], A.frames[1] + 1):
    t0 = time.time()
    scene.frame_set(fr)
    r.filepath = f"{A.out.rstrip('/')}/{fr:04d}.png"
    bpy.ops.render.render(write_still=True)
    print(f"[frame] {fr} {time.time() - t0:.1f}s", flush=True)
