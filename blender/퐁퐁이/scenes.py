"""'퐁퐁이의 크리스마스'의 단독 씬을 3D로 옮긴 시험: 0 = 저녁 눈 마을 걷기, 52 = 밤 침실 잠, 68 = 아침 침실 선물.

Blender -b pongpong_run.blend --python scenes.py -- --scene 0 --out frames/ [--res 1080] [--samples 64] [--only 1 20] [--save x.blend]
퐁퐁이·전나무·눈 재질은 run.py --save 로 만든 pongpong_run.blend 것을 쓴다.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig  # 온몸 뼈대

ap = argparse.ArgumentParser()
ap.add_argument("--scene", type=int, required=True, choices=(0, 52, 68))
ap.add_argument("--out", required=True)
ap.add_argument("--save")
ap.add_argument("--res", type=int, default=1080)
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--only", type=int, nargs="+")
A = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
FPS, N = 24, {0: 89, 52: 84, 68: 95}[A.scene]  # 원본 씬 길이
scene = bpy.context.scene
O, M = bpy.data.objects, bpy.data.materials
rng = np.random.default_rng(5)
rad = math.radians

# ---------- run.py 장면 비우기 ----------
FIRS = [[bpy.data.meshes[f"trunk{s}"], bpy.data.meshes[f"firsnow{s}"], bpy.data.hair_curves[f"needles{s}"]] for s in ("", ".001", ".002", ".003")]
BARES = [[bpy.data.meshes[f"wood{s}"], bpy.data.meshes[f"cap{s}"]] for s in ("", ".001", ".002")]
for o in list(O):
    o.animation_data_clear()
    if o.name.startswith(("tree", "forest", "ground", "puff", "follow", "sun", "face", "rim", "runcam")) or (o.name.startswith("flakes") and A.scene != 0):
        O.remove(o)
root, chest, head = O["root"], O["chest"], O["head_piv"]
rig.reset()
root.rotation_euler, root.scale = (0, 0, 0), (1, 1, 1)
root.location = (0, 0, 0)


# ---------- 공통 ----------
def lin(r, g, b):
    return ((np.array([r, g, b]) / 255 + 0.055) / 1.055) ** 2.4


def rgba(c):
    return (*lin(*c), 1)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def noise(p, f, seed=0):
    r = np.random.default_rng(seed)
    return sum(np.sin(p @ (unit(r.normal(size=p.shape[-1])) * f * r.uniform(0.6, 1.6)) + r.uniform(0, 6.28)) for _ in range(6)) / 3


def track(t, *pts):
    x, y = zip(*pts)
    if t <= x[0] or t >= x[-1]:
        return y[0] if t <= x[0] else y[-1]
    i = np.searchsorted(x, t, "right") - 1
    u = (t - x[i]) / (x[i + 1] - x[i])
    return y[i] + (y[i + 1] - y[i]) * u * u * (3 - 2 * u)


def spring(target, k, c):
    """목표를 늦게 따라가며 출렁이는 값 (2초 먼저 돌려 첫 장면부터 이어진다)"""
    x = v = 0.0
    out, sub = [], 20
    for f in range(-48, N):
        if f >= 0:
            out.append(x)
        for j in range(sub):
            v += (k * (target((f + j / sub) / FPS) - x) - c * v) / FPS / sub
            x += v / FPS / sub
    return out


def link(name, data, parent=None, loc=(0, 0, 0), rot=(0, 0, 0)):
    o = O.new(name, data)
    scene.collection.objects.link(o)
    o.parent, o.location, o.rotation_euler = parent, loc, rot
    return o


def mesh(name, v, f, mat, col=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(v).tolist(), [], np.asarray(f).tolist())
    me.shade_smooth()
    me.materials.append(mat)
    if col is not None:
        me.attributes.new("col", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[col, np.ones(len(col))].astype("f4").ravel())
    return me


def grid_faces(a, b, wrap=False):
    i, k = np.arange(a - 1)[:, None], np.arange(b if wrap else b - 1)[None]
    return np.stack([i * b + k, i * b + (k + 1) % b, (i + 1) * b + (k + 1) % b, (i + 1) * b + k], -1).reshape(-1, 4)


def sheet(name, X, Y, Z, mat, thick=0.0, col=None, **kw):
    o = link(name, mesh(name, np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(*X.shape), mat, col), **kw)
    if thick:
        o.modifiers.new("t", "SOLIDIFY").thickness = thick
    return o


def box(size, loc, mat, parent=None, rot=(0, 0, 0), bevel=0.02, name="box"):
    x, y, z = np.array(size) / 2
    v = [(a * x, b * y, c * z) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    o = link(name, mesh(name, v, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], mat), parent, loc, rot)
    if bevel:
        b = o.modifiers.new("b", "BEVEL")
        b.width, b.segments, b.harden_normals = bevel, 3, True
    else:
        o.data.shade_flat()
    return o


def ball(r, loc, mat, parent=None, name="ball", rot=(0, 0, 0)):
    """r: 반지름 하나 또는 (x, y, z)"""
    t, p = np.meshgrid(np.linspace(0.001, math.pi - 0.001, 24), np.linspace(0, 2 * math.pi, 32, endpoint=False), indexing="ij")
    v = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1).reshape(-1, 3) * r
    return link(name, mesh(name, v, grid_faces(24, 32, True), mat), parent, loc, rot)


def tube(P, r, mat, parent=None, flat=1.0, K=12, name="tube", side=(0.0, 1.0, 0.02), **kw):
    """점들을 따라가는 관. flat < 1 이면 납작한 리본"""
    P = np.asarray(P, float)
    t = unit(np.gradient(P, axis=0))
    x = unit(np.cross(t, side))
    y = np.cross(t, x)
    a = np.linspace(0, 2 * math.pi, K, endpoint=False)
    r = np.broadcast_to(r, len(P))[:, None, None]
    v = P[:, None] + r * (np.cos(a)[None, :, None] * x[:, None] * flat + np.sin(a)[None, :, None] * y[:, None])
    return link(name, mesh(name, v.reshape(-1, 3), grid_faces(len(P), K, True), mat), parent, **kw)


def snow_cap(w, d, h, seed=0, **kw):
    """위로 볼록하게 쌓인 눈 (가로 w, 깊이 d, 두께 h)"""
    X, Y = np.meshgrid(np.linspace(-1, 1, max(12, int(w * 14))), np.linspace(-1, 1, max(10, int(d * 14))), indexing="ij")
    p = np.stack([X * w / 2, Y * d / 2], -1)
    ex, ey = (1 - np.abs(X)) * w / 2, (1 - np.abs(Y)) * d / 2
    e = np.sqrt(np.clip(np.minimum(np.minimum(ex, ey) / (h * 1.1), 1), 0, 1))
    wob = 0.05 * noise(p, 5, seed)
    return sheet("cap3", p[..., 0] * (1 + wob * (ey > 0)), p[..., 1] * (1 + wob), h * e * (1 + 0.22 * noise(p, 4, seed + 1)) - 0.03 * (1 - e), M["snow"], 0.04, **kw)


class Nodes:
    def __init__(s, tree):
        s.g = tree

    def add(s, kind, *ins, named={}, **props):
        n = s.g.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (*enumerate(ins), *named.items()):
            s.put(n.inputs[k], v)
        return n

    def put(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            s.g.links.new(v, sock)
        elif v is not None:
            sock.default_value = v


def principled(m):
    return next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")  # 노드 이름은 언어 설정에 따라 다르다


def paint(name, c0, c1, scale=(1, 1, 1), rough=0.6, bump=0.15, pattern=None, detail=5, **inputs):
    """두 색을 잡음으로 섞은 재질. pattern(nodes, 좌표) 가 있으면 (색, 높이) 를 돌려받아 그 위에 잡음을 곱한다"""
    m = M.new(name)
    m.use_nodes = True
    s = Nodes(m.node_tree)
    b = principled(m)
    b.inputs["Roughness"].default_value = rough
    for k, v in inputs.items():
        b.inputs[k.replace("_", " ")].default_value = v
    co = s.add("ShaderNodeTexCoord").outputs["Object"]
    nz = s.add("ShaderNodeTexNoise", s.add("ShaderNodeMapping", co, named={"Scale": scale}).outputs[0], named={"Scale": 1.0, "Detail": detail}).outputs[0]
    ramp = s.add("ShaderNodeValToRGB", nz)
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.32, 0.68
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = rgba(c0), rgba(c1)
    col, h = ramp.outputs[0], nz
    if pattern:
        pc, ph = pattern(s, co)
        mx = s.add("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
        for i, v in ((0, 1.0), (6, pc), (7, col)):
            s.put(mx.inputs[i], v)
        col = mx.outputs[2]
        h = s.add("ShaderNodeMath", s.add("ShaderNodeMath", nz, 0.25, operation="MULTIPLY").outputs[0], ph, operation="ADD").outputs[0]
    s.put(b.inputs["Base Color"], col)
    s.put(b.inputs["Normal"], s.add("ShaderNodeBump", named={"Strength": bump, "Distance": 0.03, "Height": h}).outputs[0])
    return m


def bricks(w, h, gap, c0, c1, mortar, along):
    def build(s, co):
        x = s.add("ShaderNodeSeparateXYZ", co).outputs
        uv = s.add("ShaderNodeCombineXYZ", *((x[1], x[0]) if along == "floor" else (s.add("ShaderNodeMath", x[0], x[1], operation="ADD").outputs[0], x[2])))
        n = s.add("ShaderNodeTexBrick", uv.outputs[0], rgba(c0), rgba(c1), rgba(mortar), named={"Scale": 1.0, "Mortar Size": gap, "Mortar Smooth": 0.3, "Brick Width": w, "Row Height": h})
        return n.outputs[0], s.add("ShaderNodeMath", 1.0, n.outputs[1], operation="SUBTRACT").outputs[0]
    return build


def glow(name, color, power):
    m = M.new(name)
    m.use_nodes = True
    b = principled(m)
    b.inputs["Base Color"].default_value = rgba(color)
    b.inputs["Emission Color"].default_value = rgba(color)
    b.inputs["Emission Strength"].default_value = power
    m.cycles.emission_sampling = "NONE"  # 작은 전구가 많아서 빛은 따로 놓은 조명이 맡는다
    return m


def cloth(name, **inputs):
    """'col' 속성을 색으로 쓰는 천"""
    m = paint(name, (255, 255, 255), (255, 255, 255), (90, 90, 90), 0.9, 0.12, Sheen_Weight=0.3, **inputs)
    s = Nodes(m.node_tree)
    s.put(principled(m).inputs["Base Color"], s.add("ShaderNodeAttribute", attribute_name="col").outputs[0])
    return m


def light(name, kind, loc, target, power, color, size, parent=None, only_hero=False):
    d = bpy.data.lights.new(name, kind)
    d.energy, d.color = power, color
    if kind == "SUN":
        d.angle = size
    elif kind == "POINT":
        d.shadow_soft_size = size
    else:
        d.shape, d.size = "DISK", size
    o = link(name, d, parent, loc)
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    if only_hero:
        o.light_linking.receiver_collection = bpy.data.collections["hero"]
    return o


def camera(loc, target, lens, focus, fstop, parent=None):
    c = bpy.data.cameras.new("cam3")
    c.lens = lens
    o = link("cam3", c, parent, loc)
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    c.dof.use_dof, c.dof.focus_distance, c.dof.aperture_fstop = True, focus, fstop
    scene.camera = o
    return o


def air(seen, ambient, power, fog=None):
    """화면에 보이는 하늘색, 주변 빛, 안개색"""
    n = scene.world.node_tree.nodes
    n["Background"].inputs[0].default_value, n["Background"].inputs[1].default_value = rgba(ambient), power
    next(x for x in n if x.type == "BACKGROUND" and x.name != "Background").inputs[0].default_value = rgba(seen)
    for m in ("snow", "bark", "needle", "powder"):
        next(x for x in M[m].node_tree.nodes if x.type == "EMISSION").inputs[0].default_value = rgba(fog or seen)


def tree(kind, x, y, s, z=0.0, rz=None):
    rz = rng.uniform(0, 6.28) if rz is None else rz
    for d in kind:
        link("tree", d, None, (x, y, z), (0, 0, rz)).scale = (s, s, s)


def needles(green, tip):
    e = next(x for x in M["needle"].node_tree.nodes if x.type == "VALTORGB").color_ramp.elements
    e[0].color, e[1].color = rgba(green), rgba(tip)


# ---------- 퐁퐁이 자세 ----------
STEPS = 8  # anim.py 의 눈 감는 단계 수


def set_eyes(blink, smile, fr):
    kind, c = ("blink", blink) if blink > smile else ("smile", smile)
    step = round(c * STEPS)
    for o in O:
        if o.name.startswith(("lid_", "lash_", "eye_")):
            on = o.name.split(".")[0] == f"lid_{kind}{step}" if o.name.startswith("lid_") else step == 0
            o.hide_render = o.hide_viewport = not on
            o.keyframe_insert("hide_render", frame=fr)
            o.keyframe_insert("hide_viewport", frame=fr)


def key(fr, *extra):
    for o in (root, *extra):
        for p in ("location", "rotation_quaternion" if o.rotation_mode == "QUATERNION" else "rotation_euler", "scale"):
            o.keyframe_insert(p, frame=fr)
    rig.key(fr)


# ---------- 0: 저녁 눈 마을 ----------
def village():
    air((112, 128, 160), (140, 158, 196), 0.75, (120, 136, 168))
    needles((70, 122, 78), (176, 200, 176))
    brick = paint("brick", (190, 180, 175), (255, 250, 245), (3, 3, 3), 0.85, 0.5, bricks(0.40, 0.15, 0.014, (214, 164, 128), (188, 134, 102), (224, 212, 200), "wall"))
    wood = paint("fence", (112, 90, 76), (160, 132, 112), (14, 14, 1.2), 0.8, 0.4)
    timber = paint("timber", (92, 58, 38), (128, 84, 54), (12, 12, 2), 0.7, 0.3)
    lamp, bulb = glow("lamp", (255, 190, 92), 3.2), glow("bulb", (255, 188, 84), 9.0)

    def house(x, y, rz, w, d, h, peak):
        e = link("house", None, None, (x, y, 0), (0, 0, rz))
        a, b = w / 2, d / 2
        v = [(-a, -b, -0.5), (a, -b, -0.5), (a, -b, h), (0, -b, peak), (-a, -b, h), (-a, b, -0.5), (a, b, -0.5), (a, b, h), (0, b, peak), (-a, b, h)]
        me = mesh("walls", v, [(1, 6, 7, 2), (0, 4, 9, 5)], brick)
        me.clear_geometry()
        me.from_pydata(v, [], [(0, 1, 2, 3, 4), (5, 9, 8, 7, 6), (1, 6, 7, 2), (0, 4, 9, 5)])
        link("walls", me, e)
        L, tilt = math.hypot(a, peak - h) + 0.45, math.atan2(peak - h, a)
        for sx in (-1, 1):  # 처마와 지붕 눈
            r = link("roof", None, e, (sx * (L / 2 - 0.02) * math.cos(tilt), 0, peak + 0.06 - L / 2 * math.sin(tilt)), (0, sx * tilt, 0))
            box((L, d + 0.6, 0.12), (0, 0, 0), timber, r)
            snow_cap(L + 0.12, d + 0.75, 0.30, int(abs(x) * 7) + 1 + sx, parent=r, loc=(0, 0, 0.05))
        cx = a * 0.5
        box((0.6, 0.6, 1.9), (cx, 0.2, peak - 0.15), brick, e, bevel=0)
        box((0.72, 0.72, 0.14), (cx, 0.2, peak + 0.80), brick, e)
        snow_cap(0.8, 0.8, 0.2, 3, parent=e, loc=(cx, 0.2, peak + 0.86))

        def window(wx, wz, ww, wh, door=False):
            box((ww + 0.2, 0.12, wh + 0.2), (wx, -b, wz), timber, e)
            box((ww, 0.05, wh), (wx, -b - 0.055, wz), lamp if not door else paint("door", (150, 72, 38), (176, 90, 48), (9, 9, 1), 0.5, 0.2), e, bevel=0.005)
            if door:
                box((ww * 0.55, 0.05, wh * 0.36), (wx, -b - 0.08, wz + wh * 0.22), lamp, e, bevel=0.005)
            else:
                box((0.06, 0.05, wh), (wx, -b - 0.09, wz), timber, e, bevel=0.01)
                box((ww, 0.05, 0.06), (wx, -b - 0.09, wz), timber, e, bevel=0.01)
                snow_cap(ww + 0.34, 0.3, 0.12, 5, parent=e, loc=(wx, -b - 0.12, wz - wh / 2 - 0.08))
        window(0, h + 0.35, 0.8, 0.9)
        window(-a * 0.52, 1.5, 0.9, 1.1)
        window(a * 0.42, 1.0, 0.95, 2.0, True)
        light("houselamp", "POINT", (x + 0.4, y - b - 1.3, 2.0), (0, 0, 0), 130, (1, 0.62, 0.28), 0.3)

    house(-4.7, 9.5, rad(24), 4.6, 5.0, 3.0, 5.9)
    house(4.9, 15.5, rad(-16), 4.2, 5.0, 2.8, 5.4)
    house(9.2, 11.0, rad(-26), 4.4, 5.0, 3.0, 5.8)
    house(-1.2, 24, rad(6), 4.4, 5.0, 2.8, 5.4)
    # 전구 단 큰 나무 둘과 뒤쪽 숲
    for x, y, s, k in ((-4.6, 3.6, 0.92, 0), (4.9, 4.0, 0.90, 1)):
        tree(FIRS[k], x, y, s, 0, 0.7)
        me = FIRS[k][1]
        p = np.empty(len(me.vertices) * 3, "f4")
        me.vertices.foreach_get("co", p)
        p = p.reshape(-1, 3)
        p = p[p[:, 1] * math.cos(0.7) + p[:, 0] * math.sin(0.7) < 0.3]  # 카메라 쪽 가지에만
        p = p[np.hypot(p[:, 0], p[:, 1]) > 0.55 * 0.30 * 7 * np.clip(1 - p[:, 2] / 7, 0, 1) ** 0.8]
        got = []
        for q in p[rng.permutation(len(p))]:
            if all(((q - g) ** 2).sum() > 0.36 ** 2 for g in got):
                got.append(q)
            if len(got) == 150:
                break
        e = link("bulbs", None, None, (x, y, 0), (0, 0, 0.7))
        e.scale = (s, s, s)
        shape = ball((0.048, 0.048, 0.062), (0, 0, 0), bulb, e)
        for q in got:
            link("ball", shape.data, e, Vector(q) * 1.03 - Vector((0, 0, 0.05)))
        light("treeglow", "POINT", (x * 0.80, y - 1.9, 2.2), (0, 0, 0), 60, (1, 0.66, 0.30), 0.8)
    for x, y, s in ((-9.5, 10, 1.1), (-8.2, 16, 1.2), (-2.0, 17, 0.9), (1.4, 21, 1.1), (8.4, 20, 1.2), (12, 17, 1.2), (3.0, 27, 1.2), (-6, 27, 1.3), (13.5, 9, 1.1)):
        tree(FIRS[rng.integers(4)], x, y, s)
    for x, y, s in ((1.8, 15, 0.8), (-12, 13, 1.0), (7.5, 25, 1.0)):
        tree(BARES[rng.integers(3)], x, y, s)
    # 벽돌 담, 나무 울타리
    for sx, x0, x1, y in ((-1, 2.75, 8, -0.6), (1, 3.05, 8, -0.9)):
        box((x1 - x0, 0.4, 1.0), (sx * (x0 + x1) / 2, y, 0.5), brick, bevel=0)
        snow_cap(x1 - x0 - 0.2, 0.52, 0.30, 8 + sx, loc=(sx * (x0 + x1 + 0.2) / 2, y, 0.98))
        box((0.56, 0.56, 1.5), (sx * x0, y, 0.75), brick, bevel=0)
        box((0.68, 0.68, 0.12), (sx * x0, y, 1.54), brick)
        ball((0.36, 0.36, 0.30), (sx * x0, y, 1.72), M["snow"])
    for sx, x0, x1, y in ((-1, 1.75, 8, 1.6), (1, 2.6, 8, 2.0)):
        for z in (0.45, 0.95):
            box((x1 - x0, 0.06, 0.12), (sx * (x0 + x1) / 2, y, z), wood)
        for i, x in enumerate(np.arange(x0, x1, 0.27)):
            post = i % 7 == 0
            h, w = (1.62, 0.20) if post else (1.22 + rng.uniform(-0.04, 0.04), 0.17)
            box((w, w if post else 0.05, h), (sx * x, y - 0.06, h / 2), wood, rot=(0, rng.normal(0, 0.012), 0))
            ball((w * 0.66, 0.13 if post else 0.07, 0.07), (sx * x, y - 0.06, h + 0.02), M["snow"])
    # 땅: 돌길과 양옆 눈 둔덕
    gx = np.r_[np.arange(-30, -5, 0.6), np.arange(-5, 6, 0.05), np.arange(6, 30, 0.6)]
    gy = np.r_[np.arange(-14, 8, 0.05), np.arange(8, 60, 0.5)]
    P = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    mid = 1.9 * smooth(1, 14, P[:, 1])  # 길은 뒤로 가며 오른쪽으로 휜다
    d = np.abs(P[:, 0] - mid) + 0.22 * noise(P, 1.3, 2)
    side = smooth(1.35, 2.3, d)
    z = side * (0.20 + 0.10 * noise(P, 1.6, 3) + 0.035 * noise(P, 5, 4))
    me = mesh("ground3", np.c_[P, z], grid_faces(len(gx), len(gy))[:, ::-1], M["snow"])
    me.attributes.new("path", "FLOAT", "POINT").data.foreach_set("value", (1 - smooth(1.15, 1.75, d)).astype("f4"))
    link("ground3", me)
    m = M["snow"].copy()  # 눈 재질에 돌길을 섞는다
    me.materials[0] = m
    s = Nodes(m.node_tree)
    b = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
    co = s.add("ShaderNodeTexCoord").outputs["Object"]
    flat = s.add("ShaderNodeMapping", co, named={"Scale": (1.35, 2.0, 0)}).outputs[0]
    edge = s.add("ShaderNodeTexVoronoi", flat, feature="DISTANCE_TO_EDGE", named={"Randomness": 0.8}).outputs["Distance"]
    cell = s.add("ShaderNodeTexVoronoi", flat, named={"Randomness": 0.8}).outputs["Color"]
    stone = s.add("ShaderNodeValToRGB", s.add("ShaderNodeSeparateColor", cell).outputs[0])
    stone.color_ramp.elements[0].color, stone.color_ramp.elements[1].color = rgba((190, 142, 108)), rgba((240, 204, 168))
    dust = s.add("ShaderNodeTexNoise", co, named={"Scale": 1.7, "Detail": 6}).outputs[0]
    top = s.add("ShaderNodeMapRange", edge, 0.03, 0.12, 0.0, 1.0).outputs[0]
    bare = s.add("ShaderNodeMapRange", dust, 0.70, 0.62, 0.0, 1.0).outputs[0]
    mul = lambda a, c: s.add("ShaderNodeMath", a, c, operation="MULTIPLY").outputs[0]
    k = mul(mul(top, bare), s.add("ShaderNodeAttribute", attribute_name="path").outputs["Fac"])
    mx = s.add("ShaderNodeMix", data_type="RGBA")
    for i, v in ((0, k), (6, (0.72, 0.77, 0.86, 1)), (7, stone.outputs[0])):
        s.put(mx.inputs[i], v)
    s.put(b.inputs["Base Color"], mx.outputs[2])
    s.put(b.inputs["Roughness"], s.add("ShaderNodeMapRange", k, 0.0, 1.0, 0.75, 0.38).outputs[0])
    old = next(x for x in m.node_tree.nodes if x.type == "BUMP")
    s.put(b.inputs["Normal"], s.add("ShaderNodeBump", named={"Strength": 0.7, "Distance": 0.06, "Height": k, "Normal": old.outputs[0]}).outputs[0])
    for i in range(3):  # 내리는 눈
        me = O[f"flakes{i}"].data
        p = np.empty(len(me.vertices) * 3, "f4")
        me.vertices.foreach_get("co", p)
        p = p.reshape(-1, 12, 3)
        c = p.mean(1)
        p[(np.abs(c[:, 0] - 6.4) < 1.5) & (c[:, 1] < 1), :, 2] -= 100  # 카메라와 얼굴 사이를 지나며 눈동자를 가리는 눈송이는 치운다
        me.vertices.foreach_set("co", p.ravel())
        for fr in range(1, N + 2, 6):
            t = fr / FPS
            O[f"flakes{i}"].location = (-6.4 + 0.25 * math.sin(1.7 * t + i * 2), 0.2 * math.sin(1.3 * t + i), -(0.75 + 0.2 * i) * t)
            O[f"flakes{i}"].keyframe_insert("location", frame=fr)


def bread_bag():
    """가슴 앞에 안은 빵 봉투"""
    paper = paint("paper", (206, 162, 112), (226, 184, 134), (5, 5, 5), 0.8, 0.35)
    crust = paint("crust", (176, 84, 30), (226, 146, 72), (4, 4, 9), 0.42, 0.45, Coat_Weight=0.3)
    seed = paint("seed", (250, 232, 196), (255, 242, 214), (3, 3, 3), 0.5, 0)
    e = link("bag", None, chest, (0, -1.13, 0.52), (rad(-5), 0, rad(-12)))
    w, d, h = 0.39, 0.18, 0.66
    u, k = np.linspace(0, 1, 160, endpoint=False), np.linspace(0, 1, 40)
    c = np.array([(-w, -d), (w, -d), (w, d), (-w, d), (-w, -d)])
    q = np.interp(u, [0, 0.33, 0.5, 0.83, 1], range(5))
    ring = np.stack([np.interp(q, range(5), c[:, i]) for i in (0, 1)], -1)
    V = np.concatenate([ring[None].repeat(40, 0), (k[:, None] * h).repeat(160, 1)[..., None]], -1)
    V[..., :2] *= (1 + 0.06 * k[:, None, None]) + 0.012 * noise(V, 9, 1)[..., None] + 0.01 * noise(V, 22, 2)[..., None]
    V[-1, :, 2] += 0.012 * np.sign(np.sin(u * 2 * math.pi * 40))  # 톱니 가장자리
    o = link("paper", mesh("paper", V.reshape(-1, 3), grid_faces(40, 160, True), paper), e)
    o.modifiers.new("t", "SOLIDIFY").thickness = 0.012
    for x, y, z, r, tilt in ((-0.20, 0.0, 0.70, (0.20, 0.15, 0.16), 0.3), (0.06, -0.06, 0.67, (0.19, 0.13, 0.14), -0.4), (0.02, 0.07, 0.76, (0.18, 0.10, 0.15), 0.1), (0.25, 0.02, 0.68, (0.15, 0.13, 0.17), -0.5)):
        b = ball(r, (x, y, z), crust, e, "bun", (0, tilt, 0))
        for _ in range(26):  # 깨
            a, c = rng.uniform(math.pi, 2 * math.pi), rng.uniform(0.15, 1.15)
            q = np.array([math.sin(c) * math.cos(a), math.sin(c) * math.sin(a), math.cos(c)])
            ball((0.011, 0.007, 0.006), q * r, seed, b, "seed", (0, 0, rng.uniform(0, 3)))
    for o in e.children_recursive:
        bpy.data.collections["hero"].objects.link(o)  # 퐁퐁이와 같은 조명을 받게
    return e


# ---------- 52, 68: 침실 ----------
WALL, BED = 3.4, (-3.1, 1.35, 0.95, 3.15, 1.10)  # 뒷벽 y, 침대 x0 x1 y0 y1 매트리스 윗면


def bedroom(night):
    air(*(((38, 52, 92), (255, 226, 196), 0.42, (52, 68, 108)) if night else ((196, 218, 244), (255, 240, 220), 0.62, (206, 222, 242))))
    needles((58, 104, 70), (176, 200, 186))
    woods = {a: paint(f"wood_{a}", (186, 122, 62), (224, 168, 104), [1.1 if a == b else 11 for b in "xyz"], 0.42, 0.10, Coat_Weight=0.15) for a in "xyz"}
    white = paint("white", (238, 226, 206), (250, 242, 226), (2, 2, 2), 0.5, 0.05)
    plaster = paint("plaster", (244, 222, 188), (250, 234, 206), (0.8, 0.8, 0.8), 0.9, 0.10)
    floor = paint("floor", (215, 205, 195), (255, 252, 248), (14, 1.0, 1), 0.36, 0.12, bricks(3.4, 0.44, 0.006, (206, 144, 84), (184, 122, 66), (96, 58, 30), "floor"), Coat_Weight=0.2)
    fabric = cloth("fabric")
    box((24, 16, 0.2), (4, -4.6, -0.1), floor, bevel=0)
    wx0, wx1, wz0, wz1 = (1.45, 3.85, 1.55, 4.9) if night else (1.9, 4.3, 1.55, 4.9)
    for x0, x1, z0, z1 in ((-4.4, wx0, 0, 9), (wx1, 16, 0, 9), (wx0, wx1, 0, wz0), (wx0, wx1, wz1, 9)):
        box((x1 - x0, 0.3, z1 - z0), ((x0 + x1) / 2, WALL + 0.15, (z0 + z1) / 2), plaster, bevel=0)
    box((0.3, 14, 9), (-4.35, WALL - 7, 4.5), plaster, bevel=0)
    box((21, 0.08, 0.42), (6.1, WALL - 0.04, 0.21), white)
    box((0.08, 14, 0.42), (-4.16, WALL - 7, 0.21), white)
    # 창문
    cx, cz, w, h = (wx0 + wx1) / 2, (wz0 + wz1) / 2, wx1 - wx0, wz1 - wz0
    for x in (wx0, wx1):
        box((0.20, 0.36, h + 0.2), (x, WALL + 0.02, cz), white)
    for z in (wz0, wz1):
        box((w + 0.2, 0.36, 0.20), (cx, WALL + 0.02, z), white)
    box((w + 0.7, 0.55, 0.12), (cx, WALL - 0.12, wz0 - 0.10), white)
    box((0.13, 0.12, h), (cx, WALL + 0.14, cz), white)
    box((w, 0.12, 0.10), (cx, WALL + 0.14, wz0 + h * 0.60), white)
    for x in (wx0 + w * 0.25, wx0 + w * 0.75):
        box((0.05, 0.06, h), (x, WALL + 0.14, cz), white)
    snow_cap(w, 0.3, 0.16, 4, loc=(cx, WALL + 0.32, wz0 + 0.08))
    # 창밖
    sheet("yard", *np.meshgrid(np.linspace(-20, 40, 40), np.linspace(3.9, 60, 40), indexing="ij"), np.full((40, 40), 0.3), M["snow"])
    for x, y, s in ((4.2, 10.5, 0.62), (6.6, 12, 0.72), (2.6, 15, 0.75), (8.6, 17, 0.9), (5.6, 20, 1.0), (0.5, 17, 0.9), (-1.5, 12, 0.7), (-4, 16, 0.9), (11, 22, 1.1)):
        tree(FIRS[rng.integers(4)], x, y, s, 0.2)
    flake = ball(0.028, (0, 0, -50), glow("flake", (250, 252, 255), 1.0))
    drift = [link("snowfall", None) for _ in range(3)]
    for i in range(420):
        link("ball", flake.data, drift[i % 3], (rng.uniform(-3, 9), rng.uniform(4.2, 10), rng.uniform(0, 9)))
    for i, e in enumerate(drift):
        for fr in range(1, N + 2, 6):
            t = fr / FPS
            e.location = (0.15 * math.sin(1.5 * t + 2 * i), 0, -(0.5 + 0.12 * i) * t)
            e.keyframe_insert("location", frame=fr)
    # 커튼: 끈에서 잘록해진다
    mint = lin(178, 216, 196)
    for sx, x_in, x_out in ((-1, wx0 + 0.45, wx0 - 0.75), (1, wx1 - 0.45, wx1 + 0.75)):
        U, Z = np.meshgrid(np.linspace(0, 1, 150), np.linspace(0.75, 5.7, 110), indexing="ij")
        tie = np.exp(-((Z - 2.35) / 0.55) ** 2)
        wide = np.interp(Z, [0.75, 2.35, 3.4, 5.7], [0.80, 0.34, 0.80, 1.0]) * (1 - 0.12 * tie)
        X = x_out + (x_in - x_out) * U * wide
        Y = WALL - 0.34 + (0.075 - 0.025 * tie) * np.sin(U * 2 * math.pi * 7 + 0.5 * np.sin(Z * 1.3)) + 0.02 * np.sin(U * 31 + Z * 2)
        shade = (0.86 + 0.14 * np.sin(U * 2 * math.pi * 7))[..., None]
        sheet("curtain", X, Y, Z, fabric, 0.012, (mint * shade).reshape(-1, 3))
        tube(np.stack([x_out + (x_in - x_out) * np.linspace(-0.05, 0.36, 20), WALL - 0.45 - 0.05 * np.sin(np.linspace(0, math.pi, 20)), 2.35 + 0.08 * np.linspace(1, -1, 20)], -1), 0.075, white, flat=0.35)
    # 침대
    x0, x1, y0, y1, top = BED
    ym = (y0 + y1) / 2
    for x, hp in ((x0, 2.55), (x1, 1.75)):
        for y in (y0, y1):
            box((0.24, 0.24, hp), (x, y, hp / 2), woods["z"], bevel=0.03)
            box((0.30, 0.30, 0.08), (x, y, hp), woods["z"], bevel=0.03)
            ball(0.16, (x, y, hp + 0.17), woods["z"])
        s = np.linspace(-1, 1, 40)
        arch = np.stack([np.full(40, x), ym + s * (y1 - y0) / 2, hp - 0.42 + 0.30 * (1 - s ** 2)], -1)
        tube(arch, 0.13, woods["y"], flat=0.55, side=(0, 0, 1))
        box((0.12, y1 - y0, 0.2), (x, ym, 0.75), woods["y"])
        for y in np.linspace(y0 + 0.24, y1 - 0.24, 11):
            t = hp - 0.42 + 0.30 * (1 - ((y - ym) / (y1 - y0) * 2) ** 2)
            box((0.055, 0.155, t - 0.75), (x, y, (t + 0.75) / 2), woods["z"], bevel=0.015)
    for y in (y0, y1):
        box((x1 - x0, 0.10, 0.34), ((x0 + x1) / 2, y, 0.66), woods["x"])
    sheets = cloth("sheets")
    m = box((x1 - x0 - 0.2, y1 - y0 - 0.06, 0.42), ((x0 + x1) / 2, ym, top - 0.21), sheets, bevel=0.10, name="mattress")
    m.data.attributes.new("col", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.tile([*lin(246, 236, 220), 1], 8).astype("f4"))
    # 화환
    wx, wz, R = (-0.70, 3.30, 0.54) if night else (-2.45, 3.75, 0.66)
    n = 15000
    a, b = rng.uniform(0, 2 * math.pi, n), rng.uniform(0, 2 * math.pi, n)
    ring = np.stack([np.cos(a), 0 * a, np.sin(a)], -1)
    o = unit(ring * np.cos(b)[:, None] + np.array([0, 1, 0]) * np.sin(b)[:, None] + np.stack([-np.sin(a), 0 * a, np.cos(a)], -1) * 0.8 + rng.normal(0, 0.3, (n, 3)))
    p = ring * R + o * 0.05
    ln = rng.uniform(0.14, 0.27, n)[:, None]
    cu = bpy.data.hair_curves.new("wreath")
    cu.add_curves([3] * n)
    cu.attributes["position"].data.foreach_set("vector", np.stack([p, p + o * ln * 0.55, p + o * ln - [0, 0, 0.015]], 1).astype("f4").ravel())
    (cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")).data.foreach_set("value", np.tile([0.010, 0.009, 0.003], n).astype("f4"))
    cu.materials.append(paint("leaf", (52, 98, 60), (96, 140, 84), (6, 6, 6), 0.7, 0))
    W = link("wreath", cu, None, (wx, WALL - 0.20, wz))
    berry = paint("berry", (224, 96, 72), (238, 122, 92), (3, 3, 3), 0.22, 0, Coat_Weight=0.5)
    gold = paint("gold", (226, 158, 78), (240, 184, 108), (3, 3, 3), 0.3, 0, Coat_Weight=0.4)
    for i, t in enumerate(np.linspace(0, 2 * math.pi, 17)[:-1] + rng.normal(0, 0.08, 16)):
        r = (0.10, 0.055, 0.075, 0.05)[i % 4]
        k = R + rng.uniform(-0.07, 0.07)
        ball(r, (k * math.cos(t), -0.25, k * math.sin(t)), (berry, gold)[i % 2], W)
    bow(W, (0, -0.24, R + 0.04), 0.62, berry)
    return woods, fabric, white


def bow(parent, loc, s, mat):
    """리본 매듭: 고리 둘, 꼬리 둘"""
    e = link("bow", None, parent, loc)
    e.scale = (s, s, s)
    t = np.linspace(0, 1, 40)
    for sx in (-1, 1):
        a = 2 * math.pi * t
        loop = np.stack([sx * 0.30 * (1 - np.cos(a)), -0.05 - 0.10 * np.sin(a / 2), 0.17 * np.sin(a) + 0.13 * (1 - np.cos(a))], -1)
        ribbon(loop, 0.105 * (0.45 + 0.55 * np.sin(a / 2)), mat, e)
        ribbon(np.stack([sx * 0.42 * t, -0.10 - 0.05 * np.sin(t * 6), -0.05 - 0.34 * t ** 1.4 + 0.03 * np.sin(t * 8)], -1), 0.05 + 0.055 * t, mat, e)
    ball((0.10, 0.09, 0.10), (0, -0.09, 0.02), mat, e)
    return e


def ribbon(P, half, mat, parent):
    """y 방향으로 폭이 있는 얇은 띠"""
    V = P[:, None] + np.stack([0 * half, half, 0 * half], -1)[:, None] * np.linspace(-1, 1, 7)[None, :, None]
    o = link("ribbon", mesh("ribbon", V.reshape(-1, 3), grid_faces(len(P), 7), mat), parent)
    o.modifiers.new("t", "SOLIDIFY").thickness = 0.014


def pillow(loc, rot, size, mat, color):
    U, V = np.meshgrid(np.linspace(-1, 1, 70), np.linspace(-1, 1, 70), indexing="ij")
    p = np.stack([U, V], -1)
    k = np.sqrt(np.clip((1 - U ** 4) * (1 - V ** 4), 0, 1))
    pin = 1 - 0.07 * (1 - np.minimum(np.abs(U), np.abs(V)) ** 2) * np.maximum(np.abs(U), np.abs(V)) ** 4  # 옆선은 안으로, 모서리는 뾰족하게
    wr = 1 + 0.05 * noise(p, 5, 2) + 0.03 * noise(p, 11, 3)
    e = link("pillow", None, None, loc, rot)
    for s in (-1, 1):
        sheet("pillow", U * pin * size[0] / 2, V * pin * size[1] / 2, s * k * wr * size[2] / 2, mat, 0, np.tile(lin(*color), (4900, 1)), parent=e)
    return e


def quilt(x0, x1, lift, bands, mat, drop=0.95):
    """침대 위 이불. lift(x, y) = 매트리스보다 솟은 높이. bands = (끝 위치 0~1, 색)"""
    _, _, y0, y1, top = BED
    ym, half = (y0 + y1) / 2, (y1 - y0) / 2 + 0.10
    X, S = np.meshgrid(np.linspace(x0, x1, 260), np.linspace(-half - drop, half + drop, 330), indexing="ij")
    p = np.stack([X, S], -1)
    over = np.maximum(np.abs(S) - half, 0)  # 옆으로 늘어진 길이
    r = 0.16
    a = np.minimum(over / r, math.pi / 2)
    y = np.minimum(np.abs(S), half) + r * np.sin(a)
    down = r * (1 - np.cos(a)) + np.maximum(over - r * math.pi / 2, 0)
    k = smooth(0.1, drop, over)
    fold = 0.5 + 0.5 * np.sin(X * 6.5 + 1.2 * np.sin(X * 1.9))
    y = y + k * 0.17 * fold + 0.02 * noise(p, 4, 6)
    Y = ym + np.sign(S) * y
    H = lift(X, ym + np.clip(S, -half, half))
    puff = np.abs(np.sin(math.pi * (X - x0) / 0.44) * np.sin(math.pi * S / 0.44)) ** 0.5  # 누빔
    puff = puff + (0.7 - puff) * np.exp(-((over - 0.10) / 0.16) ** 2)  # 접히는 모서리는 매끈하게
    Z = top + 0.07 + 0.09 * smooth(0, 0.25, H) + H * np.exp(-(over / 0.25) ** 2) - down + 0.045 * puff + 0.018 * noise(p, 3.2, 7) + 0.05 * np.exp(-((X - x0 - 0.10) / 0.10) ** 2)
    Z = np.maximum(Z, 0.06)
    u = (X - x0) / (x1 - x0)
    col = np.zeros((*X.shape, 3))
    for end, c in reversed(bands):
        col[u <= end] = lin(*c)
    return sheet("quilt", X, Y, Z, mat, 0.05, (col * (0.80 + 0.20 * puff)[..., None]).reshape(-1, 3))


def gift(loc, rz):
    wrap = paint("wrap", (152, 188, 146), (170, 204, 160), (3, 3, 3), 0.45, 0.05)
    red, cream = paint("ribbon", (222, 92, 84), (234, 112, 100), (4, 4, 4), 0.32, 0.03, Sheen_Weight=0.4), paint("starpaper", (242, 226, 176), (250, 238, 200), (3, 3, 3), 0.5, 0)
    e = link("gift", None, None, loc, (0, 0, rz))
    s, h = 1.06, 0.98
    box((s, s, h - 0.2), (0, 0, (h - 0.2) / 2), wrap, e)
    box((s + 0.10, s + 0.10, 0.27), (0, 0, h - 0.12), wrap, e)
    for a, b in ((0.17, s), (s, 0.17)):
        box((a + 0.03 * (a > 1), b + 0.03 * (b > 1), h - 0.2), (0, 0, (h - 0.2) / 2), red, e, bevel=0.006)
        box((a + 0.13 * (a > 1), b + 0.13 * (b > 1), 0.30), (0, 0, h - 0.12), red, e, bevel=0.006)
    t = np.arange(10) * math.pi / 5 + math.pi / 2
    r = np.where(np.arange(10) % 2, 0.024, 0.058)
    for face in range(4):
        f = link("side", None, e, (0, 0, 0), (0, 0, face * math.pi / 2))
        for x, z, k in ((-0.38, 0.62, 1), (-0.22, 0.40, 0.8), (-0.40, 0.20, 0.9), (0.24, 0.62, 0.8), (0.40, 0.42, 1), (0.22, 0.18, 0.9), (-0.30, 0.86, 0.8), (0.34, 0.87, 0.8)):
            out = s / 2 + (0.05 if z > 0.75 else 0) + 0.004
            sp = rng.uniform(0, 1)
            link("star3", mesh("star3", np.c_[x + k * r * np.cos(t + sp), np.full(10, -out), z + k * r * np.sin(t + sp)], [list(range(10))], cream), f)
    bow(e, (0, 0.06, h + 0.05), 1.0, red)


def body_height(x, y):
    """누운 몸을 위에서 본 높이 (매트리스 기준), 이불처럼 뭉개서"""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    b = O["body"].evaluated_get(dg)
    tree_ = BVHTree.FromObject(b, dg)
    inv = O["body"].matrix_world.inverted()
    gx, gy = np.linspace(-3.4, 1.8, 105), np.linspace(0.4, 3.7, 67)
    H = np.zeros((105, 67))
    d = (inv.to_3x3() @ Vector((0, 0, -1))).normalized()
    for i, a in enumerate(gx):
        for j, c in enumerate(gy):
            hit = tree_.ray_cast(inv @ Vector((a, c, 6)), d)[0]
            if hit:
                H[i, j] = max((O["body"].matrix_world @ hit).z - BED[4], 0)
    H[H > 0] += 0.03
    I, J = np.meshgrid(gx, gy, indexing="ij")
    G = np.max([H[i, j] - 0.62 * np.hypot(I - gx[i], J - gy[j]) for i, j in zip(*np.nonzero(H > 0))] + [0 * H], axis=0)  # 천처럼 완만하게 흘러내린다
    w = np.exp(-(np.arange(-6, 7) / 2.0) ** 2)
    for ax in (0, 1):  # 가장자리를 부드럽게 늘어뜨리되 몸보다 낮아지지 않게
        G = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 6, "edge"), w / w.sum(), "valid"), ax, G)
    G = np.maximum(G, H)
    for ax in (0, 1):
        G = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 1, "edge"), [0.25, 0.5, 0.25], "valid"), ax, G)
    i, j = np.clip((x - gx[0]) / (gx[1] - gx[0]), 0, 103.99), np.clip((y - gy[0]) / (gy[1] - gy[0]), 0, 65.99)
    a, c = i.astype(int), j.astype(int)
    u, v = i - a, j - c
    return (G[a, c] * (1 - u) + G[a + 1, c] * u) * (1 - v) + (G[a, c + 1] * (1 - u) + G[a + 1, c + 1] * u) * v


# ---------- 장면별 ----------
if A.scene == 0:
    village()
    bag = bread_bag()
    V, T = 1.05, 0.84  # 걷는 속도, 두 걸음에 걸리는 시간
    follow = link("follow", None)
    camera((0.0, -9.6, 1.95), (0.0, 0, 1.75), 50, 8.9, 0.9, follow)
    light("key", "AREA", (-3.6, -6.0, 4.6), (0, 0, 1.6), 560, (1, 0.93, 0.84), 3.5, follow, True)
    light("fill", "AREA", (4.0, -6.0, 2.4), (0, 0, 1.5), 170, (0.90, 0.94, 1.0), 4.0, follow, True)
    light("rim", "AREA", (2.6, 4.0, 4.0), (0, 0, 1.8), 330, (1, 0.72, 0.42), 2.0, follow, True)
    light("dusk", "SUN", (-5, -6, 8), (0, 0, 0), 1.5, (0.80, 0.87, 1.0), rad(12))

    def lift_(t):
        return 0.045 * (0.5 - 0.5 * math.cos(4 * math.pi * t / T))

    def rate(t):
        return (lift_(t + 0.01) - lift_(t - 0.01)) / 0.02

    flap = spring(lambda t: 0.05 - 0.22 * rate(t), 200, 9)
    for f in range(N):
        t, fr = f / FPS, f + 1
        a = 2 * math.pi * t / T
        root.location = (0.02 * math.sin(a), -V * t, lift_(t))
        root.rotation_euler = (rad(1), rad(2.6) * math.sin(a), rad(2.5) * math.cos(a))
        rig.turn("hips", (0, rad(1.5) * math.sin(a), rad(3) * math.cos(a)))
        for sx in (-1, 1):
            rig.gait(sx, t, V, T, 0.60, 0.10, rad(36), rad(14))
            rig.fingers(sx, 0.35, 0.40, 0.45)
            rig.aim(sx, (-0.14, -0.84, -0.36), 1.25)
            rig.ear(sx, (0.03 * math.sin(a), -sx * max(flap[f], -0.03), 0), 0.6 * flap[max(f - 2, 0)])
        rig.turn("head", (rad(2) + rad(1.2) * math.cos(2 * a + 0.8), rad(track(t, (0.4, 0), (1.2, 5), (2.2, 5), (3.1, -2))) - rad(3) * math.sin(a), -rad(5) * math.cos(a)))
        follow.location.y = -V * t
        set_eyes(track(t, (1.60, 0), (1.72, 1), (1.76, 1), (1.92, 0)), 0, fr)
        key(fr, follow)
elif A.scene == 52:
    woods, fabric, white = bedroom(True)
    cam_at, cam_to = Vector((2.5, -5.9, 4.6)), Vector((-0.45, 1.75, 1.75))
    camera(cam_at, cam_to, 45, 8.2, 1.6)
    al, ro = rad(22), rad(30)  # 상체를 세운 각도, 카메라 쪽으로 돌아누운 각도
    z = Vector((-math.cos(al), 0, math.sin(al)))
    y = Vector((-math.sin(al), 0, -math.cos(al)))
    B = (Matrix((y.cross(z), y, z)).transposed() @ Matrix.Rotation(-ro, 3, "Z"))
    root.rotation_euler = B.to_euler()
    root.location = Vector((0.02, 1.95, BED[4] - 0.08))
    root.scale = (0.92, 0.92, 0.92)
    rig.size(("hips", "spine", "chest"), 1, 0.80)  # 누우면 배가 납작해진다
    for sx in (-1, 1):
        rig.leg(sx, rad(10), 0, rad(40))  # 발은 아래로 뻗는다
        rig.fingers(sx, 0.35, 0.45, 0.50)
    bpy.context.view_layer.update()
    neck = head.matrix_world.translation.copy()
    # 얼굴은 카메라에서 조금 비켜 위를 보고, 화면에서 왼쪽으로 기운다
    look = ((cam_at - neck).normalized() + Vector((0.15, 0.05, 0.42))).normalized()
    up = (Vector((-0.75, 0.25, 0.80)) - look * Vector((-0.75, 0.25, 0.80)).dot(look)).normalized()
    F = Matrix(((-look).cross(up), -look, up)).transposed()
    HEAD = (B.transposed() @ F)
    center = neck + F @ Vector((0, 0, 0.55))
    pillow(center + Vector((-0.38, 0.10, -0.52)), (0, rad(40), 0), (1.4, 2.0, 0.62), cloth("pillowcase"), (250, 242, 228))
    pillow(Vector((-2.30, 2.05, 1.32)), (0, rad(12), 0), (1.4, 2.0, 0.6), M["pillowcase"], (244, 232, 212))
    q = quilt(-0.72, 1.18, body_height, ((0.42, (248, 234, 210)), (0.80, (176, 214, 192)), (1, (248, 234, 210))), fabric)
    q.shape_key_add(name="Basis")
    breath = q.shape_key_add(name="breath")  # 숨 쉴 때 몸 위쪽만 오르내린다
    co = np.empty(len(q.data.vertices) * 3, "f4")
    q.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[:, 2] += 0.055 * np.clip(co[:, 2] - BED[4] - 0.25, 0, 0.8)
    breath.data.foreach_set("co", co.ravel())
    light("lamp", "AREA", (-1.2, -4.2, 5.4), (-1.4, 1.6, 1.6), 340, (1, 0.90, 0.76), 2.6)
    light("front", "AREA", (4.4, -4.0, 3.0), (-1.2, 1.6, 1.7), 130, (1, 0.92, 0.84), 3.5)
    light("moon", "SUN", (3.4, 9, 6.2), (0.4, 0, 0), 1.6, (0.62, 0.76, 1.0), rad(3))
    for f in range(N):
        t, fr = f / FPS, f + 1
        b = 0.5 - 0.5 * math.cos(2 * math.pi * t / 3.5)  # 씬 길이에 숨 한 번: 이어 붙여도 매끈하다
        rig.size(("spine", "chest"), 1 + 0.020 * b, 0.80 + 0.027 * b, 1 + 0.010 * b)
        rig.turn("head", HEAD @ Matrix.Rotation(rad(1.6) * b, 3, "X"))
        rig.aim(-1, (0.10, -0.95, -0.42 + 0.02 * b), 1.15)
        rig.aim(1, (0.10, -0.60, -0.66 + 0.02 * b), 1.05)
        for sx in (-1, 1):
            rig.ear(sx, (0, -sx * (0.02 + 0.015 * b), 0))
        breath.value = b
        breath.keyframe_insert("value", frame=fr)
        set_eyes(1, 0, fr)
        key(fr)
else:
    woods, fabric, white = bedroom(False)
    camera((0.25, -10.4, 2.35), (0.25, 0, 1.80), 50, 10.0, 1.6)
    x0, x1, y0, y1, top = BED
    pillow((x0 + 0.78, (y0 + y1) / 2, top + 0.42), (0, rad(28), 0), (1.25, 1.95, 0.55), cloth("pillowcase"), (176, 214, 190))
    quilt(x0 + 1.25, x1 - 0.16, lambda x, y: 0.04 * np.ones_like(x), ((0.22, (248, 226, 188)), (1, (176, 214, 192))), fabric)
    gift((2.0, -0.15, 0), rad(-28))
    light("sun3", "SUN", (4.2, 9.0, 6.4), (0, 0, 0), 4.5, (1, 0.80, 0.50), rad(3))
    light("key", "AREA", (-3.8, -7.0, 5.0), (0, 0, 1.6), 720, (1, 0.95, 0.88), 3.5)
    light("fill", "AREA", (3.0, -8.0, 1.2), (0, 0, 1.6), 330, (1, 0.95, 0.90), 4.0)
    spark = ball(0.016, (0, 0, -50), glow("spark", (255, 226, 160), 5.0))  # 햇살 속 반짝이
    for i in range(70):
        o = link("ball", spark.data, None)
        c, ph = np.array([rng.uniform(-2.5, 4.2), rng.uniform(-1.5, 2.6), rng.uniform(1.0, 4.4)]), rng.uniform(0, 6.28)
        for fr in range(1, N + 2, 8):
            t = fr / FPS
            o.location = c + [0.10 * math.sin(0.9 * t + ph), 0, 0.09 * t]
            o.scale = [0.25 + 0.75 * abs(math.sin(1.6 * t + ph))] * 3
            o.keyframe_insert("location", frame=fr)
            o.keyframe_insert("scale", frame=fr)
    HOPS = ((0.62, 1.04, 0.30), (1.24, 1.68, 0.36), (2.62, 3.04, 0.28))  # (뜨는 때, 닿는 때, 높이)

    def hop(t):
        return sum(4 * h * (t - a) * (b - t) / (b - a) ** 2 for a, b, h in HOPS if a < t < b)

    def rate(t):
        return (hop(t + 0.01) - hop(t - 0.01)) / 0.02

    flap = spring(lambda t: -0.10 * rate(t) if rate(t) < 0 else -0.02 * rate(t), 220, 13)
    swing = spring(lambda t: 0.10 * abs(rate(t)), 160, 10)
    sq = [(0.30, 1)]
    for a, b, h in HOPS:
        sq += [(a - 0.09, 0.91), (a + 0.04, 1.05), ((a + b) / 2, 1.0), (b - 0.04, 1.03), (b + 0.08, 0.91)]
    sq += [(3.36, 1.02), (3.55, 1)]
    # 팔 자세 (위팔, 아래팔, 손 방향): 두 손 모으기, 뛰기 전 내리기, 만세, 선물 가리키기
    HOLD = np.array([(0.35, -0.35, -0.85), (-0.35, -0.90, 0.25), (-0.45, -0.55, 0.70)])
    DIP = np.array([(0.50, -0.10, -0.85), (0.15, -0.90, -0.30), (0.05, -0.90, 0.10)])
    CHEER = np.array([(0.90, -0.35, 0.15), (0.30, -0.50, 0.85), (0.05, -0.35, 0.95)])
    POINT = np.array([(0.62, -0.60, 0.00), (0.72, -0.62, 0.48), (0.80, -0.60, 0.10)])
    # 손가락 (엄지, 앞, 뒤 굽힘, 벌림)
    HALF, OPEN, ONE = np.array([(0.4, 0.5, 0.55, 0), (0, -0.05, -0.05, 0.45), (0.7, 0, 0.95, 0)])
    for f in range(N):
        t, fr = f / FPS, f + 1
        s = track(t, *sq)
        root.scale = (s ** -0.5, s ** -0.5, s)
        root.location = (-0.19, -0.1, hop(t))
        root.rotation_euler.z = rad(track(t, (0.3, 6), (1.2, 2), (1.9, 12), (2.5, 12), (3.0, 4)))  # 가운데에 선물 쪽을 한 번 본다
        lean = track(t, (1.70, 0), (2.05, 1), (2.24, 1), (2.52, 0))  # 선물 쪽으로 몸을 기울인다
        rig.turn("hips", (0, rad(2.5) * math.sin(2 * math.pi * 1.05 * t) * (1 - lean), 0))
        for sx in (-1, 1):
            q = t - (0.07 if sx < 0 else 0)  # 두 팔이 똑같이 움직이지 않게 한쪽이 살짝 늦다
            look = POINT if sx > 0 else HOLD
            P = track(q, (0.30, HOLD), (0.54, DIP), (0.84, CHEER), (1.62, CHEER), (2.06, look), (2.28, look), (2.56, DIP), (3.00, CHEER))
            up = track(q, (0.55, 0), (0.85, 1), (1.65, 1), (1.85, 0), (2.60, 0), (2.90, 1))  # 흔드는 세기
            w = 2 * math.pi * 2.1 * q
            P = P + np.array([(0, 0, 0.9 * flap[f]), (0.28 * math.sin(w) * up, 0, 0), (0.55 * math.sin(w - 0.9) * up, 0, 0)])  # 아래팔을 흔들면 손이 늦게 따라온다
            rig.pose(sx, P, 1.10, 0.12 * up, 1.2 * track(q, (0.45, 0), (0.95, 1), (1.50, 1), (2.10, 0), (2.45, 0), (3.05, 1)))
            rig.ear(sx, (0, -sx * max(flap[f], -0.05), 0), 0.8 * flap[max(f - 2, 0)])
            # 손가락: 살짝 쥐기 → 활짝 펴기 → 가리키기 → 활짝 펴기
            c = track(q, (0.40, HALF), (0.80, OPEN), (1.65, OPEN), (2.04, ONE if sx > 0 else HALF), (2.34, ONE if sx > 0 else HALF), (2.62, HALF), (2.90, OPEN))
            rig.fingers(sx, *c)
            air = sum(max(0, 1 - abs(2 * (t - a) / (b - a) - 1)) for a, b, h in HOPS)
            tap = rad(-24) * max(0, math.sin(2 * math.pi * 2.0 * (t - 3.25))) * (t > 3.25) * (sx > 0)  # 끝에 한쪽 발가락을 까딱인다
            rig.leg(sx, -0.42 * air * (1.15 if sx > 0 else 0.85), 0.75 * air, 0.40 * air, 0.30 * air + tap)
        rig.turn("spine", (rad(5) * lean, rad(5) * lean - rad(2.5) * math.sin(2 * math.pi * 1.05 * t) * (1 - lean), 0))
        rig.turn("chest", (rad(-3) * track(t, (0.55, 0), (0.85, 1), (1.7, 1), (2.0, 0), (2.6, 0), (2.9, 1)), rad(4) * lean, rad(8) * lean))
        rig.turn("head", (rad(track(t, (0.3, 0), (0.9, -5), (1.7, -3), (2.1, 3), (2.5, 3), (2.9, -5), (3.6, -2))), rad(track(t, (0.4, 0), (1.0, -4), (1.6, 5), (2.2, 4), (2.9, -3), (3.6, 0))), rad(track(t, (1.6, 0), (2.0, 12), (2.45, 12), (2.8, 0)))))
        rig.turn("star", (-max(swing[f], 0), 0, 0))
        set_eyes(track(t, (1.86, 0), (1.95, 1), (1.99, 1), (2.12, 0)), track(t, (2.66, 0), (2.84, 1), (3.50, 1), (3.68, 0)), fr)
        key(fr)

# ---------- 렌더 ----------
r = scene.render
r.fps, scene.frame_start, scene.frame_end = FPS, 1, N
r.resolution_x, r.resolution_y = A.res * 16 // 9, A.res
r.use_persistent_data = True
r.use_motion_blur, r.motion_blur_shutter = True, 0.22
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
for fr in A.only or range(1, N + 1):
    t1 = time.time()
    scene.frame_set(fr)
    r.filepath = f"{A.out.rstrip('/')}/{fr:04d}.png"
    bpy.ops.render.render(write_still=True)
    print(f"[frame] {fr} {time.time() - t1:.1f}s", flush=True)
