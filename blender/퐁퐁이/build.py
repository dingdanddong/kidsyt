"""퐁퐁이 3D 모델 (기준: ref_front/left/back/right.png — 키 2.90 = 1000px, 바닥 y=1050. 꼬리 없음).

Blender -b --factory-startup --python build.py -- --out still.png [--res 640] [--samples 48] [--density 0.35] [--save pongpong.blend]
좌표: x 오른쪽, -y 카메라 쪽, z 위. 바닥 z=0, 머리 꼭대기 z≈2.9.
"""
import argparse
import math
import sys
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--save")
ap.add_argument("--res", type=int, default=640)
ap.add_argument("--samples", type=int, default=48)
ap.add_argument("--density", type=float, default=0.35)  # 1 = 최종 털 수
ap.add_argument("--az", type=float, default=0)  # 카메라를 옆으로 돌리는 각도 (80 = ref_left, 180 = ref_back, -80 = ref_right)
ap.add_argument("--crop", type=float, nargs=4)  # 확대 확인: x0 x1 y0 y1 (0~1, 아래가 0)
ap.add_argument("--alpha", action="store_true")  # 배경을 투명하게 (윤곽 비교용)
A = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
T0 = time.time()
rng = np.random.default_rng(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


# ---------- 공통 ----------
def lin(r, g, b):
    c = np.array([r, g, b]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


ORANGE, CREAM, LAV = lin(231, 201, 175), lin(235, 227, 212), lin(200, 184, 207)
PINK, BLUSH, BROWN = lin(212, 154, 154), lin(244, 170, 166), lin(158, 122, 94)
MINT, WOOL, DARK = lin(126, 172, 164), lin(195, 185, 169), lin(48, 28, 24)
EAR_COLOR = ORANGE, LAV  # 왼쪽(-x), 오른쪽
CHIN = 0.18  # 턱 그늘
CHEEK = 0.550, 1.965, 0.48  # 볼 홍조 자리(x, z)와 진하기
BROW, NOSE, MOUTH = lin(174, 130, 104), lin(196, 124, 128), lin(134, 78, 76)
SLEEVE = ORANGE  # 손목 위 팔
IRIS = lin(48, 35, 33), lin(108, 76, 67), 0.70  # 홍채 위쪽 색, 아래쪽 색, 눈동자 크기


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bright(c):
    """털끼리 반사하며 진해지는 만큼 미리 밝힌 색 (어두운 색은 그대로)"""
    c = np.clip(c, 0, 1)
    return c ** (0.55 + 0.6 * (1 - c.max(-1, keepdims=True)))


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def noise(p, f, seed=0):
    """부드러운 -1~1 잡음 (사인 합)."""
    r = np.random.default_rng(seed)
    out = 0
    for _ in range(5):
        d = unit(r.normal(size=3)) * f * r.uniform(0.6, 1.6)
        out = out + np.sin(p @ d + r.uniform(0, 6.28))
    return out / 3


def link(name, data, parent=None):
    o = bpy.data.objects.new(name, data)
    scene.collection.objects.link(o)
    o.parent = parent
    return o


def mesh_obj(name, verts, faces, mat=None, col=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts).tolist(), [], np.asarray(faces).tolist())
    me.shade_smooth()
    if col is not None:
        set_col(me, col)
    if mat:
        me.materials.append(mat)
    return link(name, me)


def set_col(me, col):
    col = np.clip(col, 0, 1)
    a = me.attributes.new("col", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.c_[col, np.ones(len(col))].astype("f4").ravel())


def verts_of(me):
    v = np.empty(len(me.vertices) * 3, "f4")
    me.vertices.foreach_get("co", v)
    return v.reshape(-1, 3).astype(float)


def sphere(sub=6):
    me = bpy.data.meshes.new("s")
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1)
    bm.to_mesh(me)
    bm.free()
    f = np.empty(len(me.polygons) * 3, "i4")
    me.polygons.foreach_get("vertices", f)
    return verts_of(me), f.reshape(-1, 3)


# ---------- 재질 ----------
def material(name, rough=0.6, **inputs):
    """'col' 속성을 색으로 쓰는 Principled."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes
    b = n["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    for k, v in inputs.items():
        b.inputs[k.replace("_", " ")].default_value = v
    a = n.new("ShaderNodeAttribute")
    a.attribute_name = "col"
    m.node_tree.links.new(a.outputs["Color"], b.inputs["Base Color"])
    return m


def fur_material():
    m = bpy.data.materials.new("fur")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    n.clear()
    out = n.new("ShaderNodeOutputMaterial")
    a = n.new("ShaderNodeAttribute")
    a.attribute_name = "col"
    h = n.new("ShaderNodeBsdfHairPrincipled")
    h.parametrization = "COLOR"
    h.inputs["Roughness"].default_value = 0.42
    h.inputs["Radial Roughness"].default_value = 0.6
    h.inputs["Random Roughness"].default_value = 0.2
    d = n.new("ShaderNodeBsdfDiffuse")
    mx = n.new("ShaderNodeMixShader")
    mx.inputs[0].default_value = 0.6  # 파스텔 털이 탁해지지 않게 확산을 섞는다
    l.new(a.outputs["Color"], h.inputs["Color"])
    l.new(a.outputs["Color"], d.inputs["Color"])
    l.new(h.outputs[0], mx.inputs[1])
    l.new(d.outputs[0], mx.inputs[2])
    e, add = n.new("ShaderNodeEmission"), n.new("ShaderNodeAddShader")
    e.inputs["Strength"].default_value = 0.025  # 그늘진 털 사이가 거뭇해지지 않게
    l.new(a.outputs["Color"], e.inputs["Color"])
    l.new(mx.outputs[0], add.inputs[0])
    l.new(e.outputs[0], add.inputs[1])
    l.new(add.outputs[0], out.inputs["Surface"])
    return m


FUR = fur_material()
SKIN = material("skin", 0.9, Emission_Strength=0.35)
HAND = material("hand", 0.9, Emission_Strength=0.08)  # 손가락을 굽히면 늘어난 손등이 털 사이로 비쳐서, 털과 밝기를 맞춘다
YARN = material("yarn", 0.85, Sheen_Weight=0.4, Emission_Strength=0.05)
for m in (SKIN, YARN):  # 틈이 거뭇해지지 않게 제 색으로 살짝 빛난다
    m.node_tree.links.new(next(n for n in m.node_tree.nodes if n.type == "ATTRIBUTE").outputs["Color"], m.node_tree.nodes["Principled BSDF"].inputs["Emission Color"])
GLOSS = material("eye", 0.3, Specular_IOR_Level=0.0)  # 반짝임은 그려 넣은 것만 보이게
SATIN = material("satin", 0.35, Coat_Weight=0.3)
SOFT = material("nose", 0.6)
LASH = lin(74, 50, 45)  # 눈 테두리와 속눈썹


# ---------- 털 ----------
def curves_obj(name, pts, radius, col, mat):
    """pts (N,K,3), radius (N,K), col (N,3)"""
    N, K = pts.shape[:2]
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([K] * N)
    cu.attributes["position"].data.foreach_set("vector", pts.astype("f4").ravel())
    r = cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", radius.astype("f4").ravel())
    c = cu.attributes.new("col", "FLOAT_COLOR", "CURVE")
    c.data.foreach_set("color", np.c_[col, np.ones(N)].astype("f4").ravel())
    cu.materials.append(mat)
    return link(name, cu)


def scatter(obj, n):
    """면적에 비례해 뿌린 점과 법선."""
    me = obj.data
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, "i4")
    me.loop_triangles.foreach_get("vertices", t)
    t = t.reshape(-1, 3)
    v = verts_of(me)
    nr = np.empty(len(me.vertices) * 3, "f4")
    me.vertex_normals.foreach_get("vector", nr)
    nr = nr.reshape(-1, 3)
    e = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    area = np.linalg.norm(e, axis=1)
    i = rng.choice(len(t), int(n * area.sum() / 2), p=area / area.sum())
    a, b = rng.random((2, len(i)))
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    w = np.c_[1 - a - b, a, b][..., None]
    return (v[t[i]] * w).sum(1), unit((nr[t[i]] * w).sum(1))


DENSITY = 150000  # 단위 넓이당 털 수 (density 1)


def fur(obj, color_fn, length_fn, flow_fn, keep_fn=None, lean=0.88, K=6):
    p, n = scatter(obj, DENSITY * A.density)
    if keep_fn is not None:
        k = keep_fn(p)
        p, n = p[k], n[k]
    N = len(p)
    f = flow_fn(p, n)
    f = f - (f * n).sum(1, keepdims=True) * n  # 겉면을 따라 눕는 방향만
    m = np.linalg.norm(f, axis=1, keepdims=True)
    f, lay = f / np.maximum(m, 0.35), 0.35 + 0.65 * np.clip(m / 0.35, 0, 1)  # 귀 끝처럼 방향이 갈라지는 곳은 털을 세워 맨살이 안 보이게
    f = f + 0.38 * np.c_[noise(p, 5, 1), noise(p, 5, 2), noise(p, 5, 3)] + rng.normal(0, 0.16, (N, 3))
    f = unit(f - (f * n).sum(1, keepdims=True) * n)
    L0 = length_fn(p)
    L = L0 * rng.uniform(0.7, 1.12, N) * (1 + 0.15 * noise(p, 9, 4))
    fly = rng.random(N) < 0.04  # 윤곽을 부드럽게 하는 긴 잔털
    L = np.where(fly, L * 1.25, L)
    s = np.linspace(0, 1, K)
    pts = np.empty((N, K, 3))
    pts[:, 0] = p - n * 0.004
    for j in range(1, K):
        t = (s[j] * lean * np.where(fly, 0.6, 1.0))[:, None]
        d = unit(n * (1 - t * lay) + f * (0.45 + t) * lay + rng.normal(0, 0.05, (N, 3)))
        pts[:, j] = pts[:, j - 1] + d * (L / (K - 1))[:, None]
    # 끝이 뭉치는 털 다발
    size, best, seed = 0.040, np.full(N, 9.0), np.zeros((N, 3))
    for o in np.ndindex(3, 3, 3):  # 흩어진 씨앗 가운데 가장 가까운 것끼리 한 뭉치
        k = np.floor(p / size) + o - 1.0
        d = (((k + np.mod(np.sin(k @ np.array([[12.99, 39.35, 73.16], [78.23, 11.14, 52.24], [37.72, 83.16, 9.15]])) * 43758.5, 1)) * size - p) ** 2).sum(1)
        m = d < best
        best[m], seed[m] = d[m], k[m]
    _, g = np.unique(seed.astype(np.int64) @ np.array([1, 4001, 4001 ** 2]), return_inverse=True)
    cnt = np.bincount(g)
    for j in range(1, K):
        c = np.stack([np.bincount(g, pts[:, j, a]) / cnt for a in range(3)], 1)[g]
        pts[:, j] += (c - pts[:, j]) * (0.18 * s[j] ** 1.4 * np.clip(L / 0.07, 0, 1) ** 1.5)[:, None]
    thick = min(1 / math.sqrt(A.density), 1.8)  # 털이 적은 미리보기는 굵게
    rad = 0.00125 * thick * (1 - s ** 2 * 0.85)[None] * rng.uniform(0.8, 1.2, (N, 1))
    col = bright(color_fn(p)) * rng.uniform(0.93, 1.05, (N, 1))  # 털끼리 반사하며 진해지는 만큼 밝게
    tone = np.clip(0.30 * rng.random(len(cnt))[g] ** 2 + 0.75 * rng.random(N) ** 2 + 0.10 * noise(p, 12, 8), 0, 1)[:, None] * np.clip(L0 / 0.095, 0.4, 1)[:, None] ** 1.5  # 뭉치와 가닥마다 조금씩 진한 결
    col = col * (1 - tone * (1 - (col / col.max(1, keepdims=True)) ** 1.1 * 0.92))
    col = np.clip(col, 0, 1)
    o = curves_obj(obj.name + "_fur", pts, rad, col, FUR)
    o.parent = obj
    print(f"[fur] {obj.name}: {N}", flush=True)
    return o


# ---------- 머리 ----------
def lathe(s, cz, hz, table, n=2.3):
    """높이마다 반폭·앞·뒤 두께를 준 덩어리. s = 단위 공, table = (z, 반폭, 앞, 뒤)"""
    T = np.array(table)
    t = (T[:, 0] - cz) / hz
    base = np.sqrt(np.maximum(1 - s[:, 2] ** 2, 0))
    w, f, b = (np.polyval(np.polyfit(t, c / np.sqrt(1 - t ** 2), 5), s[:, 2]) * base for c in T[:, 1:].T)
    u = unit(s[:, :2])
    u = u / np.maximum((np.abs(u) ** n).sum(1, keepdims=True) ** (1 / n), 1e-9)
    return np.c_[w * u[:, 0], np.where(u[:, 1] < 0, f, b) * u[:, 1], cz + hz * s[:, 2]]


HEAD = [(2.77, .36, .41, .28), (2.65, .505, .585, .45), (2.50, .615, .665, .575), (2.35, .72, .69, .645), (2.20, .79, .685, .68), (2.05, .83, .675, .69),
        (1.90, .855, .695, .68), (1.75, .84, .725, .65), (1.62, .75, .62, .56), (1.46, .38, .28, .30)]
# 옆에서 본 윤곽 보정: 중심(0, 2.14)에서 10도(이마)~210도(목덜미) 10도 간격의 반지름 차이, 기준 그림에서 잰 값
PROFILE = [0.013, 0.002, -0.015, -0.014, 0.005, 0.020, 0.030, 0.026, 0.015, 0.000, 0.016, 0.015, 0.027, 0.036, 0.041, 0.033, 0.031, 0.014, 0.010, -0.023, 0.000]
# 정면에서 본 얼굴 폭 보정: 높이 1.90~2.85, 0.05 간격의 배율, 기준 그림에서 잰 값
WIDTH = [1.049, 1.060, 1.069, 1.069, 1.056, 1.032, 1.025, 1.029, 1.024, 1.006, 1.009, 1.018, 1.015, 1.013, 1.012, 1.004, 0.993, 0.980, 0.940, 0.819]
# 뒤통수 폭 배율 (높이, 배율): 볼은 앞쪽이 가장 넓고 뒤는 좁다
NAPE = [(1.70, .92), (1.95, .92), (2.05, .93), (2.20, .955), (2.35, .97), (2.50, .99), (2.65, 1.0), (2.80, 1.015)]
EX, EZ, EA, EB = 0.349, 2.170, 0.141, 0.137  # 눈 중심과 반지름
NZ = 2.058  # 코 높이. 입과 주둥이는 코를 따라 오르내린다
BROW_AT = 0.383, 2.479, 1.0  # 눈썹 자리(x, z)와 크기
LIP = 0.095  # 입 반폭
# 옆에서 본 코~턱 앞 윤곽 보정 (높이, 앞으로 +), 기준 그림에서 잰 값
MUZZLE = [(1.70, .010), (1.76, .008), (1.80, -.015), (1.84, -.020), (1.88, -.030), (1.92, -.021), (1.96, -.017), (2.00, -.006), (2.04, .017), (2.08, .014), (2.12, .034), (2.16, .002), (2.20, 0)]


def eye_mask(p):
    """눈 중심까지의 거리비 (1 = 눈 가장자리)"""
    return np.hypot((np.abs(p[:, 0]) - EX) / EA, (p[:, 2] - EZ) / EB) + (p[:, 1] > 0) * 9


def lip(x):
    """다문 ㅅ 모양 입"""
    return NZ - 0.128 - 0.045 * (np.sqrt((x / LIP) ** 2 + 0.012) - 0.11)


def smile(p):
    """입 선과 인중까지 거리 (선 밖은 큼)"""
    x, z = np.abs(p[:, 0]), p[:, 2]
    return np.minimum(np.where(x < LIP, np.abs(z - lip(x)), 9), np.where((z > NZ - 0.132) & (z < NZ), x, 9)) + (p[:, 1] > 0) * 9


def brow(p):
    """눈썹 중심까지의 거리비 (1 = 가장자리): 안쪽 끝이 높고 굵다"""
    dx, dz = (BROW_AT[0] - np.abs(p[:, 0])) / BROW_AT[2], (p[:, 2] - BROW_AT[1]) / BROW_AT[2]
    u, v = dx * 0.90 + dz * 0.44, -dx * 0.44 + dz * 0.90 + 2.0 * dx ** 2
    return ((np.abs(u) / 0.068) ** 3 + (np.abs(v) / (0.0165 + 0.05 * np.clip(u, -0.07, 0.07))) ** 3) ** (1 / 3)


def head_base(p):
    """머리 바탕 무늬"""
    x, y, z = p.T
    e = 0.012 * noise(p, 14, 11)
    ax = np.abs(x)
    blaze = (1 - smooth(-0.02, 0.02, ax + e - np.interp(z, [2.03, 2.09, 2.16, 2.3, 2.45, 2.6, 2.75, 2.85], [0.30, 0.18, 0.112, 0.098, 0.115, 0.15, 0.22, 0.27]))) * smooth(0.24, 0.10, y)
    low = 1 - smooth(-0.03, 0.03, z + 2 * e - np.interp(ax, [0.2, 0.3, 0.5, 0.62, 0.90], [2.15, 2.09, 2.08, 2.08, 2.08]))
    low = low * (1 - smooth(-0.03, 0.03, y + 3 * e - np.interp(z, [1.72, 1.82, 1.87, 1.92, 1.97, 2.02, 2.07, 2.11], [-0.21, -0.255, -0.275, -0.31, -0.36, -0.43, -0.50, -0.60])))
    return mix(ORANGE, CREAM, np.maximum(blaze, low))


def head_color(p):
    x, y, z = p.T
    ax = np.abs(x)
    c = head_base(p)
    front = y < 0
    c = mix(c, BLUSH, CHEEK[2] * front * np.exp(-1.3 * (((ax - CHEEK[0]) / 0.125) ** 2 + ((z - CHEEK[1]) / 0.105) ** 2) ** 1.4))
    c = mix(c, BROW, 0.85 * front * smooth(1.12, 0.88, brow(p)))
    c = mix(c, lin(170, 110, 100), 0.25 * (1 - smooth(0.005, 0.016, smile(p))))
    k = 0.17 * np.exp(-((z - lip(ax) + 0.006) / 0.034) ** 2) * smooth(0.16, 0.08, ax) + 0.13 * np.exp(-((ax - 0.125) / 0.060) ** 2 - ((z - NZ + 0.166) / 0.042) ** 2)  # 입 선 둘레와 입꼬리의 오목한 그늘
    c = c * (1 - (k * front)[:, None] * np.array([0.78, 1.0, 1.28]))
    c = c * (1 - CHIN * front * smooth(NZ - 0.068, NZ - 0.198, z))[:, None]  # 주둥이 아래와 목도리 위 턱은 그늘지게
    shade = 0.26 * np.exp(-((np.maximum(eye_mask(p), 1.08) - 1.08) / 0.2) ** 2) * front  # 눈가와 눈꺼풀을 살짝 짙게
    c = c * (1 + smooth(-0.1, 0.4, y) * (0.10 * smooth(2.3, 2.75, z) - 0.02))[:, None]  # 뒤통수는 차분하게, 뒤쪽 정수리는 밝게
    return mix(c, c * np.array([0.84, 0.64, 0.52]), shade)


def make_head():
    s, f = sphere(7)
    v = lathe(s, 2.14, 0.71, HEAD, 2.05)
    a, r = np.degrees(np.arctan2(v[:, 2] - 2.14, -v[:, 1])) % 360, np.hypot(v[:, 1], v[:, 2] - 2.14)
    d = np.convolve(np.pad(np.interp(np.arange(361), np.arange(10, 211, 10), PROFILE), 10), np.hanning(21) / 10, "valid")
    k = 1 + np.interp(a, np.arange(361), d) / 0.72  # 겉 반지름 0.72 안팎
    v[:, 1], v[:, 2] = v[:, 1] * k, 2.14 + (v[:, 2] - 2.14) * k
    v[:, 0] *= np.interp(v[:, 2], np.arange(20) * 0.05 + 1.90, WIDTH)
    v[:, 0] *= 1 + (np.interp(v[:, 2], *np.array(NAPE).T) - 1) * smooth(-0.30, 0.05, v[:, 1])
    fr = smooth(0.1, -0.5, s[:, 1])
    ax, z = np.abs(v[:, 0]), v[:, 2]

    def bump(amp, x0, z0, rx, rz):
        return amp * np.exp(-(((ax - x0) / rx) ** 2 + ((z - z0) / rz) ** 2))

    v[:, 1] -= (0.142 * np.exp(-((ax / 0.36) ** 2 + ((z - NZ + 0.103) / 0.205) ** 2) ** 1.35) * (1 - 0.50 * (1 - np.exp(-(ax / 0.11) ** 2))) * smooth(0.85, 1.75, eye_mask(v))  # 낮고 둥근 주둥이
                + np.interp(z - NZ + 2.058, *np.array(MUZZLE).T) * np.exp(-(ax / 0.17) ** 2)
                + bump(0.028, 0.068, NZ - 0.101, 0.078, 0.060) * smooth(-0.002, 0.022, z - lip(ax))  # 코 밑 양쪽의 볼록한 주둥이, 아래는 입 선에서 접힌다
                - bump(0.01, 0.52, NZ - 0.178, 0.24, 0.18) - bump(0.095, EX + 0.03, EZ, 0.18 * EA / 0.141, 0.18 * EB / 0.137) - bump(0.032, EX - 0.145 * EA / 0.141, EZ - 0.05, 0.080, 0.14)) * fr  # 볼, 눈 자리, 눈 안쪽 비탈
    col = bright(head_color(v)) * 0.95 * (1 - 0.24 * smooth(0.05, 0.015, smile(v)))[:, None]
    col = mix(col, head_color(v) * 0.72, smooth(1.6, 1.1, eye_mask(v)))  # 눈가는 털이 짧아 살이 비치므로 털과 같은 진하기로
    lid = col  # 감은 눈꺼풀의 피부색
    col = mix(col, lin(128, 86, 70), smooth(1.02, 0.97, eye_mask(v)))  # 옆에서 틈으로 보이는 눈가는 짙게
    v[:, 1] += 0.014 * (1 - smooth(0.0, 0.018, smile(v)))
    o = mesh_obj("head", v, f, SKIN, col)
    o.data.attributes.new("lid", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[lid, np.ones(len(v))].astype("f4").ravel())
    return o


def head_flow(p, n):
    """코에서 바깥으로 퍼지고 옆·뒤로 갈수록 아래로"""
    out = p - np.array([0, -1.0, 2.05])
    out[:, 1] *= 0.3
    side = np.maximum(smooth(-0.7, 0.2, p[:, 1]), smooth(-0.72, -0.35, p[:, 1]) * smooth(2.35, 2.05, p[:, 2]))[:, None]  # 볼은 더 앞에서부터 아래로
    back = np.c_[np.sign(p[:, 0]) * 0.9 * smooth(0, 0.07, np.abs(p[:, 0])) * smooth(2.75, 2.5, p[:, 2]), 0 * p[:, 0], 0 * p[:, 0] - 0.9]  # 뒤통수는 가운데 가르마에서 갈라진다
    cheek = np.c_[0 * p[:, 0], 0 * p[:, 0] + 0.9, -0.15 - 0.6 * smooth(2.40, 1.95, p[:, 2])]  # 옆은 뒤로, 볼은 비스듬히 아래로
    return unit(out) * (1 - side) + mix(cheek, back, smooth(0.05, 0.35, p[:, 1])) * side


def head_len(p):
    L = 0.064 - 0.02 * smooth(1.65, 1.5, p[:, 2]) * (p[:, 1] < 0) + 0.036 * smooth(-0.45, 0.1, p[:, 1])
    face = (p[:, 1] < 0)
    L = np.where(face, L * (0.22 + 0.78 * smooth(1.05, 1.9, eye_mask(p))) * (0.40 + 0.60 * smooth(0.006, 0.04, smile(p))), L)
    L = np.where(face, L * (1 - (0.65 - 0.15 * smooth(NZ + 0.002, NZ - 0.078, p[:, 2])) * smooth(0.40, 0.20, np.hypot(p[:, 0], (p[:, 2] - NZ + 0.118) * 1.1))), L)
    lash = np.exp(-(((np.abs(p[:, 0]) - EX - 0.175) / 0.06) ** 2 + ((p[:, 2] - EZ - 0.045) / 0.085) ** 2))  # 속눈썹이 털에 묻히지 않게
    return L * (1 - 0.75 * bool(LASHES) * lash * face) * (1 - 0.55 * smooth(5.0, 1.0, brow(p)) * face)


def head_keep(p):
    nose = np.hypot(p[:, 0] / 0.066, (p[:, 2] - NZ) / 0.038) < 1
    return (eye_mask(p) > 0.945 + 0.055 * smooth(EX, EX - 0.08, np.abs(p[:, 0]))) & ~(nose & (p[:, 1] < 0)) & (p[:, 2] > 1.38)


# ---------- 몸 ----------
def fuse(o, voxel, soft):
    """겹친 덩어리들을 한 겉면으로 합치고 이음매를 부드럽게"""
    bpy.context.view_layer.objects.active = o
    m = o.modifiers.new("r", "REMESH")
    m.mode, m.voxel_size, m.use_smooth_shade = "VOXEL", voxel, True
    m = o.modifiers.new("s", "SMOOTH")
    m.factor, m.iterations = 0.5, soft
    for n in ("r", "s"):
        bpy.ops.object.modifier_apply(modifier=n)


def body_color(p):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    e = 0.03 * noise(p, 10, 12)
    leg = 1 - smooth(-0.08, 0.08, z + 2 * e - np.interp(x, [0.14, 0.3, 0.44, 0.6, 0.72, 0.82], [0.16, 0.19, 0.24, 0.36, 0.48, 0.56]))
    belly = (1 - smooth(-0.02, 0.02, x + e - np.interp(z, [0.08, 0.2, 0.3, 0.4, 0.55, 0.75, 1.1, 1.35], [0.12, 0.22, 0.34, 0.45, 0.57, 0.62, 0.565, 0.505]))) * (1 - smooth(-0.36, -0.30, y - 0.5 * smooth(0.4, 0.2, z)))
    c = mix(mix(ORANGE, CREAM, belly), LAV, leg * (1 - belly * (z > 0.2)))
    toe = np.exp(-(np.minimum(np.abs(x - 0.630), np.abs(x - 0.450)) / 0.012) ** 2) * (y < -0.16) * smooth(0.21, 0.17, z)
    c = c * (0.93 + 0.05 * smooth(0.3, 1.5, z) - 0.11 * smooth(0.25, 0.15, z))[:, None]  # 아래로 갈수록 차분하게
    return mix(c, c * 0.55, 0.7 * toe)  # 발가락 사이 골


# 등 쪽 몸통 폭 보정 (높이, 비율): 뒤에서 허리가 잘록해 보이지 않게 위는 넓히고 엉덩이 옆은 좁힌다
BACK = [(0.40, 0), (0.58, -.03), (0.75, -.04), (0.87, -.025), (1.00, .005), (1.15, .05), (1.25, .07), (1.50, .07)]
# 몸통 (높이, 반폭, 앞, 뒤)과 그 가운데 높이·반높이, 다리 가운데 x 와 굵기(발목, 무릎, 위; 좌우, 앞뒤), 발가락 (x, 굵기)
BODY = [(1.60, .54, .50, .50), (1.50, .58, .56, .56), (1.35, .62, .635, .62), (1.20, .675, .675, .655), (1.0, .745, .71, .69), (0.85, .785, .70, .705),
        (0.70, .855, .675, .69), (0.55, .85, .66, .64), (0.40, .74, .58, .54), (0.30, .55, .39, .39), (0.20, .33, .20, .20)]
BODY_Z = 0.96, 0.80
LEG_X, LEG_R, LEG_D = (0.475, 0.505), (0.240, 0.325, 0.345), (0.290, 0.325, 0.345)
TOES = (0.675, 0.085), (0.545, 0.105), (0.355, 0.128)


def make_body():
    s, f = sphere(6)
    parts = [lathe(s, *BODY_Z, BODY)]
    b = parts[0]
    b[:, 0] *= 1 + np.interp(b[:, 2], *np.array(BACK).T) * smooth(-0.05, 0.15, b[:, 1])
    for sx in (-1, 1):
        z = np.maximum(s[:, 2] * 0.40 + 0.42, 0.03)
        r = unit(s[:, :2]) * (np.linalg.norm(s[:, :2], axis=1) ** 0.55)[:, None]  # 발목까지 곧은 기둥
        parts.append(np.c_[r[:, 0] * np.interp(z, [0.1, 0.3, 0.5], LEG_R) + sx * np.interp(z, [0.1, 0.5], LEG_X),
                           r[:, 1] * np.interp(z, [0.1, 0.3, 0.55], LEG_D) - 0.060, z])
        parts.append(np.c_[s[:, 0] * 0.245 + sx * (LEG_X[0] + 0.010), s[:, 1] * 0.285 - 0.050, np.maximum(s[:, 2] * 0.12 + 0.10, 0.015)])
        for x, r in TOES:  # 발가락 세 개
            parts.append(np.c_[s[:, 0] * r + sx * x, s[:, 1] * 0.165 - 0.245, np.maximum(s[:, 2] * 0.112 + 0.095, 0.015)])
    o = mesh_obj("body", np.concatenate(parts), np.concatenate([f + i * len(s) for i in range(len(parts))]), SKIN)
    fuse(o, 0.016, 16)
    g = o.vertex_groups.new(name="hip")  # 엉덩이와 다리가 만나는 골을 한 번 더 편다
    for i, w in enumerate(smooth(0.17, 0.30, verts_of(o.data)[:, 2]) * smooth(0.85, 0.65, verts_of(o.data)[:, 2])):
        if w > 0:
            g.add([i], w, "REPLACE")
    m = o.modifiers.new("h", "SMOOTH")
    m.factor, m.iterations, m.vertex_group = 0.5, 60, "hip"
    bpy.ops.object.modifier_apply(modifier="h")
    set_col(o.data, bright(body_color(verts_of(o.data))) * 0.95)
    return o


def body_len(p):
    return np.where(p[:, 2] < 0.02, 0.010, 0.024) + 0.096 * smooth(0.16, 0.66, p[:, 2] + 0.35 * smooth(0.42, 0.20, np.abs(p[:, 0])) * (p[:, 2] > 0.02))  # 다리는 발목으로 갈수록 짧게


# ---------- 귀: 바깥은 털, 머리 쪽은 분홍인 도톰한 덮개 ----------
# 귀 가운데 길 (x, z), 앞뒤 가운데 y, 앞뒤 반폭, 바깥 두께, 안쪽 두께 — 뿌리에서 끝으로
EAR = [(0.380, 2.614, 0.072, 0.179, 0.170, 0.150), (0.645, 2.618, 0.054, 0.214, 0.152, 0.098), (0.825, 2.424, 0.074, 0.240, 0.115, 0.074), (0.945, 2.250, 0.090, 0.283, 0.151, 0.128), (1.030, 2.080, 0.090, 0.296, 0.157, 0.182), (1.070, 1.940, 0.085, 0.262, 0.136, 0.196), (1.060, 1.808, 0.055, 0.217, 0.129, 0.172)]
EARS = EAR, EAR  # 왼쪽(-x), 오른쪽
TWIST = 0.0, 0.0  # 귀 안쪽이 앞을 보게 비트는 각도 (라디안)
RIM = -0.05, -0.45  # 귀 안쪽 분홍이 시작되고 다 차는 곳 (-1 = 안쪽 한가운데)


def poly_dist(poly, q):
    """닫힌 윤곽까지 거리 (안쪽 +, 바깥 -)와 가장 가까운 윤곽 위의 점"""
    best, near, ins = np.full(len(q), 9.0), np.zeros((len(q), 2)), np.zeros(len(q), bool)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        e = b - a
        f = a + np.clip(((q - a) @ e) / (e @ e), 0, 1)[:, None] * e
        d = np.linalg.norm(q - f, axis=1)
        m = d < best
        best[m], near[m] = d[m], f[m]
        if a[1] != b[1]:
            ins ^= ((a[1] > q[:, 1]) != (b[1] > q[:, 1])) & (q[:, 0] < e[0] * (q[:, 1] - a[1]) / e[1] + a[0])
    return np.where(ins, best, -best), near


def make_ear(sx):
    base = EAR_COLOR[sx > 0]
    n, m = 120, 96
    T = np.array(EARS[sx > 0])
    t = np.linspace(0, len(T) - 1, n)
    ker = np.hanning(25) / np.hanning(25).sum()
    x, z, y, W, ho, hi = (np.convolve(np.pad(np.interp(t, range(len(T)), c), 12, "reflect", reflect_type="odd"), ker, "valid")[:, None] for c in T.T)
    cap = np.sqrt(np.clip(1 - np.clip((t / t[-1] - 0.80) / 0.20, 0, 1) ** 2.2, 1e-4, 1))[:, None]  # 둥근 끝
    d = unit(np.gradient(np.c_[x, z], axis=0))
    a = np.linspace(0, 2 * math.pi, m, endpoint=False)[None]
    q = (np.abs(np.cos(a)) ** 2.4 + np.abs(np.sin(a)) ** 2.4) ** (-1 / 2.4)
    h = np.where(np.sin(a) > 0, ho, hi) * q * np.sin(a) * cap  # 바깥(+) 안쪽(-)
    w = W * q * np.cos(a) * cap
    h, w = h * math.cos(TWIST[sx > 0]) - w * math.sin(TWIST[sx > 0]), h * math.sin(TWIST[sx > 0]) + w * math.cos(TWIST[sx > 0])
    v = np.stack([x - d[:, 1:] * h, y + w, z + d[:, :1] * h], -1).reshape(-1, 3)
    i, k = np.arange(n - 1)[:, None], np.arange(m)[None]
    F = np.stack([i * m + k, (i + 1) * m + k, (i + 1) * m + (k + 1) % m, i * m + (k + 1) % m], -1).reshape(-1, 4)
    pink = (smooth(*RIM, np.sin(a)) * (smooth(0.92, 0.78, t / t[-1]) * smooth(0.22, 0.52, t / t[-1]))[:, None]).ravel()
    inner = np.maximum(pink, 0.5 * np.tile(smooth(0.1, -0.5, np.sin(a)).ravel(), n))  # 얼굴에 닿는 안쪽 털은 짧게
    run = np.repeat(np.c_[d[:, 0], np.zeros(n), d[:, 1]], m, 0)
    v[:, 0] *= sx
    run[:, 0] *= sx
    if (np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 3]] - v[F[:, 0]]) * (v[F[:, 0]] - np.repeat(np.c_[x * sx, y, z], m, 0)[F[:, 0]])).sum() < 0:
        F = F[:, ::-1]
    tree = KDTree(len(v))
    for j, p in enumerate(v):
        tree.insert(p, j)
    tree.balance()
    memo = {}

    def near(p):
        if memo.get("p") is not p:
            memo.update(p=p, i=np.array([tree.find(g)[1] for g in p]))
        return memo["i"]

    def color(p):
        return mix(np.tile(base, (len(p), 1)), PINK * (0.45 + 0.55 * smooth(0.86, 1.02, np.abs(p[:, 0])))[:, None], pink[near(p)]) * (1 + 0.05 * smooth(2.25, 2.6, p[:, 2]))[:, None]  # 서 있는 털이라 어두워 보이는 귀 위쪽은 밝게

    bvh = BVHTree.FromObject(bpy.data.objects["head"], bpy.context.evaluated_depsgraph_get())

    def keep(p):
        hits = [bvh.find_nearest(Vector(g)) for g in p]
        return np.array([(Vector(g) - c[0]).dot(c[1]) > 0.0 for g, c in zip(p, hits)])

    o = mesh_obj("ear_L" if sx < 0 else "ear_R", v, F, SKIN, bright(color(v)) * 0.95)
    o["joints"] = [float(np.interp(k, range(len(T)), T[:, c])) for k in (0.453, 2.04, 3.647, 6) for c in (0, 2, 1)]  # 귀 관절 (rig.py 가 쓴다)
    tip = np.repeat(smooth(0.86, 1.0, t / t[-1]), m)  # 털이 한 점에 모이는 끝은 짧게
    fur(o, color, lambda p: (0.085 - 0.055 * inner[near(p)]) * (1 - 0.5 * tip[near(p)]), lambda p, n: run[near(p)] + np.array([0, 0, -0.25]), keep)
    return o


# ---------- 팔 ----------
# 높이 z 마다 (몸쪽 x, 바깥 x, 앞 y, 뒤 y) — 정면·옆 기준 그림에서 팔만 떼어내 잰 값
ARM = [(0.70, 0.848, 1.172, -0.460, -0.005), (0.80, 0.778, 1.172, -0.485, 0.002), (0.90, 0.744, 1.143, -0.440, 0.034), (1.00, 0.700, 1.130, -0.390, 0.072), (1.10, 0.690, 1.090, -0.354, 0.096), (1.20, 0.688, 1.031, -0.330, 0.106), (1.30, 0.625, 0.971, -0.335, 0.139), (1.54, 0.468, 0.823, -0.289, 0.141)]
ARM_Z = 0.668  # 손끝 높이
TIP = 0.755  # 이 아래로는 손가락마다 따로 둥글어진다
DIGITS = [(-0.055, -0.125, 0.705), (0.050, -0.065, 0.668), (0.005, 0.090, 0.675)]  # 엄지, 앞 손가락, 뒤 손가락: 손 가운데에서 (바깥, 뒤) 거리, 끝 높이


def make_arm(sx):
    """몸 옆에 늘어뜨린 도톰한 팔. 어깨에서 손바닥까지 한 덩어리에 손가락 셋, 손은 짧은 보라색 털."""
    s, f = sphere(6)
    hz = (1.54 - ARM_Z) / 2
    T = np.array(ARM)
    zz = np.linspace(.60, 1.60, 201)
    ker = np.hanning(21) / np.hanning(21).sum()
    E = [np.convolve(np.pad(np.interp(zz, T[:, 0], c), 10, "reflect", reflect_type="odd"), ker, "valid") for c in T[:, 1:].T]

    def around(p):
        """단면 가운데에서 본 방향(라디안)과 반폭"""
        a, b, c, d = (np.interp(p[:, 2], zz, e) for e in E)
        return np.arctan2(p[:, 1] - (c + d) / 2, np.abs(p[:, 0]) - (a + b) / 2), (a + b) / 2, (c + d) / 2, (b - a) / 2, (d - c) / 2

    def girth(z):
        """높이 z 의 단면이 관 모양에서 줄어든 비율 (손끝은 뭉툭하게)"""
        t = np.clip((z - ARM_Z) / hz - 1, -1, 1)
        return np.sqrt(1 - t * t) ** np.where(t < 0, 0.47, 0.65)

    def depth(p):
        """손 겉면에서 얼마나 안쪽인지 (1 = 겉면, 0 = 가운데)"""
        _, x, y, w, d = around(p)
        g = girth(np.maximum(p[:, 2], TIP))
        return np.hypot((np.abs(p[:, 0]) - x) / (w * g), (p[:, 1] - y) / (d * g))

    # 손바닥까지는 한 덩어리, 그 아래는 완만하게 오므려 손가락 사이에 숨긴다
    z = ARM_Z + hz * (1 + s[:, 2])
    u = np.clip((0.87 - z) / (0.87 - ARM_Z), 0, 1)
    z = np.where(u > 0, 0.87 - 0.115 * u, z)
    _, x, y, w, d = around(np.c_[z * 0, z * 0, z])
    r = unit(s[:, :2]) * (girth(z) * np.sqrt(1 - u ** 2.5))[:, None]
    v = np.c_[x + r[:, 0] * w, y + r[:, 1] * d, z]
    # 손가락: 손끝 덩어리를 세 방향으로 나누고 맞닿는 면을 둥글린다. 겉면은 나누기 전과 같다
    n, m = 40, 48
    q = np.arange(m) * 2 * math.pi / m
    parts, F, digit, off = [v], [f], [np.zeros(len(v), "i4")], len(v)
    D = np.array(DIGITS)
    grid = np.stack(np.meshgrid(np.linspace(-1, 1, 81), np.linspace(-1, 1, 81)), -1).reshape(-1, 2)
    grid = grid[np.hypot(*grid.T) < 1] * [0.14, 0.19]
    own = ((grid[:, None] - D[:, :2]) ** 2).sum(-1).argmin(1)
    for i, tip in enumerate(D[:, 2]):
        ox, oy = grid[own == i].mean(0)  # 손가락 축은 자기 몫의 한가운데 (치우치면 끝이 뾰족해진다)
        t = np.linspace(0, math.pi, n)[1:-1]
        z = np.repeat(tip + (0.95 - tip) * (1 - np.cos(t)) / 2, m)
        c, e = np.tile(np.cos(q), n - 2), np.tile(np.sin(q), n - 2)
        _, x, y, w, d = around(np.c_[z * 0, z * 0, np.maximum(z, TIP)])
        w, d = w * girth(np.maximum(z, TIP)), d * girth(np.maximum(z, TIP))
        A_, B_, C_ = (c / w) ** 2 + (e / d) ** 2, ox * c / w ** 2 + oy * e / d ** 2, (ox / w) ** 2 + (oy / d) ** 2 - 1
        R = [(-B_ + np.sqrt(np.maximum(B_ ** 2 - A_ * C_, 0))) / A_]  # 겉면까지
        for j in range(3):
            if j != i:
                g = unit(D[j, :2] - D[i, :2])
                R.append(((D[i, :2] + D[j, :2]) / 2 - [ox, oy]) @ g * 0.97 / np.maximum(c * g[0] + e * g[1], 1e-3))  # 이웃 손가락까지
        r = (np.stack(R) ** -5.0).sum(0) ** (-1 / 5)
        r = r * np.sqrt(np.clip(1 - np.clip((tip + 0.115 - z) / 0.115, 0, 1) ** 2.3, 0, 1)) * (1 - 0.35 * smooth(0.835, 0.95, z)) * np.sqrt(np.clip((0.95 - z) / 0.02, 0, 1))
        k = (n - 2) * m
        parts.append(np.r_[np.c_[x + ox + r * c, y + oy + r * e, z], [[x[0] + ox, y[0] + oy, tip], [x[-1] + ox, y[-1] + oy, 0.95]]])
        a, b = np.arange(n - 3)[:, None] * m, np.arange(m)[None]
        g = np.stack([a + b, a + (b + 1) % m, a + m + (b + 1) % m, a + m + b], -1).reshape(-1, 4)
        b = b[0]
        F.append(np.r_[g[:, [0, 1, 2]], g[:, [0, 2, 3]], np.c_[(b + 1) % m, b, b * 0 + k], np.c_[k - m + b, k - m + (b + 1) % m, b * 0 + k + 1]] + off)
        digit.append(np.full(k + 2, i + 1, "i4"))
        off += k + 2
    v, digit = np.concatenate(parts), np.concatenate(digit)
    solids = [BVHTree.FromPolygons((p * [sx, 1, 1]).tolist(), (g - g.min()).tolist()) for p, g in zip(parts, F)]
    f = np.concatenate(F)
    v = v * [sx, 1, 1]
    f = f[:, ::-1] if sx < 0 else f

    def hand(p):
        """손 털 경계까지 높이 (0 아래 = 손)"""
        return (p[:, 2] + 0.02 * noise(p, 14, 13) - 0.978 - 0.18 * (np.abs(p[:, 0]) - 0.99) + 0.9 * (np.abs(p[:, 0]) - 0.99) ** 2 + 0.26 * (p[:, 1] + 0.24))

    def color(p):
        c = mix(np.tile(SLEEVE, (len(p), 1)), LAV, 1 - smooth(-0.012, 0.012, hand(p)))
        return c * (1 - 0.06 * smooth(0.05, -0.05, hand(p)))[:, None]

    def inner(p):
        """손가락끼리 맞닿는 안쪽 면"""
        return smooth(0.95, 0.75, depth(p)) * (p[:, 2] < 0.86)

    def sunk(p):
        """다른 덩어리 속에 묻힌 깊이 (밖이면 0)"""
        far, deep = Vector((sx * 3, 0, 0.8)), np.zeros(len(p))
        low = np.flatnonzero(p[:, 2] < 0.97)
        for t in solids:
            h = t.find_nearest(far)
            out = 1 if (far - h[0]).dot(h[1]) > 0 else -1
            for i in low:
                g = Vector(p[i])
                h = t.find_nearest(g)
                if (g - h[0]).dot(h[1]) * out < 0 and h[3] > 1e-4:
                    deep[i] = max(deep[i], h[3])
        return deep

    o = mesh_obj("arm_L" if sx < 0 else "arm_R", v, f, HAND)
    o.data.attributes.new("digit", "INT", "POINT").data.foreach_set("value", digit)  # 0 손바닥과 팔, 1 엄지, 2·3 손가락 (rig.py 가 쓴다)
    set_col(o.data, bright(color(verts_of(o.data))) * (0.95 - 0.45 * smooth(1.00, 0.95, verts_of(o.data)[:, 2]))[:, None])
    def hidden(p):
        """손가락을 굽히거나 벌려야 드러나는 면. 털을 짧게 세워 심는다 (눕히면 비닐처럼 번들거린다)"""
        return np.maximum(inner(p), sunk(p) > 0)

    fur(o, color, lambda p: (0.034 + 0.040 * smooth(-0.05, 0.42, hand(p))) * (1 - 0.5 * hidden(p)),
        lambda p, n: (np.array([0, 0, -1.0]) + 0.25 * n) * (1 - 0.95 * hidden(p))[:, None], lambda p: p[:, 2] < 1.50)
    return o


# ---------- 니트 ----------
def tube_curves(name, lines, cols, bevel, mat=YARN, cyclic=False):
    """실 여러 가닥 → 색마다 하나의 튜브 메시"""
    K = 7
    V, F, C, off = [], [], [], 0
    ang = np.linspace(0, 2 * math.pi, K, endpoint=False)
    for P, c in zip(lines, cols):
        n = len(P)
        if n < 3:
            continue
        T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if cyclic else unit(np.gradient(P, axis=0))
        ref = unit(np.cross(T, np.array([0.31, 0.42, 0.85])))
        b = np.cross(T, ref)
        r = bevel if np.isscalar(bevel) else np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(bevel)), bevel)[:, None, None]
        ring = P[:, None] + r * (np.cos(ang)[None, :, None] * ref[:, None] + np.sin(ang)[None, :, None] * b[:, None])
        V.append(ring.reshape(-1, 3))
        i = np.arange(n if cyclic else n - 1)[:, None]
        k = np.arange(K)[None]
        i2 = (i + 1) % n
        F.append(np.stack([i * K + k, i * K + (k + 1) % K, i2 * K + (k + 1) % K, i2 * K + k], -1).reshape(-1, 4) + off)
        C.append(np.broadcast_to(c, (n, 3)).repeat(K, 0) if np.ndim(c) == 1 else np.repeat(c, K, 0))
        off += n * K
    return mesh_obj(name, np.concatenate(V), np.concatenate(F), mat, np.concatenate(C))


def knit_tube(name, path, normal, half_w, half_t, stripe, closed, gauge=0.052, course=0.038):
    """길 따라 뜬 납작한 니트 관. 코는 길 방향, 실은 둘레 방향. 돌려주는 값은 실 메시."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    u = np.r_[0, np.cumsum(seg)]
    total = u[-1]
    rows = round(total / course / (2 * stripe)) * 2 * stripe if closed else int(total / course)
    per = 2 * math.pi * math.sqrt((half_w ** 2 + half_t ** 2) / 2)
    st = int(per / gauge)
    th = np.linspace(0, 2 * math.pi * st, st * 14, endpoint=False)  # 코마다 14점
    lines, cols, shade, core = [], [], [], []

    def crease(uu, ang, w):
        """바깥 면을 따라 가로로 눌린 주름 (1 = 주름 한가운데)"""
        return (np.sin(ang) > 0) * np.exp(-((np.cos(ang) - 0.05 - 0.12 * np.sin(uu / total * 4 * math.pi)) / w) ** 2)

    def at(uu, ang, h):
        uu = np.mod(uu, total) if closed else np.clip(uu, 0, total)
        P = np.stack([np.interp(uu, u, path[:, k]) for k in range(3)], -1)
        P2 = np.stack([np.interp(np.mod(uu + 0.02, total) if closed else np.minimum(uu + 0.02, total), u, path[:, k]) for k in range(3)], -1)
        P1 = np.stack([np.interp(np.mod(uu - 0.02, total) if closed else np.maximum(uu - 0.02, 0), u, path[:, k]) for k in range(3)], -1)
        T = unit(P2 - P1)
        N = np.stack([np.interp(uu, u, normal[:, k]) for k in range(3)], -1)
        N = unit(N - (N * T).sum(-1, keepdims=True) * T)
        W = np.cross(N, T)
        wr = 1 + 0.07 * np.sin(uu * 7 + 2 * np.sin(ang)) + 0.05 * np.sin(uu * 13 + 1) + 0.12 * np.sin(3 * ang + 1.5 * np.sin(uu * 1.7))
        wr = wr - 0.35 * crease(uu, ang, 0.28)
        return P + W * ((half_w + h) * np.cos(ang))[..., None] + N * ((half_t * wr + h) * np.sin(ang))[..., None]

    for r in range(rows):
        ang = (th + 1.25 * np.sin(2 * th)) / st
        uu = (r + 0.5) * total / rows + course * 0.92 * np.cos(th)
        h = -0.19 * gauge * np.cos(2 * th)  # 코의 다리가 바깥: V자 무늬
        lines.append(at(uu, ang, h))
        cols.append((MINT if (r // stripe) % 2 else WOOL) * (0.97 + 0.03 * math.sin(r * 2.1)))
        shade.append(cols[-1] * (1 - 0.12 * crease(uu, ang, 0.20))[:, None])
    y = tube_curves(name, lines, shade, gauge * 0.285, cyclic=True)
    # 코 사이로 속이 비치지 않게 안쪽 관
    ang = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    core = [at(np.full(48, (r + 0.5) * total / rows), ang, -0.016) for r in range(rows)]
    n = rows if closed else rows - 1
    i, k = np.arange(n)[:, None], np.arange(48)[None]
    F = np.stack([i * 48 + k, i * 48 + (k + 1) % 48, (i + 1) % rows * 48 + (k + 1) % 48, (i + 1) % rows * 48 + k], -1).reshape(-1, 4)
    mesh_obj(name + "_core", np.concatenate(core), F, YARN, np.repeat(np.array(cols) * 0.45, 48, 0)).parent = y
    return y


def make_scarf(rx=0.85, ry=0.64, z0=1.562, tilt=0.056, sag=0.044, half_w=0.156, half_t=0.080):
    """목에 두른 한 바퀴. tilt = 뒤가 들린 정도, sag = 앞뒤 가운데가 처진 정도"""
    a = np.linspace(0, 2 * math.pi, 241) - 0.25  # 민트 줄이 앞뒤 가운데 오게
    x, y = rx * np.sin(a), ry * -np.cos(a)
    z = z0 + tilt * y / ry - sag * (y / ry) ** 2
    nrm = unit(np.c_[np.sin(a) / 0.83, -np.cos(a) / 0.63, np.full_like(a, 0.12)])
    return knit_tube("scarf", np.c_[x, y, z], nrm, half_w, half_t, 5, True, 0.041, 0.0336)


def make_star():
    R, r0 = 0.338, 0.170
    k = np.arange(10)
    rad = np.where(k % 2 == 0, R, r0)
    a = math.pi / 2 + k * math.pi / 5
    corner = np.c_[rad * np.cos(a), rad * np.sin(a)]
    out = np.concatenate([corner[i] + (corner[(i + 1) % 10] - corner[i]) * np.linspace(0, 1, 24, endpoint=False)[:, None] for i in range(10)])
    ker = np.hanning(27) / np.hanning(27).sum()
    out = np.stack([np.convolve(np.r_[out[-13:, j], out[:, j], out[:13, j]], ker, "valid") for j in range(2)], 1)  # 둥근 끝

    LILAC, LEMON, PEACH, SKY = lin(204, 169, 187), lin(222, 206, 160), lin(224, 184, 168), lin(145, 178, 182)

    def grad(x, z):
        """끝은 분홍 보라, 위는 노랑, 아래는 하늘, 가운데는 소용돌이"""
        r, th = np.hypot(x, z), np.arctan2(z, x)
        c = mix(mix(LEMON, PEACH, smooth(0.150, 0.190, r)), LILAC, smooth(0.185, 0.225, r))
        c = mix(c, mix(SKY, LILAC, smooth(0.190, 0.215, r)), smooth(-0.015, -0.035, z) * smooth(0.095, 0.110, r))
        c = mix(mix(LILAC, SKY, smooth(0.020, 0.030, r)), c, smooth(0.080, 0.090, r))
        k = np.clip((th + math.pi) / math.pi, 0, 1)  # 왼쪽에서 아래를 지나 오른쪽으로 풀리는 띠
        tail = lambda q, h: (th < 0) * smooth(h + 0.005, h - 0.005, np.abs(r - 0.055 - 0.060 * k - q))
        c = mix(c, LEMON, tail(0.026, 0.012) * smooth(0.62, 0.45, k))
        return mix(c, mix(np.tile(PEACH, (len(r), 1)), LILAC, smooth(0.55, 0.8, k)), tail(0, 0.015))

    return pendant("star", out, grad, np.array([0.0, -0.80, 1.250]))


def pendant(name, out, grad, pos, core=0.35):
    """닫힌 윤곽 out (반지름 0.33 안)을 코바늘로 뜬 도톰한 장식. grad(x, z) = 색, core = 실 사이로 비치는 속의 밝기"""
    def inside_dist(q):
        return np.maximum(poly_dist(out, q)[0], 0)

    def raw(q):
        d = inside_dist(q)
        return (d > 0) * (0.010 + 0.100 * np.clip(1 - (1 - np.clip(d / 0.14, 0, 1)) ** 2, 0, 1) ** 0.72)

    g = np.linspace(-0.35, 0.35, 200)
    X, Z = np.meshgrid(g, g)
    H = raw(np.c_[X.ravel(), Z.ravel()]).reshape(200, 200)
    win = np.hanning(23) / np.hanning(23).sum()
    for ax in (0, 1):  # 팔 가운데 각진 등줄기를 편다
        H = np.apply_along_axis(np.convolve, ax, H, win, "same")

    def puff(q):
        i = np.clip((q + 0.35) / 0.70 * 199, 0, 198.999)
        k = i.astype(int)
        (a, b), (x, z) = (i - k).T, k.T
        return (H[z, x] * (1 - a) + H[z, x + 1] * a) * (1 - b) + (H[z + 1, x] * (1 - a) + H[z + 1, x + 1] * a) * b

    w, h = 0.036, 0.0225
    lines, cols = [], []
    for r in np.arange(h * 0.6, 0.33, h):  # 가운데를 도는 코바늘 단
        t = np.linspace(-math.pi / 2, 1.5 * math.pi, max(int(2 * math.pi * r / w), 5) * 14 + 1)
        ok = inside_dist(r * np.c_[np.cos(t), np.sin(t)]) > 0.005
        edge = np.flatnonzero(np.diff(np.r_[0, ok, 0]))
        for i0, i1 in edge.reshape(-1, 2):
            if (i1 - i0) < 12:
                continue
            u = t[i0:i1]
            q = r * np.c_[np.cos(u), np.sin(u)]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.c_[q, puff(q)], axis=0), axis=1))]  # 볼록한 겉면을 따라 잰 길이
            g = np.linspace(0, 1, max(int(s[-1] / 0.0025), 12))
            ph = g * s[-1] / w * 2 * math.pi
            for side in (-1, 1):
                for turn in (0, math.pi):  # 두 가닥이 서로 꼬인 줄
                    u2, r2 = np.interp(g * s[-1], s, u), r + 0.0058 * np.cos(ph + turn)
                    px, pz = r2 * np.cos(u2), r2 * np.sin(u2)
                    lines.append(np.c_[px, side * (puff(np.c_[px, pz]) + 0.0045 * np.sin(ph + turn)), pz] + pos)
                    cols.append(grad(px, pz))
    y = tube_curves(name, lines, cols, 0.0066)
    # 테두리 실 + 속
    lines = [np.c_[out[:, 0], np.full(len(out), dy), out[:, 1]] * np.array([s_, 1, s_]) + pos for dy, s_ in ((-0.011, 0.995), (0.011, 0.995))]
    tube_curves(name + "_edge", lines, [grad(out[:, 0], out[:, 1])] * 2, 0.0115, cyclic=True).parent = y
    # 속: 격자 평면 두 장
    q = np.c_[X.ravel(), Z.ravel()]
    pf = puff(q)
    keep = inside_dist(q) > 0
    i, k = np.meshgrid(np.arange(199), np.arange(199), indexing="ij")
    F0 = np.stack([i * 200 + k, i * 200 + k + 1, (i + 1) * 200 + k + 1, (i + 1) * 200 + k], -1).reshape(-1, 4)
    F0 = F0[keep[F0].all(1)]
    for side in (-1, 1):
        mesh_obj(name + "_core", np.c_[q[:, 0], side * np.maximum(pf - 0.004, 0), q[:, 1]] + pos, F0, SKIN, grad(q[:, 0], q[:, 1]) * core).parent = y
    return y


# ---------- 눈·코·입 ----------
LASHES = (6, 0.052, -0.010, 0.026), (24, 0.045, 0.002, 0.028)  # 굵고 짧은 속눈썹 두 가닥: 자리(도), 길이, 처짐, 휘어 올라감


def shine(c, a, b, sx):
    """눈동자에 그려 넣는 반짝임. (a, b) = 눈 가운데에서 (오른쪽, 위)"""
    q = a - 0.0135 - sx * 0.0165
    g, h = q * 0.94 + (b - 0.052) * 0.34, (b - 0.052) * 0.94 - q * 0.34  # 창문 빛: 살짝 기운 둥근 네모
    c = mix(c, lin(178, 174, 172), (0.9 if sx < 0 else 0.25) * smooth(1.2, 0.75, ((np.abs(g) / 0.036) ** 3.5 + (np.abs(h) / 0.040) ** 3.5) ** (1 / 3.5)))
    if sx > 0:
        c = mix(c, lin(232, 230, 228), smooth(0.024, 0.018, np.hypot(a + 0.080, b - 0.064)))
    return c


def shine_soft(c, a, b, sx):
    """가족의 반짝임: 양쪽 눈 모두 왼쪽 위에 큰 빛, 오른쪽 아래에 작은 빛"""
    c = mix(c, lin(250, 244, 238), smooth(0.040, 0.031, np.hypot((a + 0.036) / 0.92, b - 0.056)))
    return mix(c, lin(250, 236, 214), smooth(0.0175, 0.0125, np.hypot(a - 0.044, b + 0.062)))


def make_face(head):
    bvh = BVHTree.FromObject(head, bpy.context.evaluated_depsgraph_get())
    for sx in (-1, 1):
        hit, n, *_ = bvh.ray_cast(Vector((sx * EX, -3, EZ)), Vector((0, 1, 0)))
        turn = math.radians(20)  # 옆에서도 눈이 넓게 보이게
        fwd = Vector((sx * math.sin(turn), -math.cos(turn), 0.5 * n.normalized().z)).normalized()
        s, f = sphere(7)
        a, b = s[:, 0] * 0.141, s[:, 2] * 0.137  # 무늬는 퐁퐁이 눈 크기로 그린 뒤 늘인다
        u, w = (a + sx * 0.020) / 0.120, (b - 0.003) / 0.129  # 홍채 기준 좌표: 안쪽·위아래는 테두리에 닿고, 흰자는 바깥쪽에만
        r = np.hypot(u, w)
        iris = mix(np.tile(IRIS[0], (len(s), 1)), IRIS[1], smooth(0.4, -0.9, w))
        iris = iris * (1 + 0.35 * noise(np.c_[a, b, a * 0], 150, 5))[:, None]  # 자잘하게 반짝이는 홍채
        c = mix(iris, lin(58, 34, 25), smooth(0.86, 0.98, r))
        c = mix(np.tile(lin(27, 22, 19), (len(s), 1)), c, smooth(IRIS[2], IRIS[2] + 0.10, r))  # 거의 검은 눈동자
        c = mix(c, lin(50, 47, 46), 0.7 * smooth(-0.048, -0.056, b) * smooth(IRIS[2] + 0.02, IRIS[2] - 0.02, r))  # 아래쪽 바닥 반사
        c = mix(c, mix(np.tile(lin(232, 226, 222), (len(s), 1)), lin(204, 194, 192), smooth(0.01, 0.07, b)), smooth(0.98, 1.02, r))
        out = smooth(0.0, 0.4, a * sx / 0.141)
        c = mix(c, LASH, smooth(0.90, 0.95, np.hypot(a / 0.141, b / 0.137) + out * (0.03 - 0.12 * smooth(0.1, -0.3, b / 0.137)) + (1 - out) * (0.05 * smooth(0.2, -0.6, b / 0.137) - 0.03)))
        c = shine(c, a, b, sx)
        o = mesh_obj("eye_L" if sx < 0 else "eye_R", np.c_[s[:, 0] * EA, s[:, 1] * 0.020, s[:, 2] * EB], f, GLOSS, c)
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = Vector((0, -1, 0)).rotation_difference(fwd)
        o.scale.x = 1 / math.cos(turn)
        o.location = hit + fwd * 0.012
        o.parent = head
        # 윗눈꺼풀 선과 속눈썹 (바깥쪽 = sx)
        t = np.radians(np.linspace(-32, 205, 80))
        rim = np.c_[np.cos(t) * sx * EA * 1.01, -0.010 + 0.012 * smooth(2.2, 3.4, t), np.sin(t) * EB * 1.012]
        lines, bev = [rim], [np.array([0.001, 0.008, 0.012, 0.014, 0.014, 0.013, 0.010, 0.001])]
        for deg, ln, dz, up in LASHES:
            q = math.radians(deg)
            p0 = np.array([math.cos(q) * sx * EA * 1.03, -0.018, math.sin(q) * EB * 1.03])
            k = np.linspace(0, 1, 16)[:, None]
            lines.append(p0 + np.array([sx * ln, 0.25 * ln, dz]) * k + np.array([0, 0, up]) * k ** 2)
            bev.append(np.array([0.0080, 0.0108, 0.0070, 0.0012]))
        for i, (ln, bv) in enumerate(zip(lines, bev)):
            l = tube_curves(f"lash_{sx}_{i}", [ln], [LASH], bv, GLOSS)
            l.parent = o
    s, f = sphere(5)
    v = np.c_[s[:, 0] * 0.0680 * np.minimum(0.96 + 0.50 * s[:, 2], 1.2), s[:, 1] * 0.045 + s[:, 2] * 0.010 - 0.020 * np.maximum(-s[:, 2], 0), s[:, 2] * 0.047 + 0.001]
    hit, n, *_ = bvh.ray_cast(Vector((0, -3, NZ)), Vector((0, 1, 0)))
    o = mesh_obj("nose", v + np.array(hit) + np.array([0, 0.021, 0]), f, SOFT, np.tile(NOSE, (len(v), 1)))
    o.parent = head

    # 다문 입: 털 위로 보이는 매끈한 선
    def on_face(x, z):
        P = np.array([[a, bvh.ray_cast(Vector((a, -3, b)), Vector((0, 1, 0)))[0].y - 0.005 - 0.02 * abs(a), b] for a, b in zip(x, z)])
        ker = np.hanning(13) / np.hanning(13).sum()
        return np.stack([np.convolve(np.pad(P[:, j], 6, "reflect", reflect_type="odd"), ker, "valid") for j in range(3)], 1)

    x, z = np.linspace(-LIP, LIP, 81), np.linspace(NZ - 0.128, NZ - 0.03, 20)
    tube_curves("mouth", [on_face(x, lip(x))], [MOUTH], np.array([0.0005, 0.0056] + [0.0064] * 27 + [0.0056, 0.0005]), SOFT).parent = head
    tube_curves("philtrum", [on_face(z * 0, z)], [lin(184, 122, 120)], 0.0052, SOFT).parent = head  # 인중은 가늘고 연하게


# ---------- 조립 ----------
head = make_head()
head["eye"], head["lash"] = [EX, EZ, EA, EB], [float(x) for l in LASHES for x in l[:2]]  # 눈꺼풀을 만들 때 anim.py 가 쓴다
fur(head, head_color, head_len, head_flow, head_keep)
make_face(head)
body = make_body()
fur(body, body_color, body_len, lambda p, n: np.c_[p[:, 0] * 0.35 + np.sign(p[:, 0]) * 0.8 * smooth(0, 0.07, np.abs(p[:, 0])) * smooth(0.2, 0.5, p[:, 1]) * smooth(0.35, 0.9, p[:, 2]), p[:, 1] * 0.2, np.full(len(p), -1.0)],
    lambda p: p[:, 2] < 1.60)
ears = [make_ear(sx) for sx in (-1, 1)]
arms = [make_arm(sx) for sx in (-1, 1)]
scarf = make_scarf()
star = make_star()
lid = fur(head, head_color, head_len, head_flow, lambda p: (eye_mask(p) < 1.02) & ~head_keep(p))  # 감은 눈을 덮을 털 (anim.py 가 쓴다): 얼굴 털이 비어 있는 자리에만
lid.name, lid.hide_render, lid.hide_viewport = "lid_fur", True, True
# 눈과 코가 얼굴에 묻히지 않게 그 밑의 살을 판다 (털을 심은 뒤라 겉에서는 안 보인다)
v = verts_of(head.data)
v[:, 1] += (v[:, 1] < 0) * (0.05 * smooth(1.0, 0.92, eye_mask(v)) + 0.02 * smooth(1.0, 0.85, np.hypot(v[:, 0] / 0.066, (v[:, 2] - NZ) / 0.040)))
head.data.vertices.foreach_set("co", v.astype("f4").ravel())
head.data.update()
print(f"[build] {time.time() - T0:.1f}s", flush=True)


# ---------- 무대 ----------
def stage():
    y = np.r_[np.linspace(-14, 4, 8), 4 + 8 * np.sin(np.linspace(0, math.pi / 2, 16)), 12.01]
    z = np.r_[np.zeros(8), 8 - 8 * np.cos(np.linspace(0, math.pi / 2, 16)), 24]
    v = np.concatenate([np.c_[np.full(len(y), x), y, z] for x in (-20, 20)])
    i = np.arange(len(y) - 1)
    o = mesh_obj("stage", v, np.c_[i, i + len(y), i + len(y) + 1, i + 1], material("stage", 0.9), np.tile(lin(250, 250, 250), (len(v), 1)))
    o.visible_camera = not A.alpha
    root = link("stage_root", None)  # 옆에서 볼 때는 배경·조명·카메라를 함께 돌린다
    root.rotation_euler.z = math.radians(A.az)
    o.parent = root
    w = bpy.data.worlds.new("w")
    scene.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (1, 0.98, 0.96, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.20

    def area(name, loc, target, size, power, color=(1, 1, 1)):
        d = bpy.data.lights.new(name, "AREA")
        d.shape, d.size, d.energy, d.color = "DISK", size, power, color
        q = link(name, d, root)
        loc = (-loc[0] if A.az < 0 else loc[0],) + loc[1:]  # 왼쪽을 보는 옆모습에서도 주 조명은 얼굴 앞쪽에서
        q.location = loc
        q.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        q.visible_glossy = name not in ("fill", "belly")  # 눈에 비치는 조명은 하나만

    area("key", (-4.4, -4.6, 5.2), (0, 0, 1.7), 3.4, 392, (1.0, 0.96, 0.92))
    area("fill", (5.0, -4.5, 2.6), (0, 0, 1.4), 4.0, 124, (1.0, 0.98, 0.97))
    area("top", (0, 0.6, 7.0), (0, 0, 2.0), 3.5, 330)
    area("belly", (0.6, -6.5, 0.7), (0, 0, 0.8), 3.0, 10)
    area("rim_l", (-4.0, 3.6, 4.2), (0, 0, 1.8), 2.0, 330, (1.0, 0.93, 0.86))
    area("rim_r", (4.2, 3.4, 4.0), (0, 0, 1.8), 2.0, 270, (0.97, 0.94, 1.0))
    area("backdrop", (0, 4.5, 7.5), (0, 11, 3.0), 5.0, 1500)
    c = bpy.data.cameras.new("cam")
    c.lens = 150  # 기준 그림의 원근(카메라 거리 약 15)에 맞춤
    cam = link("cam", c, root)
    cam.location = (0, -15.0, 2.25)
    cam.rotation_euler = (Vector((0.0, 0, 1.45)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam


stage()
r = scene.render
r.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
cy = scene.cycles
cy.device = "GPU"
cy.samples, cy.use_denoising = A.samples, True
cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces = 32, 12, 8, 24  # 적으면 밝은 털 사이 틈이 잿빛으로 죽는다
scene.cycles_curves.shape = "RIBBONS"
r.resolution_x = r.resolution_y = A.res
r.film_transparent = A.alpha
views = [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] or []
try:
    scene.view_settings.view_transform = "Khronos PBR Neutral"
except TypeError:
    scene.view_settings.view_transform = "Standard"
if A.crop:
    r.use_border = r.use_crop_to_border = True
    r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = A.crop
r.filepath = A.out
if A.save:
    bpy.ops.wm.save_as_mainfile(filepath=A.save, compress=True)
bpy.ops.render.render(write_still=True)
print(f"[done] {time.time() - T0:.1f}s view={scene.view_settings.view_transform}", flush=True)
