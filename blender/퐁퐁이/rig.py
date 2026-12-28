"""퐁퐁이 온몸 뼈대 (물체 이름 rig): 골반·허리·가슴·머리·별, 좌우마다 어깨·팔·손·손가락 셋(두 마디씩), 다리·발·발가락 셋, 귀 세 마디.

anim.py 가 build() 로 만들고 run.py·scenes.py 가 아래 함수로 움직인다. 털은 피부 면을 따라간다.
  turn(이름, 각도)  뼈 하나를 부모 기준으로 돌린다 (x = 앞뒤, y = 좌우로 기울기, z = 돌아보기)
  pose / aim / fingers / leg / ear / size  팔, 손가락, 다리, 귀, 몸통 굵기
자세 시험: Blender -b pongpong_v21.blend --python rig.py -- 나갈폴더 [자세 이름 ...]
"""
import math

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
# 관절 자리 (오른쪽 +x 기준)
ARM = np.array([(0.46, -0.08, 1.46), (0.72, -0.09, 1.38), (0.87, -0.12, 1.165), (0.92, -0.17, 0.975), (0.965, -0.22, 0.83)])
LEG = np.array([(0.47, -0.02, 0.62), (0.49, -0.07, 0.36), (0.485, -0.01, 0.17), (0.485, -0.23, 0.07)])
EAR = np.array([(0.50, 0.06, 2.62), (0.83, 0.074, 2.42), (1.00, 0.09, 2.14), (1.06, 0.055, 1.80)])
FINGER = {n: np.array([(0.954 + x, -0.215 + y, 0.87), (0.984 + x, -0.239 + y, 0.775), (1.005 + x, -0.235 + y, tip)])
          for n, x, y, tip in (("thumb", -0.058, -0.094, 0.705), ("index", 0.059, -0.056, 0.668), ("middle", -0.007, 0.086, 0.675))}
TOE = {"toeA": (0.355, 0.10), "toeB": (0.545, 0.095), "toeC": (0.675, 0.08)}  # 안쪽부터: x, 발가락 앞 끝까지 더 나간 길이
CENTER = {"hips": ((0, 0, 0.55), (0, 0, 0.85), None), "spine": ((0, 0, 0.85), (0, 0, 1.20), "hips"), "chest": ((0, 0, 1.20), (0, 0.05, 1.50), "spine"),
          "head": ((0, 0.05, 1.50), (0, 0.05, 2.85), "chest"), "star": ((0, -0.78, 1.55), (0, -0.80, 1.20), "chest")}
ARMS, LEGS, EARS = ("shoulder", "upper", "fore", "hand"), ("thigh", "shin", "foot"), ("ear1", "ear2", "ear3")
DIR = unit(np.diff(ARM, axis=0))
REST = DIR[1:]  # 차렷 자세: 위팔, 아래팔, 손 방향


def ear_joints(s):
    """귀 모양은 캐릭터마다 달라서 build.py 가 귀에 적어 둔 관절 자리를 쓴다"""
    return np.reshape(bpy.data.objects[f"ear_{s}"].get("joints", EAR), (4, 3))


def side(sx):
    return "L" if sx < 0 else "R"


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------- 만들기 ----------
def build(parent=None):
    data = bpy.data.armatures.new("rig")
    rig = bpy.data.objects.new("rig", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")

    def bone(name, a, b, up):
        e = data.edit_bones.new(name)
        e.head, e.tail, e.inherit_scale = a, b, "NONE"  # 굵어진 마디가 다음 마디를 찌그러뜨리지 않게
        e.parent = data.edit_bones[up] if up else None

    for n, (a, b, up) in CENTER.items():
        bone(n, a, b, up)
    if "scarf_tail" in bpy.data.objects:
        bone("tail", (0.62, -0.68, 1.48), (0.75, -0.64, 0.90), "chest")
    for sx in (-1, 1):
        s, m = side(sx), np.array([sx, 1, 1])
        for names, J, up in ((ARMS, ARM, "chest"), (LEGS, LEG, "hips"), (EARS, ear_joints(s), "head")):
            for i, n in enumerate(names):
                bone(f"{n}_{s}", J[i] * m, J[i + 1] * m, up)
                up = f"{n}_{s}"
        for n, J in FINGER.items():
            for i in (0, 1):
                bone(f"{n}{i + 1}_{s}", J[i] * m, J[i + 1] * m, f"{n}1_{s}" if i else f"hand_{s}")
        for n, (x, d) in TOE.items():
            bone(f"{n}_{s}", (x * sx, -0.24, 0.075), (x * sx, -0.31 - d, 0.06), f"foot_{s}")
    bpy.ops.object.mode_set(mode="OBJECT")
    for b in rig.pose.bones:
        b.rotation_mode = "QUATERNION"
    rig.parent = parent
    for name in ("arm_L", "arm_R", "ear_L", "ear_R", "body"):
        skin(rig, bpy.data.objects[name])
    if "pin" in bpy.data.objects:  # 엄마의 귀 머리핀
        hang(rig, bpy.data.objects["pin"], "ear1_R")
    if "scarf_tail" in bpy.data.objects:
        hang(rig, bpy.data.objects["scarf_tail"], "tail")
    return rig


def hang(rig, o, bone):
    """물체를 모양 그대로 뼈에 매단다"""
    b = rig.data.bones[bone]
    o.parent, o.parent_type, o.parent_bone = rig, "BONE", bone
    o.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted()


def past(p, J, soft):
    """관절 J[1:-1] 를 하나씩 지난 정도 (0 = 안쪽 뼈, 1 = 바깥쪽 뼈)"""
    d = unit(np.diff(J, axis=0))
    return [smooth(-s, s, (p - J[i + 1]) @ unit(d[i] + d[i + 1])) for i, s in enumerate(soft)]


def chain(names, k):
    """이어진 뼈마다의 무게"""
    w, left = {}, 1.0
    for n, t in zip(names, [*k, 0.0]):
        w[n] = left * (1 - t)
        left = left * t
    return w


def weights(o, p):
    """물체 o 의 점 p 를 뼈마다 얼마나 따라가는지 {뼈: 무게}"""
    if o.name == "body":
        W = {}
        belly = 0.24 * smooth(0.22, 0.52, p[:, 2]) * (p[:, 1] < 0)  # 배 무늬는 다리에 덜 끌려간다
        low, trunk = smooth(0.42, 0.24, p[:, 2]), 1.0  # 가랑이 아래는 다리 사이가 비어 있어 경계가 좁다
        for sx in (-1, 1):
            x, s = sx * p[:, 0], side(sx)
            w = smooth(0.74, 0.20, p[:, 2]) * smooth(0, 1, (x - 0.05 - belly - 0.07 * low) / (0.30 - 0.16 * low))
            trunk = trunk - w
            foot = smooth(0.225, 0.135, p[:, 2])
            toe = smooth(-0.20, -0.29, p[:, 1]) * smooth(0.26, 0.20, p[:, 2])
            a, b = smooth(0.445, 0.485, x), smooth(0.600, 0.630, x)
            for n, k in chain(LEGS, (smooth(0.47, 0.25, p[:, 2]), foot)).items():
                W[f"{n}_{s}"] = w * k * (1 - toe)
            for n, k in zip(TOE, (1 - a, a * (1 - b), a * b)):
                W[f"{n}_{s}"] = w * k * toe
        for n, k in chain(("hips", "spine", "chest"), (smooth(0.68, 1.02, p[:, 2]), smooth(1.05, 1.36, p[:, 2]))).items():
            W[n] = trunk * k
        return W
    s, m = o.name[-1], np.array([-1 if o.name[-1] == "L" else 1, 1, 1])
    p = p * m
    if o.name.startswith("ear"):
        return {f"{n}_{s}": w for n, w in chain(EARS, past(p, ear_joints(s), (0.13, 0.13))).items()}
    digit = np.empty(len(p), "i4")
    o.data.attributes["digit"].data.foreach_get("value", digit)
    a, b, c = [smooth(-0.10, 0.10, (p - ARM[1]) @ DIR[1]), *past(p, ARM[1:], (0.13, 0.10))]
    W = {f"{n}_{s}": w * (digit == 0) for n, w in chain(ARMS, (a, b, c)).items()}
    for i, n in enumerate(FINGER):
        k = smooth(0.90, 0.83, p[:, 2]), smooth(0.815, 0.735, p[:, 2])
        for q, w in chain((f"hand_{s}", f"{n}1_{s}", f"{n}2_{s}"), k).items():
            W[q] = W.get(q, 0) + w * (digit == i + 1)
    return W


def skin(rig, o):
    me = o.data
    p = np.empty(len(me.vertices) * 3, "f4")
    me.vertices.foreach_get("co", p)
    p = p.reshape(-1, 3).astype(float)
    o.vertex_groups.clear()
    for n, w in weights(o, p).items():
        g = o.vertex_groups.new(name=n)
        w = np.round(w, 3)
        for v in np.unique(w[w > 0.002]):  # 같은 무게끼리 한 번에
            g.add(np.flatnonzero(w == v).tolist(), v, "REPLACE")
    o.parent = rig
    m = o.modifiers.new("rig", "ARMATURE")
    m.object, m.use_deform_preserve_volume = rig, True
    # 털: 뿌리마다 피부의 자리(UV)를 적어 두고 그 면을 따라 옮기고 돌린다
    o.add_rest_position_attribute = True
    n = int(np.ceil(np.sqrt(len(me.polygons))))  # 면마다 따로 한 칸
    start, total = np.empty(len(me.polygons), "i4"), np.empty(len(me.polygons), "i4")
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    face = np.repeat(np.arange(len(total)), total)
    corner = np.array([(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)])[np.arange(len(face)) - start[face]]
    uv = (np.stack([face % n, face // n], -1) + corner) / n
    me.uv_layers.new(name="fur").uv.foreach_set("vector", uv.astype("f4").ravel())
    me.calc_loop_triangles()
    T, L = np.empty((2, len(me.loop_triangles) * 3), "i4")
    me.loop_triangles.foreach_get("vertices", T)
    me.loop_triangles.foreach_get("loops", L)
    T, L = T.reshape(-1, 3), L.reshape(-1, 3)
    cu = bpy.data.objects[f"{o.name}_fur"].data
    q = np.empty(len(cu.points) * 3, "f4")
    cu.attributes["position"].data.foreach_get("vector", q)
    tree = BVHTree.FromPolygons(p.tolist(), T.tolist())

    def planted(x):
        """털이 심긴 면. 뿌리는 겉면에서 0.004 안쪽이라, 손가락과 손바닥이 겹친 곳에서도 그 깊이인 면이 제 면이다"""
        near = tree.find_nearest_range(x, 0.008) if o.name.startswith("arm") and x[2] < 0.97 else None
        return min(near, key=lambda h: abs((h[0] - Vector(x)).dot(h[1]) - 0.004)) if near else tree.find_nearest(x)

    hit = [planted(x) for x in q.reshape(len(cu.curves), -1, 3)[:, 0].tolist()]
    f, at = np.array([h[2] for h in hit]), np.array([h[0] for h in hit])
    A, B, C = (p[T[f, i]] for i in range(3))
    N = np.cross(B - A, C - A)
    d = np.maximum((N * N).sum(1), 1e-20)
    v, w = (np.cross(at - A, C - A) * N).sum(1) / d, (np.cross(B - A, at - A) * N).sum(1) / d
    k = np.clip(np.stack([1 - v - w, v, w], -1), 1e-3, 1)
    k /= k.sum(1, keepdims=True)
    cu.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE").data.foreach_set("vector", (uv[L[f]] * k[..., None]).sum(1).astype("f4").ravel())
    cu.surface, cu.surface_uv_map = o, "fur"
    tr = bpy.data.node_groups.get("fur_on_skin")
    if not tr:
        tr = bpy.data.node_groups.new("fur_on_skin", "GeometryNodeTree")
        for io in ("INPUT", "OUTPUT"):
            tr.interface.new_socket("Geometry", in_out=io, socket_type="NodeSocketGeometry")
        i, k, e = (tr.nodes.new(x) for x in ("NodeGroupInput", "GeometryNodeDeformCurvesOnSurface", "NodeGroupOutput"))
        tr.links.new(i.outputs[0], k.inputs[0])
        tr.links.new(k.outputs[0], e.inputs[0])
    bpy.data.objects[f"{o.name}_fur"].modifiers.new("skin", "NODES").node_group = tr


# ---------- 움직이기 ----------
def turn(name, r):
    """r = (x, y, z) 라디안 또는 회전. 차렷 자세의 앞뒤·좌우·위아래 축으로, 부모 뼈가 움직인 만큼 같이 돈다"""
    b = bpy.data.objects["rig"].pose.bones[name]
    M = b.bone.matrix_local.to_3x3()
    R = r if isinstance(r, Matrix) else Euler(r).to_matrix()
    q = (M.inverted() @ R @ M).to_quaternion()
    q.make_compatible(b.rotation_quaternion)  # 장면 사이에서 반대로 돌지 않게
    b.rotation_quaternion = q


def pose(sx, P=REST, stretch=1.0, shrug=0.0, twist=0.0):
    """P = 위팔·아래팔·손 방향 (x 는 바깥쪽이 +, 앞은 -y). stretch = 위팔·아래팔 길이 배율, shrug = 어깨 올리기, twist = 손바닥을 앞으로 돌리기"""
    G = Matrix.Rotation(-sx * shrug, 3, "Y")
    turn(f"shoulder_{side(sx)}", G)
    for i, n in enumerate(ARMS[1:]):
        d = Vector(P[i]) * Vector((sx, 1, 1))
        new = (G @ Vector(DIR[i + 1] * [sx, 1, 1])).rotation_difference(d).to_matrix() @ G
        if i:
            new = Matrix.Rotation(sx * twist / 2, 3, d) @ new
        turn(f"{n}_{side(sx)}", G.inverted() @ new)
        bpy.data.objects["rig"].pose.bones[f"{n}_{side(sx)}"].scale = (1, stretch if i < 2 else 1, 1)
        G = new


def aim(sx, d, stretch=1.0):
    """팔을 굽히지 않고 통째로 방향 d 로 뻗는다"""
    R = np.array(Vector(ARM[4] - ARM[1]).rotation_difference(Vector(d)).to_matrix())
    pose(sx, REST @ R.T, stretch)


def fingers(sx, thumb=0.0, index=0.0, middle=0.0, spread=0.0):
    """손가락마다 굽힌 정도 (0 = 편 것, 1 = 주먹), spread = 손가락을 벌린 각도"""
    for n, c, k, fan in (("thumb", thumb, (0.45, 0.89), -1.6), ("index", index, (1, 0), -0.7), ("middle", middle, (1, 0), 0.9)):
        axis = Vector((k[1], sx * k[0], 0))  # 두 손가락은 손바닥 쪽으로, 엄지는 두 손가락 쪽으로 굽는다
        turn(f"{n}1_{side(sx)}", Matrix.Rotation(fan * spread, 3, "X") @ Matrix.Rotation(math.radians(68) * c, 3, axis))
        turn(f"{n}2_{side(sx)}", Matrix.Rotation(math.radians(75) * c, 3, axis))


def leg(sx, hip=0.0, knee=0.0, ankle=0.0, toes=0.0):
    """골반이 기울어도 발은 바닥과 나란하다 (turn("hips") 다음에 부른다). hip 음수 = 다리를 앞으로, knee 양수 = 무릎 굽히기, ankle 양수 = 발끝 내리기, toes 양수 = 발가락 오므리기 (라디안)"""
    s, h = side(sx), bpy.data.objects["rig"].pose.bones["hips"]
    M = h.bone.matrix_local.to_3x3()
    turn(f"thigh_{s}", M @ h.rotation_quaternion.to_matrix().inverted() @ M.inverted() @ Matrix.Rotation(hip, 3, "X"))
    for n, a in ((f"shin_{s}", knee), (f"foot_{s}", ankle), *((f"{t}_{s}", toes) for t in TOE)):
        turn(n, (a, 0, 0))


def step(sx, at, pitch=0.0, toes=0.0):
    """발목을 장면 좌표 at 에 놓고 무릎을 거기에 맞춰 굽힌다 (root 와 turn("hips") 다음에 부른다). pitch = 발 기울기, 양수면 발끝이 내려간다"""
    s, B, root = side(sx), bpy.data.objects["rig"].pose.bones, bpy.data.objects["root"]
    m, M = Vector((sx, 1, 1)), B["hips"].bone.matrix_local.to_3x3()
    H = M @ B["hips"].rotation_quaternion.to_matrix() @ M.inverted()
    J = [Vector(j) * m for j in LEG[:3]]
    c, r1, r2 = B["hips"].bone.head_local, J[1] - J[0], J[2] - J[1]
    top = c + H @ (J[0] - c)
    d = root.matrix_basis.inverted() @ Vector(at) - top
    k = max(1.0, d.length / (r1.length + r2.length) * 1.001)  # 닿지 않으면 다리가 조금 늘어난다
    a, b, e = r1.length * k, r2.length * k, d.normalized()
    x = (a * a + d.length_squared - b * b) / (2 * d.length)
    front = Vector((0, -1, 0))
    knee = e * x + (front - e * front.dot(e)).normalized() * math.sqrt(max(a * a - x * x, 0))
    G1 = r1.rotation_difference(knee).to_matrix()
    G2 = (G1 @ r2).rotation_difference(d - knee).to_matrix() @ G1
    G3 = root.rotation_euler.to_matrix().inverted() @ Matrix.Rotation(pitch, 3, "X")
    for n, R in ((f"thigh_{s}", H.inverted() @ G1), (f"shin_{s}", G1.inverted() @ G2), (f"foot_{s}", G2.inverted() @ G3), *((f"{t}_{s}", (toes, 0, 0)) for t in TOE)):
        turn(n, R)
    B[f"thigh_{s}"].scale = B[f"shin_{s}"].scale = (1, k, 1)
    return k


def gait(sx, t, V, T, stance, lift, push, land, mid=0.0, floor=0.0):
    """-y 로 속도 V 로 나아가는 한 걸음. 디딘 동안 발은 땅에 붙어 있다. T = 두 걸음 시간, stance = 디딘 비율, push·land = 뒤꿈치 떼기·발끝 들기 각도"""
    u, L = (t / T + (0 if sx > 0 else 0.5) - 0.25 + stance / 2) % 1, V * T
    a, b = mid - L * stance / 2, mid + L * stance / 2
    if u < stance:
        w = u / stance
        y, z, pitch = a + L * u, 0, push * smooth(0.5, 1, w) - land * smooth(0.25, 0, w)
        toes = -max(pitch, 0)  # 뒤꿈치를 들어도 발가락은 땅에 남는다
    else:
        w = (u - stance) / (1 - stance)
        v = L * (1 - stance)  # 땅에서 떨어지고 닿을 때 속도가 이어지게
        y = (2 * w ** 3 - 3 * w * w + 1) * b + (w ** 3 - 2 * w * w + w) * v + (3 * w * w - 2 * w ** 3) * a + (w ** 3 - w * w) * v
        z, pitch = lift * math.sin(math.pi * w), push * smooth(0.6, 0, w) - land * smooth(0.5, 1, w)
        toes = -max(pitch, 0) * smooth(0.3, 0, w)
    p = Vector((0, -0.23 if pitch > 0 else 0.08, 0.015))  # 앞꿈치나 뒤꿈치를 축으로 구른다
    return step(sx, p + Matrix.Rotation(pitch, 3, "X") @ (Vector(LEG[2]) * Vector((sx, 1, 1)) - p) + Vector((0, y - V * t, z + floor)), pitch, toes)


def swing(a):
    """가슴 장식과 목도리 끝자락을 앞으로 a 만큼 든다"""
    for n in ("star", "tail"):
        if n in bpy.data.objects["rig"].pose.bones:
            turn(n, (-a, 0, 0))


def ear(sx, r, bend=0.0):
    """r = 귀 뿌리 각도, bend = 귀 끝으로 갈수록 바깥으로 말리는 각도"""
    turn(f"ear1_{side(sx)}", r)
    for n in EARS[1:]:
        turn(f"{n}_{side(sx)}", (0, -sx * bend, 0))


def size(names, wide=1.0, deep=1.0, tall=1.0):
    """몸통 마디의 굵기: 숨쉬기 등"""
    for n in names:
        bpy.data.objects["rig"].pose.bones[n].scale = (wide, tall, deep)


def reset():
    for b in bpy.data.objects["rig"].pose.bones:
        b.rotation_quaternion, b.scale, b.location = (1, 0, 0, 0), (1, 1, 1), (0, 0, 0)


def key(fr):
    for b in bpy.data.objects["rig"].pose.bones:
        for p in ("rotation_quaternion", "scale"):
            b.keyframe_insert(p, frame=fr)


# ---------- 자세 시험 ----------
FRONT = [(0.55, -0.55, -0.45), (0.25, -0.75, 0.60), (0.10, -0.35, 0.93)]  # 손을 얼굴 앞으로 들어 보이기
TESTS = {
    "rest": lambda s: None,
    "open": lambda s: (pose(s, FRONT, 1.1, 0, 1.4), fingers(s, spread=0.35)),
    "fist": lambda s: (pose(s, FRONT, 1.1, 0, 1.4), fingers(s, 0.9, 1, 1)),
    "point": lambda s: (pose(s, FRONT, 1.1, 0, 1.4), fingers(s, 0.9, 0 if s > 0 else 1, 1) if s > 0 else fingers(s, 0, 1, 1)),
    "knee": lambda s: leg(s, -1.0, 1.1, 0.1) if s > 0 else leg(s, 0.1),
    "kick": lambda s: leg(s, -0.6, 0.0, -0.4, -0.5) if s > 0 else leg(s, 0.5, 0.6, 0.6, 0.5),
    "bend": lambda s: (turn("spine", (0.15, 0.22, 0)), turn("chest", (0.10, 0.15, 0.25)), turn("head", (0.05, 0.12, 0.35))),
    "ears": lambda s: ear(s, (0, -s * (0.9 if s > 0 else 0.1), 0), 0.45 if s > 0 else -0.25),
}
if __name__ == "__main__":
    import sys
    out, *names = sys.argv[sys.argv.index("--") + 1:]
    O, sc = bpy.data.objects, bpy.context.scene
    MESH = ("arm_L", "arm_R", "ear_L", "ear_R", "body")

    def read(data, kind, k, t="f4"):
        x = np.empty(len(data) * k, t)
        data.foreach_get(kind, x)
        return x.reshape(-1, k).astype(float if t == "f4" else int)

    def shape():
        dg = bpy.context.evaluated_depsgraph_get()
        R = []
        for n in MESH:
            a, h = (O[x].evaluated_get(dg).data for x in (n, n + "_fur"))
            a.calc_loop_triangles()
            R.append((read(a.vertices, "co", 3), read(a.loop_triangles, "vertices", 3, "i4"), read(h.attributes["position"].data, "vector", 3).reshape(len(h.curves), -1, 3)))
        return R

    before = [read(O[n + "_fur"].data.attributes["position"].data, "vector", 3) for n in MESH]
    rig = build()
    for n, b in (("head", "head"), ("scarf", "chest"), ("star", "star")):
        hang(rig, O[n], b)
    print("[rig] 뼈", len(rig.data.bones), flush=True)
    sc.render.resolution_x = sc.render.resolution_y = 1000
    sc.cycles.samples = 24
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for name in names or TESTS:
        reset()
        for sx in (-1, 1):
            TESTS[name](sx)
        bpy.context.view_layer.update()
        for n, b, (v, f, c) in zip(MESH, before, shape()):
            t = BVHTree.FromPolygons(v.tolist(), f.tolist())
            gap = max(t.find_nearest(x)[3] for x in c[::200, 0].tolist())
            b = b.reshape(c.shape)
            ln = np.abs(np.linalg.norm(np.diff(c, axis=1), axis=2).sum(1) / np.linalg.norm(np.diff(b, axis=1), axis=2).sum(1) - 1).max()
            move = np.abs(c - b).max()
            if move > 1e-3 or name == "rest":
                print(f"[rig] {name:6s} {n:6s} 털 뿌리 틈 {gap:.4f}  털 길이 변화 {ln:.4f}  차렷과 차이 {move:.4f}", flush=True)
            assert gap < 0.02 and ln < 0.01 and (name != "rest" or move < 2e-3), (name, n)
        for view in (0, 55):
            O["stage_root"].rotation_euler.z = np.radians(view)
            sc.render.filepath = f"{out}/{name}_{view}.png"
            bpy.ops.render.render(write_still=True)
