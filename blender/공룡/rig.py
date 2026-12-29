"""공룡 네 마리의 관절 뼈대 (물체 이름 rig). turn·hang·reset 은 퐁퐁이/rig.py 것을 함께 쓴다.

뼈: hips → spine → chest → neck1.. → head → jaw,  hips → tail1..
    뒷다리 thigh·shin·foot·toe,  앞다리 upper·fore·paw·tip  (티라노는 팔 upper·fore·hand·finger1~2, 발가락 toe1~3). 좌우는 _L / _R
움직이기: turn(뼈, (x, y, z) 라디안)  x 양수 = 숙이기, y = 옆으로 기울기, z = 돌아보기
    look / tail / jaw / arms / stand / walk
뼈대 넣기:  Blender -b 티라노.blend --python rig.py -- --save 티라노_rig.blend
자세 시험:  Blender -b 티라노_rig.blend --python rig.py -- [자세 이름 ...] --out 폴더
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../퐁퐁이"))
sys.modules.pop("rig", None)
import rig as base  # noqa: E402
from rig import chain, hang, past, smooth, turn, unit  # noqa: E402

NAME = os.path.basename(bpy.data.filepath).split("_")[0].split(".")[0]
# 등뼈 마디의 경계: SPINE 점 번호 (0 = 머리 쪽). 앞에서부터 머리 | 목.. | 가슴 | 허리 | 골반 | 꼬리.. , hinge = 턱관절 (f, z), snout = 머리뼈 끝
BODY = {
    "티라노": dict(neck=(.3, 1.2, 2.1), trunk=(2.7, 3.2, 3.9), tail=(4.8, 5.7, 6.6, 7.6, 8.6, 9.8), hinge=(.66, 2.08), snout=(1.35, 2.25)),
    "트리케라톱스": dict(neck=(.0, .6), trunk=(1.4, 2.2, 3.5), tail=(4.3, 5.0, 5.7, 6.4), hinge=(.98, 1.20), snout=(1.55, 1.35)),
    "스테고사우르스": dict(neck=(.4, 1.3), trunk=(2.5, 3.5, 4.8), tail=(5.6, 6.4, 7.2, 8.0), hinge=(1.05, .80), snout=(1.55, .90)),
    "브라키오사우르스": dict(neck=(.4, 1.3, 2.2, 3.1, 4.0), trunk=(5.3, 6.2, 7.2), tail=(8.0, 8.8, 9.6, 10.4, 11.2), hinge=(1.00, 2.38), snout=(1.40, 2.45)),
}


def shape(name):
    """캐릭터 파일의 몸 치수와 거리장 (색칠과 조립은 빼고)"""
    b, s = (open(os.path.join(HERE, n + ".py")).read() for n in ("build", name))
    g = dict(np=np, math=math, unit=unit, smooth=smooth, lin=lambda *a: np.array(a) / 255)
    exec(b[b.index("# ---------- 덩어리"):b.index("def solid(")] + b[b.index("def four("):b.index("def hooves(")], g)
    exec(s[:s.index("body = solid(")], g)
    return g


def limbs(g):
    """한쪽(+x) 다리·팔: 첫 뼈 이름 → 관절 자리들, 발가락(손가락) 자리들, 매달린 뼈, 거리장"""
    if "ARM" in g:
        toes = [((.45 + a, .16, .07), (.45 + a, b + .10, .04)) for a, b in g["TOE"]]
        fingers = [((x, .895, 1.02), (x, .945, .86)) for x in (.290, .370)]
        return {"thigh": ([(.44, -.02, .86), (.44, .00, .50), (.452, -.06, .19)], toes, "hips", g["leg"]),
                "upper": ([(.27, .42, 1.36), (.425, .52, 1.16), (.375, .76, 1.09), (.330, .875, 1.02)], fingers, "chest", g["arm"])}
    out = {}
    for name, up, L in zip(("upper", "thigh"), ("chest", "hips"), g["LEGS"]):
        x, f, _, w, _ = L[2]
        out[name] = [L[0][:3], L[1][:3], (x, f, .17)], [((x, f + .55 * w, .06), (x, f + 1.40 * w, .04))], up, lambda q, L=L: g["four"](q, [L, L])
    return out


PARTS = {"thigh": ("thigh", "shin", "foot"), "upper": ("upper", "fore", "paw")}


def digits(name, arm):
    return ("finger1", "finger2") if arm else ("tip",) if name == "upper" else ("toe1", "toe2", "toe3") if NAME == "티라노" else ("toe",)


def parts(name, arm):
    return ("upper", "fore", "hand") if arm else PARTS[name]


# ---------- 만들기 ----------
def build():
    g, B = shape(NAME), BODY[NAME]
    C = g["curve"](g["SPINE"], 24)
    J = [*B["neck"], *B["trunk"], *B["tail"]]
    n = len(B["neck"])
    names = ["head", *(f"neck{i}" for i in range(n - 1, 0, -1)), "chest", "spine", "hips", *(f"tail{i + 1}" for i in range(len(B["tail"]) + 1))]
    h, at = names.index("hips"), lambda j: C[int(round(j * 24)), :3] * [1, -1, 1]
    data = bpy.data.armatures.new("rig")
    rig = bpy.data.objects.new("rig", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")

    def bone(name, a, b, up):
        e = data.edit_bones.new(name)
        e.head, e.tail, e.inherit_scale = a, b, "NONE"
        e.parent = data.edit_bones[up] if up else None

    for i in range(h, -1, -1):  # 골반에서 머리로
        bone(names[i], at(J[i]), at(J[i - 1]) if i else (0, -B["snout"][0], B["snout"][1]), names[i + 1] if i < h else None)
    for i in range(h + 1, len(names)):  # 골반에서 꼬리 끝으로
        bone(names[i], at(J[i - 1]), at(J[i]) if i < len(J) else C[-1, :3] * [1, -1, 1], names[i - 1])
    bone("jaw", (0, -B["hinge"][0], B["hinge"][1]), (0, -B["snout"][0], B["hinge"][1] - .10), "head")
    for sx, s in ((-1, "L"), (1, "R")):
        for name, (K, D, up, _) in limbs(g).items():
            arm, m = len(K) == 4, np.array([sx, -1, 1])
            K = np.array(K if arm else [*K, D[len(D) // 2][0]])
            for i, q in enumerate(parts(name, arm)):
                bone(f"{q}_{s}", K[i] * m, K[i + 1] * m, up)
                up = f"{q}_{s}"
            for q, (a, b) in zip(digits(name, arm), D):
                bone(f"{q}_{s}", np.array(a) * m, np.array(b) * m, up)
    bpy.ops.object.mode_set(mode="OBJECT")
    for b in rig.pose.bones:
        b.rotation_mode = "QUATERNION"
    body = bpy.data.objects["body"]
    p, W = skin(rig, body, g, names, J)
    for o in [o for o in bpy.data.objects if o.type == "MESH" and o.name not in ("body", "stage")]:
        if o.name.startswith(("claws", "plates", "spikes", "smi")):
            pin(rig, o, p, W, g["gap"](p.T) < 0)
        else:
            hang(rig, o, "head")
    return rig


def weights(p, g, names, J):
    """점마다 뼈를 따라가는 무게 {뼈: 무게}"""
    x, f, z = p
    q = np.abs(x), f, z
    d, s, *_ = g["tube"](p, g["SPINE"], 24, True)
    s, J = s * (len(g["SPINE"]) - 1), np.array(J)
    gap = np.diff(J)
    soft = .5 * np.minimum(np.r_[gap[0], gap], np.r_[gap, gap[-1]])
    trunk = chain(names, [smooth(j - k, j + k, s) for j, k in zip(J, soft)])
    L, rest = {}, d
    for name, (K, D, up, field) in limbs(g).items():
        arm = len(K) == 4
        e = field(q)
        K, k = np.array(K), .05 if arm else .10
        on = smooth(-k, k, d - e) * smooth(K[0][2] + .45, K[0][2] + .15, z)
        rest = np.minimum(rest, e)
        a, b = K[1][2], K[2][2]
        t = past(np.stack(q, 1), K, (.06, .05)) if arm else (smooth(a + .13, a - .13, z), smooth(b + .05, b - .05, z))
        up = smooth(1.03, .975, z) * smooth(.83, .87, f) if arm else smooth(-.05, .05, f - D[0][0][1]) * smooth(.30, .20, z)  # 손가락·발가락
        X = np.array([c[0][0] for c in D])
        near = chain(range(len(X)), [smooth(-.02, .02, q[0] - m) for m in (X[1:] + X[:-1]) / 2])
        for sx, side in ((-1, "L"), (1, "R")):
            half = on * (x * sx > 0)
            for n, w in chain(parts(name, arm), t).items():
                L[f"{n}_{side}"] = half * w * (1 - up)
            for i, n in enumerate(digits(name, arm)):
                L[f"{n}_{side}"] = half * near[i] * up
    e = g["head_smooth"](p)
    if "frill" in g:
        e = np.minimum(e, g["frill"](p))
    head = smooth(-.06, .06, rest - e)
    W = {n: w * (1 - head) for n, w in L.items()}
    left = (1 - head) * (1 - sum(L.values()))
    for n, w in trunk.items():
        W[n] = w * left
    W["head"] = W["head"] + head
    # 턱: 머리 가운데 입선 아래쪽. 입꼬리에서는 위아래 입술이 같이 움직여 뾰족하게 닫히고, 그 뒤 볼은 부드럽게 늘어난다
    c, (hf, _) = g["corner"](p), BODY[NAME]["hinge"]
    b = .003 + .20 * smooth(-.08, .08, c) ** 2
    W["jaw"] = W["head"] * smooth(b, -b, g["gap"](p)) * smooth(hf - .06, hf + .22, f)
    W["head"] = W["head"] - W["jaw"]
    return W


def groups(rig, o, W):
    o.vertex_groups.clear()
    for n, w in W.items():
        w = np.round(w, 3)
        i = np.flatnonzero(w > .002)
        i = i[np.argsort(w[i], kind="stable")]
        g = o.vertex_groups.new(name=n)
        for part in np.split(i, np.flatnonzero(np.diff(w[i])) + 1) if len(i) else ():
            g.add(part.tolist(), float(w[part[0]]), "REPLACE")
    o.parent = rig
    m = o.modifiers.new("rig", "ARMATURE")
    m.object, m.use_deform_preserve_volume = rig, True


def points(o):
    p = np.empty(len(o.data.vertices) * 3, "f4")
    o.data.vertices.foreach_get("co", p)
    return p.reshape(-1, 3).astype(float) * [1, -1, 1]


def skin(rig, o, g, names, J):
    p = points(o)
    W = weights(tuple(p.T), g, names, J)
    Q = np.empty(len(o.data.polygons) * 4, "i4")
    o.data.polygons.foreach_get("vertices", Q)
    count = np.bincount(Q, minlength=len(p))
    for _ in range(12):  # 겉면을 따라 고르게 펴서 관절이 매끈하게 휜다 (위아래 입술은 이어져 있지 않아 섞이지 않는다)
        for n, w in W.items():
            W[n] = np.bincount(Q, np.repeat(w[Q].reshape(-1, 4).mean(1), 4), len(p)) / count
    total = sum(W.values())
    W = {n: w / total for n, w in W.items()}
    groups(rig, o, W)
    # 피부 무늬가 움직이는 살 위를 미끄러지지 않게, 처음 자리를 기준으로 그린다
    o.add_rest_position_attribute = True
    for m in o.data.materials:
        t = m.node_tree
        for l in [l for l in t.links if l.from_node.type == "TEX_COORD"]:
            a = t.nodes.new("ShaderNodeAttribute")
            a.attribute_name = "rest_position"
            t.links.new(a.outputs["Vector"], l.to_socket)
    return p, W


def pin(rig, o, body, W, below):
    """발톱·등판·가시: 하나하나 뿌리가 박힌 살을 모양 그대로 따라간다. 입꼬리 주름: 마디마다 윗입술 쪽 살을 따라 휜다"""
    p = points(o)
    crease = o.name[:3] == "smi"
    n = 7 if crease else {"plates": 40962}.get(o.name, 642)  # 하나를 이루는 점의 수, 첫 점이 뿌리 (build.py 의 sphere, tube_curves)
    near = [np.argmin(((body - q) ** 2).sum(1) + 9 * (crease & below)) for q in p[::n]]
    assert len(p) % n == 0 and np.linalg.norm(body[near] - p[::n], axis=1).max() < .2, o.name
    groups(rig, o, {b: np.repeat(w[near], n) for b, w in W.items() if w[near].max() > .002})


# ---------- 움직이기 ----------
def bones():
    return bpy.data.objects["rig"].pose.bones


def count(kind):
    return sum(b.name.startswith(kind) for b in bones())


def look(yaw=0.0, pitch=0.0, tilt=0.0):
    """목과 머리에 나눠서 돌아보기 (yaw), 숙이기 (pitch 양수), 갸웃하기 (tilt)"""
    names = [f"neck{i + 1}" for i in range(count("neck"))] + ["head"]
    for n in names:
        turn(n, (pitch / len(names), tilt / len(names), yaw / len(names)))


def tail(swing=0.0, lift=0.0, wave=0.0, lag=0.5):
    """swing = 좌우로 휘는 크기, wave = 물결 위상 (라디안), lag = 끝으로 갈수록 늦어지는 정도, lift 양수 = 들기 (뿌리 쪽에서 많이)"""
    k = count("tail")
    for i in range(k):
        turn(f"tail{i + 1}", (lift * 2 * (k - i) / (k * (k + 1)), 0, swing / k * math.cos(wave - lag * i)))


def jaw(a=0.0):
    """입 벌리기 (라디안, .45 쯤이 활짝)"""
    turn("jaw", (a, 0, 0))


def arms(up=0.0, bend=0.0, grip=0.0, sides=("L", "R")):
    """티라노 팔: up 양수 = 앞으로 들기, bend = 팔꿈치 굽히기, grip = 손가락 오므리기"""
    for s in sides:
        for n, a in (("upper", -up), ("fore", -bend), ("finger1", grip), ("finger2", grip)):
            turn(f"{n}_{s}", (a, 0, 0))


def frame(b):
    """뼈의 지금 회전과 관절 자리 (뼈대 좌표). 장면을 다시 계산하지 않고 바로 구한다"""
    M = b.bone.matrix_local.to_3x3()
    R = M @ b.rotation_quaternion.to_matrix() @ M.inverted()
    if not b.parent:
        return R, b.bone.head_local.copy()
    G, o = frame(b.parent)
    return G @ R, o + G @ (b.bone.head_local - b.parent.bone.head_local)


def legs():
    """걷는 다리의 첫 뼈 이름들"""
    return [n for n in ("thigh_L", "thigh_R", "upper_L", "upper_R") if n[:5] == "thigh" or "paw_L" in bones()]


def plant(name, ahead=0.0, up=0.0, pitch=0.0):
    """발목을 처음 자리에서 앞으로 ahead, 위로 up 만큼 옮긴 곳에 놓고 무릎을 맞춰 굽힌다 (몸통 자세를 정한 다음에 부른다). pitch 양수 = 뒤꿈치 들기, 발가락은 바닥에 남는다"""
    B, s = bones(), name[-2:]
    b = [B[n + s] for n in PARTS[name[:-2]]]
    toes = list(b[2].children)
    H, A, Z = (q.bone.head_local for q in b)
    G, o = frame(b[0].parent)
    top = o + G @ (H - b[0].parent.bone.head_local)
    ball = Vector((Z.x, *toes[0].bone.head_local.yz)) if pitch > 0 else Vector((Z.x, Z.y + .12, 0))  # 발가락 관절이나 뒤꿈치를 축으로 구른다
    d = ball + Matrix.Rotation(pitch, 3, "X") @ (Z - ball) + Vector((0, -ahead, up)) - bpy.data.objects["rig"].location - top
    r1, r2 = A - H, Z - A
    k = max(1.0, d.length / (r1.length + r2.length) * 1.0005)  # 닿지 않으면 다리가 조금 늘어난다
    a, c, e = r1.length * k, r2.length * k, d.normalized()
    x = (a * a + d.length_squared - c * c) / (2 * d.length)
    front = Vector((0, -1, 0))
    knee = e * x + (front - e * front.dot(e)).normalized() * math.sqrt(max(a * a - x * x, 0))
    G1 = r1.rotation_difference(knee).to_matrix()
    G2 = (G1 @ r2).rotation_difference(d - knee).to_matrix() @ G1
    G3 = Matrix.Rotation(pitch, 3, "X")
    for q, R in zip(b, (G.inverted() @ G1, G1.inverted() @ G2, G2.inverted() @ G3)):
        turn(q.name, R)
    for q in toes:
        turn(q.name, (-max(pitch, 0), 0, 0))
    b[0].scale = b[1].scale = (1, k, 1)
    return k


def stand(down=0.0):
    """발을 땅에 붙인 채 몸을 down 만큼 낮춘다"""
    bpy.data.objects["rig"].location.z = -down
    return max(plant(n) for n in legs())


def walk(u, stride=None, lift=.09, drop=.035, sway=.05):
    """제자리 걸음 한 바퀴 (u = 0~1). 디딘 발은 같은 빠르기로 뒤로 흐르므로, 몸을 한 바퀴에 stride 만큼 앞으로 옮기면 발이 미끄러지지 않는다"""
    four, w = len(legs()) == 4, 2 * math.pi * u
    stance = .66 if four else .60
    stride = stride or (.42 if four else .56)
    bpy.data.objects["rig"].location = (0, 0, -drop + .012 * math.cos(2 * w))
    turn("hips", (0, sway * .7 * math.sin(w), sway * math.sin(w)))
    turn("spine", (0, -sway * .7 * math.sin(w), -sway * math.sin(w)))
    turn("chest", (0, sway * .5 * math.sin(w - 1.5), -sway * math.sin(w)))
    look(sway * math.sin(w), .05 * math.cos(2 * w + .6), -sway * .5 * math.sin(w - 1.5))
    tail(.55, .20 + .06 * math.cos(2 * w), w)
    if not four:
        arms(.12 * math.cos(2 * w), .10 * math.cos(2 * w - .5))
    for n in legs():
        v = (u + {"thigh_L": 0, "upper_L": .25, "thigh_R": .5, "upper_R": .75}[n]) % 1  # 왼뒤 → 왼앞 → 오른뒤 → 오른앞
        if v < stance:
            t = v / stance
            plant(n, stride * stance * (.5 - t), 0, .45 * smooth(.62, 1, t))
        else:
            t = (v - stance) / (1 - stance)
            m = -stride * (1 - stance)  # 떼고 딛는 순간의 빠르기가 이어지게
            a, b = -stride * stance / 2, stride * stance / 2
            x = (2 * t ** 3 - 3 * t * t + 1) * a + (t ** 3 - 2 * t * t + t) * m + (3 * t * t - 2 * t ** 3) * b + (t ** 3 - t * t) * m
            plant(n, x, lift * math.sin(math.pi * t) ** 1.3, .45 * smooth(.55, 0, t))


def reset():
    base.reset()
    bpy.data.objects["rig"].location = (0, 0, 0)


def key(fr):
    base.key(fr)
    bpy.data.objects["rig"].keyframe_insert("location", frame=fr)


# ---------- 자세 시험 ----------
TESTS = {
    "rest": lambda: None,
    "look": lambda: (look(.95, -.10, .10), tail(1.2, .1, 0, .15)),
    "roar": lambda: (look(0, -.45), jaw(.42), tail(-.8, .35, 0, .1), arms(.5, .5, .3) if NAME == "티라노" else None),
    "bow": lambda: (turn("hips", (.10, 0, 0)), stand(.13), look(-.35, .40), tail(.9, .4, 0, .3)),
    "step": lambda: walk(.12),
}


def check(name, body):
    """살이 찢기거나 뭉개진 곳이 없는지: 모서리 길이가 처음의 몇 배가 됐는지"""
    dg = bpy.context.evaluated_depsgraph_get()
    e = np.empty(len(body.data.edges) * 2, "i4")
    body.data.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    v = points(body.evaluated_get(dg))
    a = points(body)
    keep = np.abs(a - v).max() if name == "rest" else 0
    r = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) / np.maximum(np.linalg.norm(a[e[:, 0]] - a[e[:, 1]], axis=1), 1e-5)
    lo, hi = np.percentile(r, (.1, 99.9))
    z = v[:, 2] + bpy.data.objects["rig"].location.z
    foot = z[a[:, 2] < .02]
    print(f"[rig] {NAME} {name:5s} 처음과 차이 {keep:.5f}  살 늘어남 {lo:.2f}~{hi:.2f}배  발바닥 {foot.min():.3f}~{foot.max():.3f}  가장 낮은 점 {z.min():.3f} (처음 높이 {a[z.argmin(), 2]:.2f}, 앞뒤 {a[z.argmin(), 1]:.2f})", flush=True)
    assert np.isfinite(v).all() and keep < 1e-3, name


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    ap.add_argument("--out")
    ap.add_argument("--views", type=float, nargs="+", default=[40])
    ap.add_argument("--res", type=int, default=700)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--walk", type=int, default=0)  # 걷기 한 바퀴를 이 장 수로 그린다
    ap.add_argument("poses", nargs="*")
    A = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if "rig" not in bpy.data.objects:
        r = build()
        print(f"[rig] {NAME} 뼈 {len(r.data.bones)}개", flush=True)
        if A.save:
            bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(A.save), compress=True)
    if A.out:
        sc = bpy.context.scene
        sc.render.resolution_x = sc.render.resolution_y = A.res
        sc.cycles.samples = A.samples
        sc.camera.data.lens = 118

        def shot(path, az):
            bpy.data.objects["stage_root"].rotation_euler.z = math.radians(az)
            sc.render.filepath = os.path.join(os.path.abspath(A.out), path)
            bpy.ops.render.render(write_still=True)

        for n in [] if A.walk else A.poses or TESTS:
            reset()
            TESTS[n]()
            bpy.context.view_layer.update()
            check(n, bpy.data.objects["body"])
            for a in A.views:
                shot(f"{NAME}_{n}_{a:.0f}.png", a)
        for i in range(A.walk):
            reset()
            walk(i / A.walk)
            shot(f"{NAME}_walk_{i:03d}.png", A.views[0])
