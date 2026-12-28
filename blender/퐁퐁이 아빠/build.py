"""퐁퐁이 아빠 3D 모델 (기준: library/퐁퐁이 아빠/training 01 정면, 02 옆, 04 뒤, 05 얼굴).

퐁퐁이 build.py 를 그대로 쓰고 다른 곳만 바꾼다. 실행 방법과 선택 항목도 같다 (퐁퐁이/README.md).
"""
import os

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../퐁퐁이/build.py")
PARTS, ASSEMBLE = open(SRC).read().split("# ---------- 조립 ----------")
exec(compile(PARTS, SRC, "exec"))

# ---------- 색 ----------
ORANGE, CREAM = lin(240, 178, 92), lin(248, 234, 212)
LAV = SLEEVE = lin(142, 94, 78)  # 팔과 다리
EAR_COLOR = LAV, LAV
PINK = lin(190, 102, 62)  # 귀 안쪽
MINT = WOOL = lin(198, 100, 72)  # 목도리
SUN = lin(232, 168, 66)
BLUSH, BROW, NOSE, MOUTH = lin(240, 158, 128), lin(112, 58, 42), lin(166, 92, 74), lin(120, 64, 52)
IRIS = lin(74, 38, 26), lin(184, 118, 56), 0.70
LASHES = ()
shine = shine_soft

# ---------- 모양 ----------
EX, EZ, EA, EB = 0.405, 2.040, 0.173, 0.178
NZ, LIP, CHIN = 1.890, 0.180, 0.08
CHEEK = 0.640, 1.760, 0.42
BROW_AT = 0.430, 2.440, 1.55
WIDTH = [w * k for w, k in zip(WIDTH, np.linspace(1.06, 1.04, len(WIDTH)))]
HEAD = HEAD[:-2] + [(1.62, .80, .68, .60), (1.46, .46, .36, .36)]
# 허리 없이 통통한 몸, 짧은 다리가 배 밑으로 드러난다
BODY = [(1.60, .58, .52, .52), (1.50, .63, .58, .58), (1.35, .70, .65, .64), (1.20, .755, .70, .69), (1.0, .835, .735, .725), (0.85, .87, .74, .73),
        (0.70, .855, .71, .71), (0.55, .755, .62, .63), (0.45, .60, .50, .51), (0.38, .44, .36, .37)]
BODY_Z = 1.05, 0.72
BACK = [(0, 0), (2, 0)]
LEG_X, LEG_R, LEG_D = (0.445, 0.450), (0.365, 0.335, 0.335), (0.360, 0.340, 0.345)  # 발목에 접힌 데가 없는 기둥
TOES = (0.560, 0.110), (0.445, 0.130), (0.330, 0.110)
EAR = [(x * 1.06, z, y, W * 1.08, ho, hi) for x, z, y, W, ho, hi in EAR]  # 퐁퐁이처럼 머리 옆으로 늘어진 귀
EARS = EAR, EAR


def lip(x):
    """넓게 웃는 ω 모양 입"""
    a = np.minimum(np.abs(x) / LIP, 1)
    return NZ - 0.130 - 0.040 * (1 - (2 * a - 1) ** 2) + 0.030 * a


child_head = head_base


def head_base(p):
    """퐁퐁이와 같은 무늬인데 이마 줄이 넓고 뺨의 크림색이 얼굴을 따라 내려온다"""
    return child_head(p * [1 / 1.35, 1, 1] + smooth(2.35, 1.95, p[:, 2])[:, None] * [0, 0, 0.18])


def body_color(p):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    e = 0.03 * noise(p, 10, 12)
    belly = smooth(1.03, 0.95, np.hypot(x / 0.60, (z - 0.78) / 0.62) + e) * smooth(-0.28, -0.36, y)
    rump = smooth(1.04, 0.94, np.hypot(x / 0.62, (z - 0.62) / 0.30) + e) * smooth(0.25, 0.35, y)
    c = mix(ORANGE, CREAM, np.maximum(belly, rump))
    return mix(c, LAV, smooth(0.02, -0.02, z + 0.5 * e - np.interp(x, [0.10, 0.40, 0.75], [0.35, 0.39, 0.45])))


def body_len(p):
    """다리까지 북슬북슬하게"""
    return np.where(p[:, 2] < 0.02, 0.012, 0.058) + 0.062 * smooth(0.25, 0.70, p[:, 2])


child_scarf = make_scarf


def make_scarf():
    return child_scarf(rx=0.875, ry=0.665, half_w=0.175)


def make_star():
    """목도리에 달린 해 펜던트 (뼈대가 찾는 이름은 star)"""
    s, f = sphere(5)
    n = np.sign(s) * np.abs(s) ** [0.9, 0.75, 0.9]
    parts = [n * [0.295, 0.150, 0.295]]
    for k in range(6):
        a = math.pi / 2 + k * math.pi / 3
        q = np.c_[s[:, 0] * 0.098 * (1 - 0.30 * s[:, 2]), s[:, 1] * 0.075, s[:, 2] * 0.130 + 0.365]  # 끝이 뾰족한 햇살
        parts.append(np.c_[q[:, 0] * math.sin(a) + q[:, 2] * math.cos(a), q[:, 1] + 0.02, q[:, 2] * math.sin(a) - q[:, 0] * math.cos(a)])
    o = mesh_obj("star", np.concatenate(parts), np.concatenate([f + i * len(s) for i in range(7)]), HAND)
    v = verts_of(o.data) * 0.72 + [0, -0.830, 1.220]
    o.data.vertices.foreach_set("co", v.astype("f4").ravel())
    o.data.update()
    set_col(o.data, np.tile(bright(SUN) * 0.95, (len(v), 1)))
    fur(o, lambda p: np.tile(SUN, (len(p), 1)), lambda p: np.full(len(p), 0.018), lambda p, n: np.tile([0.0, 0.0, -0.6], (len(p), 1)))
    return o


exec(compile("\n" * PARTS.count("\n") + ASSEMBLE, SRC, "exec"))
