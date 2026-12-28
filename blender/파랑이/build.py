"""파랑이 3D 모델 (기준: library/파랑이/training 01 정면, 02·03 옆, 04 뒤, 05 얼굴).

퐁퐁이 build.py 를 그대로 쓰고 다른 곳만 바꾼다. 실행 방법과 선택 항목도 같다 (퐁퐁이/README.md).
퐁퐁이와 같은 크기(키 2.90)로 만든다. 함께 나올 때는 0.7배로 줄인다.
"""
import os

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../퐁퐁이/build.py")
PARTS, ASSEMBLE = open(SRC).read().split("# ---------- 조립 ----------")
exec(compile(PARTS, SRC, "exec"))

# ---------- 색 ----------
ORANGE, CREAM = lin(247, 234, 178), lin(253, 245, 232)  # 노란 털, 얼굴과 배의 크림색
LAV = SLEEVE = lin(182, 213, 231)  # 팔과 다리
EAR_COLOR = LAV, LAV
PINK = lin(212, 180, 146)  # 귀 안쪽
MINT = WOOL = lin(146, 176, 202)  # 목도리
BOLT = lin(240, 212, 126)
BLUSH, BROW, NOSE, MOUTH = lin(244, 172, 156), lin(150, 190, 220), lin(232, 162, 156), lin(150, 84, 76)
IRIS = lin(80, 44, 30), lin(166, 102, 56), 0.70
LASHES = ()
shine = shine_soft

# ---------- 모양 ----------
EX, EZ, EA, EB = 0.380, 2.085, 0.163, 0.174
NZ, LIP, CHIN = 1.950, 0.185, 0.07
CHEEK = 0.560, 1.810, 0.50
WIDTH = [w * k for w, k in zip(WIDTH, np.interp(np.arange(20) * 0.05 + 1.90, [1.95, 2.20, 2.50, 2.75, 2.85], [1.0, 1.03, 1.09, 1.10, 1.06]))]
BODY = [(1.60, .56, .52, .52), (1.50, .61, .58, .58), (1.35, .67, .65, .64), (1.20, .73, .69, .68), (1.0, .785, .72, .71), (0.85, .815, .72, .72),
        (0.70, .825, .69, .70), (0.55, .765, .62, .63), (0.42, .62, .49, .50), (0.32, .41, .32, .33)]
BODY_Z = 1.00, 0.76
BACK = [(0, 0), (2, 0)]
LEG_X, LEG_R, LEG_D = (0.420, 0.430), (0.340, 0.305, 0.310), (0.350, 0.335, 0.345)  # 발목에 접힌 데가 없는 기둥
TOES = (0.530, 0.105), (0.425, 0.125), (0.320, 0.105)
# 왼쪽 귀는 늘어지고, 오른쪽 귀는 섰다가 접힌다
EARS = ([(0.390, 2.650, 0.072, 0.170, 0.160, 0.140), (0.650, 2.665, 0.074, 0.215, 0.145, 0.120), (0.865, 2.450, 0.110, 0.265, 0.130, 0.120), (1.010, 2.190, 0.150, 0.300, 0.130, 0.130), (1.105, 1.950, 0.170, 0.300, 0.130, 0.135), (1.140, 1.780, 0.170, 0.255, 0.120, 0.125), (1.125, 1.670, 0.160, 0.175, 0.090, 0.095)],
        [(0.350, 2.600, 0.072, 0.170, 0.140, 0.140), (0.410, 2.830, 0.072, 0.175, 0.140, 0.130), (0.570, 2.960, 0.080, 0.215, 0.150, 0.130), (0.725, 2.880, 0.095, 0.275, 0.155, 0.155), (0.815, 2.720, 0.105, 0.310, 0.160, 0.180), (0.865, 2.545, 0.110, 0.262, 0.150, 0.175), (0.870, 2.415, 0.110, 0.160, 0.105, 0.110)])
TWIST = 0.40, -0.35
RIM = -0.35, -0.70


def lip(x):
    """넓게 웃는 ω 모양 입"""
    a = np.minimum(np.abs(x) / LIP, 1)
    return NZ - 0.128 - 0.036 * (1 - (2 * a - 1) ** 2) + 0.034 * a


def brow(p):
    """씩씩한 눈썹: 안쪽 끝이 낮고 짧고 통통하다"""
    dx, dz = 0.350 - np.abs(p[:, 0]), p[:, 2] - 2.395
    u, v = dx * 0.88 - dz * 0.47, dx * 0.47 + dz * 0.88
    return ((np.abs(u) / 0.068) ** 2.4 + (np.abs(v) / 0.036) ** 2.4) ** (1 / 2.4)


def head_base(p):
    """얼굴 앞은 크림색, 옆과 뒤로 갈수록 노란색"""
    a = np.arctan2(np.abs(p[:, 0]), -p[:, 1]) + 0.05 * noise(p, 8, 11)
    t = np.maximum(smooth(0.45, 1.35, a + 0.35 * smooth(2.2, 1.8, p[:, 2]) * -1), 0.35 * np.exp(-((np.maximum(eye_mask(p), 1.3) - 1.3) / 0.45) ** 2))
    return mix(CREAM, ORANGE, t)


def body_color(p):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    e = 0.03 * noise(p, 10, 12)
    belly = smooth(1.05, 0.92, np.hypot(x / 0.56, (z - 0.72) / 0.52) + e) * smooth(-0.26, -0.36, y)
    return mix(mix(ORANGE, CREAM, belly), LAV, smooth(0.02, -0.02, z + 0.5 * e - np.interp(x, [0.10, 0.40, 0.70], [0.28, 0.31, 0.36])))


def body_len(p):
    """다리까지 북슬북슬하게"""
    return np.where(p[:, 2] < 0.02, 0.012, 0.058) + 0.062 * smooth(0.25, 0.70, p[:, 2])


child_scarf = make_scarf


def make_scarf():
    return child_scarf(rx=0.865, ry=0.655, half_w=0.165)


def make_star():
    """목도리에 달린 번개 펜던트 (뼈대가 찾는 이름은 star). 천으로 만든 도톰한 쿠션"""
    P = np.array([(-0.165, 0.485), (0.220, 0.500), (0.130, 0.165), (0.275, 0.145), (0.262, 0.000), (-0.105, -0.510), (-0.095, -0.130), (-0.275, -0.115), (-0.250, 0.060)])
    out = np.concatenate([P[i] + (P[(i + 1) % 9] - P[i]) * np.linspace(0, 1, 40, endpoint=False)[:, None] for i in range(9)])
    ker = np.hanning(17) / np.hanning(17).sum()
    out = np.stack([np.convolve(np.r_[out[-8:, j], out[:, j], out[:8, j]], ker, "valid") for j in range(2)], 1)
    m, K = len(out), 28
    k = np.linspace(0, 1, K)[:, None, None]
    q = (np.array([0.02, 0.05]) * (1 - k) + out[None] * k).reshape(-1, 2)  # 가운데에서 윤곽까지 고리를 넓힌다
    h = 0.100 * np.sqrt(np.clip(1 - (1 - np.clip(poly_dist(out, q)[0] / 0.10, 0, 1)) ** 2, 0, 1))
    V = np.concatenate([np.c_[q[:, 0], side * h, q[:, 1]] for side in (-1, 1)])
    i, j = np.arange(K - 1)[:, None] * m, np.arange(m)[None]
    F = np.stack([i + j, i + (j + 1) % m, i + m + (j + 1) % m, i + m + j], -1).reshape(-1, 4)
    o = mesh_obj("star", V, np.r_[F, F[:, ::-1] + K * m], HAND)
    fuse(o, 0.010, 10)
    v = verts_of(o.data) * 0.72 + [0.0, -0.820, 1.210]
    o.data.vertices.foreach_set("co", v.astype("f4").ravel())
    o.data.update()
    set_col(o.data, np.tile(bright(BOLT) * 0.95, (len(v), 1)))
    fur(o, lambda p: np.tile(BOLT, (len(p), 1)), lambda p: np.full(len(p), 0.018), lambda p, n: np.tile([0.0, 0.0, -0.6], (len(p), 1)))
    return o


exec(compile("\n" * PARTS.count("\n") + ASSEMBLE, SRC, "exec"))
