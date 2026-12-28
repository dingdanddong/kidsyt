"""퐁퐁이 엄마 3D 모델 (기준: library/퐁퐁이 엄마/2d/training 01~05, 털·눈 질감은 training/05).

퐁퐁이 build.py 를 그대로 쓰고 다른 곳만 바꾼다. 실행 방법과 선택 항목도 같다:
Blender -b --factory-startup --python build.py -- --out still.png [--res 640] [--samples 48] [--density 0.35] [--save mom.blend]
퐁퐁이와 같은 크기(키 2.90)로 만든다. 함께 나올 때는 1.3배로 키운다.
"""
import os

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../퐁퐁이/build.py")
PARTS, ASSEMBLE = open(SRC).read().split("# ---------- 조립 ----------")
exec(compile(PARTS, SRC, "exec"))

# ---------- 색 ----------
CREAM = ORANGE = SLEEVE = lin(248, 234, 218)
LAV = lin(236, 178, 180)  # 손과 발
EAR_COLOR = lin(234, 172, 176), lin(234, 172, 176)
PINK = lin(242, 196, 194)  # 귀 안쪽
PATCH = lin(243, 188, 196)  # 눈가
BLUSH = lin(240, 150, 148)
MINT, WOOL = lin(230, 138, 134), lin(232, 211, 186)  # 목도리 줄무늬
MOON = lin(234, 214, 156)
CHIN = 0.07
CHEEK = 0.590, 1.885, 0.70
BROW = lin(146, 94, 84)
IRIS = lin(66, 38, 32), lin(148, 92, 56), 0.66
LASHES = (4, 0.058, -0.012, 0.028), (20, 0.060, 0.002, 0.034), (37, 0.046, 0.012, 0.030)

# ---------- 모양 ----------
LIP = 0.132
# 퐁퐁이보다 길고, 바깥으로 벌어지고, 뒤로 눕는다
EAR = [(0.390, 2.640, 0.072, 0.179, 0.170, 0.150), (0.670, 2.655, 0.074, 0.200, 0.152, 0.115), (0.880, 2.465, 0.135, 0.228, 0.122, 0.150), (1.020, 2.275, 0.195, 0.264, 0.152, 0.215), (1.115, 2.095, 0.238, 0.268, 0.158, 0.255), (1.150, 1.950, 0.250, 0.226, 0.138, 0.240), (1.125, 1.825, 0.240, 0.160, 0.112, 0.175)]
EARS = EAR, EAR


def lip(x):
    """웃는 ω 모양 입"""
    a = np.minimum(np.abs(x) / LIP, 1)
    return NZ - 0.128 - 0.038 * (1 - (2 * a - 1) ** 2) + 0.014 * a


def head_base(p):
    """크림색 얼굴에 눈과 눈썹을 감싸는 분홍 무늬"""
    a = np.arctan2(np.abs(p[:, 0]), -p[:, 1])  # 얼굴을 감아 도는 각도: 옆에서도 둥근 무늬
    d = np.hypot((a - 0.67) / 0.47, (p[:, 2] - 2.285) / 0.290) + 0.03 * noise(p, 14, 11)
    return mix(CREAM, PATCH, 0.9 * smooth(1.06, 0.92, d))


def body_color(p):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    foot = smooth(0.02, -0.02, z + 0.02 * noise(p, 10, 12) - np.interp(y, [-0.35, -0.10, 0.20], [0.215, 0.165, 0.125]))
    toe = np.exp(-(np.minimum(np.abs(x - 0.630), np.abs(x - 0.450)) / 0.012) ** 2) * (y < -0.16) * smooth(0.21, 0.17, z)
    fold = np.exp(-((z - np.interp(x, [0.10, 0.25, 0.45, 0.62, 0.76], [0.24, 0.27, 0.33, 0.39, 0.42])) / 0.055) ** 2) * smooth(0.08, 0.25, x) * smooth(0.15, -0.25, y)  # 배와 다리의 경계
    c = mix(CREAM, LAV, foot) * (1 + np.interp(z, [0.2, 0.6, 1.0, 1.5], [0.35, 0.75, 0.65, 0])[:, None] * [0.0, 0.07, 0.14])  # 아래쪽은 그늘에서 누렇게 죽지 않게 * (1 - 0.17 * fold[:, None] * np.array([0.6, 1.0, 1.1]))
    return mix(c, c * 0.55, 0.7 * toe)  # 발가락 사이 골


def shine(c, a, b, sx):
    """양쪽 눈 모두 왼쪽 위에 큰 빛, 오른쪽 아래에 작은 빛"""
    c = mix(c, lin(250, 244, 238), smooth(0.040, 0.031, np.hypot((a + 0.036) / 0.92, b - 0.056)))
    return mix(c, lin(250, 236, 214), smooth(0.0175, 0.0125, np.hypot(a - 0.044, b + 0.062)))


child_brow, child_body = brow, make_body


def brow(p):
    """조금 더 도톰한 눈썹"""
    return child_brow(p) * 0.86


def make_body():
    """배와 다리가 만나는 옆구리는 잘록하게, 가랑이는 조금 높게"""
    o = child_body()
    v = verts_of(o.data)
    v[:, 0] *= 1 - 0.085 * np.exp(-((v[:, 2] - 0.40) / 0.11) ** 2)
    v[:, 2] += 0.075 * np.exp(-(v[:, 0] / 0.20) ** 4) * smooth(0.55, 0.25, v[:, 2])
    o.data.vertices.foreach_set("co", v.astype("f4").ravel())
    o.data.update()
    return o


def make_star():
    """목도리의 초승달(뼈대가 찾는 이름은 star), 귀의 초승달 머리핀, 정수리 털"""
    open_, half, d, r = math.radians(24), math.radians(47), 0.632, 0.732  # 벌어진 방향과 반각, 안쪽 원의 자리와 크기
    a = np.linspace(half, 2 * math.pi - half, 160, endpoint=False)
    b = np.radians(np.linspace(273.9, 86.1, 80, endpoint=False))
    out = np.r_[np.c_[np.cos(a), np.sin(a)], np.c_[d + r * np.cos(b), r * np.sin(b)]] @ np.array([[math.cos(open_), math.sin(open_)], [-math.sin(open_), math.cos(open_)]])
    out = np.roll(out, 40, 0)
    ker = np.hanning(19) / np.hanning(19).sum()
    out = np.stack([np.convolve(np.r_[out[-9:, j], out[:, j], out[:9, j]], ker, "valid") for j in range(2)], 1)  # 둥근 끝

    def gold(x, z):
        return np.tile(MOON, (len(x), 1))

    moon = pendant("star", out * 0.205, gold, np.array([0.0, -0.81, 1.315]), 0.8)
    pin = pendant("pin", out * 0.205, gold, np.zeros(3), 0.8)
    t = np.linspace(0, 2 * math.pi, 60, endpoint=False)
    loops = [np.c_[0.030 + w * np.cos(t) * math.cos(g) - 0.026 * np.sin(t) * math.sin(g), np.full(60, y), 0.020 + w * np.cos(t) * math.sin(g) + 0.026 * np.sin(t) * math.cos(g)] for w, g, y in ((0.090, 0.9, -0.030), (0.080, 0.35, -0.045))]
    tube_curves("pin_loop", loops, [MOON] * 2, 0.0115, cyclic=True).parent = pin
    pin.location, pin.rotation_euler = (0.745, -0.230, 2.665), (-0.15, 0, 0.55)
    # 정수리 털: 세 갈래로 휘어 오르는 다발
    n = max(int(9000 * A.density), 1500)
    g = rng.integers(0, 3, n)
    s = np.linspace(0, 1, 8)[None, :, None]
    off = rng.normal(0, 1, (n, 1, 3)) * [0.019, 0.019, 0.010]  # 가운데가 통통하고 끝이 모인다
    root = np.array([(-0.05, 0, 2.80), (-0.005, 0, 2.80), (0.05, 0, 2.80)])[g][:, None]
    tip = np.array([(-0.175, -0.02, 2.950), (-0.020, -0.03, 3.045), (0.150, -0.02, 2.965)])[g][:, None] + rng.normal(0, 0.012, (n, 1, 3))
    bow = np.array([(-0.012, 0, 0.060), (-0.014, 0, 0.0), (0.012, 0, 0.060)])[g][:, None]
    pts = root * (1 - s) + tip * s + (bow + off) * 4 * s * (1 - s) + off * (1 - s) ** 2
    rad = np.tile(0.0013 * min(1 / math.sqrt(A.density), 1.8) * (1 - 0.85 * s[0, :, 0] ** 2), (n, 1))
    curves_obj("tuft", pts, rad, bright(np.tile(CREAM, (n, 1))) * rng.uniform(0.93, 1.05, (n, 1)), FUR).parent = head
    return moon


exec(compile("\n" * PARTS.count("\n") + ASSEMBLE, SRC, "exec"))
