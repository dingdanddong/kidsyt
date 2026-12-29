"""스테고사우르스 (기준: library/스테고사우르스 training 01 정면, 02 옆, 04 뒤, 05 얼굴). build.py 가 읽어 실행한다."""
BROWN, DARK_, CREAM, LEAF, HORN_ = lin(184, 116, 60), lin(146, 82, 52), lin(236, 200, 146), lin(198, 116, 68), lin(216, 188, 150)
SPINE = [(0, 1.02, .95, .32, .29), (0, .76, .96, .48, .45), (0, .44, 1.04, .67, .63), (0, .05, 1.07, .78, .76), (0, -.35, 1.03, .75, .705), (0, -.72, .88, .54, .50),
         (0, -1.09, .70, .35, .32), (0, -1.47, .59, .225, .205), (0, -1.82, .65, .130, .130), (0, -2.08, .81, .050, .055)]
C_ = curve(SPINE, 12)
LEGS = ([(.44, .45, .66, .24, .26), (.46, .47, .38, .19, .20), (.46, .48, .12, .205, .215)], [(.44, -.48, .80, .29, .36), (.50, -.54, .38, .195, .205), (.50, -.52, .12, .21, .22)])


def head_smooth(p):
    q = np.abs(p[0]), p[1], p[2]
    return join(.10, ball(q, (0, 1.115, 1.035), (.410, .40, .347)), ball(q, (0, 1.109, 0.859), (.455, .387, .261), 0, 2.2), join(.045, ball(q, (0, 1.405, 0.846), (.230, .207, .122)), ball(q, (0, 1.388, 0.760), (.216, .18, .09))))  # 동그랗게 나온 주둥이


def mouth_z(x):
    """가운데가 부리처럼 살짝 내려온 웃는 입"""
    a = np.abs(x)
    return 0.726 + .032 * smooth(0, .108, a) + .056 * smooth(.108, .234, a)


def gap(p):
    return p[2] - mouth_z(p[0])


def corner(p):
    return np.maximum(np.abs(p[0]) - .2205, 1.0 - p[1])


def head_of(p):
    x, f, z = p
    d = head_smooth(p)
    d = cut(.02, d, ball((np.abs(x), f, z), (0.0765, 1.613, 0.886), (.018, .05, .016), 20))
    return bite(d, p, .009, .15)


def field(p):
    q = np.abs(p[0]), p[1], p[2]
    return np.maximum(join(.08, join(.20, tube(p, SPINE, 14), four(q, LEGS)), head_of(p)), -p[2])


def color(p, v):
    x, f, z = p
    q = np.abs(x), f, z
    n = noise(v, 5, 3)
    d, s, u, w = tube(p, SPINE, 24, True)
    head, limb = head_smooth(p), four(q, LEGS)
    skin = np.tile(BROWN, (len(x), 1)) * (1 + .04 * n)[:, None]
    c = paint(skin, DARK_, .75 * smooth(.62, .10, z) * smooth(.05, .0, limb))
    ang = np.degrees(np.arctan2(np.abs(u), -w)) + 2 * noise(v, 4, 9)
    c = paint(c, CREAM, patch(ang, np.interp(s, [0, .2, .45, .7, .93, 1], [58, 56, 52, 62, 30, -5]), limb))
    on = smooth(.02, .0, head) * smooth(.70, .85, f)
    c = mix(c, skin, on)
    a = np.abs(x)
    low = 0.917 + .032 * smooth(.09, .0, a) + .050 * smooth(.32, .45, a) - .027 * smooth(.09, .25, a) * smooth(.36, .27, a)
    back = (np.hypot(np.minimum(f - 1.280, 0) / .324, (z - 0.769) / .324) - 1) * .324
    c = paint(c, CREAM, on * smooth(.010, -.010, -join(.12, low - z, -back)))  # 볼 뒤쪽은 턱으로 둥글게 내려간다
    c = paint(c, lin(240, 136, 112), .85 * on * smooth(1.10, .80, np.hypot((a - 0.3465) / .070, (z - 0.846) / .036)))  # 볼 홍조
    c = paint(c, lin(84, 40, 44), on * smooth(.0125, .0085, np.maximum(np.abs(gap(p)), corner(p))))
    c = mouth_color(c, p, head, lin(84, 40, 44))
    deep = smooth(-.003, -.009, head) * (f > 1.2)
    return paint(c, lin(92, 44, 42), deep * smooth(.036, .027, np.hypot(a - 0.0765, z - 0.886)))


def leaves(items):
    """등판: 밑이 좁고 가운데가 넓은 잎 모양. items = (등뼈 자리, 옆으로 벌어진 각도(도), 반폭, 높이)"""
    V, F, C, k = [], [], [], 0
    q, f = sphere(7)
    t, h = (q[:, 2] + 1) / 2, np.maximum(np.hypot(q[:, 0], q[:, 1]), 1e-6)
    prof = np.interp(t, np.linspace(0, 1, 11), [.0, .74, .82, .90, .97, 1.0, .97, .86, .66, .38, .0])
    for s, a, w, H in items:
        i = int(s * (len(C_) - 1))
        T = unit(C_[i + 1, :3] - C_[i, :3])
        S = np.array([1.0, 0, 0])
        U = np.cross(T, S)
        r = math.radians(a)
        N, B = U * math.cos(r) + S * math.sin(r), S * math.cos(r) - U * math.sin(r)
        base = C_[i, :3] + S * math.sin(r) * C_[i, 3] + U * math.cos(r) * C_[i, 4] - N * .06
        lat = q[:, 0] / h * prof
        V.append((base + np.outer(t * (H + .06), N) + np.outer(lat * w, T) + np.outer(q[:, 1] / h * np.sqrt(prof) * .042, B)) * [1, -1, 1])
        c = mix(np.tile(LEAF * .62, (len(q), 1)), LEAF, smooth(.05, .45, t))
        c = paint(c, LEAF * 1.35 + .02, .6 * smooth(.70, 1.0, np.abs(lat) / np.maximum(prof, .05) * .5 + t * .6))
        vein = np.minimum(np.abs(lat) + 9 * np.maximum(np.maximum(.16 - t, t - .72), 0), np.abs(np.abs(lat) - .55 * (t - .10)) + 9 * np.maximum(np.maximum(.20 - t, t - .50), 0))
        C.append(paint(c, LEAF * .42, .8 * smooth(.040, .018, vein)))
        F.append(f + k)
        k += len(q)
    return mesh_obj("plates", np.concatenate(V), np.concatenate(F), HORN, np.concatenate(C))


body = solid("body", field, (-.92, -2.20, -.03), (.92, 1.75, 1.95), STEP, HIDE, color)
at = surface(body)
INK = lin(84, 40, 44)
for sx in (-1, 1):
    fw = unit(np.array([sx * .46, .87, .12]))
    eye(at, sx, at((sx * 0.2493, 3, 1.016), (0, -1, 0))[0], fw, .121, .119, look=(.13, .02), size=(.72, .86), iris=((72, 38, 42), (190, 140, 92)), rim=(84, 40, 44), pupil=.50, glint=.27)
    line(f"smile_{sx}", at, sx * (0.225 + np.linspace(-.015, .020, 9)), 0.816 + np.linspace(.014, -.013, 9) + .006 * np.sin(np.linspace(0, math.pi, 9)), INK, [.002, .009, .011, .009, .002])
    t = np.linspace(0, 1, 9)
    line(f"brow_{sx}", at, sx * (0.2025 + .086 * t), 1.205 + .012 * np.sin(t * math.pi) - .010 * t, lin(126, 72, 42), [.007, .018, .021, .018, .007])
# 두 줄로 어긋나게 선 등판
leaves([(.130, 20, .133, .26), (.215, 17, .215, .45), (.335, 14, .307, .62), (.478, 14, .278, .54), (.598, 16, .215, .39), (.695, 18, .160, .29), (.775, 20, .116, .21),
        (.085, -20, .116, .23), (.168, -18, .180, .37), (.272, -15, .267, .56), (.408, -14, .296, .59), (.542, -15, .249, .47), (.650, -17, .186, .34), (.737, -19, .137, .25)])
spikes = []
for s_, a_ in ((.86, .27), (.925, .25)):
    i_ = int(s_ * (len(C_) - 1))
    for sx in (-1, 1):
        o_ = C_[i_, :3] + [sx * C_[i_, 3] * .55, 0, C_[i_, 4] * .60]
        spikes.append((o_, o_ + [sx * .13, -.06, a_], .052, (sx * .02, -.02, 0)))
cones("spikes", spikes, HORN_ * .80, HORN_ * 1.15, 1.8)
hooves(LEGS, .056, HORN_ * .95, lin(250, 228, 194))
