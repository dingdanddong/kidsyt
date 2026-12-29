"""트리케라톱스 (기준: library/트리케라톱스 image.png, training 01 정면, 02 옆, 04 뒤). build.py 가 읽어 실행한다."""
TEAL, DARK_, BLUE = lin(104, 168, 150), lin(66, 130, 134), lin(54, 102, 140)
LEAF, MINT_, PLUM, LILAC, SPOT_ = lin(112, 184, 160), lin(160, 208, 170), lin(82, 76, 140), lin(158, 142, 190), lin(88, 94, 158)
SPINE = [(0, .62, 1.10, .46, .46), (0, .30, 1.03, .62, .60), (0, -.10, 1.015, .70, .70), (0, -.50, 1.000, .66, .675), (0, -.86, .92, .46, .470), (0, -1.17, .825, .27, .295),
         (0, -1.46, .91, .155, .165), (0, -1.70, 1.12, .055, .062)]
C_ = curve(SPINE, 12)
LEGS = ([(.39, .30, .72, .24, .25), (.41, .33, .40, .185, .195), (.41, .34, .12, .205, .215)], [(.40, -.55, .74, .28, .34), (.43, -.64, .40, .19, .20), (.43, -.63, .12, .21, .22)])
RIM_ = [(0, .865), (9, .862), (25, .865), (42, .935), (59, .960), (76, 1.000), (90, 1.005), (99, 1.005), (110, 1.030), (117, 1.005), (124, .860), (150, .62), (180, .52)]  # 목 주름판 테두리: (위에서부터 각도, 반지름)
HUB = 1.75
BEAK = [(0, 1.43, 1.27, .17, .13), (0, 1.548, 1.180, .100, .080), (0, 1.552, 1.115, .050, .044), (0, 1.520, 1.055, .014, .014)]


def polar(x, z):
    a = np.degrees(np.arctan2(np.abs(x), z - HUB))
    return a, np.hypot(x, z - HUB)


def plate(x, z):
    """주름판이 뒤로 휜 자리: 머리 위에서 바로 이어지고 양옆은 뒤로 젖혀진다"""
    return .62 + .42 * np.minimum(2.6 - z, .9) - .87 * (x * x + .03) ** .7


def frill(p):
    x, f, z = p
    a, r = polar(x, z)
    out = (r - np.interp(a, *np.array(RIM_, float).T)) * .92
    return -join(.10, .075 - np.abs(f - plate(x, z)) * .80, -out)


def head_smooth(p):
    q = np.abs(p[0]), p[1], p[2]
    d = join(.13, ball(q, (0, .87, 1.530), (.617, .44, .497), 0, 2.13), ball(q, (0, .90, 1.274), (.678, .46, .307), 0, 2.07))  # 정면 윤곽을 기준 01 의 얼굴 선에 맞춘 값
    d = join(.14, d, ball(q, (0, 1.24, 1.261), (.325, .39, .220), 0, 2.2), ball(q, (0, 1.16, 1.086), (.288, .245, .077)))  # 앞으로 나온 주둥이
    return join(.07, d, tube(q, BEAK))  # 아래로 굽은 뾰족한 부리


def mouth_z(a):
    """입선 높이. a = 주둥이를 위에서 볼 때 앞에서 옆으로 돌아간 각도(도). 부리 끝 바로 아래를 지나므로 부리는 모두 윗턱이고, 부리 양옆에서 올라가 입꼬리까지 웃는다"""
    return 1.060 + .080 * smooth(0, 30, a) + .125 * np.clip((a - 14) / 42, 0, 1.2) ** 1.9


def around(p):
    return np.degrees(np.arctan2(np.abs(p[0]), p[1] - 1))


def gap(p):
    a = around(p)
    return p[2] - mouth_z(a) + .08 * smooth(1.44, 1.50, p[1]) * smooth(19, 4, a)  # 아래턱보다 앞에서는 늘어진 부리 끝 밑으로 비켜 간다


def corner(p):
    return np.maximum((around(p) - np.where(p[0] > 0, 54, 47)) * .006, 1.17 - p[1])  # 오른쪽(x > 0) 입꼬리가 더 길다


def head_of(p):
    x, f, z = p
    d = head_smooth(p)
    d = cut(.02, d, ball((np.abs(x), f, z), (.135, 1.600, 1.365), (.024, .07, .020), 20))
    return bite(d, p, .012, .15)


def field(p):
    q = np.abs(p[0]), p[1], p[2]
    d = join(.20, tube(p, SPINE, 14), four(q, LEGS))
    d = join(.06, d, frill(p))
    return np.maximum(join(.13, d, head_of(p)), -p[2])


SPOTS = [(.27, 20, .085), (.33, 42, .060), (.38, 16, .090), (.40, 58, .040), (.44, 38, .075), (.50, 22, .070), (.51, 52, .040), (.57, 34, .050), (.64, 18, .055), (.78, 16, .034)]


def color(p, v):
    x, f, z = p
    q = np.abs(x), f, z
    n = noise(v, 5, 3)
    d, s, u, w = tube(p, SPINE, 24, True)
    head, limb, fr = head_smooth(p), four(q, LEGS), frill(p)
    c = np.tile(TEAL, (len(x), 1)) * (1 + .035 * n)[:, None]
    c = paint(c, DARK_, .30 * smooth(.55, .05, z))
    ang = np.degrees(np.arctan2(np.abs(u), -w)) + 2 * noise(v, 4, 9)
    c = paint(c, MINT_, patch(ang, np.interp(s, [0, .2, .45, .7, .93, 1], [50, 50, 46, 40, 14, -5]), limb))
    c = dots(c, p, v, C_, SPOTS, SPOT_, smooth(.0, .02, limb))
    # 주름판: 테두리로 갈수록 짙은 물결무늬
    on = smooth(.02, .0, fr) * smooth(.0, .03, head) * smooth(1.18, 1.24, z)
    a, r = polar(x, z)
    R = np.interp(a, *np.array(RIM_, float).T)
    wave = R * (.70 + .13 * np.cos(np.radians(a) * 7.2) + .02 * n)
    g = mix(np.tile(DARK_, (len(x), 1)), BLUE, smooth(75, 125, a))
    g = mix(g, LEAF, np.maximum(smooth(.012, -.012, r - wave), smooth(R - .050, R - .030, r)))
    for sx in (-1, 1):
        for X, Z, e, k in ((.69, 1.99, .080, 1.10), (.61, 2.17, .032, 1.0), (.27, 2.36, .048, .80)):
            g = paint(g, SPOT_, smooth(1.10, .90, np.hypot((x - sx * X) / (e * k), (z - Z) / (e / k))))
    g = paint(g, DARK_ * .70, .80 * smooth(.17, .05, head) * smooth(2.0, 1.85, z))  # 얼굴 가장자리 그늘: 얼굴 선이 갈기와 구분된다
    c = mix(c, g, on)
    # 얼굴
    on = smooth(.02, .0, head) * smooth(.45, .60, f)
    c = mix(c, np.tile(TEAL, (len(x), 1)) * (1 + .035 * n)[:, None], on)
    low = 1.370 + .10 * smooth(.30, .05, np.abs(x)) + .035 * smooth(.45, .70, np.abs(x))
    back = (np.hypot(np.minimum(f - 1.02, 0) / .40, (z - 1.16) / .29) - 1) * .29
    c = paint(c, MINT_, on * smooth(.012, -.012, -join(.10, low - z, -back)))  # 볼 뒤쪽은 턱으로 둥글게 내려간다
    for X, Z, e, k in ((-.12, 1.945, .052, 1.4), (.10, 1.925, .066, 1.25), (-.055, 1.845, .040, 1.2), (.065, 1.785, .034, 1.0)):
        c = paint(c, SPOT_, on * (f > .9) * smooth(1.10, .90, np.hypot((x - X) / (e * k), (z - Z) / (e / k))))
    c = paint(c, lin(44, 26, 40), on * smooth(.016, .011, np.maximum(np.abs(gap(p)), corner(p))))
    c = mouth_color(c, p, head, lin(44, 26, 40))
    deep = smooth(-.003, -.010, head) * (f > 1.0)
    return paint(c, lin(44, 40, 60), deep * smooth(.045, .035, np.hypot(np.abs(x) - .135, z - 1.365)))


body = solid("body", field, (-1.12, -1.85, -.03), (1.12, 1.75, 2.72), STEP, HIDE, color)
at = surface(body)
INK = lin(44, 26, 40)
for sx in (-1, 1):
    fw = unit(np.array([sx * .58, .80, .15]))
    eye(at, sx, at((sx * .322, 3, 1.502), (0, -1, 0))[0], fw, .162, .138, look=(.16, -.02), size=(.60, .82), iris=((40, 26, 44), (58, 92, 104)), rim=(44, 26, 40), cover=(.50, .40), lid=1.25, glint=.24)
    t = np.linspace(0, 1, 15)
    line(f"brow_{sx}", at, sx * (.150 + .265 * t), 1.650 + .115 * np.sin(t * 2.35) - .015 * t, INK, [.020, .034, .036, .032, .024, .012, .002])  # 안쪽이 내려간 짙은 눈썹
k = math.radians(54)
end = at((3 * math.sin(k), 1 + 3 * math.cos(k), mouth_z(54)), (-math.sin(k), -math.cos(k), 0))[0]
line("smirk", at, end[1] + np.linspace(.055, -.055, 9), end[2] + np.array([-.004, .010, .018, .020, .016, .007, -.005, -.018, -.030]), INK, [.004, .010, .012, .009, .003], 1)  # 올라간 입꼬리 끝의 갈고리
horns = [((sx * .385, .900, 1.885), (sx * .478, 1.120, 2.390), .155, (sx * .02, .035, -.01)) for sx in (-1, 1)] + [((0, 1.48, 1.400), (0, 1.625, 1.680), .124, (0, .045, -.01))]
cones("horns", horns, PLUM * .85, PLUM * 1.25, 1.6)
knobs = []
for a in (0, 20, 39, 58, 76, 93, 110):
    for sx in ((-1, 1) if a else (1,)):
        k = math.radians(a)
        D, R = np.array([sx * math.sin(k), math.cos(k)]), float(np.interp(a, *np.array(RIM_, float).T))
        i, o_ = D * (R - .05) + [0, HUB], D * (R + .118) + [0, HUB]
        knobs.append(((i[0], plate(i[0], i[1]), i[1]), (o_[0], plate(*o_), o_[1]), .118, (0, 0, 0)))
cones("knobs", knobs, LILAC * .85, LILAC * 1.1, 3)
hooves(LEGS, .062, PLUM * 1.1, LILAC)
