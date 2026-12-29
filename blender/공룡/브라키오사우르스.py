"""브라키오사우르스 (기준: library/브라키오사우르스 training 01 정면, 02 옆, 04 뒤, 05 얼굴). build.py 가 읽어 실행한다."""
GOLD, AMBER, CREAM, SPOT_ = lin(250, 220, 122), lin(242, 196, 104), lin(252, 234, 204), lin(206, 156, 78)
SPINE = [(0, .895, 2.50, .150, .170), (0, .805, 2.16, .150, .170), (0, .740, 1.86, .160, .164), (0, .695, 1.56, .210, .200), (0, .55, 1.20, .35, .335), (0, .26, .93, .49, .430), (0, -.10, .90, .53, .530),
         (0, -.50, .79, .45, .400), (0, -.80, .655, .30, .235), (0, -1.12, .575, .190, .152), (0, -1.41, .69, .120, .115), (0, -1.515, .97, .076, .074), (0, -1.34, 1.26, .024, .026)]
C_ = curve(SPINE, 12)
LEGS = ([(.31, .36, .72, .19, .21), (.335, .38, .40, .145, .155), (.335, .39, .12, .150, .160)], [(.33, -.44, .76, .215, .27), (.355, -.50, .38, .148, .160), (.355, -.48, .12, .155, .165)])


EYE, EYE_FW = np.array([.145, 1.195, 2.567]), unit(np.array([.42, .905, .06]))


def head_smooth(p):
    q = np.abs(p[0]), p[1], p[2]
    d = join(.09, ball(q, (0, 1.020, 2.582), (.240, .245, .213), 0, 2.2), ball(q, (0, 1.03, 2.425), (.276, .225, .182)))  # 정수리에서 볼까지 완만하게 넓어진다
    d = join(.05, d, ball(q, EYE - .103 * EYE_FW, (.108, .108, .108)))  # 눈자리
    return join(.05, d, ball(q, (0, 1.275, 2.437), (.160, .143, .122)), ball(q, (0, 1.175, 2.332), (.165, .160, .096)))  # 짧고 둥근 주둥이와 턱


def mouth_z(x):
    return 2.302 + .108 * (np.abs(x) / .180) ** 2.4


def gap(p):
    return p[2] - mouth_z(p[0])


def corner(p):
    return np.maximum(np.abs(p[0]) - .182, .98 - p[1])


def head_of(p):
    x, f, z = p
    d = head_smooth(p)
    d = cut(.012, d, ball((np.abs(x), f, z), (.068, 1.400, 2.478), (.013, .045, .012), 20))
    return bite(d, p, .0075, .11)


def field(p):
    q = np.abs(p[0]), p[1], p[2]
    return np.maximum(join(.13, join(.18, tube(p, SPINE, 14), four(q, LEGS)), head_of(p)), -p[2])


SPOTS = [(.095, 40, .034), (.125, 62, .022), (.15, 32, .042), (.18, 58, .024), (.205, 36, .038), (.235, 62, .026), (.26, 34, .050), (.295, 60, .028), (.325, 38, .046), (.385, 48, .036), (.43, 24, .080), (.455, 48, .056), (.49, 22, .088), (.51, 60, .034), (.535, 42, .060), (.565, 22, .050), (.59, 46, .036), (.625, 28, .034)]


def color(p, v):
    x, f, z = p
    q = np.abs(x), f, z
    n = noise(v, 5, 3)
    d, s, u, w = tube(p, SPINE, 24, True)
    head, limb = head_smooth(p), four(q, LEGS)
    skin = np.tile(GOLD, (len(x), 1)) * (1 + .03 * n)[:, None]
    c = paint(skin, AMBER, .70 * smooth(.60, .08, z) * smooth(.05, .0, limb))
    ang = np.degrees(np.arctan2(np.abs(u), -w)) + 2 * noise(v, 4, 9)
    c = paint(c, CREAM, patch(ang, np.interp(s, [0, .2, .35, .5, .7, .85, .93], [58, 58, 52, 46, 40, 22, -9]), limb))
    c = dots(c, p, v, C_, [(t, 1.3 * a, 1.25 * r) for t, a, r in SPOTS], SPOT_, smooth(.0, .02, limb))
    on = smooth(.012, .0, head) * smooth(.74, .88, f + .5 * (z - 2.4))
    c = mix(c, skin, on)
    a = np.abs(x)
    c = paint(c, lin(250, 164, 96), .30 * on * smooth(1.15, .6, np.hypot((f - 1.13) / .070, (z - 2.460) / .034)) * smooth(.14, .18, a))  # 볼 홍조
    c = paint(c, lin(92, 52, 38), on * smooth(.0105, .0070, np.maximum(np.abs(gap(p)), corner(p))))
    c = mouth_color(c, p, head, lin(92, 52, 38))
    deep = smooth(-.002, -.007, head) * (f > 1.1)
    return paint(c, lin(112, 66, 44), deep * smooth(.026, .020, np.hypot(a - .068, z - 2.478)))


body = solid("body", field, (-.75, -1.78, -.03), (.75, 1.60, 2.88), STEP * .85, HIDE, color)
at = surface(body)
INK = lin(92, 52, 38)
for sx in (-1, 1):
    fw = EYE_FW * [sx, 1, 1]
    eye(at, sx, at(EYE * [sx, 1, 1] + fw, -fw)[0], fw, .063, .073, look=(.18, .0), size=(.66, .80), iris=((84, 46, 34), (150, 90, 54)), rim=(92, 52, 38), lid=.5, glint=.24)
    line(f"smile_{sx}", at, sx * (.184 + np.linspace(-.012, .014, 9)), 2.414 + np.linspace(.013, -.011, 9) + .004 * np.sin(np.linspace(0, math.pi, 9)), INK, [.002, .0065, .008, .0065, .002])
    t = np.linspace(0, 1, 9)
    line(f"brow_{sx}", at, sx * (.110 + .068 * t), 2.698 + .016 * np.sin(t * math.pi) - .004 * t, INK, [.002, .008, .010, .008, .002])
hooves(LEGS, .042, lin(238, 212, 164), lin(255, 240, 210))
freckles(at, [(-.030, 2.752, .036), (.036, 2.712, .027), (-.032, 2.690, .016), (.004, 2.652, .014), (.062, 2.758, .023)]
         + [(i * X, Z, .0135) for i in (-1, 1) for X, Z in ((.238, 2.492), (.250, 2.446), (.212, 2.462))], SPOT_)  # 이마와 볼의 점무늬
