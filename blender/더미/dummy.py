"""Wan 2.2 깊이 조종용 범용 더미 8종: 회색 마네킹 + 관절 뼈대 + 기본 움직임 한 바퀴.

만들기:  Blender -b --factory-startup --python dummy.py -- [이름 ...] --save
그리기:  Blender -b 4족.blend --python dummy.py -- --out 폴더 [--depth] [--az 40] [--frames 1 7 13]
이름: SD2족 인간 4족 새 곤충 물고기 말랑이 탈것

좌표 (x 오른쪽, f 앞 = -y, z 위, 바닥 0). limb() 한 줄이 살 모양이자 뼈이자 무게다.
뼈: root = 통째로 옮기기, ik_* = 발 놓을 자리 (무릎·팔꿈치는 따라 굽는다), 좌우는 _L / _R (R = +x)
움직임은 제자리에서 24장마다 되풀이된다. root 를 한 바퀴에 rig["stride"] 만큼 앞(-y)으로 옮기면 발·바퀴가 미끄러지지 않는다.
"""
import argparse
import importlib.util
import math
import os
import sys

import bpy
import numpy as np
import openvdb  # noqa: F401  (solid 가 쓴다)
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
DINO = os.path.join(HERE, "../공룡")
spec = importlib.util.spec_from_file_location("dino", DINO + "/rig.py")
dino = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dino)
chain, groups, past, points, reset, smooth, turn, unit = (getattr(dino, n) for n in "chain groups past points reset smooth turn unit".split())
_b = open(DINO + "/build.py").read()
exec(_b[_b.index("# ---------- 덩어리"):_b.index("def skin_material(")])  # join cut ball curve tube solid
N = 24  # 한 바퀴 장 수


# ---------- 모양 재료 ----------
def cone(p, a, b, ra, rb):
    v = np.subtract(b, a)
    q = [p[i] - a[i] for i in range(len(v))]
    t = np.clip(sum(c * w for c, w in zip(q, v)) / (v @ v), 0, 1)
    return np.sqrt(sum((c - t * w) ** 2 for c, w in zip(q, v))) - (ra + (rb - ra) * t)


def slab(d2, h, half):
    """평면 모양 d2 를 두께 half * 2 의 판으로"""
    return -join(.012, -d2, half - np.abs(h))


def outline(a, b, pts, bend=6):
    """점들을 매끈하게 잇는 닫힌 윤곽까지의 거리 (안쪽 음수)"""
    q = curve([*pts[-2:], *pts, *pts[:2]], bend)[bend * 2:-bend - 1] if bend > 1 else np.array(pts, float)
    best, inside = 1e9, False
    for (x0, y0), (x1, y1) in zip(q, np.roll(q, -1, 0)):
        best = np.minimum(best, cone((a, b), (x0, y0), (x1, y1), 0, 0))
        if y0 != y1:
            inside = inside ^ (((y0 > b) != (y1 > b)) & (a < (x1 - x0) * (b - y0) / (y1 - y0) + x0))
    return np.where(inside, -best, best)


LIMBS = []


def limb(names, J, r, up, *extra, k=.05, seam=.04, soft=None, mirror=False, ik=False, solo=False, pivot=0, eye=None):
    """이어진 뼈들. J = 관절 자리 (뼈 수 + 1), r = 관절마다 굵기 (None 이면 extra 만), extra = 더 붙일 덩어리 p → 거리
    k = 몸에 붙는 이음매의 둥글기, seam = 붙은 자리에서 무게가 섞이는 폭, soft = 관절마다 휘는 폭, pivot = 줄기 가운데 부모가 되는 뼈
    ik = 셋째 뼈를 ik_ 뼈로 놓는다, solo = 몸과 떨어진 딱딱한 물체, eye = 얼굴 안내선의 눈높이"""
    names, J = names.split(), np.array(J, float)
    r = None if r is None else np.broadcast_to(r, len(J))
    soft = () if len(J) == 2 else r[1:-1] * 1.1 if soft is None else np.broadcast_to(soft, len(J) - 2)

    def field(p):
        if mirror:
            p = np.abs(p[0]), p[1], p[2]
        return join(min(k, .05), *([] if r is None else [cone(p, *c) for c in zip(J, J[1:], r, r[1:])]), *(e(p) for e in extra))

    LIMBS.append(argparse.Namespace(names=names, J=J, up=up, field=field, k=k, seam=seam, soft=soft, mirror=mirror, ik=ik, solo=solo, pivot=pivot, eye=eye))


def blob(at, r, tilt=0, n=2):
    return lambda p: ball(p, at, r, tilt, n)


# ---------- 8종 ----------
def sd():
    limb("hips spine chest neck", [(0, 0, .46), (0, 0, .62), (0, 0, .79), (0, 0, .95), (0, 0, 1.05)], None, "root",
         blob((0, 0, .56), (.265, .22, .19)), blob((0, .01, .73), (.24, .195, .28)), soft=(.09, .09, .05))
    limb("head", [(0, 0, 1.05), (0, 0, 1.97)], None, "neck", blob((0, 0, 1.50), (.465, .45, .47)), blob((0, .04, 1.36), (.41, .39, .34)), k=.05, seam=.05, eye=1.43)
    limb("shoulder upper fore hand fingers", [(.05, 0, .91), (.20, 0, .89), (.37, 0, .73), (.52, .01, .58), (.60, .02, .50), (.685, .03, .415)], (.07, .085, .075, .065, .075, .05), "chest",
         blob((.60, .02, .50), (.085, .09, .088)), mirror=True, seam=.09)
    limb("thumb", [(.575, .07, .53), (.61, .155, .48)], (.036, .03), "hand", k=.02, seam=.02, mirror=True)
    limb("thigh shin foot toe", [(.14, 0, .48), (.15, .03, .29), (.155, 0, .12), (.16, .13, .055), (.165, .235, .05)], (.125, .11, .09, .07, .06), "hips",
         blob((.16, .08, .065), (.11, .185, .09)), mirror=True, ik=True)
    return .0085, 1, lambda u: walk(u, .32, .06, .03, arm=.40, bend=.45)


def human():
    limb("hips spine chest neck", [(0, 0, 1.0), (0, 0, 1.15), (0, .01, 1.33), (0, -.015, 1.62), (0, .01, 1.755)], None, "root",
         blob((0, -.005, 1.03), (.17, .115, .125)), blob((0, .005, 1.20), (.13, .09, .20)), blob((0, .005, 1.45), (.165, .112, .19)), blob((0, -.01, 1.575), (.19, .065, .055)),
         lambda p: cone(p, (0, -.015, 1.60), (0, .01, 1.78), .056, .05), soft=(.09, .10, .05), seam=.03)
    limb("head", [(0, .01, 1.755), (0, .01, 2.0)], None, "neck", blob((0, 0, 1.875), (.098, .118, .125)), blob((0, .042, 1.80), (.068, .076, .078)),
         blob((0, .118, 1.838), (.015, .024, .026)), k=.03, seam=.03, eye=1.868)
    limb("shoulder upper fore hand", [(.03, 0, 1.585), (.185, -.01, 1.57), (.36, -.015, 1.335), (.515, .01, 1.115), (.60, .015, .995)], (.05, .058, .045, .030, .02), "chest",
         lambda p: tube(p, [(.520, .010, 1.108, .024, .032), (.558, .012, 1.055, .024, .062), (.592, .014, 1.007, .016, .066)]), blob((.445, -.012, 1.215), (.047, .047, .075)), k=.04, mirror=True)
    T = np.array([.578, 0, -.816])
    for i, (f, fan, L) in enumerate(((.068, .24, .104), (.032, .08, .116), (-.004, -.08, .108), (-.040, -.24, .088))):  # 검지부터
        d, a = unit(T + [0, fan, 0]), np.array([.590, f, 1.010])
        limb(" ".join(f"finger{i + 1}{c}" for c in "abc"), [a + d * L * s for s in (0, .42, .74, 1)], (.0140, .0132, .0124, .0112), "hand", k=.008, seam=.007, mirror=True)
    limb("thumb1 thumb2", [(.535, .050, 1.085), (.560, .098, 1.035), (.588, .122, .982)], (.018, .016, .013), "hand", k=.016, seam=.014, mirror=True)
    limb("thigh shin foot toe", [(.092, 0, 1.0), (.10, .018, .545), (.105, -.02, .095), (.11, .095, .032), (.112, .16, .028)], (.088, .060, .040, .032, .026), "hips",
         blob((.112, .06, .032), (.045, .115, .042)), blob((.105, -.035, .04), (.037, .05, .045)), blob((.102, -.012, .40), (.054, .062, .15)), k=.04, seam=.05, mirror=True, ik=True)
    return .0052, 1, lambda u: (walk(u, .78, .07, .035, arm=.42, bend=.30), wave(u))


def four():
    limb("hips spine chest neck", [(0, -.52, .80), (0, -.18, .82), (0, .16, .81), (0, .50, .90), (0, .70, 1.14)], None, "root",
         blob((0, -.40, .77), (.20, .27, .22)), blob((0, -.08, .77), (.19, .44, .19)), blob((0, .27, .76), (.22, .29, .26)),
         lambda p: cone(p, (0, .38, .86), (0, .72, 1.18), .19, .14), soft=(.16, .16, .13), k=.05)
    limb("head", [(0, .70, 1.14), (0, 1.18, 1.22)], None, "neck", blob((0, .76, 1.30), (.215, .23, .21)),
         lambda p: cone(p, (0, .88, 1.23), (0, 1.12, 1.205), .125, .085), blob((0, 1.195, 1.255), (.045, .035, .035)), blob((.095, .925, 1.375), (.03, .03, .035)), blob((-.095, .925, 1.375), (.03, .03, .035)),
         seam=.05, eye=1.375)
    limb("ear1 ear2", [(.14, .70, 1.46), (.255, .72, 1.36), (.295, .75, 1.10)], None, "head",
         lambda p: tube(p, [(.13, .70, 1.46, .035, .07), (.235, .715, 1.42, .03, .10), (.280, .73, 1.26, .028, .115), (.295, .75, 1.12, .022, .07)]), soft=.06, k=.02, seam=.025, mirror=True)
    limb("tail1 tail2 tail3", [(0, -.62, .86), (0, -.80, .97), (0, -.92, 1.14), (0, -.94, 1.34)], (.07, .058, .048, .03), "hips", k=.05)
    limb("upper fore paw tip", [(.14, .34, .70), (.16, .24, .45), (.16, .30, .15), (.16, .36, .06), (.16, .45, .045)], (.125, .078, .055, .055, .045), "chest",
         blob((.16, .365, .05), (.075, .115, .062)), mirror=True, ik=True, seam=.06)
    limb("thigh shin foot toe", [(.13, -.44, .74), (.155, -.32, .46), (.155, -.55, .23), (.155, -.48, .06), (.155, -.38, .045)], (.15, .088, .048, .052, .045), "hips",
         blob((.13, -.40, .64), (.10, .15, .19)), blob((.155, -.465, .05), (.072, .115, .06)), mirror=True, ik=True, seam=.06)
    return .0075, 1, trot


def fan(p, z, feathers, half=.013):
    """깃털 하나하나 = (뿌리, 끝, 뿌리 폭, 끝 폭) 의 평평한 막대. 이웃끼리 높이를 조금 달리해 결이 보인다"""
    return np.minimum.reduce([slab(cone(p, a, b, ra, rb), p[2] - z - .008 * (i % 2), half) for i, (a, b, ra, rb) in enumerate(feathers)])


def bird():
    limb("hips chest neck", [(0, -.28, .98), (0, .0, 1.05), (0, .26, 1.17), (0, .38, 1.28)], None, "root",
         blob((0, -.02, 1.04), (.165, .40, .175), 17), lambda p: cone(p, (0, .18, 1.14), (0, .40, 1.30), .13, .11), soft=(.12, .08))
    limb("head", [(0, .38, 1.28), (0, .78, 1.27)], None, "neck", blob((0, .44, 1.335), (.142, .155, .14)),
         blob((.085, .545, 1.365), (.026, .026, .028)), blob((-.085, .545, 1.365), (.026, .026, .028)), eye=1.365, k=.05)
    limb("beak", [(0, .56, 1.325), (0, .76, 1.28)], (.058, .010), "head", k=.012, seam=.012)
    W = [(.09, .06), (.40, .17), (.74, .13), (.90, .06)]
    sec = [((x, .05 + .06 * math.sin(3 * x)), (x + .04 + .10 * x, -.31 - .04 * math.sin(4 * x)), .055, .068) for x in np.linspace(.12, .72, 7)]
    pri = [((.74 + .025 * i, .10 - .008 * i), (.74 + .025 * i + L * math.cos(math.radians(a)), .10 + L * math.sin(math.radians(a))), .05, .058)
           for i, (a, L) in enumerate(((-80, .45), (-70, .51), (-60, .56), (-50, .59), (-41, .60), (-32, .57)))]
    limb("wing1 wing2 wing3", [(.09, .06, 1.13), (.40, .17, 1.14), (.74, .13, 1.14), (1.30, -.16, 1.14)], None, "chest",
         lambda p: fan(p, 1.135, sec + pri), *(lambda p, a=a, b=b, r=r, s=s: cone(p, (*a, 1.14), (*b, 1.14), r, s) for a, b, r, s in zip(W, W[1:], (.055, .045, .035), (.045, .035, .022))),
         lambda p: slab(outline(p[0], p[1], [(.05, .16), (.40, .20), (.76, .16), (.90, .05), (.76, -.10), (.40, -.14), (.05, -.16)]), p[2] - 1.14, .018),
         soft=(.10, .10), k=.03, seam=.045, mirror=True)
    limb("tail1 tail2", [(0, -.36, .955), (0, -.56, .92), (0, -.90, .875)], None, "hips",
         lambda p: fan(p, .955 + .14 * (p[1] + .36), [((.02 * i, -.34), (.075 * i, -.88 + .010 * i * i), .035, .055) for i in range(-3, 4)]), soft=.09, k=.03)
    limb("thigh shin foot", [(.075, -.10, .90), (.085, -.02, .76), (.085, -.10, .60), (.085, -.085, .565)], (.055, .026, .018, .020), "hips", mirror=True, k=.03)
    for n, x, f in (("toe1", -.045, .10), ("toe2", 0, .12), ("toe3", .045, .10), ("toe4", 0, -.08)):  # 넷째가 뒤
        limb(n, [(.085 + x * .2, -.085 + f * .1, .565), (.085 + x, -.085 + f, .545)], (.018, .013), "foot", k=.01, seam=.01, mirror=True)
    return .0068, 2, fly


def insect():
    limb("thorax", [(0, -.10, 1.0), (0, .14, 1.02)], None, "root", blob((0, .02, 1.01), (.105, .15, .105)))
    limb("head", [(0, .16, 1.03), (0, .38, 1.05)], None, "thorax", blob((0, .27, 1.05), (.115, .11, .11)), blob((.075, .315, 1.07), (.05, .055, .06)), blob((-.075, .315, 1.07), (.05, .055, .06)), k=.02, seam=.02)
    limb("belly1 belly2 belly3", [(0, -.11, .99), (0, -.27, .95), (0, -.43, .89), (0, -.60, .81)], (.075, .092, .08, .03), "thorax", k=.02, seam=.03)
    limb("feeler1 feeler2", [(.035, .33, 1.13), (.11, .45, 1.28), (.20, .53, 1.41)], (.016, .014, .014), "head", blob((.205, .535, 1.42), (.026, .026, .026)), k=.012, seam=.012, soft=.03, mirror=True)
    limb("wing1 wing2", [(.06, .06, 1.10), (.50, .32, 1.10), (1.02, .60, 1.10)], None, "thorax",
         lambda p: slab(outline(p[0], p[1], [(.03, .05), (.30, .32), (.62, .60), (.93, .79), (1.10, .72), (1.10, .48), (.97, .18), (.70, .00), (.35, .00)]), p[2] - 1.10, .013), lambda p: cone(p, (.05, .06, 1.09), (.55, .36, 1.10), .03, .013),
         soft=.16, k=.015, seam=.015, mirror=True)
    limb("hind1 hind2", [(.06, -.03, 1.05), (.42, -.24, 1.05), (.72, -.50, 1.05)], None, "thorax",
         lambda p: slab(outline(p[0], p[1], [(.03, -.01), (.40, .00), (.72, -.05), (.88, -.27), (.80, -.55), (.60, -.73), (.40, -.66), (.22, -.36)]), p[2] - 1.05, .013),
         soft=.13, k=.015, seam=.015, mirror=True)
    for i, f in enumerate((.10, .02, -.06)):
        limb(f"leg{i + 1}a leg{i + 1}b", [(.06, f, .95), (.17, f * 1.6, .86), (.21, f * 2.2, .70)], (.018, .016, .013), "thorax", k=.015, seam=.015, mirror=True)
    return .0075, 2, flutter


def fish():
    limb("head body1 body2 tail1 tail2 fin", [(0, .78, 1.0), (0, .34, 1.0), (0, .08, 1.0), (0, -.18, 1.0), (0, -.40, 1.0), (0, -.62, 1.0), (0, -1.0, 1.0)], None, "root",
         lambda p: tube(p, [(0, .70, .985, .085, .10), (0, .60, .99, .12, .175), (0, .36, 1.01, .165, .285), (0, .04, 1.01, .165, .305), (0, -.26, 1.0, .115, .20), (0, -.50, 1.0, .055, .095), (0, -.66, 1.0, .03, .085)], 14),
         blob((.115, .535, 1.05), (.035, .045, .045)), blob((-.115, .535, 1.05), (.035, .045, .045)),
         lambda p: slab(outline(p[1], p[2], [(-.58, 1.05), (-.80, 1.27), (-1.04, 1.40), (-1.00, 1.16), (-.93, 1.0), (-1.00, .84), (-1.04, .60), (-.80, .73), (-.58, .95)]), p[0], .014),
         lambda p: slab(outline(p[1], p[2], [(.34, 1.20), (.20, 1.45), (.0, 1.52), (-.22, 1.44), (-.38, 1.32), (-.34, 1.10), (.0, 1.15)]), p[0], .014),
         lambda p: slab(outline(p[1], p[2], [(-.08, .80), (-.18, .60), (-.36, .57), (-.36, .74), (-.32, .92)]), p[0], .014),
         soft=(.10, .10, .10, .09, .07), k=.03, pivot=1)
    limb("side1 side2", [(.145, .24, .92), (.26, .09, .82), (.37, -.08, .72)], None, "body1",
         lambda p: tube(p, [(.13, .26, .93, .016, .03), (.22, .13, .85, .013, .075), (.31, .00, .77, .011, .125), (.345, -.05, .74, .010, .12), (.375, -.09, .715, .009, .075)], 10), soft=.06, k=.015, seam=.02, mirror=True)
    limb("under", [(.05, .20, .75), (.13, .02, .54)], None, "body1",
         lambda p: tube(p, [(.05, .21, .76, .016, .03), (.10, .10, .64, .014, .06), (.13, .02, .55, .012, .03)]), k=.015, seam=.02, mirror=True)
    return .0068, 1, swim


def jelly():
    limb("base mid top", [(0, 0, 0), (0, 0, .32), (0, 0, .64), (0, 0, .98)], None, "root",
         lambda p: join(.30, ball(p, (0, 0, .36), (.60, .56, .58)), ball(p, (0, 0, .24), (.60, .56, .24))), soft=(.22, .22), k=.10, eye=.50)
    return .010, 1, hop


WHEEL = .205


def car():
    def shell(p):
        q = np.abs(p[0]), p[1], p[2]
        low = join(.05, ball(q, (0, 0, .43), (.47, .93, .20), 0, 5), ball(q, (0, .50, .50), (.42, .42, .19), 0, 3.5))
        d = join(.05, low, ball(q, (0, -.17, .76), (.40, .56, .32), 0, 3.6))
        d = join(.02, d, ball(q, (0, .93, .33), (.44, .07, .06), 0, 4), ball(q, (0, -.93, .33), (.44, .07, .06), 0, 4))
        for f in (.56, -.56):
            d = cut(.015, d, np.maximum(np.hypot(q[1] - f, q[2] - WHEEL) - WHEEL - .045, .19 - q[0]))
        glass = [np.maximum(outline(q[1], q[2], o, 1) - .02, .30 - q[0]) for o in (((.25, .69), (.12, .94), (-.10, .97), (-.10, .69)), ((-.18, .69), (-.18, .97), (-.42, .94), (-.55, .69)))]
        glass += [np.maximum(outline(p[0], p[2], ((-.29, .70), (-.23, .95), (.23, .95), (.29, .70)), 1) - .02, s) for s in (.20 - q[1], q[1] + .55)]
        d = cut(.008, d, np.maximum(np.minimum.reduce(glass), -d - .022))
        d = cut(.006, d, np.maximum(np.abs(outline(q[1], q[2], ((.31, .34), (.31, .66), (-.14, .66), (-.14, .34)), 1)) - .006, np.maximum(.30 - q[0], -d - .012)))  # 문틈
        return join(.012, d, ball(q, (.30, .90, .50), (.075, .05, .075)), ball(q, (.34, -.90, .50), (.05, .04, .06)), ball(q, (.42, .27, .70), (.075, .035, .04)))

    def wheel(f0):
        def d(p):
            x, f, z = np.abs(p[0]) - .365, p[1] - f0, p[2] - WHEEL
            r = np.hypot(f, z)
            e = -join(.035, WHEEL - r, .085 - np.abs(x))
            e = cut(.012, e, np.maximum(r - .135, .062 - x))
            holes = np.minimum.reduce([np.hypot(f - .085 * math.cos(a), z - .085 * math.sin(a)) for a in np.arange(5) * math.tau / 5]) - .027
            return cut(.008, e, np.maximum(holes, .02 - x))
        return d

    limb("body", [(0, 0, .25), (0, 0, 1.08)], None, "root", shell)
    limb("steer wheelF", [(.25, .56, WHEEL), (.365, .56, WHEEL), (.46, .56, WHEEL)], None, "root", wheel(.56), soft=.01, solo=True, mirror=True)
    limb("wheelB", [(.365, -.56, WHEEL), (.46, -.56, WHEEL)], None, "root", wheel(-.56), solo=True, mirror=True)
    return .0075, 1, drive


DUMMIES = {"SD2족": sd, "인간": human, "4족": four, "새": bird, "곤충": insect, "물고기": fish, "말랑이": jelly, "탈것": car}
STRIDE = {"SD2족": .32, "인간": .78, "4족": .62, "탈것": math.tau * WHEEL}


# ---------- 만들기 ----------
def material(name, node, **inputs):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    s, out = t.nodes.new(node), t.nodes.new("ShaderNodeOutputMaterial")
    t.links.new(s.outputs[0], out.inputs[0])
    for k, v in inputs.items():
        s.inputs[k.replace("_", " ")].default_value = v
    return m, t, s


def mesh_obj(name, v, q, mat, color):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], q)
    me.shade_smooth()
    me.color_attributes.new("ink", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[color, np.ones(len(v))].astype("f4").ravel())
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def body_field(p):
    d = None
    for l in LIMBS:
        if not l.solo:
            d = l.field(p) if d is None else join(l.k, d, l.field(p))
    return -join(.02, -d, p[2])  # 바닥에 닿는 면은 평평하게


def weights(p, limbs, width=.006):
    """점마다 {뼈: 무게} 와 관절·이음매·얼굴 안내선의 진하기"""
    W, rest, ink = {}, None, 0
    near = lambda t, s: smooth(1.6, .4, np.abs(t - .5) * s / .75 / min(width, .35 * s))  # t 가 절반인 자리에서 width 안쪽
    for l in limbs:
        e = l.field(p)
        on = np.ones(len(p[0])) if rest is None else smooth(-l.seam, l.seam, rest - e)
        ink = np.maximum(ink * (1 - on), 0 if rest is None else near(on, l.seam))
        rest = e if rest is None else np.minimum(rest, e)
        T = past(np.stack([np.abs(p[0]) if l.mirror else p[0], p[1], p[2]], 1), l.J, l.soft) if len(l.names) > 1 else []
        W = {n: w * (1 - on) for n, w in W.items()}
        w, mine = chain(l.names, T), on > .5
        for t, s in zip(T, l.soft):
            ink = np.maximum(ink, near(t, s) * mine)
            mine = mine & (t > .5)
        if l.eye:
            ink = np.maximum(ink, smooth(width * 1.6, width * .4, np.minimum(np.abs(p[0]), np.abs(p[2] - l.eye))) * (on > .5))
        for n in l.names:
            for s, half in (("_L", p[0] < 0), ("_R", p[0] >= 0)) if l.mirror else (("", 1),):
                W[n + s] = on * w[n] * half
    return W, ink


def skeleton():
    data = bpy.data.armatures.new("rig")
    rig = bpy.data.objects.new("rig", data)
    rig.show_in_front, data.display_type = True, "STICK"
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")

    def bone(name, a, b, up, deform=True):
        e = data.edit_bones.new(name)
        e.head, e.tail, e.inherit_scale, e.use_deform = a, b, "NONE", deform
        e.parent = data.edit_bones[up] if up else None

    bone("root", (0, 0, 0), (0, -.3, 0), None, False)
    mirrored = {n for l in LIMBS if l.mirror for n in l.names}
    for l in LIMBS:
        for s, sx in (("_L", -1), ("_R", 1)) if l.mirror else (("", 1),):
            J, up = l.J * [sx, -1, 1], l.up + (s if l.up in mirrored else "")
            for i in [*range(l.pivot, -1, -1), *range(l.pivot + 1, len(l.names))]:
                back = i < l.pivot or (l.pivot and i == 0)
                bone(l.names[i] + s, J[i + back], J[i + 1 - back], up if i == l.pivot else l.names[i + (1 if back else -1)] + s, not l.solo or i == len(l.names) - 1)
            if l.ik:
                bone(f"ik_{l.names[2]}{s}", J[2], J[3], "root", False)
    bpy.ops.object.mode_set(mode="OBJECT")
    for b in rig.pose.bones:
        b.rotation_mode = "QUATERNION"
    for l in LIMBS:
        for s in ("_L", "_R") if l.ik else ():
            for n, kind in ((l.names[1], "IK"), (l.names[2], "COPY_ROTATION")):
                c = rig.pose.bones[n + s].constraints.new(kind)
                c.target, c.subtarget = rig, f"ik_{l.names[2]}{s}"
                if kind == "IK":
                    c.chain_count = 2
    return rig


def build(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    LIMBS.clear()
    step, loops, motion = DUMMIES[name]()
    clay, t, s = material("clay", "ShaderNodeBsdfPrincipled", Roughness=.55)
    a, m = t.nodes.new("ShaderNodeAttribute"), t.nodes.new("ShaderNodeMix")
    a.attribute_name, m.data_type = "ink", "RGBA"
    m.inputs["A"].default_value, m.inputs["B"].default_value = (.52, .53, .55, 1), (.06, .065, .08, 1)
    t.links.new(a.outputs["Fac"], m.inputs["Factor"])
    t.links.new(m.outputs["Result"], s.inputs["Base Color"])
    rig = skeleton()
    g = np.arange(-1.6, 2.2, .04, "f4")
    p = g[:, None, None], g[None, :, None], g[None, None, :]
    rigid = [l for l in LIMBS if l.solo]
    for key, field, limbs in [("body", body_field, [l for l in LIMBS if not l.solo]), *((l.names[-1], l.field, [l]) for l in rigid)]:
        at = np.argwhere(field(p) < .09)
        o = solid(key, field, g[at.min(0)] - .04, g[at.max(0)] + .04, step, clay, lambda q, v: np.repeat(weights(q, limbs)[1][:, None], 3, 1))
        q = points(o)
        W, _ = weights(tuple(q.T), limbs)
        if key != "body":
            W = {k: (np.sign(q[:, 0]) == sx).astype(float) for k, sx in ((key + "_L", -1), (key + "_R", 1))}
        count = np.bincount(QUADS.ravel(), minlength=len(q))
        for _ in range(8 if key == "body" else 0):  # 겉면을 따라 고르게 펴서 관절이 매끈하게 휜다
            W = {n: np.bincount(QUADS.ravel(), np.repeat(w[QUADS].mean(1), 4), len(q)) / count for n, w in W.items()}
        total = sum(W.values())
        groups(rig, o, {n: w / total for n, w in W.items()})
        inspect(name, o, W)
    rig["stride"] = STRIDE.get(name, 0.0)
    rest(name, rig)
    animate(name, rig, motion, loops)


def inspect(name, o, W):
    """닫힌 표면인지, 떨어진 조각이 없는지, 빈 뼈가 없는지"""
    e = np.sort(np.concatenate([QUADS[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    k, was = np.arange(len(o.data.vertices)), None
    while was is None or (k != was).any():  # 이어진 점끼리 가장 작은 번호로 모인다
        was = k.copy()
        np.minimum.at(k, k[e[:, 0]], k[e[:, 1]])
        np.minimum.at(k, k[e[:, 1]], k[e[:, 0]])
        k = k[k]
    k = len(np.unique(k))
    empty = [n for n, w in W.items() if w.max() < .5]
    print(f"[dummy] {name} {o.name}: 점 {len(o.data.vertices)}  열린 모서리 {(c == 1).sum()}  조각 {k}  빈 뼈 {empty}", flush=True)
    assert not (c == 1).any() and k == (1 if o.name == "body" else 2) and not empty, name


def now(o):
    return points(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))


def rest(name, rig):
    d = max(np.abs(now(o) - points(o)).max() for o in rig.children)
    print(f"[dummy] {name}: 뼈 {len(rig.data.bones)}개  뼈대를 넣기 전과 차이 {d:.5f}", flush=True)
    assert d < 2e-3, name


# ---------- 움직이기 ----------
def bones():
    return bpy.data.objects["rig"].pose.bones


def tilt(name, to, a):
    """뼈를 방향 to = (x, f, z) 쪽으로 a 라디안 눕히는 회전. _L 은 x 를 뒤집어 좌우가 같은 뜻이다"""
    b = bones()[name].bone
    t = Vector((to[0] * (-1 if name.endswith("_L") else 1), -to[1], to[2]))
    return Matrix.Rotation(a, 3, (b.tail_local - b.head_local).cross(t))


def twist(name, a):
    b = bones()[name].bone
    return Matrix.Rotation(-a if name.endswith("_L") else a, 3, b.tail_local - b.head_local)


def bend(names, to, a):
    """names 를 to 쪽으로 a 만큼. 좌우가 있는 이름은 둘 다"""
    for n in names.split():
        for q in (n,) if n in bones() else (n + "_L", n + "_R"):
            turn(q, tilt(q, to, a))


def shift(name, x=0.0, f=0.0, z=0.0):
    b = bones()[name]
    b.location = b.bone.matrix_local.to_3x3().inverted() @ Vector((x, -f, z))


def size(name, wide, tall):
    bones()[name].scale = (wide, tall, wide)


UP, DOWN, FRONT, BACK = (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0)


def step(name, ahead=0.0, up=0.0, pitch=0.0):
    """발(ik_ 뼈)을 처음 자리에서 옮긴다. pitch 양수 = 뒤꿈치 들기, 발가락은 바닥에 남는다"""
    b = bones()["ik_" + name].bone
    a, ball = b.head_local, b.tail_local
    d = ball + Matrix.Rotation(pitch, 3, "X") @ (a - ball) - a
    shift("ik_" + name, d.x, -d.y + ahead, d.z + up)
    turn("ik_" + name, (pitch, 0, 0))
    toe = bones()[name].children[0].name if not name.startswith("foot") else "toe" + name[-2:]
    turn(toe, (-max(pitch, 0), 0, 0))


def gait(u, feet, stride, lift, stance=.6, push=.5):
    """feet = {발: 박자}. 디딘 발은 같은 빠르기로 뒤로 흐른다"""
    for n, at in feet.items():
        v = (u + at) % 1
        a = stride * stance / 2
        if v < stance:
            t = v / stance
            step(n, a - 2 * a * t, 0, push * smooth(.6, 1, t))
        else:
            t, m = (v - stance) / (1 - stance), -stride * (1 - stance)
            x = -(2 * t ** 3 - 3 * t * t + 1) * a + (2 * t ** 3 - 3 * t * t + t) * m + (3 * t * t - 2 * t ** 3) * a
            step(n, x, lift * math.sin(math.pi * t) ** 1.3, push * smooth(.6, 0, t))


def walk(u, stride, lift, drop, arm, bend=.3):
    w = math.tau * u
    shift("hips", 0, 0, -drop + drop * .4 * math.cos(2 * w - 1.2))
    turn("hips", (.03, .04 * math.sin(w), .10 * math.sin(w + .3)))
    turn("spine", (0, -.03 * math.sin(w), -.08 * math.sin(w + .3)))
    turn("chest", (0, -.03 * math.sin(w), -.12 * math.sin(w + .3)))
    turn("head", (.02 * math.cos(2 * w), .03 * math.sin(w), .08 * math.sin(w + .3)))
    gait(u, {"foot_L": 0, "foot_R": .5}, stride, lift)
    for s, c in (("_L", 1), ("_R", -1)):
        a = -arm * c * math.cos(w - .2)  # 같은 쪽 다리와 반대로
        turn("upper" + s, Matrix.Rotation(-a, 3, "X") @ tilt("upper" + s, DOWN, .42))
        turn("fore" + s, tilt("fore" + s, FRONT, bend + .25 * a))


def wave(u):
    """오른손 흔들기"""
    w = math.tau * 2 * u
    turn("shoulder_R", tilt("shoulder_R", UP, .15))
    turn("upper_R", tilt("upper_R", UP, .95))
    turn("fore_R", tilt("fore_R", UP, 1.25 + .28 * math.sin(w)) @ twist("fore_R", .8))
    turn("hand_R", tilt("hand_R", UP, .18 * math.sin(w - .7)) @ twist("hand_R", .75))
    for i in "1234":
        for c in "abc":
            turn(f"finger{i}{c}_L", tilt(f"finger{i}{c}_L", (-1, 0, 0), .32))


def trot(u):
    w = math.tau * u
    shift("hips", 0, 0, -.045 + .022 * math.cos(2 * w - 1.0))
    turn("hips", (.03 * math.cos(2 * w), .03 * math.sin(w), .05 * math.sin(w)))
    turn("spine", (-.04 * math.cos(2 * w), 0, -.05 * math.sin(w)))
    turn("chest", (.02 * math.cos(2 * w), -.03 * math.sin(w), -.05 * math.sin(w)))
    turn("neck", (.06 * math.cos(2 * w - .8), 0, 0))
    turn("head", (-.05 * math.cos(2 * w - 1.2), .03 * math.sin(w), .05 * math.sin(w)))
    gait(u, {"foot_L": 0, "paw_R": .03, "foot_R": .5, "paw_L": .53}, STRIDE["4족"], .10, .5, .55)
    for i in (1, 2, 3):
        turn(f"tail{i}", (-.05 * math.cos(2 * w - i), 0, .28 * math.sin(2 * w - .6 * i)))
    bend("ear1", (1, 0, 0), .18 + .20 * math.cos(2 * w - 2.0))
    bend("ear2", (1, 0, 0), .10 + .24 * math.cos(2 * w - 2.9))


def fly(u):
    w = math.tau * u
    shift("hips", 0, 0, -.06 * math.cos(w - .5))
    turn("hips", (-.18 + .05 * math.sin(w), 0, 0))
    bend("neck", DOWN, .10 - .04 * math.sin(w))
    bend("wing1", UP, .22 + .62 * math.cos(w))
    bend("wing2", UP, .02 + .42 * math.cos(w - .9))
    bend("wing3", UP, .06 + .45 * math.cos(w - 1.6))
    bend("tail1", DOWN, .10 + .12 * math.cos(w - 1.2))
    bend("tail2", DOWN, .08 * math.cos(w - 1.8))
    bend("thigh", BACK, .35)
    bend("shin", BACK, .15 + .08 * math.cos(w - 1))
    bend("toe1 toe2 toe3 toe4", DOWN, .5)


def flutter(u):
    w = math.tau * u
    shift("thorax", 0, 0, -.05 * math.cos(w - .6))
    turn("thorax", (-.25 + .06 * math.sin(w), 0, 0))
    bend("wing1", UP, .42 + .78 * math.cos(w))
    bend("wing2", UP, .24 * math.cos(w - 1.1))
    bend("hind1", UP, .36 + .70 * math.cos(w - .35))
    bend("hind2", UP, .22 * math.cos(w - 1.4))
    for i in (1, 2, 3):
        bend(f"belly{i}", DOWN, .06 + .07 * math.cos(w - .5 * i))
        bend(f"leg{i}a", BACK, .15 + .08 * math.cos(w - i))
        bend(f"leg{i}b", BACK, .30)
    bend("feeler1 feeler2", BACK, .08 * math.cos(w - 1.5))


def swim(u):
    w = math.tau * u
    shift("body1", .025 * math.sin(w), 0, .02 * math.sin(w))
    turn("body1", (0, 0, .07 * math.cos(w)))
    turn("head", (0, 0, -.10 * math.cos(w)))
    for i, (n, a) in enumerate((("body2", .10), ("tail1", .20), ("tail2", .28), ("fin", .38))):
        turn(n, (0, 0, a * math.cos(w - .75 * (i + 1))))
    bend("side1", (1, 0, .3), .25 + .25 * math.cos(w))
    bend("side2", (1, 0, .3), .20 * math.cos(w - .9))
    bend("under", BACK, .15 * math.cos(w - .5))


def hop(u):
    """움츠렸다가 (0~.25) 뛰고 (~.75) 떨어져 눌린다"""
    t = np.clip((u - .22) / .50, 0, 1)
    air = 4 * t * (1 - t)
    tall = 1 - .26 * math.sin(math.pi * np.clip(u / .22, 0, 1)) ** 2 + .16 * math.sin(math.tau * t) ** 2 * (air > 0) - .30 * math.sin(math.pi * np.clip((u - .72) / .28, 0, 1)) ** 2 * (1.3 - u)
    shift("base", 0, 0, .55 * air)
    for i, n in enumerate(("base", "mid", "top")):
        size(n, tall ** -.5, tall)
        turn(n, (.04 * i * math.sin(math.tau * u - .8 * i), .02 * i * math.sin(math.tau * u - .8 * i), 0))


def drive(u):
    w = math.tau * u
    shift("body", 0, 0, .012 * math.cos(2 * w))
    turn("body", (.014 * math.sin(2 * w), .02 * math.sin(w), 0))
    for s in "LR":
        turn("steer_" + s, (0, 0, .28 * math.sin(w)))
        turn("wheelF_" + s, (w, 0, 0))
        turn("wheelB_" + s, (w, 0, 0))


def animate(name, rig, motion, loops):
    """한 바퀴를 열쇠 장면으로 굽고 끝없이 되풀이되게 한다. 그러면서 살이 찢기거나 땅에 박히지 않는지 본다"""
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end, sc.render.fps = 1, N, 24
    e = [np.array([x.vertices[:] for x in o.data.edges]) for o in rig.children]
    span = lambda v, e: np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    L = [np.maximum(span(points(o), i), 1e-4) for o, i in zip(rig.children, e)]
    lo, hi, floor, reach = 9, 0, 9, 0
    for fr in range(1, N + 2):
        reset()
        motion((fr - 1) * loops / N % 1 if fr <= N else 0.0)
        for b in rig.pose.bones:
            for c in ("location", "rotation_quaternion", "scale"):
                b.keyframe_insert(c, frame=fr)
        sc.frame_set(fr)
        V = [now(o) for o in rig.children]
        r = np.concatenate([span(v, i) / l for v, i, l in zip(V, e, L)])
        lo, hi, floor = min(lo, np.percentile(r, .1)), max(hi, np.percentile(r, 99.9)), min(floor, min(v[:, 2].min() for v in V))
        for b in rig.pose.bones:
            if b.name.startswith("ik_"):
                reach = max(reach, (b.head - rig.pose.bones[b.name[3:]].head).length)
    for bag in rig.animation_data.action.layers[0].strips[0].channelbags:
        for c in bag.fcurves:
            c.modifiers.new("CYCLES")
    rig.animation_data.action.name = name
    print(f"[dummy] {name}: 살 늘어남 {lo:.2f}~{hi:.2f}배  가장 낮은 점 {floor:.3f}  발이 목표에서 벗어난 거리 {reach:.4f}", flush=True)
    assert floor > -.02 and reach < .01, name


# ---------- 그리기 ----------
def stage(az, el, depth, res):
    """몸이 한 바퀴 내내 들어오는 카메라. depth = 가까울수록 흰 깊이 화면 (배경 검정)"""
    sc, rig = bpy.context.scene, bpy.data.objects["rig"]
    P = []
    for fr in range(1, N + 1, 3):
        sc.frame_set(fr)
        P += [now(o)[::37] * [1, -1, 1] for o in rig.children]
    P = np.concatenate(P)
    a, b = math.radians(az), math.radians(el)
    out = np.array([-math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b)])  # 몸 → 카메라
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    sc.collection.objects.link(cam)
    sc.camera, cam.data.lens = cam, 85
    cam.rotation_euler = Vector(out).to_track_quat("Z", "Y").to_euler()
    R = np.array(cam.rotation_euler.to_matrix())
    q = P @ R
    mid = (q.min(0) + q.max(0)) / 2
    far = np.ptp(q[:, :2], 0).max() * 1.12 / 36 * 85 + np.ptp(q[:, 2]) / 2
    cam.location = R @ mid + out * far
    sc.render.engine, sc.cycles.device = "CYCLES", "CPU"  # GPU 는 ComfyUI 몫
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.film_transparent, sc.render.use_persistent_data = not depth, True
    sc.world = bpy.data.worlds.new("world")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes["Background"].inputs
    if depth:
        z = far + mid[2] - q[:, 2]
        m, t, s = material("depth", "ShaderNodeEmission")
        c, r = t.nodes.new("ShaderNodeCameraData"), t.nodes.new("ShaderNodeMapRange")
        for k, v in zip(("From Min", "From Max", "To Min", "To Max"), (z.min(), z.max(), 1, .15)):
            r.inputs[k].default_value = v
        t.links.new(c.outputs["View Z Depth"], r.inputs["Value"])
        t.links.new(r.outputs[0], s.inputs["Color"])
        bpy.context.view_layer.material_override = m
        bg["Strength"].default_value, sc.view_settings.view_transform, sc.cycles.samples = 0, "Raw", 8
        return
    bg["Color"].default_value, bg["Strength"].default_value = (.80, .87, 1, 1), .55
    sc.view_settings.view_transform, sc.cycles.samples, sc.cycles.use_denoising = "Standard", 24, True
    for e, d, power in ((50, 45, 3.2), (-60, 25, .8)):
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy, sun.data.angle = power, .25
        k, h = math.radians(az + e), math.radians(d)
        sun.rotation_euler = Vector((-math.sin(k) * math.cos(h), -math.cos(k) * math.cos(h), math.sin(h))).to_track_quat("Z", "Y").to_euler()
        sc.collection.objects.link(sun)
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
    bpy.context.object.is_shadow_catcher = True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--az", type=float, default=40)
    ap.add_argument("--el", type=float, default=12)
    ap.add_argument("--res", type=int, default=480)
    ap.add_argument("--frames", type=int, nargs="*", default=range(1, N + 1))
    A = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if A.save:
        for name in A.names or DUMMIES:
            build(name)
            for s in (s for w in bpy.data.screens for a in w.areas for s in a.spaces if s.type == "FILE_BROWSER" and s.params):
                s.params.directory = b"//"  # 파일 창에 남은 이 컴퓨터의 폴더 이름을 지운다
            bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, name + ".blend"), compress=True)
    if A.out:
        for name in A.names or [os.path.basename(bpy.data.filepath)[:-6]]:
            bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, name + ".blend"))
            stage(A.az, A.el, A.depth, A.res)
            for fr in A.frames:
                bpy.context.scene.frame_set(fr)
                bpy.context.scene.render.filepath = os.path.join(os.path.abspath(A.out), f"{name}_{'depth' if A.depth else 'clay'}_{fr:03d}.png")
                bpy.ops.render.render(write_still=True)
