"""영상 위에 얹는 그래픽: 화면 글자, 효과(반짝이·하트·별·음표·색종이·물음표·느낌표), 컷 전환, 타이틀.

이미지·영상 모델은 한글을 제대로 못 그리고(키프레임은 글자를 아예 막는다) 구름 펑 같은 모션 그래픽도 못 하므로, 합성 때 PIL로 그려 얹는다.
씬마다 그 씬 길이만큼 투명 영상(.mov, qtrle) 하나를 만들고 pipeline.compose가 씬 클립 위에 얹는다.
씬·오디오 길이는 그대로다. 전환은 두 가지: 덮는 전환(흰 빛·까맣게·구름·무지개·동그랗게)은 컷 순간 화면을 다 덮는 그림을 컷 앞뒤로
절반씩 얹어 바로 바뀌는 것을 가리고, 겹치는 전환(XFADE: 겹쳐 바뀜·밀어내기)은 여기서 그리지 않고 pipeline.compose가
컷 앞 클립을 TRANS_SEC/2만큼 늘리고 뒤 클립을 그만큼 앞당겨 ffmpeg xfade로 겹친다 (컷 시각은 그대로).
모델 없이 돌아서 바로 시험한다 (test_overlays.py).
"""

import math
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).parent / "assets/fonts/Pretendard-ExtraBold.otf"

# 기획 LLM이 고르는 값 → 화면에 보이는 이름
EFFECTS = {"none": "없음", "sparkles": "반짝이", "hearts": "하트", "stars": "별", "notes": "음표", "confetti": "색종이",
           "question": "물음표", "exclamation": "느낌표"}
TRANSITIONS = {"cut": "바로 바뀜", "flash": "흰 빛", "cloud": "구름 펑", "rainbow": "무지개 쓸기", "iris": "동그랗게 닫힘",
               "fade": "겹쳐 바뀜", "fadeblack": "까맣게 사라졌다 나타남", "push_left": "왼쪽으로 밀어내기",
               "push_right": "오른쪽으로 밀어내기", "push_up": "위로 밀어내기", "push_down": "아래로 밀어내기"}
# 겹치는 전환 → ffmpeg xfade 이름 (slideleft: 앞 컷이 왼쪽으로 밀려나고 뒤 컷이 오른쪽에서 들어온다). 나머지(cut 빼고)는 덮는 전환.
# 까맣게는 xfade fadeblack이 앞 컷을 0.2초 만에 꺼 버려서, 흰 빛처럼 검은 화면을 컷 앞뒤로 같은 빠르기로 덮었다 걷는다
XFADE = {"fade": "fade", "push_left": "slideleft", "push_right": "slideright", "push_up": "slideup", "push_down": "slidedown"}
COVER = set(TRANSITIONS) - set(XFADE) - {"cut"}
TRANS_SEC = 0.8  # 전환 전체 길이. 컷 앞 씬 끝 0.4초 + 뒤 씬 처음 0.4초
TEXT_MAX = 12  # 화면 글자 한 덩어리 최대 글자 수 (길면 작아져 아이가 못 읽는다)
TEXT_Y = 0.2  # 화면 글자 가운데 높이 (화면 높이 비율). 자막(아래)·캐릭터(가운데)와 겹치지 않게 위쪽
TEXT_FILL, TEXT_LINE = "#FFE14D", "#4A2A12"  # 노란 글자 + 진한 갈색 테두리 (흰 글자 자막과 구별)
COLORS = ["#FFD84D", "#FF8FB1", "#7FD6FF", "#A6E07A", "#C9A0FF", "#FFA94D"]
RAINBOW = ["#FF6B6B", "#FFA94D", "#FFE14D", "#8CE07A", "#6BC7FF", "#B48CFF"]
POP_SEC = 0.35  # 튀어나오는 시간
FADE_SEC = 0.25  # 사라지는 시간
SS = 4  # 효과 그림을 이 배로 크게 그려 줄인다 (가장자리를 부드럽게)


# ── 시간 곡선 ───────────────────────────────────────────────────


def clamp(x, lo=0.0, hi=1.0):
    return min(max(x, lo), hi)


def ease_out_back(x, k=1.70158):
    """0 → 살짝 넘쳤다가 → 1 (튀어나오기)."""
    x = clamp(x) - 1
    return 1 + (k + 1) * x ** 3 + k * x ** 2


def ease_out_cubic(x):
    return 1 - (1 - clamp(x)) ** 3


def smoothstep(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def pop(t, sec=POP_SEC):
    return ease_out_back(t / sec) if t < sec else 1.0


def text_tokens(text):
    """화면 글자: '/'로 나누면 차례로 바뀐다 (예: 3/2/1/출발!). 빈 덩어리는 빼고, 덩어리마다 TEXT_MAX자까지."""
    return [x.strip()[:TEXT_MAX] for x in str(text or "").split("/") if x.strip()][:6]


# ── 그림 조각 ───────────────────────────────────────────────────

_fonts = {}


def font(size):
    if size not in _fonts:
        _fonts[size] = ImageFont.truetype(str(FONT), size)
    return _fonts[size]


def text_image(text, size, fill=TEXT_FILL, line=TEXT_LINE):
    """굵은 테두리와 아래 그림자가 있는 글자 그림 (투명 배경, 글자 크기에 딱 맞게)."""
    f, stroke, drop = font(size), max(2, round(size * 0.09)), max(1, round(size * 0.06))
    l, t, r, b = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=f, stroke_width=stroke)
    w, h = r - l, b - t + drop
    shadow, img = Image.new("RGBA", (w, h)), Image.new("RGBA", (w, h))
    ImageDraw.Draw(shadow).text((-l, -t + drop), text, font=f, fill=(40, 20, 0, 110), stroke_width=stroke,
                                stroke_fill=(40, 20, 0, 110))
    ImageDraw.Draw(img).text((-l, -t), text, font=f, fill=fill, stroke_width=stroke, stroke_fill=line)
    return Image.alpha_composite(shadow, img)


def _star(cx, cy, r_out, r_in, n, rot=-math.pi / 2):
    return [(cx + (r_out if i % 2 == 0 else r_in) * math.cos(rot + i * math.pi / n),
             cy + (r_out if i % 2 == 0 else r_in) * math.sin(rot + i * math.pi / n)) for i in range(2 * n)]


def _outlined(mask, fill, line, width):
    """모양(mask)을 fill로 칠하고 둘레에 width 굵기 line 테두리 (모양을 여러 방향으로 밀어 겹친다)."""
    out, dark = Image.new("RGBA", mask.size), Image.new("RGBA", mask.size, line)
    for r in (width, width / 2):
        for k in range(16):
            a = 2 * math.pi * k / 16
            out.paste(dark, (round(r * math.cos(a)), round(r * math.sin(a))), mask)
    out.paste(Image.new("RGBA", mask.size, fill), (0, 0), mask)
    return out


_sprites = {}


def sprite(kind, color="#FFD84D", size=128):
    """효과 그림 하나 (투명 배경, size×size). 한 번 그려 두고 다시 쓴다."""
    key = (kind, color, size)
    if key in _sprites:
        return _sprites[key]
    s = size * SS
    mask = Image.new("L", (s, s))
    d = ImageDraw.Draw(mask)
    if kind == "sparkle":  # 4갈래 반짝임: 색 + 가운데 흰 빛, 테두리 없음
        img = Image.new("RGBA", (s, s))
        ImageDraw.Draw(img).polygon(_star(s / 2, s / 2, s * 0.48, s * 0.11, 4), fill=color)
        ImageDraw.Draw(img).polygon(_star(s / 2, s / 2, s * 0.25, s * 0.06, 4), fill="white")
    elif kind == "confetti":  # 색종이 한 장 (세로로 긴 네모)
        img = Image.new("RGBA", (s, s))
        ImageDraw.Draw(img).rounded_rectangle((s * 0.32, s * 0.15, s * 0.68, s * 0.85), s * 0.05, fill=color)
    else:
        if kind == "star":
            d.polygon(_star(s / 2, s * 0.53, s * 0.42, s * 0.18, 5), fill=255)
        elif kind == "heart":
            d.ellipse((s * 0.12, s * 0.16, s * 0.52, s * 0.56), fill=255)
            d.ellipse((s * 0.48, s * 0.16, s * 0.88, s * 0.56), fill=255)
            d.polygon([(s * 0.135, s * 0.44), (s * 0.5, s * 0.86), (s * 0.865, s * 0.44), (s * 0.5, s * 0.36)], fill=255)
        elif kind == "note":  # 8분음표
            d.ellipse((s * 0.16, s * 0.6, s * 0.52, s * 0.86), fill=255)
            d.rectangle((s * 0.44, s * 0.16, s * 0.52, s * 0.74), fill=255)
            d.polygon([(s * 0.44, s * 0.14), (s * 0.82, s * 0.32), (s * 0.8, s * 0.46), (s * 0.5, s * 0.32)], fill=255)
        else:
            raise ValueError(kind)
        img = _outlined(mask, color, TEXT_LINE, s * 0.05)
    _sprites[key] = img.resize((size, size), Image.LANCZOS)
    return _sprites[key]


def paste(canvas, img, cx, cy, scale=1.0, alpha=1.0, angle=0.0, sy=None):
    """img를 (cx, cy) 가운데에 크기·투명도·회전을 바꿔 얹는다. 화면 밖으로 나간 부분은 자른다.
    sy: 세로 크기 비율을 따로 (색종이가 뒤집히는 모습)."""
    w, h = round(img.width * scale), round(img.height * (scale if sy is None else sy))
    if w < 2 or h < 1 or alpha <= 0.01:
        return
    if (w, h) != img.size:
        img = img.resize((w, h), Image.BILINEAR)
    if angle:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True)
    if alpha < 0.99:
        img = img.copy()
        img.putalpha(img.getchannel("A").point(lambda a: round(a * alpha)))
    x, y = round(cx - img.width / 2), round(cy - img.height / 2)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + img.width, canvas.width), min(y + img.height, canvas.height)
    if x0 < x1 and y0 < y1:
        canvas.alpha_composite(img, (x0, y0), (x0 - x, y0 - y, x1 - x, y1 - y))


# ── 씬 하나의 그래픽 ────────────────────────────────────────────


class SceneLayer:
    """씬 하나 길이의 그래픽. spec (pipeline.fx_spec):
    frames·fps·size [w, h], text (화면 글자, '/'로 나누면 차례로), effect (EFFECTS), area (효과를 둘 캐릭터 자리 [x0, y0, x1, y1],
    화면 좌표, 없으면 가운데), trans_in (이 씬으로 들어올 때 전환), trans_out (다음 씬으로 넘어갈 때 전환), seed."""

    def __init__(self, spec):
        self.n, self.fps = spec["frames"], spec["fps"]
        self.size = w, h = tuple(spec["size"])
        self.T = self.n / self.fps
        self.tokens = text_tokens(spec.get("text"))
        self.effect = spec.get("effect") if spec.get("effect") in EFFECTS else "none"
        self.trans_in = spec.get("trans_in") if spec.get("trans_in") in TRANSITIONS else "cut"
        self.trans_out = spec.get("trans_out") if spec.get("trans_out") in TRANSITIONS else "cut"
        self.rng = random.Random(spec.get("seed", 0))
        x0, y0, x1, y1 = spec.get("area") or (w * 0.3, h * 0.25, w * 0.7, h * 0.9)
        self.area = (clamp(x0, 0, w), clamp(y0, 0, h), clamp(x1, 0, w), clamp(y1, 0, h))
        half = TRANS_SEC / 2
        # 글자·효과가 보이는 시간: 전환이 화면을 덮는 동안은 뺀다
        self.a = (half if self.trans_in != "cut" else 0) + 0.05
        self.b = self.T - (half if self.trans_out != "cut" else 0)
        self._grid, self._text_cache = None, {}
        self._items = self._make_items()

    # 효과마다 위치·속도 같은 값을 미리 뽑는다 (seed가 같으면 언제 그려도 같다)
    def _make_items(self):
        r, (w, h), (x0, y0, x1, y1) = self.rng, self.size, self.area
        aw, ah = x1 - x0, y1 - y0
        k = h / 1080
        e = self.effect
        if e == "sparkles":
            return [dict(x=r.uniform(x0 - aw * 0.2, x1 + aw * 0.2), y=r.uniform(y0 - ah * 0.15, y1 - ah * 0.1),
                         s=r.uniform(90, 150) * k / 128, ph=r.random(), c=r.choice(["#FFD84D", "#FFE98A", "#FFC83D"]))
                    for _ in range(10)]
        if e in ("hearts", "notes"):
            n = 7
            return [dict(x=r.uniform(x0 - aw * 0.15, x1 + aw * 0.15), ph=j / n, sw=r.random(), s=r.uniform(80, 115) * k / 128,
                         c="#FF6F91" if e == "hearts" and j % 2 else "#FF9EB5" if e == "hearts" else COLORS[j % len(COLORS)])
                    for j in range(n)]
        if e == "stars":
            return [dict(c=COLORS[j % len(COLORS)], s=r.uniform(75, 100) * k / 128) for j in range(8)]
        if e == "confetti":
            return [dict(x=r.uniform(0, w), y=r.uniform(-1.2 * h, -0.02 * h), v=r.uniform(0.25, 0.45) * h,
                         ph=r.random(), rot=r.uniform(-300, 300), flip=r.uniform(0.8, 1.6), s=r.uniform(75, 105) * k / 128,
                         c=COLORS[j % len(COLORS)]) for j in range(90)]
        if e in ("question", "exclamation"):
            mark, fill = ("?", "#FFFFFF") if e == "question" else ("!", "#FF6B3D")
            big = text_image(mark, round(170 * k), fill=fill)
            cy = max(y0 - big.height * 0.35, big.height * 0.6)
            out = [dict(img=big, x=min(x1 - aw * 0.1, w - big.width), y=cy, delay=0.0)]
            if e == "question":  # 작은 물음표 하나 더 (조금 늦게)
                out.append(dict(img=text_image(mark, round(110 * k), fill=fill), x=max(x0 + aw * 0.15, big.width), y=cy + 20 * k,
                                delay=0.25))
            return out
        return []

    def frame(self, i):
        """i번째 프레임 (RGBA). 아무것도 없으면 None."""
        t, (w, h) = i / self.fps, self.size
        canvas = None

        def cv():
            nonlocal canvas
            if canvas is None:
                canvas = Image.new("RGBA", (w, h))
            return canvas

        if self.a <= t <= self.b:
            alpha = clamp(min((t - self.a) / FADE_SEC, (self.b - t) / FADE_SEC))
            if self.effect != "none" and alpha > 0:
                self._effect(cv(), t - self.a, alpha)
            if self.tokens:
                self._text(cv(), t)
        cover, kind, entering = self._transition_at(t)
        if cover > 0:
            self._transition(cv(), kind, cover, entering)
        return canvas

    def _text(self, canvas, t):
        w, h = self.size
        slot = (self.b - 0.05 - self.a) / len(self.tokens)
        k = min(int((t - self.a) / slot), len(self.tokens) - 1) if slot > 0 else 0
        local = t - self.a - k * slot
        img = self._text_img(self.tokens[k])
        last = k == len(self.tokens) - 1
        alpha = clamp((self.b - t) / FADE_SEC) if last else 1.0
        paste(canvas, img, w / 2, h * TEXT_Y, scale=pop(local), alpha=alpha)

    def _text_img(self, token):
        if token not in self._text_cache:
            w, h = self.size
            img = text_image(token, round(150 * h / 1080))
            if img.width > w * 0.85:  # 길면 줄여서 화면 안에
                img = img.resize((round(w * 0.85), round(img.height * w * 0.85 / img.width)), Image.LANCZOS)
            self._text_cache[token] = img
        return self._text_cache[token]

    def _effect(self, canvas, t, alpha):
        h, (x0, y0, x1, y1), e = self.size[1], self.area, self.effect
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        k = h / 1080
        if e == "sparkles":
            for it in self._items:
                v = math.sin(2 * math.pi * (t / 1.1 + it["ph"]))
                if v > 0:
                    paste(canvas, sprite("sparkle", it["c"]), it["x"], it["y"], scale=it["s"] * v ** 0.7, alpha=alpha,
                          angle=20 * t)
        elif e in ("hearts", "notes"):
            life, rise = 2.2, max(y1 - y0, h * 0.4) * 0.9
            for it in self._items:
                age = (t / life + it["ph"]) % 1
                a = alpha * clamp(min(age / 0.15, (1 - age) / 0.3))
                x = it["x"] + 28 * k * math.sin(2 * math.pi * (age * 1.5 + it["sw"]))
                paste(canvas, sprite("heart" if e == "hearts" else "note", it["c"]), x, y0 + (y1 - y0) * 0.35 - age * rise,
                      scale=it["s"] * (0.7 + 0.3 * age), alpha=a, angle=12 * math.sin(2 * math.pi * (age + it["sw"])))
        elif e == "stars":
            cycle, r0 = 1.2, max(x1 - x0, y1 - y0) * 0.35
            burst, tau = int(t // cycle), (t % cycle) / cycle
            for j, it in enumerate(self._items):
                ang = 2 * math.pi * j / len(self._items) + burst * 0.4
                dist = r0 + ease_out_cubic(tau) * h * 0.22
                paste(canvas, sprite("star", it["c"]), cx + dist * math.cos(ang), cy + dist * math.sin(ang) * 0.8,
                      scale=it["s"] * pop(tau * cycle, 0.25), alpha=alpha * (1 - tau ** 2), angle=140 * tau)
        elif e == "confetti":
            for it in self._items:
                y = it["y"] + it["v"] * t
                if -60 * k < y < h + 60 * k:
                    x = it["x"] + 30 * k * math.sin(2 * math.pi * (t * 0.7 + it["ph"]))
                    paste(canvas, sprite("confetti", it["c"]), x, y, scale=it["s"], alpha=alpha, angle=it["rot"] * t,
                          sy=it["s"] * max(abs(math.cos(2 * math.pi * (it["flip"] * t + it["ph"]))), 0.15))
        elif e in ("question", "exclamation"):
            for j, it in enumerate(self._items):
                local = t - it["delay"]
                if local < 0:
                    continue
                bob = 12 * k * math.sin(2 * math.pi * (local / 0.9 + j * 0.3))
                ang = 7 * math.sin(2 * math.pi * local * 2.5) if e == "exclamation" else 0
                paste(canvas, it["img"], it["x"], it["y"] + bob, scale=pop(local), alpha=alpha, angle=ang)

    def _transition_at(self, t):
        """(덮은 정도 0~1, 전환 종류, 씬 처음(걷히는 쪽)인지). 컷 순간 1: 들어올 때는 씬 처음, 넘어갈 때는 씬 끝.
        겹치는 전환(XFADE)은 그리지 않는다 (글자·효과가 비켜 있는 것만 같다)."""
        half = TRANS_SEC / 2
        if self.trans_in in COVER and t < half:
            return 1 - t / half, self.trans_in, True
        if self.trans_out in COVER and t > self.T - half:
            return 1 - (self.T - t) / half, self.trans_out, False
        return 0.0, "cut", False

    def _xy(self):
        if self._grid is None:
            w, h = self.size
            self._grid = np.mgrid[0:h, 0:w].astype(np.float32)
        return self._grid

    def _transition(self, canvas, kind, cover, entering):
        """동그랗게 닫힘은 이 씬 캐릭터 자리를 가운데로 닫히고(컷 앞) 다음 씬 캐릭터 자리에서 열린다(컷 뒤)."""
        w, h = self.size
        if kind in ("flash", "fadeblack"):
            canvas.alpha_composite(Image.new("RGBA", (w, h), (*((235, 228, 214) if kind == "flash" else (0, 0, 0)),
                                                             round(255 * smoothstep(cover)))))
        elif kind == "cloud":
            canvas.alpha_composite(cloud_image(w, h, cover))
        elif kind == "rainbow":
            canvas.alpha_composite(rainbow_image(w, h, cover, self._xy(), entering))
        elif kind == "iris":
            yy, xx = self._xy()
            x0, y0, x1, y1 = self.area
            center = ((x0 + x1) / 2, (y0 + y1) / 2)
            dist = np.hypot(xx - center[0], yy - center[1])
            far = max(math.hypot(cx - center[0], cy - center[1]) for cx in (0, w) for cy in (0, h))
            a = np.clip(dist - (1 - cover) * far * 1.02 + 1, 0, 1) * 255  # +1: 컷 순간 가운데 픽셀까지 덮는다
            rgba = np.zeros((h, w, 4), np.uint8)
            rgba[..., 3] = a.astype(np.uint8)
            canvas.alpha_composite(Image.fromarray(rgba, "RGBA"))


def _puffs(w, h, seed=7):
    """구름 덩어리 자리: 화면을 격자로 나눠 칸마다 하나씩 (조금씩 흔들어). 다 커지면 화면을 빈틈없이 덮는다
    (칸 간격 g, 흔들림 ±0.25g → 어느 점이든 가장 가까운 덩어리 중심까지 1.06g 이하 < 가장 작은 반지름 1.1g)."""
    r, g = random.Random(seed), h * 0.18
    out = []
    for i in range(-1, math.ceil(w / g) + 1):
        for j in range(-1, math.ceil(h / g) + 1):
            x, y = (i + 0.5 + r.uniform(-0.25, 0.25)) * g, (j + 0.5 + r.uniform(-0.25, 0.25)) * g
            d = math.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) / math.sqrt(2)  # 가운데 0 → 모서리 1
            out.append((x, y, g * (1.1 + 0.3 * r.random()), 0.45 * clamp(d)))
    return out


_puff_cache = {}


def cloud_image(w, h, cover):
    """구름 펑: 화면 가운데에서 구름 덩어리들이 부풀어 cover=1이면 화면을 다 덮는다. 덩어리마다 연한 그림자 위에 흰 구름."""
    puffs = _puff_cache.setdefault((w, h), _puffs(w, h))
    img = Image.new("RGBA", (w, h))
    d = ImageDraw.Draw(img)
    sizes = [(x, y, rmax * ease_out_cubic((cover - delay) / (1 - delay))) for x, y, rmax, delay in puffs]
    for x, y, r in sizes:
        if r > 1:
            d.ellipse((x - r, y - r, x + r, y + r), fill=(214, 226, 240, 255))
    for x, y, r in sizes:
        if r > 1:
            r2 = r * 0.86
            d.ellipse((x - r2, y - 0.1 * r - r2, x + r2, y - 0.1 * r + r2), fill=(255, 255, 255, 255))
    return img


def rainbow_image(w, h, cover, grid, entering):
    """무지개 쓸기: 비스듬한 무지개 띠가 왼쪽에서 오른쪽으로 화면을 덮고(컷 앞), 같은 방향으로 걷힌다(컷 뒤)."""
    yy, xx = grid
    s = xx + 0.5 * yy
    total = w + 0.5 * h
    band = (s // (w * 0.06)).astype(np.int32) % len(RAINBOW)
    colors = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in RAINBOW], np.uint8)
    edge = (1 - cover) * total if entering else cover * total
    a = np.clip(s - edge + 1, 0, 1) if entering else np.clip(edge - s, 0, 1)  # +1: 컷 순간 왼쪽 위 끝 픽셀까지 덮는다
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[..., :3] = colors[band]
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


# ── 타이틀 ──────────────────────────────────────────────────────


class TitleLayer:
    """영상 처음에 얹는 타이틀 그림. 투명 배경 그림(글자 로고 등)은 화면 위쪽 가운데에 튀어나오듯, 꽉 찬 그림은 화면 크기로
    서서히 나타난다. 끝에 서서히 사라진다."""

    def __init__(self, image, frames, fps, size):
        self.n, self.fps, self.size = frames, fps, size
        w, h = size
        img = Image.open(image).convert("RGBA")
        self.opaque = img.getchannel("A").getextrema()[0] >= 250
        box = (w, h) if self.opaque else (w * 0.8, h * 0.55)
        ratio = min(box[0] / img.width, box[1] / img.height)
        self.img = img.resize((max(1, round(img.width * ratio)), max(1, round(img.height * ratio))), Image.LANCZOS)
        self.center = (w / 2, h / 2) if self.opaque else (w / 2, h * 0.42)

    def frame(self, i):
        t, T = i / self.fps, self.n / self.fps
        canvas = Image.new("RGBA", self.size)
        out = clamp((T - t) / 0.5)
        if self.opaque:
            paste(canvas, self.img, *self.center, alpha=min(clamp(t / 0.4), out))
        else:
            paste(canvas, self.img, *self.center, scale=pop(t, 0.5), alpha=out)
        return canvas


# ── 투명 영상으로 쓰기 ──────────────────────────────────────────


def render(layer, out):
    """layer(frame(i) → RGBA 또는 None)를 투명 영상(.mov, qtrle 무손실)으로 쓴다. 다 쓰고 나서 이름을 바꾼다."""
    w, h = layer.size
    part = out.with_name(out.stem + ".part.mov")
    proc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
                             "-r", str(layer.fps), "-i", "-", "-c:v", "qtrle", "-pix_fmt", "argb", str(part)],
                            stdin=subprocess.PIPE)
    blank = bytes(w * h * 4)
    try:
        for i in range(layer.n):
            img = layer.frame(i)
            proc.stdin.write(blank if img is None else img.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"그래픽 영상을 쓰지 못했습니다: {out.name}")
    part.rename(out)
    return out


def timing(spec):
    """씬 그래픽의 시간표 (효과음을 맞추려고): {"a": 글자·효과가 나타나는 초, "tokens": [(글자 덩어리가 튀어나오는 초, 글자)],
    "trans_in", "trans_out"} (씬 안 시간). SceneLayer와 같은 규칙."""
    half = TRANS_SEC / 2
    trans_in = spec.get("trans_in") if spec.get("trans_in") in TRANSITIONS else "cut"
    trans_out = spec.get("trans_out") if spec.get("trans_out") in TRANSITIONS else "cut"
    total = spec["frames"] / spec["fps"]
    a = (half if trans_in != "cut" else 0) + 0.05
    b = total - (half if trans_out != "cut" else 0)
    toks = text_tokens(spec.get("text"))
    slot = (b - 0.05 - a) / len(toks) if toks else 0
    return {"a": a, "tokens": [(a + k * slot, t) for k, t in enumerate(toks)], "trans_in": trans_in, "trans_out": trans_out,
            "effect": spec.get("effect") if spec.get("effect") in EFFECTS else "none"}


def needed(spec):
    """그릴 것이 있는지 (없으면 그 씬은 그래픽 영상을 만들지 않는다). 겹치는 전환만 있으면 그릴 것이 없다."""
    return bool(text_tokens(spec.get("text")) or spec.get("effect", "none") != "none"
                or spec.get("trans_in") in COVER or spec.get("trans_out") in COVER)
