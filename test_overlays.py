"""overlays.py(화면 글자·효과·전환·타이틀) 확인. 모델 없이 돈다. 실행: .venv/bin/python test_overlays.py"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import overlays as o

W, H = 640, 360


def layer(**kw):
    return o.SceneLayer({"frames": 48, "fps": 24, "size": [W, H], "seed": 1, **kw})


def alpha(img):
    return np.asarray(img)[..., 3] if img is not None else np.zeros((H, W), np.uint8)


# 시간 곡선: 튀어나오기는 0에서 시작해 살짝 넘쳤다가 1
assert abs(o.pop(0)) < 1e-9 and o.pop(o.POP_SEC) == 1 and max(o.pop(x / 100) for x in range(40)) > 1.05
# 화면 글자: '/'로 나누면 차례로, 빈 덩어리는 빼고, 덩어리마다 TEXT_MAX자까지
assert o.text_tokens("3/2/ /1/출발!") == ["3", "2", "1", "출발!"] and o.text_tokens("") == [] and o.text_tokens(None) == []
assert o.text_tokens("가" * 20) == ["가" * o.TEXT_MAX]

# 그릴 것이 없으면 프레임이 None, 그래픽 영상도 만들지 않는다
assert layer(effect="none").frame(10) is None and not o.needed({"effect": "none", "trans_in": "cut"})
assert o.needed({"text": "짠"}) and o.needed({"effect": "hearts"}) and o.needed({"trans_out": "cloud"})
# 틀린 값은 없음으로
assert layer(effect="boom", trans_in="wipe").frame(10) is None

# 글자: 화면 위쪽 가운데에 나온다. 차례로 바뀌는 글자는 시간마다 다른 그림
L = layer(text="3/2/1")
a = alpha(L.frame(4))
ys, xs = np.nonzero(a)
assert len(xs) and abs(xs.mean() - W / 2) < W * 0.05 and ys.mean() < H * 0.35
assert not np.array_equal(alpha(L.frame(4)), alpha(L.frame(24)))
# 긴 글자는 화면 안으로 줄인다
assert o.text_image("가나다라마바사아자차", 150).width > W and np.nonzero(alpha(layer(text="가나다라마바사아자차").frame(20)))[1].max() < W

# 효과마다 무언가 그려지고, 같은 seed면 언제 그려도 같다
for e in o.EFFECTS:
    if e != "none":
        assert alpha(layer(effect=e, area=[200, 100, 440, 340]).frame(20)).any(), e
assert np.array_equal(alpha(layer(effect="confetti").frame(30)), alpha(layer(effect="confetti").frame(30)))

# 덮는 전환: 컷 순간(들어오는 씬 첫 프레임)은 화면을 빈틈없이 덮고, 전환이 끝나면 아무것도 없다. 넘어가는 씬 끝도 거의 덮는다
assert o.COVER == {"flash", "fadeblack", "cloud", "rainbow", "iris"} and set(o.XFADE) | o.COVER | {"cut"} == set(o.TRANSITIONS)
for tr in o.COVER:
    a0 = alpha(layer(trans_in=tr).frame(0))
    assert a0.min() == 255, (tr, a0.min())
    assert layer(trans_in=tr).frame(round(o.TRANS_SEC / 2 * 24) + 1) is None, tr
    assert (alpha(layer(trans_out=tr).frame(47)) > 0).mean() > 0.8, tr
# 전환이 덮는 동안은 글자를 띄우지 않는다
L = layer(text="짠", trans_in="flash")
assert L.a >= o.TRANS_SEC / 2
# 겹치는 전환(합성 때 xfade): 그리지 않는다. 그것만 있으면 그래픽 영상도 없고, 글자·효과는 겹치는 동안 비켜 있다
for tr in o.XFADE:
    assert layer(trans_in=tr).frame(0) is None and layer(trans_out=tr).frame(47) is None, tr
    assert not o.needed({"trans_in": tr, "trans_out": tr}), tr
L = layer(text="짠", trans_in="push_left", trans_out="fade")
assert L.a >= o.TRANS_SEC / 2 and L.b == 2 - o.TRANS_SEC / 2 and L.frame(0) is None and L.frame(20) is not None

# 타이틀: 투명 배경 그림은 위쪽 가운데에 튀어나오고, 끝에 사라진다. 꽉 찬 그림은 화면 크기로
d = Path(tempfile.mkdtemp())
logo = Image.new("RGBA", (400, 100))
logo.paste((255, 0, 0, 255), (0, 0, 400, 100))
logo.putpixel((0, 0), (0, 0, 0, 0))
logo.save(d / "t.png")
T = o.TitleLayer(d / "t.png", 48, 24, (W, H))
assert not T.opaque and T.img.width <= W * 0.8
assert alpha(T.frame(0)).max() == 0 and alpha(T.frame(20)).any() and alpha(T.frame(47)).max() < 60
Image.new("RGB", (1280, 720), "blue").save(d / "full.png")
F = o.TitleLayer(d / "full.png", 48, 24, (W, H))
assert F.opaque and F.img.size == (W, H) and alpha(F.frame(20)).min() == 255

# 투명 영상으로 쓰기: 프레임 수·크기 그대로, 투명도가 남는다 (Mac 설치에는 ffprobe가 없어 ffmpeg로 풀어 본다)
out = o.render(layer(text="짠", trans_in="cloud"), d / "fx.mov")
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgba", "-"], capture_output=True,
                     check=True).stdout
frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 4)
assert len(frames) == 48 and not (d / "fx.part.mov").exists()
assert frames[0, ..., 3].min() == 255  # 컷 순간: 구름이 다 덮음
assert 0 < frames[47, ..., 3].max() < 60 and frames[47, 0, 0, 3] == 0  # 마지막 프레임: 글자가 거의 사라지고 나머지는 투명

print("ok")
