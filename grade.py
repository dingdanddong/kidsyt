"""생성 영상 후보정: 키프레임에 맞춘다. 합성할 영상이면 1080p로 키운다(--up, Real-ESRGAN).

영상 모델(Wan 2.2 5B + FastWan 가속)은 첫 프레임만 키프레임과 같고, 1초 안에 어두워지고 대비·채도가 올라 점토 인형처럼 진해진다.
주원인은 가속 LoRA 세기다 (1.0에서 대비 ×1.85, 0.8 + 4단계에서 ×1.71 · ×1.51, docs/keyframe-video-gap.md). 정식 20스텝은 색은
남지만 4.4배 걸리고 움직임이 줄어, 남은 색은 합성 때 여기서 되돌린다.
예전에는 참고 영상(Veo로 만든 퐁퐁이)의 값으로 고정해서(조명 ×0.92, 번짐 25%) 키프레임보다 더 어둡고(−16) 흐렸다.

순서 (Lab: L 0~100, a·b 색):
 1. 프레임마다 Lab 평균·표준편차를 재고 시간으로 부드럽게 한다 (smooth 프레임, 한 프레임만 튀어 깜빡이지 않게)
 2. 목표: 시작 그림(키프레임) → 끝 그림(다음 씬 키프레임, FLF로 끝을 고정한 씬) 통계를 시간에 따라 섞은 값.
    끝 그림이 없으면 내내 시작 그림
 3. 밝기: 평균을 목표 쪽으로 옮기고(최대 L_shift) 밝고 어두운 폭을 목표 비율로(L_gain 범위), strength만큼
 4. 색: a·b 평균을 목표 쪽으로 옮기고(최대 ab_shift) 색 퍼짐(채도)을 목표 비율로(ab_gain 범위), strength만큼
 5. 하이라이트 어깨: shoulder[0]을 넘는 밝기는 shoulder[1]에 점점 가까워진다 (흰색으로 날아가지 않게 = 눈부심)
 6. 어두운 쪽: 영상의 가장 어두운 2% 밝기를 키프레임 값으로 옮기고, 그보다 DARK_KNEE 위까지 이어 붙인다. 영상은 키프레임의
    부드러운 갈색 선(밝기 35 안팎)을 거의 검정(8)으로 짙게 만드는데, 3의 대비만 줄이면 진짜 검정 선이 회색으로 뜬다
첫 프레임은 키프레임과 같아 거의 그대로고, 화면 전체의 통계만 맞추므로 캐릭터 하나만 바뀐 색(검은 충치괴물이 남색으로)은 못 고친다.
--up: 후보정한 프레임을 Real-ESRGAN realesr-animevideov3(BSD-3, 4배)로 키운 뒤 높이 UP_H로 줄인다. lanczos + cas보다 선이 단단하다
(키프레임보다 날카롭다는 것을 알고 고름). 4:4:4로 써서 색 경계를 지킨다 (최종은 어차피 4:2:0이지만 경계 오차 −11%).

--blur <영역.npz> <세기>: 캐릭터 영역(조금 넓혀서) 밖을 모든 프레임에서 흐린다 (동화 미디엄·클로즈업의 배경, 세기는 원본 영상 크기
기준 픽셀이라 키운 만큼 키운다). 확대 뒤에 흐려야 확대 모델이 흐린 배경을 다시 날카롭게 하지 않는다.

실행: python grade.py <원본 영상> <결과 영상> [시작 그림] [끝 그림] [--up] [--blur 영역.npz 세기]  (pipeline.grade_clips가 씬마다 따로 띄운다)
"""

import hashlib
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

GRADE = {"strength": 1.0, "L_gain": (0.5, 1.4), "L_shift": 15.0, "ab_gain": (0.6, 1.3), "ab_shift": 8.0, "smooth": 3.0,
         "shoulder": (92.0, 100.0)}
# 3: 대비 한도 0.7 → 0.5 (씬 12개 중 10개가 0.7에 걸려 대비 +13%가 남았다) + 어두운 쪽 맞추기 + 4:4:4
# 4: 확대 뒤 넓은 면의 색을 확대 전으로 (모델이 평균 +3, 밝은 면은 최대 +8 밝고 초록 쪽으로 밀었다)
# 5: 어두운 쪽 맞추기 경계 (최소 폭 10, 기울기 0.5~3, 켜짐/꺼짐 없음)
# 6: 후보정 파일을 BT.709로 쓰고 표시 (한 프로젝트 안에서 예전 파일과 섞여 색이 튀지 않게 모두 다시 만든다)
VERSION = 6  # 계산이 바뀌면 올린다 (예전 후보정 파일을 다시 만든다). 2: 참고 영상 값 고정 → 키프레임에 맞추기
DARK_KNEE = 20.0  # 어두운 쪽 맞추기를 이어 붙이는 폭 (키프레임 어두운 밝기 + 이만큼, 최대 60)
DARK_BAND = 10.0  # od(영상 어두운 쪽)에서 이어 붙이는 끝까지 최소 폭. 예전엔 od가 knee에 붙으면 절벽, 넘으면 통째로 꺼졌다 (한 프레임 튐)
UP_H = 1080  # --up: 키운 뒤 높이 (1280×704 → 1964×1080, 합성이 양옆을 잘라 1920×1080)
ESRGAN = ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
          "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d")
ESRGAN_PATH = Path.home() / ".cache/kidsyt/realesr-animevideov3.pth"
BATCH = 16  # 통계를 잴 때 한 번에 계산하는 프레임 수 (메모리)
STEP = 4  # 통계는 가로세로 4px마다 잰다

_M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
_MI = np.linalg.inv(_M).astype(np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)


def to_lab(rgb):
    c = rgb.astype(np.float32) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = (c @ _M.T) / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def from_lab(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > 0.2069, f ** 3, (f - 16 / 116) / 7.787) * _WHITE
    c = np.clip(xyz @ _MI.T, 0, 1)
    c = np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)
    return (np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8)


def stats(lab):
    """[..., H, W, 3] Lab → (평균 [..., 3], 표준편차 [..., 3])."""
    return lab.mean((-3, -2)), np.maximum(lab.std((-3, -2)), 1e-3)


def dark_level(L):
    """가장 어두운 2% 밝기의 평균 (어두운 선·그림자가 얼마나 짙은지)."""
    q = np.percentile(L, 2)
    return float(L[L <= q].mean())


def image_lab(path, w, h):
    return to_lab(np.asarray(Image.open(path).convert("RGB").resize((w, h)))[::STEP, ::STEP])


def image_stats(path, w, h):
    return stats(image_lab(path, w, h))


def frame_stats(frames, smooth):
    """프레임마다 Lab 평균·표준편차 [N, 3], 시간으로 부드럽게."""
    m, s = zip(*(stats(to_lab(frames[i:i + BATCH, ::STEP, ::STEP])) for i in range(0, len(frames), BATCH)))
    return tuple(gaussian_filter1d(np.concatenate(x), smooth, axis=0, mode="nearest") for x in (m, s))


def shoulder(L, knee, white):
    return np.where(L > knee, knee + (white - knee) * (1 - np.exp(-np.maximum(L - knee, 0) / (white - knee))), L)


def grade_frames(frames, start=None, end=None, g=GRADE, dark=None):
    """frames [N, H, W, 3] uint8 → 후보정한 프레임. start·end: 시작·끝 그림의 stats (start가 없으면 어깨만, end가 없으면 내내 start).
    dark: (시작, 끝) 그림의 dark_level. 있으면 영상의 어두운 쪽을 그 값으로 맞춘다 (6)."""
    n, k = len(frames), g["strength"]
    m, s = frame_stats(frames, g["smooth"])
    if start is None:
        mt, st = m, s
    else:
        t = np.linspace(0, 1, n)[:, None]
        (m0, s0), (m1, s1) = start, end or start
        mt, st = m0 + (m1 - m0) * t, s0 + (s1 - s0) * t
    lg = 1 + (np.clip(st[:, 0] / s[:, 0], *g["L_gain"]) - 1) * k
    ls = np.clip(mt[:, 0] - m[:, 0], -g["L_shift"], g["L_shift"]) * k
    cg = 1 + (np.clip(np.hypot(st[:, 1], st[:, 2]) / np.hypot(s[:, 1], s[:, 2]), *g["ab_gain"]) - 1) * k
    cs = np.clip(mt[:, 1:] - m[:, 1:], -g["ab_shift"], g["ab_shift"]) * k
    if dark:  # 프레임마다 3을 거친 뒤의 어두운 쪽 밝기 (시간으로 부드럽게) → 목표(시작 → 끝 그림)
        raw = np.array([dark_level(to_lab(f[::STEP, ::STEP])[..., 0]) for f in frames])
        od = gaussian_filter1d((raw - m[:, 0]) * lg + m[:, 0] + ls, g["smooth"], mode="nearest")
        kd = np.linspace(dark[0], dark[1], n)
    out = np.empty_like(frames)
    for i in range(n):
        lab = to_lab(frames[i])
        L = shoulder((lab[..., 0] - m[i, 0]) * lg[i] + m[i, 0] + ls[i], *g["shoulder"])
        if dark:  # od 아래는 통째로 옮기고, od~top은 직선으로 이어 붙인다 (top 위는 그대로)
            top = max(min(kd[i] + DARK_KNEE, 60.0), od[i] + DARK_BAND)  # 폭이 좁으면 절벽 (od가 knee에 붙으면 기울기 수십 배)
            w = top - od[i]
            shift = float(np.clip(kd[i] - od[i], -2 * w, w / 2))  # 기울기 0.5~3: 밝게 많이 옮기면 중간 밝기가 눌린다
            L = np.where(L < od[i], L + shift, np.where(L < top, L + shift * (top - L) / w, L))
        lab[..., 0] = L
        lab[..., 1:] = (lab[..., 1:] - m[i, 1:]) * cg[i] + m[i, 1:] + cs[i]
        out[i] = from_lab(lab)
    return out


def esrgan():
    """Real-ESRGAN realesr-animevideov3 (SRVGGNetCompact: 합성곱 18개 + PReLU, 4배). 처음 쓸 때 받아 해시를 확인한다."""
    import torch
    from torch import nn

    if not ESRGAN_PATH.exists():
        ESRGAN_PATH.parent.mkdir(parents=True, exist_ok=True)
        part = ESRGAN_PATH.with_suffix(f".{os.getpid()}.part")  # 프로세스마다 따로 받는다 (후보정을 동시에 띄운 첫 실행)
        urllib.request.urlretrieve(ESRGAN[0], part)
        if hashlib.sha256(part.read_bytes()).hexdigest() != ESRGAN[1]:
            part.unlink()
            raise RuntimeError("확대 모델 파일의 해시가 맞지 않습니다")
        part.replace(ESRGAN_PATH)
    layers = [nn.Conv2d(3, 64, 3, 1, 1), nn.PReLU(64)]
    for _ in range(16):
        layers += [nn.Conv2d(64, 64, 3, 1, 1), nn.PReLU(64)]
    body = nn.ModuleList(layers + [nn.Conv2d(64, 48, 3, 1, 1)])
    body.load_state_dict({k.removeprefix("body."): v for k, v in
                          torch.load(ESRGAN_PATH, map_location="cpu", weights_only=True)["params"].items()})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return body.eval().to(dev), dev


def upscale(frames, out_h=UP_H):
    """[N, H, W, 3] uint8 → 높이 out_h (폭은 비율대로 짝수). 4배로 키운 뒤 bicubic(안티에일리어싱)으로 줄인다. 프레임당 0.1초(M5 Max).
    선·디테일만 모델 것을 쓰고, 넓은 면의 색(가우스 σ=6로 흐린 성분)은 확대 전 그림을 그냥 키운 것에 맞춘다."""
    import torch
    import torch.nn.functional as F

    body, dev = esrgan()
    h, w = frames.shape[1:3]
    out_w = round(w * out_h / h / 2) * 2
    out = np.empty((len(frames), out_h, out_w, 3), np.uint8)
    k = torch.exp(-torch.arange(-18, 19, dtype=torch.float32) ** 2 / 72).to(dev)  # 가우스 σ=6
    k /= k.sum()
    kx, ky = k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1)

    def blur(t):
        return F.conv2d(F.conv2d(F.pad(t, (18, 18, 18, 18), mode="replicate"), kx, groups=3), ky, groups=3)

    with torch.no_grad():
        for i, f in enumerate(frames):
            x = y = torch.from_numpy(f.copy()).to(dev).permute(2, 0, 1)[None].float() / 255
            for layer in body:
                y = layer(y)
            y = F.pixel_shuffle(y, 4) + F.interpolate(x, scale_factor=4, mode="nearest")
            y = F.interpolate(y.clamp(0, 1), size=(out_h, out_w), mode="bicubic", antialias=True).clamp(0, 1)
            y = (y + blur(F.interpolate(x, size=(out_h, out_w), mode="bicubic", antialias=True) - y)).clamp(0, 1)
            out[i] = (y[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    return out


def probe(path):
    """(폭, 높이, 초당 프레임) — ffmpeg -i의 영상 줄에서."""
    err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    line = next(x for x in err.splitlines() if "Video:" in x)
    w, h = map(int, re.search(r"\b(\d{2,5})x(\d{2,5})\b", line).groups())
    fps = re.search(r"([\d.]+) fps", line)
    return w, h, (fps.group(1) if fps else "24")


def read_frames(path, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def write_frames(frames, path, fps):
    """합성 전용 중간 파일. x264는 4:4:4 (VideoToolbox는 4:2:0만). BT.709로 바꾸고 표시한다: 표시가 없으면 합성이 BT.601로 읽어
    모든 씬이 원본보다 조금 어둡고 초록빛이었다 (0~255에서 약 1.5, 2026-12 측정)."""
    h, w = frames.shape[1:3]
    for enc, pix in ((["-c:v", "libx264", "-preset", "medium", "-crf", "12"], "yuv444p"),
                     (["-c:v", "h264_videotoolbox", "-b:v", "20M"], "yuv420p")):
        p = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", fps,
                            "-i", "-", "-vf", f"scale=out_color_matrix=bt709:out_range=tv,format={pix}", *enc,
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-f", "mp4", str(path)],
                           input=frames.tobytes())
        if p.returncode == 0:
            return
    raise RuntimeError(f"후보정 영상을 쓰지 못했습니다: {path}")


BLUR_GROW = 0.03  # 배경을 흐릴 때 캐릭터 영역을 화면 높이의 이만큼 넓힌다 (털·움직인 앞발까지)


def blur_background(frames, mask, radius):
    """[N, H, W, 3] uint8의 캐릭터 영역(mask, 아무 크기) 밖을 radius로 흐린다. 경계는 부드럽게."""
    from PIL import ImageFilter

    h, w = frames.shape[1:3]
    m = Image.fromarray(np.asarray(mask, np.uint8) * 255).resize((w, h), Image.NEAREST)
    a = np.asarray(m.filter(ImageFilter.MaxFilter(2 * round(BLUR_GROW * h / 2) + 1)).filter(ImageFilter.GaussianBlur(4 * h / 704)),
                   np.float32)[..., None] / 255
    out = np.empty_like(frames)
    for i, f in enumerate(frames):
        blurred = np.asarray(Image.fromarray(f).filter(ImageFilter.GaussianBlur(radius)), np.float32)
        out[i] = (f * a + blurred * (1 - a) + 0.5).astype(np.uint8)
    return out


def grade_clip(src, dst, start_image=None, end_image=None, g=GRADE, up=False, blur=None):
    """blur: (캐릭터 영역 mask, 세기) 또는 None."""
    w, h, fps = probe(src)
    frames = read_frames(src, w, h)
    labs = [image_lab(x, w, h) if x else None for x in (start_image, end_image)]
    ref = [stats(x) if x is not None else None for x in labs]
    dark = (dark_level(labs[0][..., 0]), dark_level((labs[1] if labs[1] is not None else labs[0])[..., 0])) if labs[0] is not None else None
    out, ok = grade_frames(frames, *ref, g, dark=dark), True
    if up:
        try:
            out = upscale(out)
        except (OSError, RuntimeError, ImportError) as e:  # 모델을 못 받거나 못 올려도 후보정한 영상은 쓴다 (합성이 lanczos로 키운다)
            print(f"확대 모델을 쓰지 못해 후보정만 합니다 ({src}): {type(e).__name__} {e}", file=sys.stderr)
            ok = False
    if blur is not None:
        out = blur_background(out, blur[0], blur[1] * out.shape[1] / h)
    write_frames(out, dst, fps)
    return ok


if __name__ == "__main__":
    try:
        argv = sys.argv[1:]
        blur = None
        if "--blur" in argv:
            i = argv.index("--blur")
            blur, argv = (np.load(argv[i + 1])["mask"], float(argv[i + 2])), argv[:i] + argv[i + 3:]
        args = [x for x in argv if x != "--up"]
        if not grade_clip(*(args[:2] + [x or None for x in args[2:4]]), up="--up" in sys.argv, blur=blur):
            sys.exit(3)  # 확대만 실패: pipeline이 이번에만 쓰고 다음 실행에서 다시 만든다
    except (StopIteration, AttributeError, ValueError, subprocess.CalledProcessError, RuntimeError, OSError) as e:
        sys.exit(f"후보정 실패 ({sys.argv[1]}): {type(e).__name__} {e}")  # 읽을 수 없는 영상: pipeline이 원본을 쓴다
