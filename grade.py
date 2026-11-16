"""생성 영상 후보정: 키프레임에 맞춘다.

영상 모델(Wan 2.2 5B + FastWan 3스텝)은 첫 프레임만 키프레임과 같고, 1초 안에 어두워지고(밝기 −8~−12) 대비·채도가 올라 점토
인형처럼 진해진다. 같은 시드로 가속(3스텝)만 빼고 정식 20스텝으로 만들면 색이 키프레임과 비슷하게 남아서(씬 1), 진한 색은
가속 탓으로 본다. 정식 단계는 클립당 14분(5~6배)이고 움직임이 큰 씬은 오히려 뭉개져서, 색은 합성 때 여기서 되돌린다.
예전에는 참고 영상(Veo로 만든 퐁퐁이)의 값으로 고정해서(조명 ×0.92, 번짐 25%) 키프레임보다 더 어둡고(−16) 흐렸다.

순서 (Lab: L 0~100, a·b 색):
 1. 프레임마다 Lab 평균·표준편차를 재고 시간으로 부드럽게 한다 (smooth 프레임, 한 프레임만 튀어 깜빡이지 않게)
 2. 목표: 시작 그림(키프레임) → 끝 그림(다음 씬 키프레임, FLF로 끝을 고정한 씬) 통계를 시간에 따라 섞은 값.
    끝 그림이 없으면 내내 시작 그림
 3. 밝기: 평균을 목표 쪽으로 옮기고(최대 L_shift) 밝고 어두운 폭을 목표 비율로(L_gain 범위), strength만큼
 4. 색: a·b 평균을 목표 쪽으로 옮기고(최대 ab_shift) 색 퍼짐(채도)을 목표 비율로(ab_gain 범위), strength만큼
 5. 하이라이트 어깨: shoulder[0]을 넘는 밝기는 shoulder[1]에 점점 가까워진다 (흰색으로 날아가지 않게 = 눈부심)
첫 프레임은 키프레임과 같아 거의 그대로고, 화면 전체의 통계만 맞추므로 캐릭터 하나만 바뀐 색(검은 충치괴물이 남색으로)은 못 고친다.

실행: python grade.py <원본 영상> <결과 영상> [시작 그림] [끝 그림]  (pipeline.grade_clips가 씬마다 따로 띄운다)
"""

import re
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

GRADE = {"strength": 1.0, "L_gain": (0.7, 1.4), "L_shift": 15.0, "ab_gain": (0.6, 1.3), "ab_shift": 8.0, "smooth": 3.0,
         "shoulder": (92.0, 100.0)}
VERSION = 2  # 계산이 바뀌면 올린다 (예전 후보정 파일을 다시 만든다). 2: 참고 영상 값 고정 → 키프레임에 맞추기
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


def image_stats(path, w, h):
    return stats(to_lab(np.asarray(Image.open(path).convert("RGB").resize((w, h)))[::STEP, ::STEP]))


def frame_stats(frames, smooth):
    """프레임마다 Lab 평균·표준편차 [N, 3], 시간으로 부드럽게."""
    m, s = zip(*(stats(to_lab(frames[i:i + BATCH, ::STEP, ::STEP])) for i in range(0, len(frames), BATCH)))
    return tuple(gaussian_filter1d(np.concatenate(x), smooth, axis=0, mode="nearest") for x in (m, s))


def shoulder(L, knee, white):
    return np.where(L > knee, knee + (white - knee) * (1 - np.exp(-np.maximum(L - knee, 0) / (white - knee))), L)


def grade_frames(frames, start=None, end=None, g=GRADE):
    """frames [N, H, W, 3] uint8 → 후보정한 프레임. start·end: 시작·끝 그림의 stats (start가 없으면 어깨만, end가 없으면 내내 start)."""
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
    out = np.empty_like(frames)
    for i in range(n):
        lab = to_lab(frames[i])
        lab[..., 0] = shoulder((lab[..., 0] - m[i, 0]) * lg[i] + m[i, 0] + ls[i], *g["shoulder"])
        lab[..., 1:] = (lab[..., 1:] - m[i, 1:]) * cg[i] + m[i, 1:] + cs[i]
        out[i] = from_lab(lab)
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
    h, w = frames.shape[1:3]
    for enc in (["-c:v", "libx264", "-preset", "medium", "-crf", "12"], ["-c:v", "h264_videotoolbox", "-b:v", "20M"]):
        p = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", fps,
                            "-i", "-", *enc, "-pix_fmt", "yuv420p", "-f", "mp4", str(path)], input=frames.tobytes())
        if p.returncode == 0:
            return
    raise RuntimeError(f"후보정 영상을 쓰지 못했습니다: {path}")


def grade_clip(src, dst, start_image=None, end_image=None, g=GRADE):
    w, h, fps = probe(src)
    frames = read_frames(src, w, h)
    ref = [image_stats(x, w, h) if x else None for x in (start_image, end_image)]
    write_frames(grade_frames(frames, *ref, g), dst, fps)


if __name__ == "__main__":
    try:
        grade_clip(*(sys.argv[1:3] + [x or None for x in sys.argv[3:5]]))
    except (StopIteration, AttributeError, ValueError, subprocess.CalledProcessError, RuntimeError, OSError) as e:
        sys.exit(f"후보정 실패 ({sys.argv[1]}): {type(e).__name__} {e}")  # 읽을 수 없는 영상: pipeline이 원본을 쓴다
