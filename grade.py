"""생성 영상 후보정: 부드러운 인형 느낌 (부드럽게 '보통' + 조명 '낮춤'으로 고정).

영상 모델(Wan 2.2 5B + FastWan 3스텝)은 첫 프레임만 키프레임과 같고, 1초 안에 채도·대비가 오르고 밝은 곳이 하얗게 날아간다
(동화 씬1: 채도 0.25→0.42, 대비 0.20→0.28. 화면의 13~14%가 거의 흰색). 참고 영상(Veo로 만든 퐁퐁이, 부드러운 인형 느낌)의
캐릭터 머리 부분과 같은 지표가 되게 값을 찾았다 (대비·잔결·윤곽·그림자·색 편차, 아주 밝은 부분 1.4%, 가장 밝은 곳 93).

순서 (Lab: L 0~100, a·b 색):
 1. 대비: 밝기 평균은 그대로 두고, 밝고 어두운 폭만 시작 그림(키프레임) 비율 쪽으로 contrast만큼 (키프레임보다 세게는 안 한다)
 2. 조명: 밝기 × exposure (낮춤 0.92)
 3. 하이라이트 어깨: shoulder[0]을 넘는 밝기는 shoulder[1]에 점점 가까워진다 (흰색으로 날아가지 않게 = 눈부심)
 4. 진한 색 누르기: 채도 chroma[0]을 넘는 만큼만 chroma[1]배 (크림·파스텔은 그대로, 진한 주황·보라만 복숭아빛으로)
 5. 번짐: 흐린 사본을 glow[0]만큼 섞는다, 반경 glow[1]px (1280 폭 기준, 화면 폭에 비례)
모든 프레임에 같은 변환을 걸어 깜빡이지 않는다 (통계는 클립 전체에서 한 번).

실행: python grade.py <원본 영상> <결과 영상> [시작 그림]  (pipeline.grade_clips가 씬마다 따로 띄운다)
"""

import re
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

GRADE = {"contrast": 0.6, "exposure": 0.92, "shoulder": (84.0, 98.0), "chroma": (30.0, 0.4), "glow": (0.25, 4.0)}
VERSION = 1  # 계산이 바뀌면 올린다 (예전 후보정 파일을 다시 만든다)
BATCH = 8  # 한 번에 계산하는 프레임 수 (메모리)
SAMPLE = 8  # 통계를 잴 프레임 수 (첫 프레임은 키프레임과 같아서 뺀다)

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


def lab_stats(lab):
    x = lab.reshape(-1, 3)
    return x.mean(0), np.maximum(x.std(0), 1e-3)


def clip_stats(frames):
    """클립 전체에서 고르게 뽑은 프레임(첫 프레임 빼고)의 Lab 평균·표준편차."""
    idx = np.linspace(min(1, len(frames) - 1), len(frames) - 1, min(SAMPLE, len(frames))).astype(int)
    return lab_stats(to_lab(frames[idx]))


def shoulder(L, knee, white):
    return np.where(L > knee, knee + (white - knee) * (1 - np.exp(-np.maximum(L - knee, 0) / (white - knee))), L)


def grade_frames(frames, stats, ref=None, g=GRADE):
    """frames [N, H, W, 3] uint8 → 후보정한 프레임. stats: clip_stats(그 클립), ref: 시작 그림의 lab_stats (없으면 대비는 그대로)."""
    (ms, ss), w = stats, frames.shape[2]
    ratio = min(float(ref[1][0] / ss[0]), 1.0) if ref is not None else 1.0  # 키프레임보다 대비를 키우지는 않는다
    gain = 1 + (ratio - 1) * g["contrast"]
    (knee, white), (c_at, c_k), (blend, radius) = g["shoulder"], g["chroma"], g["glow"]
    sigma = radius * w / 1280
    out = np.empty_like(frames)
    for i in range(0, len(frames), BATCH):
        lab = to_lab(frames[i:i + BATCH])
        L = (ms[0] + (lab[..., 0] - ms[0]) * gain) * g["exposure"]
        lab[..., 0] = shoulder(L, knee, white)
        c = np.hypot(lab[..., 1], lab[..., 2])
        lab[..., 1:] *= (np.where(c > c_at, c_at + (c - c_at) * c_k, c) / np.maximum(c, 1e-6))[..., None]
        rgb = from_lab(lab).astype(np.float32)
        if blend:
            rgb = rgb * (1 - blend) + gaussian_filter(rgb, sigma=(0, sigma, sigma, 0)) * blend
        out[i:i + BATCH] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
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


def grade_clip(src, dst, ref_image=None, g=GRADE):
    w, h, fps = probe(src)
    frames = read_frames(src, w, h)
    ref = lab_stats(to_lab(np.asarray(Image.open(ref_image).convert("RGB").resize((w, h))))) if ref_image else None
    write_frames(grade_frames(frames, clip_stats(frames), ref, g), dst, fps)


if __name__ == "__main__":
    try:
        grade_clip(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None)
    except (StopIteration, AttributeError, ValueError, subprocess.CalledProcessError, RuntimeError, OSError) as e:
        sys.exit(f"후보정 실패 ({sys.argv[1]}): {type(e).__name__} {e}")  # 읽을 수 없는 영상: pipeline이 원본을 쓴다
