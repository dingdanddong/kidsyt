"""효과음: 화면 그래픽(글자·효과·전환·타이틀)이 나올 때 '뿅'·'반짝'·'슝'을 노래 밑에 작게 깐다 (유아 채널 느낌).

소리는 코드로 직접 만든다 (라이선스 걱정 없음). assets/sfx/<이름>.wav를 넣으면 그 소리를 대신 쓴다 (이름: NAMES).
pipeline.compose가 프로젝트 설정(효과음 크기)대로 노래와 섞고, 마지막에 음량을 맞춘다. 모델 없이 시험한다 (test_quality.py).
"""

import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 44100
ASSETS = Path(__file__).parent / "assets/sfx"
NAMES = ("pop", "chime", "twinkle", "whoosh", "poof", "boing", "ding", "party", "knock")
EFFECT_SFX = {"sparkles": "chime", "hearts": "pop", "stars": "twinkle", "notes": "chime", "confetti": "party",
              "question": "boing", "exclamation": "ding"}
# 겹쳐 바뀜·까맣게는 조용히 (None), 밀어내기는 '슝'
TRANS_SFX = {"flash": "chime", "cloud": "poof", "rainbow": "whoosh", "iris": "whoosh", "fade": None, "fadeblack": None,
             "push_left": "whoosh", "push_right": "whoosh", "push_up": "whoosh", "push_down": "whoosh"}
# 효과음 크기 (dB, 가장 큰 소리 0.9 기준): 기준 음량(-14 LUFS) 노래에 깔 때. 노래가 그보다 크거나 작으면 그만큼 따라간다
# (pipeline.sfx_track). 마지막 음량 맞추기에서 노래와 함께 움직이므로 노래 대비 크기는 그대로다
LEVELS = {"off": None, "small": -16.0, "normal": -10.0, "big": -5.0}


def _t(sec):
    return np.arange(int(SR * sec)) / SR


def _bell(freq, sec, decay):
    t = _t(sec)
    return (np.sin(2 * np.pi * freq * t) + 0.15 * np.sin(2 * np.pi * freq * 2.76 * t) * np.exp(-t * decay * 2.0)) * np.exp(-t * decay)


def _mix(parts, sec):
    """[(소리, 시작 초)]를 sec초 길이로 겹친다."""
    out = np.zeros(int(SR * sec), np.float32)
    for y, d in parts:
        i = int(SR * d)
        seg = y[:max(len(out) - i, 0)]
        out[i:i + len(seg)] += seg
    return out


def _noise(sec, seed, smooth):
    """부드러운 잡음 (smooth 샘플 평균으로 높은 소리를 깎는다)."""
    n = np.random.default_rng(seed).standard_normal(int(SR * sec))
    k = np.ones(smooth) / smooth
    return np.convolve(n, k, "same") * np.sqrt(smooth)


def synth(name):
    """효과음 하나 (모노 float32, -1~1). 유아 청력 보호를 위해 고주파를 부드럽게 깎는다."""
    if name == "pop":  # 뿅: 빠르게 내려가는 짧은 음
        t = _t(0.12)
        f = 720 * np.exp(-t * 14) + 220
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 28)
    elif name == "chime":  # 반짝: 따뜻한 중음 종소리 셋 (도·미·솔)
        y = _mix([(_bell(fq, 0.7, 6), d) for fq, d in ((1047, 0), (1319, 0.06), (1568, 0.12))], 0.85)
    elif name == "twinkle":  # 반짝반짝: 올라가는 따뜻한 종소리 넷
        y = _mix([(_bell(fq, 0.4, 9), d) for fq, d in ((784, 0), (1047, 0.07), (1319, 0.14), (1568, 0.21))], 0.7)
    elif name == "whoosh":  # 슝: 커졌다 작아지는 바람 소리
        t = _t(0.6)
        y = _noise(0.6, 1, 24) * np.sin(np.pi * t / 0.6) ** 2
    elif name == "poof":  # 펑: 낮은 쿵 + 부드러운 바람
        t = _t(0.45)
        y = 0.8 * _noise(0.45, 2, 60) * np.exp(-t * 9) + 0.6 * np.sin(2 * np.pi * 110 * t) * np.exp(-t * 14)
    elif name == "boing":  # 띠용: 흔들리며 올라가는 음
        t = _t(0.5)
        f = 220 + 260 * t / 0.5 + 25 * np.sin(2 * np.pi * 18 * t)
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 5)
    elif name == "ding":  # 띵: 맑은 종 하나
        y = _bell(988, 0.9, 4.5)
    elif name == "party":  # 축하: 펑 + 반짝임
        y = _mix([(synth("poof")[:int(SR * 0.15)], 0), (0.6 * synth("twinkle"), 0.08)], 0.8)
    elif name == "knock":  # 똑: 나무문 두드리는 소리 (짧은 저음 울림 + 나무 타격)
        t = _t(0.14)
        y = (0.75 * np.sin(2 * np.pi * (170 + 60 * np.exp(-t * 60)) * t) * np.exp(-t * 32)
             + 0.45 * np.sin(2 * np.pi * 430 * t) * np.exp(-t * 55)
             + 0.35 * _noise(0.14, 7, 14) * np.exp(-t * 95))
    else:
        raise ValueError(name)
    y = np.asarray(y, np.float64)
    y = np.fft.irfft(np.fft.rfft(y) / (1 + (np.fft.rfftfreq(len(y), 1 / SR) / 3200) ** 2), len(y))
    fade = min(len(y), int(SR * 0.005))
    y[:fade] *= np.linspace(0, 1, fade)
    y = np.asarray(y, np.float32)
    return y / (np.abs(y).max() + 1e-9) * 0.9


def load(name):
    """assets/sfx/<이름>.wav가 있으면 그 소리 (44.1kHz 모노로 바꿔서), 없으면 synth."""
    f = ASSETS / f"{name}.wav"
    if f.exists():
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                             capture_output=True).stdout
        if raw:
            y = np.frombuffer(raw, np.float32)
            return y / (np.abs(y).max() + 1e-9) * 0.9
    return synth(name)


def events(scenes_specs, title=False):
    """(전체 시간 초, 효과음 이름) 목록. scenes_specs: [(씬 시작 초, overlays.timing 결과)]. 전환 소리는 컷보다 조금 먼저 시작한다."""
    out = [(0.1, "chime")] if title else []
    for start, tm in scenes_specs:
        if TRANS_SFX.get(tm["trans_in"]):
            out.append((max(start - 0.15, 0), TRANS_SFX[tm["trans_in"]]))
        if tm["effect"] != "none":
            out.append((start + tm["a"], EFFECT_SFX[tm["effect"]]))
        out += [(start + t, "pop") for t, _ in tm["tokens"]]
    return sorted(out)


def render(evts, duration, path, gain_db):
    """효과음 트랙(스테레오 16비트 wav, 노래 길이)을 쓴다. gain_db: 노래 대비 크기."""
    track = np.zeros(int(SR * duration) + SR, np.float32)
    cache = {}
    for t, name in evts:
        y = cache.setdefault(name, load(name))
        i = int(t * SR)
        if i < len(track):
            seg = y[:len(track) - i]
            track[i:i + len(seg)] += seg
    track = track[:int(SR * duration)] * (10 ** (gain_db / 20))
    pcm = (np.clip(track, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.repeat(pcm[:, None], 2, 1).tobytes())
    return path
