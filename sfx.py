"""효과음: 화면 그래픽(글자·효과·전환·타이틀)이 나올 때 '뿅'·'반짝'·'슝'을 노래 밑에 작게 깐다 (유아 채널 느낌).

소리는 코드로 직접 만든다 (라이선스 걱정 없음). assets/sfx/<이름>.wav를 넣으면 그 소리를 대신 쓴다 (이름: NAMES).
pipeline.compose가 프로젝트 설정(효과음 크기)대로 노래와 섞고, 마지막에 음량을 맞춘다. 모델 없이 시험한다 (test_quality.py).
"""

import re
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 44100
ASSETS = Path(__file__).parent / "assets/sfx"
NAMES = ("pop", "chime", "twinkle", "whoosh", "poof", "boing", "ding", "party", "knock", "rumble", "bubble", "fart_pop", "whistle", "siren")
# 동화 내레이션 의성어·의태어 → 효과음 이름 (처음 맞는 패턴, auto_sfx)
ONOMATOPOEIA = [
    (r"똑[,\s]*똑(?:[,\s]*똑)?|콩콩콩|쿵쿵쿵|두드[리렸]", "knock"),
    (r"딩동|띵동|땡그랑|딸랑", "ding"),
    (r"반짝반짝|초롱초롱", "twinkle"),
    (r"반짝|샤랄라", "chime"),
    (r"뿅|톡톡|뽀옹", "pop"),
    (r"띠용|통통|폴짝", "boing"),
    (r"휘익|쌩|슈웅|슝", "whoosh"),
    (r"삐빅|호루라기", "whistle"),
    (r"삐뽀삐[뽀보]|사이렌|싸이렌|앵~", "siren"),
    (r"펑|팡|뻥|쿠당탕", "poof"),
]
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
    elif name == "rumble":  # 꼬르륵: 부드러운 저음 배꼽시계 울림 (assets/sfx/rumble.wav 없을 때 대체)
        t = _t(0.75)
        f = 95 + 35 * np.sin(2 * np.pi * 6.5 * t)
        y = (0.7 * np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.3 * _noise(0.75, 11, 80)) * np.sin(np.pi * t / 0.75)
    elif name == "bubble":  # 부글부글: 올라가는 물방울 세 개 (assets/sfx/bubble.wav 없을 때 대체)
        def _bub(f0):
            bt = _t(0.16)
            return np.sin(2 * np.pi * np.cumsum(f0 * np.exp(bt * 4.5)) / SR) * np.sin(np.pi * bt / 0.16)
        y = _mix([(_bub(280), 0.0), (_bub(340), 0.14), (_bub(410), 0.28)], 0.55)
    elif name == "fart_pop":  # 뽕: 장난스러운 만화 방귀 뽕 소리 (assets/sfx/fart_pop.wav 없을 때 대체)
        t = _t(0.28)
        f = 150 * np.exp(-t * 3.5) + 65 + 22 * np.sin(2 * np.pi * 38 * t)
        y = (0.8 * np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.25 * _noise(0.28, 19, 30)) * np.exp(-t * 8)
    elif name == "whistle":  # 삐빅: 부드러운 교통 경찰 호루라기 두 번 (assets/sfx/whistle.wav 없을 때 대체)
        def _toot(sec):
            wt = _t(sec)
            return np.sin(2 * np.pi * (2150 + 60 * np.sin(2 * np.pi * 28 * wt)) * wt) * np.sin(np.pi * wt / sec) ** 0.5
        y = _mix([(_toot(0.16), 0.0), (_toot(0.32), 0.24)], 0.62)
    elif name == "siren":  # 삐뽀삐뽀: 다가오며 멈추는 부드러운 소방차 사이렌 (assets/sfx/siren.wav 없을 때 대체)
        t = _t(2.2)
        hi_lo = 660 + 220 * (0.5 + 0.5 * np.tanh(6.0 * np.sin(2 * np.pi * 1.45 * t)))
        env = np.clip(t / 0.9, 0.15, 1.0) * np.clip((2.2 - t) / 0.45, 0.0, 1.0)
        ph = 2 * np.pi * np.cumsum(hi_lo) / SR
        y = (0.75 * np.sin(ph) + 0.20 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)) * env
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


def find_onsets(pcm, sr, count=1, min_gap=0.22, earliest=False):
    """모노 파형(pcm)에서 RMS 상승 피크(어택) 최대 count개의 시각(초)을 시간순으로 돌려준다.
    earliest=True면 뚜렷한 어택 중 앞쪽(시간순) count개를 우선 고른다 (문장 앞 '똑, 똑, 똑' 싱크용)."""
    hop, win = max(1, round(sr * 0.02)), max(1, round(sr * 0.03))
    if len(pcm) < win or count <= 0:
        return []
    sq = np.asarray(pcm, np.float32) ** 2
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    idx = np.arange(0, len(pcm) - win + 1, hop)
    env = np.sqrt(np.maximum(0.0, cs[idx + win] - cs[idx]) / win)
    peak = float(env.max())
    if peak < 1e-4:
        return []
    flux = np.maximum(0.0, np.diff(env, prepend=0.0))
    score = flux * np.sqrt(env)
    gap = max(1, round(min_gap / (hop / sr)))
    picked = []
    for i in np.argsort(score)[::-1]:
        if env[i] < 0.15 * peak or score[i] <= 0:
            break
        if all(abs(int(i) - p) >= gap for p in picked):
            picked.append(int(i))
            if not earliest and len(picked) == count:
                break
    picked.sort()
    return [round(i * hop / sr, 3) for i in (picked[:count] if earliest else picked)]


def auto_sfx(text, start, end, pcm=None, sr=SR, chars=None):
    """내레이션 문장의 의성어를 찾아 씬 기준 [{"at": 초, "name": 효과음}] 목록을 만든다.
    pcm이 있으면 파형 RMS 상승 피크에 맞추고, 없으면 align.json 글자 시간(chars)이나 문장 비율로 어림한다."""
    mt = next(((m, name) for rx, name in ONOMATOPOEIA if (m := re.search(rx, text or ""))), None)
    if not mt:
        return []
    m, name = mt
    tok = m.group(0)
    count = max(len(re.findall(r"똑", tok)), 1) if "똑" in tok else 3 if tok in ("콩콩콩", "쿵쿵쿵") else 1
    if chars and len(chars) >= m.end():
        sub_c = [c for c in chars[m.start():m.end()] if "start" in c and "end" in c]
        wa, wb = (float(sub_c[0]["start"]), float(sub_c[-1]["end"])) if sub_c else (start, end)
    else:
        n = max(len(text), 1)
        wa, wb = start + (end - start) * (m.start() / n), start + (end - start) * (m.end() / n)
    if wb <= start + 0.02 or wa >= end - 0.02:
        return []
    # 쉼표 휴지가 있는 반복 의성어('똑, 똑, 똑')는 균등 배분 글자 시간보다 실제 발화가 길어 뒤쪽 탐색 여유를 넉넉히 둔다
    pa, pb = max(start, wa - 0.25), min(end, wb + max(0.35, count * 0.45))
    hits = []
    if pcm is not None and len(pcm):
        i0, i1 = max(0, round(pa * sr)), min(len(pcm), round(pb * sr))
        hits = [pa + dt for dt in find_onsets(pcm[i0:i1], sr, count=count, earliest=(count > 1 and m.start() <= 2))]
    if len(hits) < count:
        a, b = max(start, wa), min(end, wb)
        hits = [a + (b - a) * (i / max(count, 1)) for i in range(count)]
    return [{"at": round(max(t - start, 0.0), 2), "name": name} for t in hits]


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
