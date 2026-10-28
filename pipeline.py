"""어린이 노래 2D 애니메이션 파이프라인.

보컬 분리(Demucs) → 가사 정렬(WhisperX) → 씬 분할 → 기획(Ollama: 곡 전체 콘티 → 씬별 프롬프트)
→ 키프레임(ComfyUI, 새 컷마다) → 영상 생성(ComfyUI I2V, 씬당 3개) → 검수(DINOv2·깜빡임 + Qwen3-VL) → 합성(FFmpeg).

결과는 projects/<이름>/ 에 파일로 남기고, 이미 있는 파일은 건너뛴다 (중단 후 이어하기).
메모리: torch를 쓰는 단계(분리, 정렬, 수치 검수)는 별도 프로세스로 돌려 끝나면 반환된다.
Ollama 모델은 LLM 구간이 어떻게 끝나든(정상·에러·중지) 내리고 내려갈 때까지 확인한다. ComfyUI는 /free를 부른다.

실행: python pipeline.py run projects/<이름> [--until keyframes]
"""

import fcntl
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import ollama
from PIL import Image

ROOT = Path(__file__).parent
PROJECTS = ROOT / "projects"
FONTS = ROOT / "assets/fonts"  # Pretendard (OFL)
WORKFLOWS = ROOT / "workflows"  # ComfyUI에서 API 형식으로 내보낸 keyframe.json, i2v.json
LIBRARY = ROOT / "library"  # 캐릭터 저장소: 여러 프로젝트가 같이 쓰는 캐릭터·학습 이미지·LoRA (library.py)
COMFY_LORAS = ROOT.parent / "ComfyUI/models/loras"  # setup.sh가 ComfyUI를 이 폴더 옆에 설치한다
# 키프레임 후보: 컷마다 KF_VARIANTS대로 1장씩 만들어 검수하고, 모두 미달이면 KF_ROUNDS번까지 다시 만든다.
# 학습을 마친 캐릭터가 있으면 후보마다 LoRA 세기·참조 사진 조합을 달리한다 (어느 조합이 잘 되는지 화면에 남는다).
# (LoRA 세기 또는 None=LoRA 안 씀, LoRA 캐릭터의 원본 사진도 참조로 넣을지). LoRA는 한 컷에 한 캐릭터만 건다
# (여러 개를 겹치면 캐릭터끼리 섞인다). LoRA는 Base 모델로 학습해 4스텝 모델에 거는 것이라 1.0은 너무 세다.
KF_VARIANTS_LORA = [(0.6, True), (0.8, False), (None, True)]
KF_VARIANTS = [(None, True)] * 3  # 학습한 캐릭터가 없는 컷: 시드만 다르게
KF_ROUNDS = 2
KF_SIM_MIN = 0.45  # 키프레임과 등장 캐릭터 원본의 DINOv2 유사도 기준 (클립 검수 DINO_MIN과 같은 값)
COMFY = "http://127.0.0.1:8188"
COMFY_TIMEOUT_SEC = 3600  # 작업 하나가 이보다 오래 걸리면 멈춘 것으로 본다
PLAN_MODEL = "qwen3:14b"
# 생각 모드가 없는 판. 기본 qwen3-vl:8b는 think=False를 줘도 생각을 수천 자 써서, 답이 비어 실행이 멈추거나 한 번에 20분 넘게 걸렸다
VLM_MODEL = "qwen3-vl:8b-instruct"
LLM_KEEP_ALIVE = "30s"  # 실행이 강제로 끊겨 unload를 못 해도 Ollama가 이 시간 뒤에 모델을 내린다
DINO_MODEL = "facebook/dinov2-base"

W, H = 1024, 576  # 생성 해상도: 16:9, 32의 배수. Wan 2.2 5B 기본은 1280×704인데, 생성 시간을 줄이려고 낮췄다
OUT_W, OUT_H = 1920, 1080  # 최종 영상
FPS = 24
FRAME_STEP = 4  # 영상 모델의 프레임 수 규칙: Wan 4n+1 (LTX로 바꾸면 8n+1)
SCENE_MIN, SCENE_MAX = 3.0, 5.0
SEEDS = 3  # 씬당 후보 수
# 한 컷에서 앞 씬의 마지막 프레임으로 이어 붙이는 최대 씬 수. 넘으면 새 키프레임으로 다시 시작해 변형이 쌓이지 않게 한다.
# 3이었을 때 입·눈이 뭉개진 마지막 프레임을 다음 씬이 물려받아 얼굴이 점점 무섭게 바뀌어서 2로 줄였다. 그래도 쌓이면 1(씬마다 새 키프레임)
SHOT_MAX = 2
LOCATION_REF = True  # 같은 장소가 앞 컷에 나왔으면 그 키프레임을 배경 참조로 함께 넣는다. 캐릭터가 겹쳐 그려지면 False로
CLIP_SEC = 85  # 클립 하나 생성 시간 실측 (M5 Max, FastWan 4스텝, 1024×576). 화면의 예상 시간 안내용

# 검수 기준값. 샘플 몇 곡을 돌려 화면에 나오는 점수를 보고 정한다.
DINO_MIN = 0.45  # 캐릭터 원본과 프레임 유사도(가장 낮은 프레임 기준) 이상
FLICKER_MAX = 4.0  # 프레임 간 변화량 최대치 / 중앙값 이하 (깜빡임·급변)
VLM_TOP = 2  # 수치 통과 후보 중 VLM에 보낼 개수
VLM_FRAMES = 6  # 클립에서 VLM에 보여 줄 프레임 수 (같은 간격, 첫·마지막 포함)
VLM_TRIES = 3  # VLM 답이 비거나 형식이 틀리면 다시 묻는 횟수. 끝내 못 읽으면 미달로 본다


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))


def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


RUN_START = ("== 전체 실행합니다", "== 키프레임까지 실행합니다")  # 화면 로그는 마지막으로 이 줄로 시작하는 곳부터 보여준다


def working(proj, scene=None, stage=None):
    """지금 만드는 씬과 단계를 current.json에 적는다 (화면의 씬별 진행 표시용). 인자 없이 부르면 지운다."""
    if scene is None:
        (proj / "current.json").unlink(missing_ok=True)
    else:
        _save(proj / "current.json", {"scene": scene, "stage": stage})


def _ffmpeg(*args, cwd=None):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True, cwd=cwd)


def _sub(stage, proj):
    """torch를 쓰는 단계는 별도 프로세스로 돌린다. 끝나면 메모리가 운영체제로 돌아간다."""
    subprocess.run([sys.executable, __file__, stage, str(proj)], check=True)


def song(proj):
    return next(proj.glob("song.*"))


def scene_dir(proj, i):
    return proj / "scenes" / f"{i:03d}"


def scene_frames(s):
    """씬 경계를 전체 타임라인의 프레임 번호로 반올림해서, 씬이 많아도 오디오와 어긋나지 않는다."""
    return round(s["end"] * FPS) - round(s["start"] * FPS)


def gen_frames(n):
    """영상 모델이 받는 프레임 수(FRAME_STEP·k+1) 중 n 이상인 가장 작은 값."""
    return FRAME_STEP * math.ceil((n - 1) / FRAME_STEP) + 1


# ── 1. 보컬 분리 ─────────────────────────────────────────────────


def separate(proj):
    out = proj / "demucs"
    subprocess.run(
        [sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs", "-o", str(out), str(song(proj))],
        check=True,
    )
    shutil.move(next(out.glob("htdemucs/*/vocals.wav")), proj / "vocals.wav")
    shutil.rmtree(out)


# ── 2. 가사 정렬 ─────────────────────────────────────────────────


def lyric_lines(proj):
    return [line.strip() for line in (proj / "lyrics.txt").read_text().splitlines() if line.strip()]


def align(proj):
    """받아쓰기가 아니라, 가진 가사를 보컬 트랙에 강제 정렬해 글자(음절)마다 시간을 붙인다."""
    import whisperx

    lines = lyric_lines(proj)
    audio = whisperx.load_audio(str(proj / "vocals.wav"))
    duration = len(audio) / whisperx.audio.SAMPLE_RATE
    model, meta = whisperx.load_align_model("ko", "cpu")
    # 가사 전체를 한 구간으로 정렬한다. 줄별 대략적인 시간이 없어서다.
    # ponytail: 3분 곡 약 23초·최대 9GB (길이 제곱으로 늘어남). 5분 넘는 곡에서 메모리가 모자라면 구간을 나눠 정렬
    res = whisperx.align(
        [{"start": 0.0, "end": duration, "text": " ".join(lines)}],
        model, meta, audio, "cpu", return_char_alignments=True,
    )
    timed = iter(c for seg in res["segments"] for c in seg["chars"] if c["char"].strip())
    out, last = [], 0.0
    for text in lines:
        chars = []
        for ch in text:
            if not ch.strip():
                chars.append({"char": ch})
                continue
            c = next(timed)
            assert c["char"] == ch, f"정렬 결과의 글자 순서가 가사와 다릅니다: {c['char']!r} != {ch!r}"
            # 정렬 못 한 글자(숫자·기호 등)는 앞 글자 끝에 붙인다
            start, end = c.get("start", last), c.get("end", last)
            chars.append({"char": ch, "start": start, "end": end})
            last = end
        timed_chars = [c for c in chars if "start" in c]
        out.append({"text": text, "start": timed_chars[0]["start"], "end": timed_chars[-1]["end"], "chars": chars})
    _save(proj / "align.json", {"duration": duration, "lines": out})


# ── 자막 (.ass, 음절 단위 노래방 효과) ───────────────────────────

ASS_HEADER = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Lyric,Pretendard-ExtraBold,84,&H0000E5FF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,6,2,2,80,80,70,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
# 폰트 이름은 PostScript 이름으로 쓴다 ("Pretendard ExtraBold"는 libass가 못 찾는다).
# 노래방 효과: 아직 안 부른 글자는 흰색(Secondary), 부르는 순간 노란색(Primary)으로 채워진다.
SUB_LEAD_SEC = 0.3  # 부르기 직전에 미리 띄우는 시간
SUB_HOLD_SEC = 1.0  # 다 부른 뒤 남겨 두는 시간


def _ass_time(t):
    t = max(t, 0)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def _ass_text(s):
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


def karaoke(line, shown):
    """{\\k}는 쉬는 시간, {\\kf}는 글자를 채우는 시간(1/100초). 줄 시작 기준 누적값으로 반올림해 오차가 쌓이지 않는다."""
    def cs(t):
        return round((t - shown) * 100)

    out, pos = "", 0
    for c in line["chars"]:
        if "start" not in c:
            out += _ass_text(c["char"])
            continue
        if cs(c["start"]) > pos:
            out += f"{{\\k{cs(c['start']) - pos}}}"
        out += f"{{\\kf{max(cs(c['end']) - cs(c['start']), 1)}}}{_ass_text(c['char'])}"
        pos = max(cs(c["end"]), pos + 1)
    return out


def write_ass(proj):
    lines = _load(proj / "align.json")["lines"]
    events, hidden = [], 0.0
    for i, line in enumerate(lines):
        nxt = lines[i + 1]["start"] if i + 1 < len(lines) else math.inf
        shown = max(line["start"] - SUB_LEAD_SEC, hidden)  # 앞 줄과 겹쳐 두 줄이 동시에 뜨지 않게
        hidden = max(min(line["end"] + SUB_HOLD_SEC, nxt - SUB_LEAD_SEC), line["end"])
        events.append(f"Dialogue: 0,{_ass_time(shown)},{_ass_time(hidden)},Lyric,,0,0,0,,{karaoke(line, shown)}")
    (proj / "lyrics.ass").write_text(ASS_HEADER + "\n".join(events) + "\n")


# ── 3. 씬 분할 ───────────────────────────────────────────────────


def cut_points(line_starts, beats, end):
    """SCENE_MIN~SCENE_MAX초 간격의 씬 경계. 가사 줄 시작을 먼저, 없으면 가운데에 가장 가까운 비트를 고른다."""
    cuts = [0.0]
    while end - cuts[-1] > SCENE_MAX:
        t = cuts[-1]
        lo, hi = t + SCENE_MIN, min(t + SCENE_MAX, end - SCENE_MIN)
        if lo > hi:  # 남은 길이가 5~6초: 반으로 나눈다
            cuts.append((t + end) / 2)
            continue
        mid = (lo + hi) / 2
        starts = [x for x in line_starts if lo <= x <= hi]
        in_beats = [x for x in beats if lo <= x <= hi]
        cuts.append(starts[0] if starts else min(in_beats, key=lambda x: abs(x - mid)) if in_beats else mid)
    return cuts + [end]


def split_scenes(proj):
    """manifest.json 뼈대: 씬 시간과 그 사이 가사. 영상은 끊기지 않고 이어진다 (씬마다 앞 클립의 마지막 프레임에서 시작)."""
    import librosa

    a = _load(proj / "align.json")
    y, sr = librosa.load(song(proj), sr=22050)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    lines = a["lines"]
    cuts = cut_points([line["start"] for line in lines], list(beats), a["duration"])
    scenes = []
    for i, (start, end) in enumerate(zip(cuts, cuts[1:])):
        sung = [line["text"] for line in lines if line["start"] < end and line["end"] > start]
        scenes.append({"id": i, "start": round(start, 3), "end": round(end, 3), "lyrics": " / ".join(sung)})
    _save(proj / "manifest.json", {"scenes": scenes})


# ── 4. 기획 (LLM) ────────────────────────────────────────────────
# 두 번에 나눠 쓴다.
# ① 콘티 (곡 전체를 한 번에): 캐릭터 영어 이름, 장소 목록, 씬마다 새 컷 여부·장소·등장 캐릭터·장면 설명.
# ② 씬마다 영상 프롬프트: 콘티 전체를 보고 이번 씬의 키프레임(새 컷만)·움직임 프롬프트를 쓴다.
# 같은 장소는 콘티의 배경 문장을 글자 그대로 같이 쓰고, 캐릭터는 늘 번호순으로 화면 왼쪽부터 서서 컷이 바뀌어도 자리가 같다.

STORY_SCHEMA = {
    "type": "object",
    "properties": {
        "characters": {"type": "array", "items": {"type": "string"}},
        "locations": {"type": "array", "items": {"type": "string"}},
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scene": {"type": "integer"},
                    "cut": {"type": "boolean"},
                    "location": {"type": "integer"},
                    "characters": {"type": "array", "items": {"type": "integer"}},
                    "description": {"type": "string"},
                },
                "required": ["scene", "cut", "location", "characters", "description"],
            },
        },
    },
    "required": ["characters", "locations", "scenes"],
}

STORY_PROMPT = """너는 유아용 동요 2D 애니메이션 연출가다. 노래 한 곡을 {total}개의 짧은 씬(3~5초)으로 나눴다. 곡 전체의 콘티를 짠다.

시나리오 (어떤 내용의 영상인지)
{scenario}

캐릭터 (번호. 설명)
{characters}

씬 (번호. 길이: 가사)
{scene_list}

필드
- characters: 캐릭터마다 짧은 영어 이름 (예: the chick, the rabbit). 위 번호 순서대로 {n_chars}개. 생김새·색은 넣지 않는다.
- locations: 영상에 나오는 장소의 배경 설명, 영어. 구체적인 장소·풍경·시간대
  (예: a sunny prehistoric valley with volcanoes, palm trees and a blue sky). 흰 배경, 단색 배경, 배경 없음은 안 된다.
  장소는 줄거리에 꼭 필요한 만큼만 (보통 1~4개).
- scenes: 씬마다 하나씩, 1번부터 {total}번까지 빠짐없이.
  - scene: 씬 번호
  - cut: 새 컷으로 시작하면 true, 앞 씬 화면에서 끊김 없이 이어지면 false. 1번 씬은 true.
    가사 구절이 바뀌거나 장소·등장 캐릭터가 바뀔 때 컷을 나눈다. 한 컷은 {shot_max}씬을 넘지 않는다.
  - location: 장소 번호 (locations의 몇 번째인지, 1부터)
  - characters: 이 씬에 나오는 캐릭터 번호 목록 (1명 이상). 한 컷 안에서는 바꾸지 않는다.
  - description: 장면 설명 한국어 한 줄 (사람이 검수할 때 읽는다)

조건
- 시나리오의 줄거리와 분위기를 따르고, 장면이 그 씬의 가사 내용과 맞게 한다.
- 아이에게 무섭거나 위험한 장면은 넣지 않는다.
- 캐릭터 설명에 있는 배경 표현(흰 배경, 배경 없음 등)은 원본 사진에 대한 설명일 뿐이니 무시한다."""

SCENE_PROMPT = """너는 유아용 동요 2D 애니메이션 연출가다. 곡 전체 콘티는 정해졌고, 지금은 그중 한 씬의 영상 프롬프트를 쓴다.

시나리오
{scenario}

전체 콘티 (번호. [새 컷] 장소 · 등장 캐릭터 · 장면)
{outline}

이번 씬: {n}/{total}번째, {dur:.1f}초, {link}
이번 씬 가사: {scene_lyrics}
장면: {description}
배경: {background}
등장 캐릭터 (화면 왼쪽부터): {cast}
앞 씬 움직임: {prev}

필드
{fields}

조건
- 캐릭터는 위 영어 이름으로만 부르고 색·옷 같은 생김새는 쓰지 않는다. 생김새는 참조 이미지가 정한다.
- 등장 캐릭터 말고 다른 인물·동물은 넣지 않는다.
- 대사·가사·글자를 따옴표로 넣지 않는다 (이미지·영상 모델이 그 글자를 화면에 그린다).
- 노래하기·말하기·소리 내어 웃기처럼 입을 움직이는 동작과 입·입술은 쓰지 않는다 (영상 모델이 입을 움직이면 이빨·혀를 지어 그려
  얼굴이 무섭게 바뀐다). 즐거운 모습은 몸을 흔들거나 깡충 뛰는 몸 동작으로 쓴다.
- 아이에게 무섭거나 위험한 장면은 넣지 않는다.
- 동작은 캐릭터 몸에 있는 부위로만 한다. 병아리처럼 팔·손이 없는 캐릭터에게 "arms", "hands"를 쓰면
  영상 모델이 사람 팔을 새로 그려 캐릭터가 바뀐다. 날개를 파닥이기, 깡충 뛰기, 고개 끄덕이기처럼 쓴다."""

KEYFRAME_FIELD = """- keyframe_prompt: 이 컷 첫 장면 이미지 프롬프트, 영어. 등장 캐릭터가 배경 속에 함께 있는 모습,
  캐릭터의 동작·표정, 구도. 2D cartoon, flat colors, children's animation style."""
MOTION_FIELD = """- motion_prompt: 이 씬 {dur:.0f}초 동안의 움직임 프롬프트, 영어. {start}
  캐릭터의 단순한 동작과 카메라 움직임. 컷·장면 전환·새 인물 등장은 넣지 않는다."""
# 입을 움직이는 동작. 영상 모델이 납작한 만화 입을 움직이면 이빨·혀를 지어 그려 얼굴이 무섭게 바뀐다.
# 기획 LLM이 조건을 어기고 쓰는 일이 있어(arms 금지를 어긴 것처럼) 코드에서 확인하고 다시 요청한다 (_plan_scene)
MOUTH = re.compile(r"\b(?:sing|sings|singing|sang|hum|hums|humming|talk|talks|talking|speak|speaks|speaking|chant|chants|"
                   r"chanting|shout|shouts|shouting|yell|yells|yelling|laugh|laughs|laughing|giggle|giggles|giggling|"
                   r"mouths?|lips?)\b", re.I)
PLAN_TRIES = 3  # 입 동작이 든 씬 프롬프트를 다시 요청하는 횟수. 끝내 들어 있으면 그대로 쓰고 로그에 남긴다


def characters(proj):
    """[(원본 이미지, 설명), ...]. 캐릭터 번호는 1부터: characters/1.png, characters/1.txt
    캐릭터 저장소에서 가져온 캐릭터는 characters/1.name에 저장소 이름이 있다."""
    pngs = sorted((proj / "characters").glob("*.png"), key=lambda f: int(f.stem))
    return [(f, f.with_suffix(".txt").read_text().strip()) for f in pngs]


def char_name(proj, k):
    """프로젝트 캐릭터 k의 캐릭터 저장소 이름 (저장소와 연결 안 된 캐릭터는 None)."""
    f = proj / "characters" / f"{k}.name"
    return f.read_text().strip() if f.exists() else None


def char_lora(proj, k):
    """캐릭터 k가 학습을 마친 저장소 캐릭터면 (LoRA 파일 이름, 트리거 단어), 아니면 None."""
    name = char_name(proj, k)
    info = _load(LIBRARY / name / "lora.json") if name else None
    return (info["file"], info["trigger"]) if info and info.get("state") == "done" else None


def is_shot(s):
    """새 컷의 첫 씬인지. 새 컷은 캐릭터 원본으로 만든 키프레임에서, 나머지는 앞 씬의 마지막 프레임에서 시작한다.
    예전 기획(콘티 없음)은 첫 씬만 새 컷이다."""
    return s.get("shot", s["id"] == 0)


def cast(s, n_chars):
    """씬에 나오는 캐릭터 번호 (1부터). 예전 기획은 전원."""
    return s.get("cast") or list(range(1, n_chars + 1))


def layout(names, who):
    """캐릭터는 늘 번호순으로 화면 왼쪽부터 선다. 컷이 바뀌어도 자리가 같아야 아이가 헷갈리지 않는다 (180도 규칙)."""
    return "From left to right: " + ", ".join(names[k - 1] for k in who) + "." if len(who) > 1 else ""


def fix_story(raw, n_scenes, n_chars):
    """LLM 콘티를 규칙에 맞게 고쳐 (story, 씬별 값 목록)을 돌려준다. 빠진 씬이 있으면 None (다시 요청한다).
    새 컷: 첫 씬, 장소나 등장 캐릭터가 바뀌는 씬, 이어진 씬이 SHOT_MAX개가 된 다음 씬.
    컷 중간에 캐릭터가 새로 들어오면 영상 모델이 참조 없이 지어내 그리므로 등장 캐릭터가 바뀌면 컷을 나눈다."""
    by_id = {s.get("scene"): s for s in raw.get("scenes", [])}
    if any(i not in by_id for i in range(1, n_scenes + 1)):
        return None
    names = [n.strip() for n in raw.get("characters", []) if n.strip()][:n_chars]
    names += [f"character {k}" for k in range(len(names) + 1, n_chars + 1)]
    locs = [x.strip() for x in raw.get("locations", []) if x.strip()] or ["a sunny green meadow with flowers and a blue sky"]
    out, run = [], 0
    for i in range(1, n_scenes + 1):
        s, prev = by_id[i], out[-1] if out else None
        loc = s.get("location") if 1 <= s.get("location", 0) <= len(locs) else prev["location"] if prev else 1
        who = (sorted({k for k in s.get("characters", []) if 1 <= k <= n_chars})
               or (prev["cast"] if prev else list(range(1, n_chars + 1))))
        shot = not prev or s.get("cut", False) or loc != prev["location"] or who != prev["cast"] or run >= SHOT_MAX
        run = 1 if shot else run + 1
        out.append({"shot": bool(shot), "location": loc, "cast": who, "description": s.get("description", "").strip()})
    return {"characters": names, "locations": locs}, out


def plan(proj):
    """곡 전체 콘티를 한 번 짜고, 씬마다 영상 프롬프트를 쓴다. 시간 값은 LLM에 출력시키지 않고 코드가 그대로 둔다.
    예전 방식으로 기획이 끝난 프로젝트(콘티 없음)는 그대로 둔다. 화면의 '기획부터 다시'로 새 방식으로 바꾼다."""
    m = _load(proj / "manifest.json")
    scenes = m["scenes"]
    if "story" not in m and all(s.get("motion_prompt") for s in scenes):
        return
    chars = characters(proj)
    scenario = (proj / "scenario.txt").read_text().strip()
    with llm(PLAN_MODEL):
        if "story" not in m:
            _plan_story(m, chars, scenario)
            _save(proj / "manifest.json", m)
            print(f"콘티: 컷 {sum(s['shot'] for s in scenes)}개, 장소 {len(m['story']['locations'])}개", flush=True)
        for s in scenes:
            if not s.get("motion_prompt"):
                _plan_scene(s, m, scenario)
                _save(proj / "manifest.json", m)
                print(f"기획 {s['id'] + 1}/{len(scenes)}: {s['description']}", flush=True)


def _ask(prompt, schema, num_ctx):
    resp = ollama.chat(
        model=PLAN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=schema,
        options={"num_ctx": num_ctx, "num_predict": -1, "temperature": 0.7},
        think=False,
        keep_alive=LLM_KEEP_ALIVE,
    )
    return json.loads(resp.message.content)


def _plan_story(m, chars, scenario):
    """곡 전체 콘티를 받아 m["story"]와 씬마다 새 컷 여부·장소·등장 캐릭터·장면 설명·배경·배치를 넣는다."""
    scenes = m["scenes"]
    prompt = STORY_PROMPT.format(
        scenario=scenario,
        total=len(scenes),
        n_chars=len(chars),
        shot_max=SHOT_MAX,
        characters="\n".join(f"{k}. {desc}" for k, (_, desc) in enumerate(chars, 1)),
        scene_list="\n".join(f"{s['id'] + 1}. {s['end'] - s['start']:.1f}초: {s['lyrics'] or '(간주)'}" for s in scenes),
    )
    for _ in range(3):
        try:
            fixed = fix_story(_ask(prompt, STORY_SCHEMA, 16384), len(scenes), len(chars))
        except ValueError:  # 출력이 잘려 JSON이 깨진 경우
            fixed = None
        if fixed:
            break
        print("콘티에 빠진 씬이 있어 다시 요청합니다", flush=True)
    else:
        raise RuntimeError("기획 LLM이 3번 모두 콘티를 끝까지 쓰지 못했습니다. 다시 실행하세요.")
    story, per_scene = fixed
    m["story"] = story
    for s, f in zip(scenes, per_scene):
        for k in ("keyframe_prompt", "motion_prompt"):  # 콘티가 바뀌었으니 프롬프트는 새로 쓴다
            s.pop(k, None)
        s.update(f, background=story["locations"][f["location"] - 1], layout=layout(story["characters"], f["cast"]))


def _plan_scene(s, m, scenario):
    """한 씬의 키프레임 프롬프트(새 컷만)·움직임 프롬프트를 받아 s에 넣는다."""
    scenes, names = m["scenes"], m["story"]["characters"]
    shot, dur = s["shot"], s["end"] - s["start"]
    outline = "\n".join(
        f"{t['id'] + 1}. {'[새 컷] ' if t['shot'] else ''}장소{t['location']} · "
        f"{', '.join(names[k - 1] for k in t['cast'])} · {t['description']}"
        for t in scenes
    )
    start = "컷의 첫 장면(키프레임)에서 시작한다." if shot else "앞 씬의 마지막 장면에서 끊김 없이 이어진다."
    fields = ([KEYFRAME_FIELD] if shot else []) + [MOTION_FIELD.format(dur=dur, start=start)]
    prompt = SCENE_PROMPT.format(
        scenario=scenario,
        outline=outline,
        n=s["id"] + 1,
        total=len(scenes),
        dur=dur,
        link="새 컷의 첫 씬" if shot else "앞 씬에서 이어지는 씬",
        scene_lyrics=s["lyrics"] or "(간주, 가사 없음)",
        description=s["description"],
        background=s["background"],
        cast=", ".join(names[k - 1] for k in s["cast"]),
        prev="없음 (새 컷)" if shot else scenes[s["id"] - 1].get("motion_prompt", "-"),
        fields="\n".join(fields),
    )
    keys = (["keyframe_prompt"] if shot else []) + ["motion_prompt"]
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in keys}, "required": keys}
    for t in range(PLAN_TRIES):
        out = _ask(prompt, schema, 8192)
        found = sorted({w.lower() for k in keys for w in MOUTH.findall(out.get(k, ""))})
        if not found:
            break
        print(f"씬 {s['id'] + 1} 프롬프트에 입 동작({', '.join(found)})이 있어 "
              + ("다시 요청합니다" if t + 1 < PLAN_TRIES else f"{PLAN_TRIES}번 모두 같아 그대로 씁니다. 확인하세요"), flush=True)
    s.update(out)


@contextmanager
def llm(model):
    """LLM을 쓰는 구간. 정상 종료든 에러든 중지(SIGTERM)든 빠져나가면 반드시 모델을 내린다."""
    try:
        yield
    finally:
        unload(model)


def unload(model):
    """Ollama는 모델을 별도 프로세스(llama-server)에 올려 둔다. 내리면 그 프로세스가 끝나 메모리가 풀린다.
    실제로 내려갈 때까지 기다린다: 바로 다음 단계(ComfyUI)가 그 메모리를 쓴다.
    올라가 있지 않은 모델은 건드리지 않는다 (내리라는 호출만으로도 모델이 한 번 올라간다)."""
    for _ in range(60):
        if model not in [m.model for m in ollama.ps().models]:
            return
        ollama.generate(model=model, keep_alive=0)
        time.sleep(0.5)
    raise RuntimeError(f"Ollama 모델 {model}이(가) 30초 안에 내려가지 않았습니다. Ollama를 재시작하세요.")


# ── ComfyUI ──────────────────────────────────────────────────────


def _fill(node, values):
    """워크플로 JSON의 {{PROMPT}} 같은 자리표시자를 채운다. 값 전체가 자리표시자면 숫자도 그대로 넣는다."""
    if isinstance(node, dict):
        return {k: _fill(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [_fill(v, values) for v in node]
    if isinstance(node, str):
        if node in values:
            return values[node]
        for k, v in values.items():
            node = node.replace(k, str(v))
    return node


def _users(wf, k):
    """노드 k의 출력을 입력으로 쓰는 노드들."""
    return [j for j, v in wf.items() if any(isinstance(x, list) and x[:1] == [k] for x in v["inputs"].values())]


def _add_refs(wf, n):
    """참조 이미지를 n장 받게 워크플로를 늘린다 (FLUX.2 다중 참조: ReferenceLatent를 이미지마다 하나씩 이어 붙인다).
    {{IMAGE}}를 읽는 노드부터 ReferenceLatent 앞까지(불러오기·크기 조정·인코딩)를 이미지마다 복제해 {{IMAGE2}}, {{IMAGE3}}…을
    읽게 하고, 기존 ReferenceLatent 뒤마다 새 ReferenceLatent를 끼운다."""
    load = next(k for k, v in wf.items() if v["inputs"].get("image") == "{{IMAGE}}")
    branch, refs, todo = [], [], [load]
    while todo:
        k = todo.pop()
        branch.append(k)
        for j in _users(wf, k):
            if wf[j]["class_type"] == "ReferenceLatent":
                refs.append(j)
            elif j not in branch and j not in todo:
                todo.append(j)
    if n == 0:  # 참조 없이: ReferenceLatent를 쓰던 노드가 그 앞 conditioning을 쓰게 하고, 불러오기~인코딩·ReferenceLatent를 뺀다
        for r in refs:
            for j in _users(wf, r):
                wf[j]["inputs"] = {a: wf[r]["inputs"]["conditioning"] if isinstance(x, list) and x[0] == r else x
                                   for a, x in wf[j]["inputs"].items()}
        for k in branch + refs:
            del wf[k]
        return wf
    tail = {r: r for r in refs}
    nid = max((int(k) for k in wf if k.isdigit()), default=0)
    for i in range(2, n + 1):
        new = {}
        for k in branch:
            nid += 1
            new[k] = str(nid)
        for k in branch:
            node = json.loads(json.dumps(wf[k]))
            node["inputs"] = {a: [new[x[0]], x[1]] if isinstance(x, list) and x[0] in new else x
                              for a, x in node["inputs"].items()}
            if k == load:
                node["inputs"]["image"] = f"{{{{IMAGE{i}}}}}"
            wf[new[k]] = node
        for r in refs:
            nid += 1
            rid, latent = str(nid), wf[r]["inputs"]["latent"]
            for j in _users(wf, tail[r]):  # 지금 꼬리를 쓰던 노드가 새 노드를 쓰게 한다
                wf[j]["inputs"] = {a: [rid, x[1]] if isinstance(x, list) and x[0] == tail[r] else x
                                   for a, x in wf[j]["inputs"].items()}
            wf[rid] = {"class_type": "ReferenceLatent",
                       "inputs": {"conditioning": [tail[r], 0], "latent": [new[latent[0]], latent[1]]}}
            tail[r] = rid
    return wf


def _add_loras(wf, loras):
    """모델을 불러오는 노드 바로 뒤에 LoRA를 이어 붙인다. loras: [(LoRA 파일 이름, 세기), ...] (ComfyUI models/loras 안)."""
    loader = next(k for k, v in wf.items() if v["class_type"] in ("UNETLoader", "UnetLoaderGGUF", "CheckpointLoaderSimple"))
    users = _users(wf, loader)
    nid, tail = max((int(k) for k in wf if k.isdigit()), default=0), loader
    for lora, strength in loras:
        nid += 1
        wf[str(nid)] = {"class_type": "LoraLoaderModelOnly",
                        "inputs": {"model": [tail, 0], "lora_name": lora, "strength_model": strength}}
        tail = str(nid)
    for j in users:  # 모델(출력 0)을 쓰던 노드가 마지막 LoRA를 쓰게 한다
        wf[j]["inputs"] = {a: [tail, 0] if x == [loader, 0] else x for a, x in wf[j]["inputs"].items()}
    return wf


def comfy(workflow, images, out, loras=(), **values):
    """images(PIL 한 장 또는 목록)를 올리고 워크플로를 실행해 첫 번째 out 확장자 출력 파일을 out에 저장한다.
    여러 장이면 모두 참조 이미지로 넣고, 빈 목록이면 참조 없이 만든다 (_add_refs).
    loras: 모델에 걸 [(LoRA 파일 이름, 세기), ...] (_add_loras)."""
    images = images if isinstance(images, list) else [images]
    names = []
    for image in images:
        buf = BytesIO()
        image.save(buf, "PNG")
        names.append(httpx.post(
            f"{COMFY}/upload/image",
            files={"image": (f"kidsyt_{time.time_ns()}.png", buf.getvalue())},
            data={"overwrite": "true"},
        ).raise_for_status().json()["name"])
    values = {f"{{{{{k.upper()}}}}}": v for k, v in values.items()}
    values.update({"{{IMAGE}}" if i == 1 else f"{{{{IMAGE{i}}}}}": name for i, name in enumerate(names, 1)})
    wf = json.loads((WORKFLOWS / workflow).read_text())
    if len(names) != 1:
        wf = _add_refs(wf, len(names))
    if loras:
        wf = _add_loras(wf, loras)
    wf = _fill(wf, values)
    r = httpx.post(f"{COMFY}/prompt", json={"prompt": wf})
    if r.status_code != 200:
        raise RuntimeError(f"ComfyUI가 워크플로를 거부했습니다: {r.text[:1000]}")
    pid = r.json()["prompt_id"]
    deadline = time.time() + COMFY_TIMEOUT_SEC
    while not (h := httpx.get(f"{COMFY}/history/{pid}").json().get(pid)):
        if time.time() > deadline:
            raise TimeoutError(f"ComfyUI 작업이 {COMFY_TIMEOUT_SEC}초 안에 끝나지 않았습니다.")
        time.sleep(2)
    if h["status"]["status_str"] != "success":
        raise RuntimeError(f"ComfyUI 실행 실패: {json.dumps(h['status']['messages'], ensure_ascii=False)[:1000]}")
    files = [f for o in h["outputs"].values() for v in o.values() if isinstance(v, list) for f in v if isinstance(f, dict)]
    f = next((f for f in files if f.get("filename", "").endswith(out.suffix)), None)
    if not f:
        raise RuntimeError(f"{workflow} 출력에 {out.suffix} 파일이 없습니다: {files}")
    params = {k: f.get(k, "") for k in ("filename", "subfolder", "type")}
    # 받는 도중 중단돼도 반쪽 파일이 완성본으로 보이지 않게 다 받은 뒤 이름을 바꾼다
    part = out.with_suffix(".part")
    part.write_bytes(httpx.get(f"{COMFY}/view", params=params, timeout=120).raise_for_status().content)
    if out.suffix == ".mp4":  # 영상 모델이 만든 소리는 쓰지 않는다 (최종 영상에는 원곡만). 영상 트랙만 남긴다
        _ffmpeg("-i", str(part), "-map", "0:v", "-c", "copy", "-f", "mp4", str(out.with_suffix(".video")))
        part.unlink()
        part = out.with_suffix(".video")
    part.rename(out)


def comfy_free():
    httpx.post(f"{COMFY}/free", json={"unload_models": True, "free_memory": True})


# ── 5. 키프레임 ──────────────────────────────────────────────────


def ref_image(proj, who=None):
    """캐릭터 원본을 번호순으로 왼쪽부터 나란히 붙인 한 장 (검수 때 비교 기준). who: 캐릭터 번호 목록, 없으면 전원."""
    chars = characters(proj)
    ims = [_on_white(chars[k - 1][0]) for k in (who or range(1, len(chars) + 1))]
    h = 768
    ims = [im.resize((round(im.width * h / im.height), h)) for im in ims]
    sheet = Image.new("RGB", (sum(im.width for im in ims), h), "white")
    x = 0
    for im in ims:
        sheet.paste(im, (x, 0))
        x += im.width
    return sheet


# 캐릭터 설명(사진 설명문)의 "plain white background" 같은 표현을 기획 LLM이 그대로 옮겨 적어 배경이 비는 일이 있다
NO_BG = re.compile(r"\b(?:an?\s+)?(?:(?:plain|pure|solid|simple|blank|clean|empty|white)\s+)+background\b", re.I)
NONE_BG = re.compile(r",?\s*\b(?:with\s+no|without(?:\s+any)?)\s+(?:background|environment)(?:\s+elements)?\b", re.I)
# 기획 LLM이 대사·가사를 따옴표로 넣으면(saying 'To see the skies.') 키프레임 모델이 그 글자를 그림에 그린다
SPEECH = re.compile(r",?\s*\b(?:say|says|saying|shout|shouts|shouting|sing|sings|singing|ask|asks|asking|call|calls|calling)"
                    r"\s+['\"“‘][^'\"”’]*['\"”’]", re.I)
NO_TEXT = "No text, letters or speech bubbles anywhere in the image."


def keyframe_text(s):
    """컷 첫 장면 프롬프트에 배경과 캐릭터 배치를 확실히 넣는다.
    흰·단색 배경 표현은 씬 배경으로 바꾸고, 따옴표 대사는 지우고, 배치(왼쪽부터 누구)·배경·글자 없음 문장을 끝에 붙인다."""
    bg = s.get("background", "").strip().rstrip(".")
    if not bg:
        return s["keyframe_prompt"]
    text = NONE_BG.sub("", NO_BG.sub(f"{bg} background", SPEECH.sub("", s["keyframe_prompt"])))
    return " ".join(x for x in (text.rstrip(), s.get("layout"), f"The background is {bg}, filling the whole frame.", NO_TEXT)
                    if x)


def start_image(proj, s):
    """씬의 시작 이미지. 새 컷은 캐릭터 원본으로 만든 키프레임, 나머지는 앞 씬 확정 클립의 마지막 프레임."""
    return scene_dir(proj, s["id"]) / ("keyframe.png" if is_shot(s) else "start.png")


def kf_variant_label(strength, lora_ref):
    return "참조만" if strength is None else f"LoRA {strength}" + (" + 참조" if lora_ref else ", 참조 없음")


def keyframes(proj):
    """새 컷마다 첫 장면을 만든다. 그 컷에 나오는 캐릭터 원본을 한 장씩 따로 참조로 넣는다 (한 장에 붙이면 서로 섞이기 쉽다).
    같은 장소가 앞 컷에 나왔으면 그 키프레임도 배경 참조로 넣어 장소 모습을 맞춘다 (LOCATION_REF).
    한 장만 만들면 깨진 장면이 그대로 쓰이므로 후보를 만들어 검수한다 (_keyframe).
    학습을 마친 저장소 캐릭터는 LoRA를 걸고 프롬프트에 트리거 단어를 넣는다."""
    m = _load(proj / "manifest.json")
    scenes, names = m["scenes"], m.get("story", {}).get("characters")
    chars = characters(proj)
    place = {}  # 장소 번호 → 그 장소가 처음 나온 컷의 키프레임
    try:
        for s in filter(is_shot, scenes):
            out = start_image(proj, s)
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                _keyframe(proj, s, chars, names, place.get(s.get("location")) if LOCATION_REF else None)
            place.setdefault(s.get("location"), out)
    finally:
        comfy_free()  # 에러·중지로 끝나도 ComfyUI 모델을 내린다


def _keyframe(proj, s, chars, names, bg):
    """한 컷의 키프레임: 후보를 만들어 등장 캐릭터 원본과의 유사도로 줄 세우고, 기준을 넘은 상위 VLM_TOP개를 VLM이
    깨짐 판정해 처음 통과한 것을 고른다. 모두 미달이면 KF_ROUNDS번까지 다시 만들고, 그래도 미달이면 가장 비슷한 것을 쓰고 기록한다.
    기록(kf_qa.json): 후보별 조합·VLM 판정, 고른 후보, 대체 여부."""
    d = scene_dir(proj, s["id"])
    qa = _load(d / "kf_qa.json") or {"round": 0, "variants": {}, "vlm": {}}
    who = cast(s, len(chars))
    lk = next((k for k in who if char_lora(proj, k)), None)  # LoRA는 한 캐릭터만
    lora = char_lora(proj, lk) if lk else None
    picked = None
    while True:
        r = qa["round"]
        working(proj, s["id"], f"키프레임 후보 만드는 중 ({r + 1}차)")
        for i, (strength, lora_ref) in enumerate(KF_VARIANTS_LORA if lora else KF_VARIANTS):
            c = d / f"kf{r}_{i}.png"
            qa["variants"][c.name] = kf_variant_label(strength, lora_ref)
            if c.exists():
                continue
            refs = [_on_white(chars[k - 1][0]) for k in who if lora_ref or k != lk or strength is None]
            prompt = keyframe_text(s)
            if strength is not None:
                prompt += f" {names[lk - 1] if names else 'The character'} is {lora[1]}."
            if bg and refs:
                refs.append(Image.open(bg).convert("RGB"))
                prompt += (" Use the last reference image only for the place, background and art style."
                           " Draw the characters only from the other reference images.")
            elif bg:  # LoRA 캐릭터 혼자, 참조 없는 후보: 참조는 배경 한 장뿐
                refs.append(Image.open(bg).convert("RGB"))
                prompt += " Use the reference image only for the place, background and art style."
            comfy("keyframe.json", refs, c, loras=[(lora[0], strength)] if strength is not None else [], prompt=prompt,
                  seed=random.randrange(2**31), width=W, height=H)
        _save(d / "kf_qa.json", qa)
        working(proj, s["id"], f"키프레임 검수 중 ({r + 1}차)")
        comfy_free()  # 검수(DINOv2·VLM) 전에 이미지 모델을 내린다 (영상 검수와 같이). 다음 차례에 다시 올린다
        _sub("kfscore", proj)
        scores = _load(d / "kf_scores.json")
        cands = sorted((c for c in d.glob(f"kf{r}_*.png")), key=lambda c: -scores[c.name])
        with llm(VLM_MODEL):
            for c in [c for c in cands if scores[c.name] >= KF_SIM_MIN][:VLM_TOP]:
                qa["vlm"][c.name] = vlm_keyframe(proj, s, c)
                if qa["vlm"][c.name]["ok"]:
                    picked = c
                    break
        if picked or r + 1 >= KF_ROUNDS:
            break
        qa["round"] = r + 1
        _save(d / "kf_qa.json", qa)
        print(f"키프레임 씬 {s['id'] + 1}: 후보 모두 미달, 다시 만듭니다", flush=True)
    if not picked:
        picked = max(d.glob("kf*_*.png"), key=lambda c: scores[c.name])
        qa["fallback"] = f"키프레임 후보 {len(scores)}개 모두 검수 미달 → 원본과 가장 비슷한 것을 썼습니다. 확인하세요."
    shutil.copy(picked, d / "keyframe.part.png")
    (d / "keyframe.part.png").rename(d / "keyframe.png")
    qa["selected"] = picked.name
    _save(d / "kf_qa.json", qa)
    print(f"키프레임 씬 {s['id'] + 1}: {picked.name} ({qa['variants'][picked.name]}, 유사도 {scores[picked.name]})"
          + (" ⚠ 검수 미달" if qa.get("fallback") else ""), flush=True)


def keyframe_score(proj):
    """키프레임 후보마다 등장 캐릭터 원본(나란히 붙인 한 장)과의 DINOv2 유사도를 매긴다 (별도 프로세스에서 실행)."""
    embed = _dino()
    n_chars, refs = len(characters(proj)), {}
    for s in _load(proj / "manifest.json")["scenes"]:
        d = scene_dir(proj, s["id"])
        new = sorted(d.glob("kf*_*.png"))
        scores = _load(d / "kf_scores.json") or {}
        new = [c for c in new if c.name not in scores]
        if not new:
            continue
        who = tuple(cast(s, n_chars))
        if who not in refs:
            refs[who] = embed([ref_image(proj, who)])
        for c in new:
            scores[c.name] = round((embed([Image.open(c).convert("RGB")]) @ refs[who].T).item(), 3)
        _save(d / "kf_scores.json", scores)


# ── 6~7. 영상 생성 + 검수 ────────────────────────────────────────


def _frames(video, w=256, h=144):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def _on_white(path):
    """투명 배경 캐릭터 원본은 흰 배경에 얹는다 (그냥 RGB로 바꾸면 검은 배경이 된다)."""
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, "white")
    return Image.alpha_composite(bg, img).convert("RGB")


def flicker(frames):
    """프레임 간 변화량의 최대치 / 중앙값. 움직임이 많아도 꾸준하면 낮고, 한 번 확 바뀌면 높다."""
    gray = frames.mean(-1)
    diffs = np.abs(np.diff(gray, axis=0)).mean((1, 2))
    return float(diffs.max() / (np.median(diffs) + 1))


def _dino():
    """DINOv2 이미지 임베딩 함수. torch를 올리므로 별도 프로세스(_sub)에서만 쓴다."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).to(device).eval()

    def embed(images):
        with torch.no_grad():
            out = model(**proc(images=images, return_tensors="pt").to(device)).pooler_output
        return torch.nn.functional.normalize(out, dim=-1)

    return embed


def score(proj):
    """점수가 없는 후보 클립 전부에 수치 지표를 매긴다 (별도 프로세스에서 실행)."""
    embed = _dino()
    # 그 씬에 나오는 캐릭터 원본과 비교한다. 클립을 이어 붙이며 캐릭터가 조금씩 변해 가는 것도 잡으려면
    # 시작 프레임이 아니라 원본이 기준이어야 한다
    n_chars, refs = len(characters(proj)), {}
    for s in _load(proj / "manifest.json")["scenes"]:
        d = scene_dir(proj, s["id"])
        if not d.exists():
            continue
        who = tuple(cast(s, n_chars))
        if who not in refs:
            refs[who] = embed([ref_image(proj, who)])
        ref = refs[who]
        path = d / "scores.json"
        scores = _load(path) or {}
        for c in sorted(d.glob("c*_*.mp4")):
            if c.name in scores:
                continue
            frames = _frames(c)
            idx = np.linspace(0, len(frames) - 1, 8).astype(int)
            sim = (embed([Image.fromarray(frames[i]) for i in idx]) @ ref.T).min().item()
            scores[c.name] = {"dino": round(sim, 3), "flicker": round(flicker(frames), 2)}
        _save(path, scores)


VLM_SCHEMA = {
    "type": "object",
    # 원본의 옷·소품 → 이유 → 판정 순서로 쓰게 한다 (JSON은 이 순서대로 만들어진다).
    # 원본을 먼저 적게 하지 않으면 영상이 바꿔 그린 조끼를 원본에도 있다고 보고 통과시켰다
    "properties": {"original": {"type": "string"}, "reason": {"type": "string"}, "ok": {"type": "boolean"}},
    "required": ["original", "reason", "ok"],
}
# 영상 모델은 형태를 뭉개기보다 옷·소품을 다른 것으로 바꿔 그리는 일이 많다 (목도리 → 주머니 조끼, 들고 있던 별 → 넥타이).
# 유사도(DINOv2)로는 이걸 못 가려서 VLM이 원본과 하나하나 비교하게 한다
VLM_PROMPT = f"""첫 번째 이미지는 캐릭터 원본이고(여러 명이면 왼쪽부터 나란히), 나머지 {VLM_FRAMES}장은 어린이 애니메이션 클립에서 시간 순서대로 뽑은 프레임이다.
클립 속 캐릭터가 원본과 달라졌거나 형태가 무너졌는지 판정하라.
먼저 원본 이미지만 보고 캐릭터의 옷·소품·특징을 색까지 빠짐없이 적은 뒤, 프레임마다 그것이 그대로인지 확인한다.
미달:
- 얼굴이나 몸이 녹거나 뭉개짐, 팔다리·눈·손가락 개수 이상, 몸 일부가 갑자기 사라지거나 생김
- 원본에 있는 옷·소품이 사라지거나 다른 것으로 바뀜 (예: 목도리가 조끼로, 들고 있던 물건이 다른 모양으로), 원본에 없는 옷·소품이 생김
- 몸 비율·색·무늬가 원본과 달라짐, 원본과 다른 캐릭터로 바뀜
- 원본에 없는 인물·동물이 나옴, 화면에 글자·말풍선이 있음
- original: 원본 캐릭터의 옷·소품·특징 목록 (원본 이미지만 보고)
- reason: 판정 이유 한국어 한 줄 (달라진 것이 있으면 무엇이 어떻게 바뀌었는지)
- ok: 미달 항목이 하나도 없으면 true"""


def _jpeg(img):
    buf = BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


KF_VLM_PROMPT = """첫 번째 이미지는 캐릭터 원본이고(여러 명이면 왼쪽부터 나란히), 두 번째 이미지는 그 캐릭터들이 나오는 어린이 애니메이션 장면이다.
장면 속 캐릭터가 깨졌는지 판정하라.
먼저 원본 이미지만 보고 캐릭터의 옷·소품·특징을 색까지 빠짐없이 적은 뒤, 장면 속 캐릭터와 하나하나 비교한다.
깨짐: 얼굴이나 몸이 녹거나 뭉개짐, 눈·팔다리 개수 이상, 원본과 다른 캐릭터로 바뀜, 원본에 있는 부위나 옷·소품이 사라짐,
두 캐릭터가 섞이거나 합쳐짐, 같은 캐릭터가 두 번 나옴, 원본에 없는 캐릭터가 더 있음, 화면에 글자·말풍선이 있음.
- original: 원본 캐릭터의 옷·소품·특징 목록 (원본 이미지만 보고)
- reason: 판정 이유 한국어 한 줄
- ok: 깨지지 않았으면 true"""


def vlm_keyframe(proj, s, img):
    ref = ref_image(proj, cast(s, len(characters(proj))))
    return _vlm(KF_VLM_PROMPT, [_jpeg(ref), _jpeg(Image.open(img).convert("RGB"))])


def vlm_check(proj, s, clip):
    frames = _frames(clip, 640, 360)  # 작은 소품이 바뀐 것도 보이게
    idx = np.linspace(0, len(frames) - 1, VLM_FRAMES).astype(int)
    images = [_jpeg(ref_image(proj, cast(s, len(characters(proj)))))] + [_jpeg(Image.fromarray(frames[i])) for i in idx]
    return _vlm(VLM_PROMPT, images)


def _vlm(prompt, images):
    """VLM 판정 {"ok", "reason"}. 답이 비거나 형식이 틀리면 VLM_TRIES번까지 다시 묻고(다시 물을 때는 온도를 조금 올린다),
    끝내 못 읽으면 미달로 본다. 판정 하나 때문에 밤새 돌던 실행이 멈추지 않게 한다."""
    for t in range(VLM_TRIES):
        resp = ollama.chat(
            model=VLM_MODEL,
            messages=[{"role": "user", "content": prompt, "images": images}],
            format=VLM_SCHEMA,
            options={"temperature": 0 if t == 0 else 0.5, "num_predict": 512},  # 길게 늘어지는 답을 끊는다
            keep_alive=LLM_KEEP_ALIVE,
        )
        try:
            out = json.loads(resp.message.content)
            if isinstance(out.get("ok"), bool):
                return {"ok": out["ok"], "reason": str(out.get("reason", ""))}
        except (ValueError, AttributeError):
            pass
        print(f"VLM 답을 읽지 못해 다시 묻습니다 ({t + 1}/{VLM_TRIES}): {resp.message.content[:80]!r}", flush=True)
    return {"ok": False, "reason": "VLM 답을 읽지 못했습니다 (미달로 처리)"}


def still_clip(keyframe, out, frames):
    """후보가 모두 미달일 때 대체: 시작 이미지에 천천히 줌인했다가 원래 크기로. 확대 후 줌해야 떨리지 않는다.
    다음 씬이 이 클립의 마지막 프레임에서 시작하므로, 끝을 원래 크기로 돌려 대체될 때마다 화면이 커지지 않게 한다."""
    z = f"1+0.12*sin(PI*on/{frames})"
    vf = (f"scale={W * 4}:{H * 4},zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
          f":d={frames}:s={W}x{H}:fps={FPS}")
    _ffmpeg("-i", str(keyframe), "-vf", vf, "-frames:v", str(frames), "-c:v", "h264_videotoolbox", "-b:v", "8M",
            "-pix_fmt", "yuv420p", "-f", "mp4", str(out.with_suffix(".part")))
    out.with_suffix(".part").rename(out)


def judge(proj, s):
    """수치 기준 통과 후보 중 상위 VLM_TOP개를 VLM에 보내 처음 통과한 것을 고른다.
    모두 미달이면 시드를 바꿔 한 번 더, 그래도 미달이면 정지 이미지 + 줌으로 대체하고 기록한다."""
    d = scene_dir(proj, s["id"])
    qa = _load(d / "qa.json") or {"attempt": 0, "vlm": {}}
    scores = _load(d / "scores.json")
    cands = [c for c in sorted(d.glob(f"c{qa['attempt']}_*.mp4"))
             if scores[c.name]["dino"] >= DINO_MIN and scores[c.name]["flicker"] <= FLICKER_MAX]
    cands.sort(key=lambda c: -scores[c.name]["dino"])
    for c in cands[:VLM_TOP]:
        qa["vlm"][c.name] = vlm_check(proj, s, c)
        if qa["vlm"][c.name]["ok"]:
            shutil.copy(c, d / "clip.part")
            (d / "clip.part").rename(d / "clip.mp4")
            qa["selected"] = c.name
            break
    else:
        if qa["attempt"] == 0:
            qa["attempt"] = 1
            print(f"씬 {s['id'] + 1}: 후보 {SEEDS}개 모두 미달, 시드를 바꿔 다시 생성", flush=True)
        else:
            still_clip(start_image(proj, s), d / "clip.mp4", gen_frames(scene_frames(s)))
            qa["fallback"] = f"후보 {SEEDS * 2}개 모두 기준 미달 → 시작 프레임 줌인·줌아웃으로 대체"
            print(f"씬 {s['id'] + 1}: {qa['fallback']}", flush=True)
    _save(d / "qa.json", qa)


def last_frame(video, out, n):
    """완성 영상에 실제로 나오는 마지막 프레임(n-1번째). 클립은 모델 규칙 때문에 씬보다 몇 프레임 길게 생성되고
    합성 때 n프레임으로 잘리므로, 클립의 진짜 마지막 프레임에서 이으면 그만큼 건너뛴다. 짧으면 합성처럼 마지막 프레임을 늘린다."""
    _ffmpeg("-i", str(video), "-vf", f"tpad=stop_mode=clone:stop={n},select=eq(n\\,{n - 1})", "-frames:v", "1", str(out))


def clips(proj):
    """씬마다 시작 이미지(새 컷은 키프레임, 나머지는 앞 씬 확정 클립의 마지막 프레임)에서 후보 생성 → ComfyUI 메모리 반환 → 검수.
    앞 씬이 확정돼야 다음 씬의 시작 프레임이 생기므로 한 바퀴에 컷마다 한 씬씩 (재생성이면 같은 씬을 한 번 더) 돈다."""
    scenes = _load(proj / "manifest.json")["scenes"]
    while todo := [s for s in scenes if not (scene_dir(proj, s["id"]) / "clip.mp4").exists()]:
        ready = []
        for s in todo:
            d, start = scene_dir(proj, s["id"]), start_image(proj, s)
            prev = scene_dir(proj, s["id"] - 1) / "clip.mp4"
            if not is_shot(s) and not start.exists() and prev.exists():
                d.mkdir(parents=True, exist_ok=True)
                last_frame(prev, start, scene_frames(scenes[s["id"] - 1]))
            if start.exists():
                ready.append(s)
        if not ready:
            raise RuntimeError("시작 이미지가 있는 씬이 없습니다. 키프레임 단계를 먼저 실행하세요.")
        try:
            for s in ready:
                d = scene_dir(proj, s["id"])
                attempt = (_load(d / "qa.json") or {"attempt": 0})["attempt"]
                working(proj, s["id"], f"영상 만드는 중 (시도 {attempt + 1})")
                for k in range(SEEDS):
                    out = d / f"c{attempt}_{k}.mp4"
                    if not out.exists():
                        comfy("i2v.json", _on_white(start_image(proj, s)), out, prompt=s["motion_prompt"],
                              seed=random.randrange(2**31), width=W, height=H,
                              frames=gen_frames(scene_frames(s)), fps=FPS)
                print(f"영상 생성 씬 {s['id'] + 1}/{len(scenes)} (시도 {attempt + 1})", flush=True)
        finally:
            comfy_free()  # 에러·중지로 끝나도 ComfyUI 모델을 내린다
        _sub("score", proj)
        with llm(VLM_MODEL):
            for s in ready:
                working(proj, s["id"], "검수 중")
                judge(proj, s)


# ── 8. 합성 ──────────────────────────────────────────────────────


def compose(proj):
    """선정 클립을 씬 길이(프레임 단위)로 잘라 잇고, 원곡 오디오와 노래방 자막을 합친다."""
    scenes = _load(proj / "manifest.json")["scenes"]
    inputs, parts = [], []
    for i, s in enumerate(scenes):
        inputs += ["-i", f"scenes/{i:03d}/clip.mp4"]
        n = scene_frames(s)
        # 모델이 프레임을 덜 만들었으면 마지막 프레임을 늘려서라도 길이를 맞춘다
        parts.append(f"[{i}:v]fps={FPS},tpad=stop_mode=clone:stop={n},trim=end_frame={n},setpts=PTS-STARTPTS,"
                     f"scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1[v{i}]")
    chain = "".join(f"[v{i}]" for i in range(len(scenes)))
    fonts = os.path.relpath(FONTS, proj)
    graph = ";".join(parts) + f";{chain}concat=n={len(scenes)}:v=1:a=0,ass=lyrics.ass:fontsdir={fonts}[out]"
    _ffmpeg(*inputs, "-i", song(proj).name, "-filter_complex", graph, "-map", "[out]", "-map", f"{len(scenes)}:a",
            "-c:v", "h264_videotoolbox", "-b:v", "12M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "final.tmp.mp4", cwd=proj)
    (proj / "final.tmp.mp4").rename(proj / "final.mp4")


# ── 실행 ─────────────────────────────────────────────────────────


def run(proj, until=None):
    def step(name, done, fn):
        if not done:
            print(f"== {name}", flush=True)
            fn()

    step("보컬 분리", (proj / "vocals.wav").exists(), lambda: separate(proj))
    step("가사 정렬", (proj / "align.json").exists(), lambda: _sub("align", proj))
    step("자막", (proj / "lyrics.ass").exists(), lambda: write_ass(proj))
    step("씬 분할", (proj / "manifest.json").exists(), lambda: split_scenes(proj))
    try:
        step("기획", False, lambda: plan(proj))
        step("키프레임", False, lambda: keyframes(proj))
        if until == "keyframes":
            print("== 키프레임까지 완료. 화면에서 확인 후 전체 실행", flush=True)
            return
        step("영상 생성·검수", False, lambda: clips(proj))
        working(proj)
        step("합성", (proj / "final.mp4").exists(), lambda: compose(proj))
        print("== 완료. 대체 처리된 씬을 확인한 뒤 업로드하세요.", flush=True)
    finally:
        working(proj)


def start(proj, until=None):
    """화면을 닫거나 Streamlit이 재시작돼도 끝까지 돌도록 새 세션으로 띄운다. caffeinate로 잠자기 방지."""
    cmd = ["/usr/bin/caffeinate", "-i", sys.executable, __file__, "run", str(proj)] + (["--until", until] if until else [])
    if running(proj):
        return
    with open(proj / "run.log", "a") as log:  # 서버 로그는 지우지 않는다. 화면은 마지막 시작 줄부터만 보여준다
        log.write(RUN_START[until == "keyframes"] + "\n")
        log.flush()
        subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT)


def _lock(proj):
    """프로젝트당 실행은 하나만. 잠금은 프로세스가 어떻게 끝나든(정상·에러·강제 종료) 운영체제가 푼다."""
    fd = os.open(proj / "run.lock", os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None


def running(proj):
    """run.lock이 잠겨 있으면 실행 중이다. pid 파일과 달리 덮어쓰이거나 죽은 프로세스를 가리킬 일이 없다."""
    fd = _lock(proj)
    if fd is None:
        return True
    os.close(fd)
    return False


def stop(proj):
    os.killpg(int((proj / "run.pid").read_text()), signal.SIGTERM)


PLAN_FIELDS = ("description", "background", "keyframe_prompt", "motion_prompt", "shot", "location", "cast", "layout",
               "characters", "link")  # 뒤 둘은 예전 형식


def invalidate(proj, changed):
    """입력이 바뀌면 다시 만들어야 하는 결과를 지운다. 실행하면 지운 단계부터 이어서 한다 (있는 파일은 건너뛰므로).
    changed: 바뀐 것 {"song", "lyrics", "plan"}. plan = 시나리오·캐릭터 (기획부터 다시).
    몇 시간 걸려 만든 이전 완성 영상은 지우지 않고 final_이전_<시각>.mp4로 남긴다."""
    if not changed:
        return
    redo = (["vocals.wav"] if "song" in changed else []) + (
        ["align.json", "lyrics.ass", "manifest.json"] if changed & {"song", "lyrics"} else [])
    for f in redo:
        (proj / f).unlink(missing_ok=True)
    if m := _load(proj / "manifest.json"):  # 기획만 다시: 씬 시간·가사는 두고 콘티·기획 내용만 지운다
        m.pop("story", None)
        for s in m["scenes"]:
            for k in PLAN_FIELDS:
                s.pop(k, None)
        _save(proj / "manifest.json", m)
    reset_keyframes(proj)


def reset_keyframes(proj):
    """모든 컷의 키프레임과 그 뒤 결과(영상)를 지운다. 기획(프롬프트)은 그대로 둔다.
    영상은 키프레임에서 시작하므로 키프레임이 바뀌면 함께 다시 만들어야 한다. 이전 완성 영상은 final_이전_<시각>.mp4로 남긴다."""
    shutil.rmtree(proj / "scenes", ignore_errors=True)
    if (proj / "final.mp4").exists():
        (proj / "final.mp4").rename(proj / f"final_이전_{time.strftime('%Y%m%d_%H%M%S')}.mp4")


def reset_scene(proj, i, keyframe=False):
    """씬 i의 결과를 지운다 (시작 이미지는 남긴다. keyframe=True면 새 컷의 키프레임도).
    같은 컷의 뒤 씬은 앞 씬의 마지막 프레임에서 이어지므로 시작 이미지가 바뀐다. 함께 지운다.
    다음 컷부터는 자기 키프레임에서 시작하므로 그대로 둔다."""
    scenes = _load(proj / "manifest.json")["scenes"]
    for f in scene_dir(proj, i).glob("*"):
        if f.name != "start.png" and (keyframe or not (f.name == "keyframe.png" or f.name.startswith("kf"))):
            f.unlink()  # 키프레임을 남길 때는 그 후보·검수 기록(kf*)도 남긴다
    for s in scenes[i + 1:]:
        if is_shot(s):
            break
        shutil.rmtree(scene_dir(proj, s["id"]), ignore_errors=True)
    (proj / "final.mp4").unlink(missing_ok=True)


if __name__ == "__main__":
    cmd, proj = sys.argv[1], Path(sys.argv[2])
    if cmd == "run":
        # 화면이 실행 여부를 확인하느라 잠깐 잠금을 쥘 수 있어서 몇 번 더 시도한다
        for _ in range(20):
            if lock := _lock(proj):
                break
            time.sleep(0.1)
        else:
            sys.exit("이미 실행 중입니다.")
        (proj / "run.pid").write_text(str(os.getpgrp()))  # 중지 버튼이 이 프로세스 그룹을 통째로 끈다
        # 중지 버튼(SIGTERM)을 정상 종료로 바꿔 finally가 돌게 한다. 기본 동작은 정리 없이 바로 죽어서 모델이 남는다.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit("중지됨"))
        run(proj, sys.argv[4] if sys.argv[3:4] == ["--until"] else None)
    else:
        {"align": align, "score": score, "kfscore": keyframe_score}[cmd](proj)
