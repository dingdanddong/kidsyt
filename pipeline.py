"""어린이 노래 2D 애니메이션 파이프라인.

보컬 분리(Demucs) → 가사 정렬(WhisperX) → 씬 분할 → 기획(Ollama) → 키프레임(ComfyUI)
→ 영상 생성(ComfyUI I2V, 씬당 3개) → 검수(DINOv2·깜빡임 + Qwen3-VL) → 합성(FFmpeg).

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
COMFY = "http://127.0.0.1:8188"
COMFY_TIMEOUT_SEC = 3600  # 작업 하나가 이보다 오래 걸리면 멈춘 것으로 본다
PLAN_MODEL = "qwen3:14b"
VLM_MODEL = "qwen3-vl:8b"
LLM_KEEP_ALIVE = "30s"  # 실행이 강제로 끊겨 unload를 못 해도 Ollama가 이 시간 뒤에 모델을 내린다
DINO_MODEL = "facebook/dinov2-base"

W, H = 1024, 576  # 생성 해상도: 16:9, 32의 배수. Wan 2.2 5B 기본은 1280×704인데, 생성 시간을 줄이려고 낮췄다
OUT_W, OUT_H = 1920, 1080  # 최종 영상
FPS = 24
FRAME_STEP = 4  # 영상 모델의 프레임 수 규칙: Wan 4n+1 (LTX로 바꾸면 8n+1)
SCENE_MIN, SCENE_MAX = 3.0, 5.0
SEEDS = 3  # 씬당 후보 수
CLIP_SEC = 85  # 클립 하나 생성 시간 실측 (M5 Max, FastWan 4스텝, 1024×576). 화면의 예상 시간 안내용

# 검수 기준값. 샘플 몇 곡을 돌려 화면에 나오는 점수를 보고 정한다.
DINO_MIN = 0.45  # 캐릭터 원본과 프레임 유사도(가장 낮은 프레임 기준) 이상
FLICKER_MAX = 4.0  # 프레임 간 변화량 최대치 / 중앙값 이하 (깜빡임·급변)
VLM_TOP = 2  # 수치 통과 후보 중 VLM에 보낼 개수


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))


def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


RUN_START = ("== 전체 실행합니다", "== 키프레임까지 실행합니다")  # 화면 로그는 마지막으로 이 줄이 나온 곳부터 보여준다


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

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "background": {"type": "string"},
        "keyframe_prompt": {"type": "string"},
        "motion_prompt": {"type": "string"},
    },
    "required": ["description", "background", "keyframe_prompt", "motion_prompt"],
}

PLAN_PROMPT = """너는 유아용 동요 2D 애니메이션 연출가다. 노래 한 곡을 짧은 씬으로 나눴고, 지금은 그중 한 씬을 기획한다.
영상은 처음부터 끝까지 한 번도 끊기지 않는 연속 장면이다. 씬마다 앞 씬 영상의 마지막 프레임에서 시작한다.

시나리오 (어떤 내용의 영상인지)
{scenario}

캐릭터 (모두 첫 장면부터 끝까지 함께 나온다)
{characters}

전체 가사
{lyrics}

앞 씬: {prev}
이번 씬: {n}/{total}번째, {dur:.1f}초, {link}
이번 씬 가사: {scene_lyrics}

필드
- description: 장면 설명 한국어 한 줄 (사람이 검수할 때 읽는다)
- background: 배경, 영어. 시나리오·가사에 맞는 구체적인 장소·풍경·시간대 (예: a sunny prehistoric valley with volcanoes,
  palm trees and a blue sky). 흰 배경, 단색 배경, 배경 없음은 안 된다. 앞 씬과 같은 장소면 같은 배경을 쓴다.
- keyframe_prompt: 첫 장면 이미지 프롬프트, 영어 (첫 씬에서만 쓰인다). 모든 캐릭터가 배경 속에 함께 있는 모습,
  캐릭터의 동작·표정, 구도. 2D cartoon, flat colors, children's animation style.
- motion_prompt: 이 씬 {dur:.0f}초 동안의 움직임 프롬프트, 영어. 앞 장면에서 이어지는 캐릭터의 단순한 동작과 카메라 움직임.
  장면 전환·컷·새 인물 등장은 넣지 않는다. 다른 장소를 보여주고 싶으면 카메라를 천천히 움직여 보여준다.
- 프롬프트에서 캐릭터는 짧은 영어 이름(예: the chick, the rabbit)으로만 부르고 색·옷 같은 생김새는 쓰지 않는다.
  생김새는 참조 이미지가 정한다.

조건
- 시나리오의 줄거리와 분위기를 따른다.
- 아이에게 무섭거나 위험한 장면은 넣지 않는다.
- 캐릭터 설명에 있는 배경 표현(흰 배경, 배경 없음 등)은 원본 사진에 대한 설명일 뿐이니 무시한다.
- 동작은 캐릭터 몸에 있는 부위로만 한다. 병아리처럼 팔·손이 없는 캐릭터에게 "arms", "hands"를 쓰면
  영상 모델이 사람 팔을 새로 그려 캐릭터가 바뀐다. 날개를 파닥이기, 깡충 뛰기, 고개 끄덕이기처럼 쓴다."""


def characters(proj):
    """[(원본 이미지, 설명), ...]. 캐릭터 번호는 1부터: characters/1.png, characters/1.txt"""
    pngs = sorted((proj / "characters").glob("*.png"), key=lambda f: int(f.stem))
    return [(f, f.with_suffix(".txt").read_text().strip()) for f in pngs]


def plan(proj):
    """씬마다 프롬프트를 쓴다. 시간 값은 LLM에 출력시키지 않고 코드가 그대로 둔다."""
    m = _load(proj / "manifest.json")
    scenes = m["scenes"]
    ctx = {
        "scenario": (proj / "scenario.txt").read_text().strip(),
        "characters": "\n".join(f"{i}. {desc}" for i, (_, desc) in enumerate(characters(proj), 1)),
        "lyrics": "\n".join(lyric_lines(proj)),
    }
    with llm(PLAN_MODEL):
        for s in scenes:
            if not s.get("description"):
                _plan_scene(s, scenes, ctx)
                _save(proj / "manifest.json", m)
                print(f"기획 {s['id'] + 1}/{len(scenes)}: {s['description']}", flush=True)


def _plan_scene(s, scenes, ctx):
    """한 씬의 장면 설명·배경·키프레임 프롬프트·움직임 프롬프트를 받아 s에 넣는다."""
    prev = scenes[s["id"] - 1].get("description") if s["id"] else None
    prompt = PLAN_PROMPT.format(
        **ctx,
        prev=prev or "없음 (첫 씬)",
        n=s["id"] + 1,
        total=len(scenes),
        dur=s["end"] - s["start"],
        link="앞 씬의 마지막 장면에서 끊김 없이 이어진다" if s["id"] else "영상의 첫 장면",
        scene_lyrics=s["lyrics"] or "(간주, 가사 없음)",
    )
    resp = ollama.chat(
        model=PLAN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=PLAN_SCHEMA,
        options={"num_ctx": 8192, "temperature": 0.7},
        think=False,
        keep_alive=LLM_KEEP_ALIVE,
    )
    s.update(json.loads(resp.message.content))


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


def comfy(workflow, image, out, **values):
    """image(PIL, 흰 배경)를 올리고 워크플로를 실행해 첫 번째 out 확장자 출력 파일을 out에 저장한다."""
    buf = BytesIO()
    image.save(buf, "PNG")
    up = httpx.post(
        f"{COMFY}/upload/image",
        files={"image": (f"kidsyt_{time.time_ns()}.png", buf.getvalue())},
        data={"overwrite": "true"},
    ).raise_for_status().json()
    values = {f"{{{{{k.upper()}}}}}": v for k, v in values.items()}
    values["{{IMAGE}}"] = up["name"]
    wf = _fill(json.loads((WORKFLOWS / workflow).read_text()), values)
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


def ref_image(proj):
    """캐릭터 원본을 번호순으로 왼쪽부터 나란히 붙인 한 장. 워크플로는 참조 이미지를 하나만 받는다.
    영상이 끊기지 않고 이어지므로 모든 캐릭터가 첫 장면부터 함께 나온다."""
    ims = [_on_white(img) for img, _ in characters(proj)]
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


def keyframe_text(s):
    """첫 장면 프롬프트에 배경을 확실히 넣는다: 흰·단색 배경 표현은 씬 배경으로 바꾸고, 배경 문장을 끝에 붙인다."""
    bg = s.get("background", "").strip().rstrip(".")
    if not bg:
        return s["keyframe_prompt"]
    text = NONE_BG.sub("", NO_BG.sub(f"{bg} background", s["keyframe_prompt"]))
    return f"{text.rstrip()} The background is {bg}, filling the whole frame."


def start_image(proj, i):
    """씬 i의 시작 이미지. 첫 씬은 캐릭터로 만든 키프레임, 나머지는 앞 씬 확정 클립의 마지막 프레임."""
    return scene_dir(proj, i) / ("keyframe.png" if i == 0 else "start.png")


def keyframes(proj):
    """첫 씬의 시작 이미지를 모든 캐릭터 원본을 참조해 만든다. 나머지 씬은 앞 클립의 마지막 프레임에서 시작한다."""
    s = _load(proj / "manifest.json")["scenes"][0]
    out = start_image(proj, 0)
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    working(proj, 0, "키프레임 만드는 중")
    try:
        comfy("keyframe.json", ref_image(proj), out, prompt=keyframe_text(s), seed=random.randrange(2**31),
              width=W, height=H)
        print("키프레임 (첫 장면)", flush=True)
    finally:
        comfy_free()  # 에러·중지로 끝나도 ComfyUI 모델을 내린다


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


def score(proj):
    """점수가 없는 후보 클립 전부에 수치 지표를 매긴다 (별도 프로세스에서 실행)."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(DINO_MODEL)
    model = AutoModel.from_pretrained(DINO_MODEL).to(device).eval()

    def embed(images):
        with torch.no_grad():
            out = model(**proc(images=images, return_tensors="pt").to(device)).pooler_output
        return torch.nn.functional.normalize(out, dim=-1)

    # 캐릭터 원본과 비교한다. 클립을 이어 붙이며 캐릭터가 조금씩 변해 가는 것도 잡으려면 시작 프레임이 아니라 원본이 기준이어야 한다
    ref = embed([ref_image(proj)])
    for d in sorted((proj / "scenes").iterdir()):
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
    "properties": {"ok": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["ok", "reason"],
}
VLM_PROMPT = """첫 번째 이미지는 캐릭터 원본이고(여러 명이면 왼쪽부터 나란히), 나머지 4장은 어린이 애니메이션 클립에서 시간 순서대로 뽑은 프레임이다.
클립 속 캐릭터의 형태가 무너졌는지 판정하라.
무너짐: 얼굴이나 몸이 녹거나 뭉개짐, 팔다리·눈·손가락 개수 이상, 원본과 다른 캐릭터로 바뀜, 몸 일부가 갑자기 사라지거나 생김.
- ok: 무너지지 않았으면 true
- reason: 판정 이유 한국어 한 줄"""


def _jpeg(img):
    buf = BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def vlm_check(proj, clip):
    frames = _frames(clip, 512, 288)
    idx = np.linspace(0, len(frames) - 1, 4).astype(int)
    images = [_jpeg(ref_image(proj))] + [_jpeg(Image.fromarray(frames[i])) for i in idx]
    resp = ollama.chat(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": VLM_PROMPT, "images": images}],
        format=VLM_SCHEMA,
        options={"temperature": 0},
        keep_alive=LLM_KEEP_ALIVE,
    )
    return json.loads(resp.message.content)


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
        qa["vlm"][c.name] = vlm_check(proj, c)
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
            still_clip(start_image(proj, s["id"]), d / "clip.mp4", gen_frames(scene_frames(s)))
            qa["fallback"] = f"후보 {SEEDS * 2}개 모두 기준 미달 → 시작 프레임 줌인·줌아웃으로 대체"
            print(f"씬 {s['id'] + 1}: {qa['fallback']}", flush=True)
    _save(d / "qa.json", qa)


def last_frame(video, out, n):
    """완성 영상에 실제로 나오는 마지막 프레임(n-1번째). 클립은 모델 규칙 때문에 씬보다 몇 프레임 길게 생성되고
    합성 때 n프레임으로 잘리므로, 클립의 진짜 마지막 프레임에서 이으면 그만큼 건너뛴다. 짧으면 합성처럼 마지막 프레임을 늘린다."""
    _ffmpeg("-i", str(video), "-vf", f"tpad=stop_mode=clone:stop={n},select=eq(n\\,{n - 1})", "-frames:v", "1", str(out))


def clips(proj):
    """씬마다 앞 씬 확정 클립의 마지막 프레임에서 후보 생성 → ComfyUI 메모리 반환 → 검수.
    앞 씬이 확정돼야 다음 씬의 시작 프레임이 생기므로 한 바퀴에 한 씬씩 (재생성이면 같은 씬을 한 번 더) 돈다."""
    scenes = _load(proj / "manifest.json")["scenes"]
    while todo := [s for s in scenes if not (scene_dir(proj, s["id"]) / "clip.mp4").exists()]:
        ready = []
        for s in todo:
            d, start = scene_dir(proj, s["id"]), start_image(proj, s["id"])
            prev = scene_dir(proj, s["id"] - 1) / "clip.mp4"
            if s["id"] and not start.exists() and prev.exists():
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
                        comfy("i2v.json", _on_white(start_image(proj, s["id"])), out, prompt=s["motion_prompt"],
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


PLAN_FIELDS = ("description", "background", "keyframe_prompt", "motion_prompt", "characters", "link")  # 뒤 둘은 예전 형식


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
    if m := _load(proj / "manifest.json"):  # 기획만 다시: 씬 시간·연결은 두고 기획 내용만 지운다
        for s in m["scenes"]:
            for k in PLAN_FIELDS:
                s.pop(k, None)
        _save(proj / "manifest.json", m)
    shutil.rmtree(proj / "scenes", ignore_errors=True)
    if (proj / "final.mp4").exists():
        (proj / "final.mp4").rename(proj / f"final_이전_{time.strftime('%Y%m%d_%H%M%S')}.mp4")


def reset_scene(proj, i, keyframe=False):
    """씬 i의 결과를 지운다 (시작 이미지는 남긴다. keyframe=True면 첫 씬 키프레임도).
    뒤 씬은 모두 앞 씬의 마지막 프레임에서 이어지므로 시작 이미지가 바뀐다. 함께 지운다."""
    n = len(_load(proj / "manifest.json")["scenes"])
    keep = {"start.png"} | (set() if keyframe else {"keyframe.png"})
    for f in scene_dir(proj, i).glob("*"):
        if f.name not in keep:
            f.unlink()
    for j in range(i + 1, n):
        shutil.rmtree(scene_dir(proj, j), ignore_errors=True)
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
        {"align": align, "score": score}[cmd](proj)
