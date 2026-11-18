"""캐릭터 저장소: 여러 프로젝트가 같이 쓰는 캐릭터와 그 학습 이미지·LoRA.

library/<이름>/
  meta.json      {"id": 영문 고유 id, "desc": 설명}. id로 Kaggle 이름·트리거 단어·LoRA 파일 이름을 만든다
  image.png      캐릭터 원본 (2D 그림이어도 된다)
  base/          3D 기준 그림 후보 c_<번호>.png
  base.png       사람이 고른 3D 기준 그림. 학습 이미지와 프로젝트의 캐릭터 그림이 모두 이 그림을 쓴다
  training/      학습 이미지: 00.png(3D 기준 그림), <번호>.png(고른 것), <번호>_a<시도>.png(생성 시도), picked.json
  lora.json      학습 상태 {"state", "kernel"(Kaggle)·"pod"(RunPod), "url", "file", "trigger", "message", ...}
  job.log        학습 이미지 생성·학습 작업 기록 (화면에 보여준다)
  2d/            2D 화풍 학습 (2D 프로젝트용): base/, base.png(2D 기준 그림), training/, lora.json, samples/ 등 위와 같은 구성.
                 3D 학습 파일은 그대로 두고 따로 학습한다. LoRA 파일은 kidsyt_<id>2d.safetensors, 트리거 단어는 3D와 같다

작업은 프로젝트 실행처럼 별도 프로세스로 돌아서 브라우저를 닫아도 계속된다:
python library.py base|images|train|resume|runpod <이름> [3d|2d]
"""

import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

import pipeline as p

LIBRARY = p.LIBRARY
PROMPTS = p.ROOT / "training/prompts.json"
NOTEBOOK = p.ROOT / "training/kaggle_lora.ipynb"

TRAIN_W, TRAIN_H = 1024, 1024  # 학습 이미지는 긴 변 1024 이상 (BFL 권장)
SIM_MIN = 0.8  # 원본과 유사도가 이보다 낮으면 다시 만든다
RETRIES = 5  # 미달이면 다시 만드는 최대 횟수 (처음 포함 최대 6장). 그래도 미달이면 빨간색으로 표시
SIM_COPY = 0.97  # 이보다 높으면 프롬프트를 무시하고 원본을 거의 그대로 낸 것으로 보고 미달로 친다

KAGGLE_GPU = "NvidiaTeslaT4"
KAGGLE_POLL_SEC = 120  # 학습 상태를 확인하는 간격
KAGGLE_STATUS_RETRIES = 15  # 상태 조회가 이만큼 연속 실패해야(약 30분) 학습 실패로 본다
# Kaggle은 한 번에 12시간까지만 돌린다. 끝내지 못하면 마지막 중간본에서 다음 실행으로 이어 학습한다 (처음 실행 포함 최대 횟수).
# 3000스텝 + DOP는 T4에서 스텝당 약 44초라 한 번에 약 750스텝 → 4번(약 40시간). 무료 GPU는 한 주에 30시간이라 두 주에 걸친다
# (한도가 끝나 실패하면 다음 주에 화면의 이어서 학습으로 잇는다)
KAGGLE_RUNS = 4
JOB_TITLE = {"base": "== 3D 기준 그림 후보를 만듭니다", "images": "== 학습 이미지를 만듭니다", "train": "== 학습을 시작합니다",
             "resume": "== 마지막 중간본에서 이어서 학습합니다", "runpod": "== RunPod에서 학습합니다"}

# RunPod: Kaggle 무료 T4는 bf16을 흉내 내서 스텝당 약 44초다 (3000스텝 + DOP에 약 37시간, 12시간씩 끊어 두 주).
# GPU를 시간 단위로 빌려 같은 노트북을 돌린다. Pod는 켜져 있는 동안 요금이 나가서 끝나든 실패하든 반드시 지운다:
# 학습을 지켜보는 프로세스가 지우고(중지 포함), 그 프로세스가 죽었으면 Pod가 학습을 마치고 RUNPOD_GRACE_SEC 뒤 스스로 지운다
# REST API v2. v1(rest.runpod.io/v1)은 2026-11-15에 없어져 주소를 찾지 못했다 (Pod 만들기·조회 형식도 바뀌었다)
RUNPOD_API = "https://api.runpod.io/v2"
RUNPOD_KEY = Path.home() / ".runpod/api_key"  # console.runpod.io → Settings → API Keys에서 만든 키
RUNPOD_SSH = Path.home() / ".runpod/kidsyt_ed25519"  # Pod 접속용 SSH 키 (처음 쓸 때 만든다)
RUNPOD_IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"  # 공식 PyTorch 템플릿 (SSH 포함). 학습 도구는 노트북이 따로 설치
# 메모리 24GB 이상, 앞쪽부터 빌린다 (v2는 GPU 종류를 하나만 받아서 하나씩 시도한다). Blackwell(RTX 5090 등)은 노트북이 설치하는
# CUDA 12.6 torch가 못 쓴다
RUNPOD_GPUS = ["NVIDIA GeForce RTX 4090", "NVIDIA L40S", "NVIDIA RTX A6000", "NVIDIA A40"]  # A40: 4090·L40S가 다 빌려졌을 때 (2026-11)
RUNPOD_HOURS = 8  # 요금 상한: 노트북이 이 안에 다음 중간 저장까지 못 갈 것 같으면 멈추고, 1시간이 더 지나면 학습을 강제로 끝낸다
RUNPOD_GRACE_SEC = 3600  # 학습이 끝났는데 결과를 받아 가지 않으면(앱이 꺼짐 등) 이만큼 기다렸다가 Pod가 스스로 지운다
RUNPOD_DIR = "/workspace"
# Pod가 스스로 지우는 스크립트. Pod 전용 키(PID 1의 환경 변수)는 REST API에서는 403이고 GraphQL에서는 된다 (2026-11 확인)
RUNPOD_CLEANUP = '''import json, urllib.request
env = dict(x.split("=", 1) for x in open("/proc/1/environ").read().split("\\0") if "=" in x)
q = {"query": 'mutation { podTerminate(input: {podId: "%s"}) }' % env["RUNPOD_POD_ID"]}
req = urllib.request.Request("https://api.runpod.io/graphql", json.dumps(q).encode(),
                             {"Content-Type": "application/json", "Authorization": "Bearer " + env["RUNPOD_API_KEY"]})
print(urllib.request.urlopen(req, timeout=60).read().decode())
'''


# ── 저장소 ───────────────────────────────────────────────────────


def _save_png(img, path):
    """그림을 한 번에 바꾼다: 옆 숨김 파일에 다 쓴 뒤 이름을 바꾼다. 생성이 돌 때 캐릭터 화면이 쓰는 중인 파일을 읽어 멈췄다
    (잘린 PNG: 'unpack_from requires a buffer of at least 4 bytes', 학습 이미지 00.png)."""
    part = path.with_name(f".{path.name}.part")
    img.save(part, format="PNG")
    os.replace(part, path)


def _copy(src, dst):
    """파일 복사도 한 번에 (_save_png와 같은 이유)."""
    part = dst.with_name(f".{dst.name}.part")
    shutil.copy(src, part)
    os.replace(part, dst)


def names():
    LIBRARY.mkdir(exist_ok=True)
    return sorted(d.name for d in LIBRARY.iterdir() if (d / "meta.json").exists())


def char_dir(name):
    return LIBRARY / name


def meta(name):
    return p._load(char_dir(name) / "meta.json")


def clean_name(name):
    return re.sub(r'[\\/:*?"<>|]', "", name).strip(". ")  # 폴더 이름으로 쓰므로 경로 문자 제거


def create(name, image, desc, base=None):
    """새 캐릭터를 저장소에 넣는다. image: 파일 경로나 업로드한 파일. base: 이미 고른 3D 기준 그림 (프로젝트에서 등록할 때)."""
    d = char_dir(name)
    d.mkdir(parents=True)
    _save_png(Image.open(image), d / "image.png")
    if base:
        _save_png(Image.open(base), d / "base.png")
    p._save(d / "meta.json", {"id": uuid.uuid4().hex[:8], "desc": desc})


def set_desc(name, desc):
    """설명만 바꾼다. 학습 이미지·LoRA는 설명을 쓰지 않아 그대로 둔다. 이 캐릭터를 쓰는 프로젝트는 이 설명을 바로 쓴다
    (pipeline.char_desc. 이미 기획한 프롬프트는 그대로라, 바뀐 설명대로 다시 그리려면 그 프로젝트에서 기획부터 다시)."""
    m = meta(name)
    m["desc"] = desc
    p._save(char_dir(name) / "meta.json", m)


def set_height(name, h):
    """키 (기준 1, 예: 퐁퐁이 엄마 1.3). 이 캐릭터를 쓰는 프로젝트의 둘 이상 나오는 컷에서 이 비율로 붙인다 (pipeline.char_height)."""
    m = meta(name)
    m["height"] = round(float(h), 2)
    p._save(char_dir(name) / "meta.json", m)


def set_gait(name, gait):
    """걷는 방식 (two·four, 그 밖: 정하지 않음). 이 캐릭터를 쓰는 프로젝트는 프로젝트에서 따로 정하지 않았으면 이 값을 쓴다
    (pipeline.char_gait). 학습 이미지·LoRA와는 상관없다 (영상·키프레임 프롬프트에 문장으로 들어간다)."""
    m = meta(name)
    if gait in p.GAITS:
        m["gait"] = gait
    else:
        m.pop("gait", None)
    p._save(char_dir(name) / "meta.json", m)


def users(name):
    """이 캐릭터를 쓰는 프로젝트 [(프로젝트 폴더, 캐릭터 번호)] (프로젝트의 characters/<번호>.name이 이 이름)."""
    out = []
    for proj in sorted(p.PROJECTS.iterdir()) if p.PROJECTS.exists() else []:
        for f in sorted((proj / "characters").glob("*.name")) if (proj / "characters").is_dir() else []:
            if f.stem.isdigit() and f.read_text().strip() == name:
                out.append((proj, int(f.stem)))
    return out


def delete(name):
    """저장소에서 캐릭터를 지운다: 폴더(원본·3D 기준 그림·학습 이미지·학습 기록)와 ComfyUI에 설치한 LoRA.
    이 캐릭터를 쓰던 프로젝트는 그림·설명을 복사해 가지고 있어 그대로 두고 연결(.name)만 끊는다: 그 프로젝트에서는 학습 없는
    '이 프로젝트 사진' 캐릭터가 된다 (LoRA 없이 참조 그림으로 그린다). Kaggle에 올린 데이터·노트북은 Kaggle에 남는다.
    학습·생성 중이거나 이 캐릭터를 쓰는 프로젝트가 실행 중이면 지우지 않는다. → 못 지운 이유 또는 None"""
    d = char_dir(name)
    if not (d / "meta.json").exists():
        return "없는 캐릭터입니다."
    if p.running(d):
        return "학습·생성 중에는 지울 수 없습니다. 끝나거나 중지한 뒤에 지우세요."
    if busy := [proj.name for proj, _ in users(name) if p.running(proj)]:
        return f"이 캐릭터를 쓰는 프로젝트가 실행 중입니다: {', '.join(busy)}. 끝나거나 중지한 뒤에 지우세요."
    for f in {x for st in p.STYLES for x in (lora_file(name, st), lora(name, st).get("file"))} - {None, ""}:
        (p.COMFY_LORAS / f).unlink(missing_ok=True)
    for proj, k in users(name):
        (proj / "characters" / f"{k}.name").unlink()
    shutil.rmtree(d)
    return None


def copy_to_project(name, proj, k):
    """저장소 캐릭터를 프로젝트의 캐릭터 k로 넣는다 (그림·설명을 복사하고 저장소 이름으로 연결).
    3D 기준 그림을 골라 두었으면 그 그림이 프로젝트 캐릭터 그림이 되고 원본은 2d/에 둔다. 아니면 원본을 넣고,
    프로젝트를 실행하면 후보를 만들어 화면에서 고르게 한다."""
    d, out = char_dir(name), proj / "characters"
    out.mkdir(parents=True, exist_ok=True)
    if (d / "base.png").exists():
        (out / "2d").mkdir(exist_ok=True)
        shutil.copy(d / "image.png", out / "2d" / f"{k}.png")
        shutil.copy(d / "base.png", out / f"{k}.png")
    else:
        shutil.copy(d / "image.png", out / f"{k}.png")
    (out / f"{k}.txt").write_text(meta(name)["desc"])
    (out / f"{k}.name").write_text(name)


def sdir(name, style="3d"):
    """화풍별 학습 폴더: 3D는 캐릭터 폴더 그대로(예전 구성), 2D는 그 안의 2d/."""
    return char_dir(name) if style == "3d" else char_dir(name) / "2d"


def train_id(name, style="3d"):
    """학습 결과·Kaggle 데이터셋·노트북 이름에 쓰는 id (2D는 뒤에 2d를 붙여 3D와 섞이지 않게)."""
    return meta(name)["id"] + ("" if style == "3d" else style)


def trigger(name):
    return f"kds{meta(name)['id']}"  # 실제 단어와 겹치지 않는 고유 단어 (화풍마다 같다: 한 프로젝트에는 한 화풍 LoRA만 건다)


def lora_file(name, style="3d"):
    return f"kidsyt_{train_id(name, style)}.safetensors"


def lora(name, style="3d"):
    return p._load(sdir(name, style) / "lora.json") or {}


def lora_2d(name):
    """예전 2D 학습 이미지로 학습을 마친 LoRA인지 (3D 영상에는 쓰지 않는다)."""
    info = lora(name)
    return info.get("state") == "done" and info.get("style") != p.STYLE_ID


# ── 3D 기준 그림 ─────────────────────────────────────────────────


def base(name, style="3d"):
    """고른 기준 그림 (그 화풍, 없으면 None)."""
    return f if (f := sdir(name, style) / "base.png").exists() else None


def base_candidates(name, style="3d"):
    return sorted((sdir(name, style) / "base").glob("c_*.png"))


def make_base(name, style="3d"):
    """원본으로 그 화풍의 기준 그림 후보를 새로 만든다 (예전 후보는 지운다)."""
    for f in base_candidates(name, style):
        f.unlink()
    kind = p.STYLE_NAMES[style]
    try:
        p.working(char_dir(name), "base", f"{kind} 기준 그림 후보 만드는 중")
        make = p.make_flats if style == "2d" else p.make_bases
        make(char_dir(name) / "image.png", sdir(name, style) / "base", "c")
    finally:
        p.comfy_free()
        p.working(char_dir(name))
    print(f"== {kind} 기준 그림 후보 {p.BASE_CANDS}장 완료. 화면에서 하나를 고르세요.", flush=True)


def set_base(name, cand=None, data=None, style="3d", original=False):
    """후보(cand: 파일 이름)나 직접 올린 그림(data), original이면 원본(이미 그 화풍 그림일 때)을 그 화풍의 기준 그림으로.
    학습 이미지는 예전 기준 그림으로 만든 것이라 지운다 (다시 만든다). 이미 학습한 LoRA는 남지만, 기준 그림이 바뀌었으니
    다시 학습해야 맞다."""
    src = (char_dir(name) / "image.png" if original else sdir(name, style) / "base" / cand if cand else BytesIO(data))
    sdir(name, style).mkdir(exist_ok=True)
    _save_png(ImageOps.exif_transpose(Image.open(src)), sdir(name, style) / "base.png")
    shutil.rmtree(train_dir(name, style), ignore_errors=True)


# ── 학습 이미지 ──────────────────────────────────────────────────


# 2D 학습 이미지: training/prompts.json의 공통 문장 중 3D 화풍 부분만 2D로 바꾼다 (각도·표정·동작 항목은 같다)
COMMON_3D = "3D animated movie look (soft rounded shapes, smooth materials, soft lighting)"
COMMON_2D = "2D cartoon look (flat colors, clean outlines, simple shading)"


def spec(style="3d"):
    sp = json.loads(PROMPTS.read_text())
    if style == "2d":
        if COMMON_3D not in sp["common"]:
            raise RuntimeError("training/prompts.json의 공통 문장에서 3D 화풍 부분을 찾지 못했습니다 (2D 학습 이미지용으로 바꿀 곳).")
        sp["common"] = sp["common"].replace(COMMON_3D, COMMON_2D)
    return sp


def train_dir(name, style="3d"):
    return sdir(name, style) / "training"


def best_attempt(sims):
    """시도들 {파일 이름: 원본과 유사도} 중 고를 것과 기준 통과 여부. 원본을 거의 그대로 낸 시도는 0점으로 본다."""
    score = {f: 0 if v >= SIM_COPY else v for f, v in sims.items()}
    best = max(score, key=score.get)
    return best, score[best] >= SIM_MIN


def _scorer(ref):
    """이미지 파일 → 원본(ref)과의 DINOv2 유사도."""
    embed = p._dino()
    base = embed([ref])
    return lambda f: round((embed([Image.open(f).convert("RGB")]) @ base.T).item(), 3)


def current(info, it, style="3d"):
    """고른 학습 이미지 기록(info)이 지금 항목(it)·화풍으로 만든 것인지. 예전(3D 전) 2D로 만든 이미지는 다시 만든다."""
    return bool(info) and info.get("name") == it["name"] and info.get("style") == style


def make_images(name, score=None, style="3d"):
    """학습 이미지를 만든다. 그 화풍의 기준 그림을 참조로 번호마다 1장 만들어 기준 그림과 유사도를 재고, SIM_MIN 미만이면 RETRIES번까지
    다시 만든다. 가장 나은 시도를 <번호>.png로 둔다. 이미 고른 번호(직접 올린 것 포함)는 건너뛴다. score: 시험용 대체 점수 함수.
    prompts.json이 바뀌어 번호의 항목이 달라졌거나 다른 화풍으로 만든 번호는 예전 시도를 지우고 새로 만든다."""
    if not base(name, style):
        raise RuntimeError(f"{p.STYLE_NAMES[style]} 기준 그림을 먼저 고르세요 (캐릭터 화면 위쪽).")
    d, sp = train_dir(name, style), spec(style)
    d.mkdir(parents=True, exist_ok=True)
    ref = p._on_white(base(name, style))
    _save_png(ref, d / "00.png")  # 기준 그림도 학습에 넣는다 (원본은 넣지 않는다: 화풍이 섞일 수 있다)
    picked = p._load(d / "picked.json") or {}
    scores = p._load(d / "scores.json") or {}
    todo = [it for it in sp["items"] if not current(picked.get(it["no"]), it, style)]
    for it in todo:  # 예전 항목으로 만든 시도·점수가 새 항목에 섞이지 않게
        for f in d.glob(f"{it['no']}_a*.png"):
            f.unlink()
        scores = {f: v for f, v in scores.items() if not f.startswith(f"{it['no']}_a")}
        picked.pop(it["no"], None)
    score = score or _scorer(ref)
    try:
        for n, it in enumerate(todo, 1):
            no = it["no"]
            p.working(char_dir(name), no, f"{no}번 만드는 중")
            for a in range(1 + RETRIES):
                out = d / f"{no}_a{a}.png"
                if not out.exists():
                    p.comfy("keyframe.json", ref, out, prompt=f"{sp['common']} {it['prompt']}",
                            seed=random.randrange(2**31), width=TRAIN_W, height=TRAIN_H)
                if out.name not in scores:
                    scores[out.name] = score(out)
                    p._save(d / "scores.json", scores)
                best, ok = best_attempt({f: v for f, v in scores.items() if f.startswith(f"{no}_a")})
                if ok:
                    break
            _copy(d / best, d / f"{no}.png")
            picked[no] = {"name": it["name"], "from": best, "sim": scores[best], "ok": ok, "style": style}
            p._save(d / "picked.json", picked)
            mark = "" if ok else f" ⚠ {1 + RETRIES}번 모두 {SIM_MIN} 미만"
            print(f"학습 이미지 {n}/{len(todo)}: {no} {it['name']} · 유사도 {scores[best]}{mark}", flush=True)
    finally:
        p.comfy_free()
        p.working(char_dir(name))
    print("== 학습 이미지 완료. 빨간색 이미지는 다시 올리거나 그대로 학습할 수 있습니다.", flush=True)


def reupload(name, no, file, style="3d"):
    """직접 그린 이미지로 바꾼다. 직접 올린 이미지는 유사도를 재지 않는다."""
    d = train_dir(name, style)
    d.mkdir(parents=True, exist_ok=True)
    _save_png(p._on_white(file), d / f"{no}.png")
    picked = p._load(d / "picked.json") or {}
    picked[no] = {"name": next(it["name"] for it in spec()["items"] if it["no"] == no), "uploaded": True, "style": style}
    p._save(d / "picked.json", picked)


def images(name, style="3d"):
    """번호마다 {"no", "name", "path", "sim", "state"}. state: ok, low(기준 미달), uploaded(직접 올림), missing.
    다른 항목(prompts.json이 바뀌기 전)이나 다른 화풍으로 만든 이미지는 missing으로 본다."""
    d = train_dir(name, style)
    picked = p._load(d / "picked.json") or {}
    out = []
    for it in spec()["items"]:
        info, f = picked.get(it["no"]), d / f"{it['no']}.png"
        if not current(info, it, style):
            info = None
        state = ("missing" if not info or not f.exists() else "uploaded" if info.get("uploaded")
                 else "ok" if info["ok"] else "low")
        out.append({"no": it["no"], "name": it["name"], "path": f, "sim": (info or {}).get("sim"), "state": state})
    return out


def low_count(name, style="3d"):
    return sum(i["state"] == "low" for i in images(name, style))


# ── Kaggle 학습 ──────────────────────────────────────────────────


def kaggle_ready():
    """Kaggle API 키가 있는지 (새 토큰 방식 ~/.kaggle/access_token, 예전 방식 kaggle.json, 환경 변수)."""
    home = Path.home() / ".kaggle"
    return bool(os.environ.get("KAGGLE_API_TOKEN") or (home / "access_token").exists() or (home / "kaggle.json").exists()
                or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")))


def kaggle_api():
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except SystemExit:  # 키가 없으면 kaggle 패키지가 안내를 찍고 프로그램을 끝내려 한다
        raise RuntimeError("Kaggle API 키가 없습니다. 캐릭터 화면의 안내대로 키를 넣으세요.")
    return api


# 2D 학습 노트북: DOP 일반 이름과 확인용 그림 문장의 화풍만 바꾼다
NOTEBOOK_2D = {'DOP_CLASS = "3D cartoon character"': 'DOP_CLASS = "2D cartoon character"',
               "3D animated movie style, soft lighting": "2D cartoon style, flat colors, clean outlines"}


def notebook(name, style="3d"):
    """학습 노트북에 이 캐릭터의 설정(이름·트리거 단어)과 현재 프롬프트의 설명 글을 넣는다. 2D는 화풍 문장도 2D로."""
    nb = json.loads(NOTEBOOK.read_text())
    caps = "CAPTIONS = {  # training/prompts.json의 번호별 설명 글\n" + "".join(
        f'    "{it["no"]}": "{it["caption"]}",\n' for it in spec()["items"]) + "}\n"
    for c in nb["cells"]:
        src = "".join(c["source"])
        if style == "2d":
            for a, b in NOTEBOOK_2D.items():
                src = src.replace(a, b)
        src = re.sub(r'^NAME = "[^"]*"', f'NAME = "{train_id(name, style)}"', src, flags=re.M)
        src = re.sub(r'^TRIGGER = "[^"]*"', f'TRIGGER = "{trigger(name)}"', src, flags=re.M)
        src = re.sub(r"^CAPTIONS = \{.*?^\}\n", lambda _: caps, src, flags=re.M | re.S)
        c["source"] = src.splitlines(True)
    return nb


def _wait_ready(api, ds, sleep, minutes=10):
    """데이터셋이 준비될 때까지 기다린다. 만든 직후 잠깐은 상태 조회가 403(없는 것처럼)으로 실패한다.
    진짜 권한 문제가 숨지 않게 시간이 지나면 마지막 에러를 함께 보여준다."""
    last = None
    for _ in range(minutes * 6):
        try:
            if api.dataset_status(ds) == "ready":
                return ds
        except Exception as e:
            last = e
        sleep(10)
    raise RuntimeError(f"Kaggle 데이터셋이 {minutes}분 안에 준비되지 않았습니다." + (f" 마지막 에러: {last}" if last else ""))


def _publish(api, ds, data, title, notes):
    """폴더를 비공개 데이터셋으로 올린다 (있으면 새 버전)."""
    p._save(data / "dataset-metadata.json", {"title": title, "id": ds, "licenses": [{"name": "CC0-1.0"}]})
    try:
        api.dataset_status(ds)
        resp = api.dataset_create_version(str(data), notes, quiet=True)
    except Exception:  # 아직 없는 데이터셋
        resp = api.dataset_create_new(str(data), public=False, quiet=True)
    if getattr(resp, "error", None):
        raise RuntimeError(f"Kaggle 데이터셋 올리기 실패: {resp.error}")


def _upload(api, name, user, work, sleep=time.sleep, style="3d"):
    """학습 이미지를 비공개 데이터셋으로 올리고(있으면 새 버전) 준비될 때까지 기다린다."""
    c = train_id(name, style)
    ds = f"{user}/kidsyt-{c}"
    data = work / "data"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    shutil.copy(train_dir(name, style) / "00.png", data / "00.png")
    for it in images(name, style):  # 지금 목록의 이미지만 (예전 목록에서 남은 번호 파일은 올리지 않는다)
        shutil.copy(it["path"], data / it["path"].name)
    _publish(api, ds, data, f"kidsyt {c}", "학습 이미지 갱신")
    return _wait_ready(api, ds, sleep)


def _upload_resume(api, name, user, work, ckpt, sleep=time.sleep, style="3d"):
    """이어서 학습할 중간본(LoRA + optimizer.pt)을 따로 비공개 데이터셋으로 올린다. 노트북의 이어하기 칸이 찾아 쓴다.
    파일이 수백 MB라 준비되는 데 더 오래 걸릴 수 있다."""
    rid = train_id(name, style)
    ds = f"{user}/kidsyt-{rid}-resume"
    data = work / "resume_data"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    shutil.copy(ckpt, data / ckpt.name)
    if (opt := ckpt.parent / "optimizer.pt").exists():
        shutil.copy(opt, data / "optimizer.pt")
    _publish(api, ds, data, f"kidsyt {rid} resume", ckpt.stem)
    return _wait_ready(api, ds, sleep, minutes=30)


def _push(api, name, user, sources, work, style="3d"):
    """학습 노트북을 비공개로 올린다. 올리면 Kaggle이 GPU에서 바로 실행한다. sources: 붙일 데이터셋 (학습 이미지, 이어할 중간본)."""
    cid = train_id(name, style)
    kernel = work / "kernel"
    shutil.rmtree(kernel, ignore_errors=True)
    kernel.mkdir(parents=True)
    (kernel / "train.ipynb").write_text(json.dumps(notebook(name, style), ensure_ascii=False))
    p._save(kernel / "kernel-metadata.json", {
        "id": f"{user}/kidsyt-train-{cid}", "title": f"kidsyt train {cid}", "code_file": "train.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": list(sources), "competition_sources": [], "kernel_sources": [],
    })
    resp = api.kernels_push(str(kernel), acc=KAGGLE_GPU)
    if getattr(resp, "error", None):
        raise RuntimeError(f"Kaggle 노트북 올리기 실패: {resp.error}")
    return f"{user}/kidsyt-train-{cid}", getattr(resp, "url", "")


def checkpoint(api, kernel, cid, work):
    """Kaggle 실행(마지막 버전)이 남긴 가장 늦은 중간본을 받는다 → (스텝, LoRA 파일) 또는 None.
    노트북이 시간 제한 전에 스스로 멈췄으면 진행 기록(<id>_progress.json)에, Kaggle이 강제로 끊었으면 실행 기록의
    'Saved checkpoint to …<id>_<스텝>.safetensors' 줄에 마지막 스텝이 있다. 같은 스텝의 optimizer.pt도 함께 받는다."""
    dl = work / "resume"
    shutil.rmtree(dl, ignore_errors=True)
    dl.mkdir(parents=True)
    try:
        api.kernels_output(kernel, str(dl), file_pattern=rf"(^|/){cid}_progress\.json$", force=True)  # 실행 기록(.log)도 함께 온다
    except ValueError:  # Kaggle에 노트북이 없다 (지웠다). 같은 이름으로 다시 올리면 새로 생긴다
        return None
    step = None
    if prog := next(dl.rglob(f"{cid}_progress.json"), None):
        step = json.loads(prog.read_text()).get("step")
    if not step:
        found = [int(x) for f in dl.glob("*.log") for x in re.findall(rf"{cid}_(\d{{9}})\.safetensors", f.read_text())]
        step = max(found, default=None)
    if not step:
        return None
    name = f"{cid}_{step:09d}.safetensors"
    api.kernels_output(kernel, str(dl), file_pattern=rf"(^|/)({re.escape(name)}|optimizer\.pt)$", force=True)
    ckpt = next(dl.rglob(name), None)
    return (step, ckpt) if ckpt else None


def _resume_ck(api, info, cid, work):
    """끊긴 학습의 마지막 중간본 → (스텝, 파일) 또는 None. Kaggle 마지막 실행(api가 있으면)에서 찾고, 없으면(그 실행이 중간본을 남기기 전에
    실패했거나 노트북을 지웠으면) 그 실행이 이어받으려던 중간본의 로컬 사본(올릴 때 남긴 resume_data)."""
    ck = checkpoint(api, info["kernel"], cid, work) if api and info.get("kernel") else None
    old = work / "resume_data" / f"{cid}_{info.get('resumed_from', 0):09d}.safetensors"
    if not ck and info.get("resumed_from") and old.exists():
        shutil.copytree(old.parent, work / "resume", dirs_exist_ok=True)  # resume_data는 올릴 때 지우는 폴더라 옮겨 둔다
        ck = (info["resumed_from"], work / "resume" / old.name)
    return ck


def _install(name, out, info, save, style="3d"):
    """받은 학습 결과(out)의 LoRA를 ComfyUI에 넣고 확인용 그림을 저장소에 둔다."""
    c, d = train_id(name, style), sdir(name, style)
    found = next(out.rglob(f"{c}.safetensors"), None)
    if not found:
        raise RuntimeError("학습 결과에 LoRA 파일이 없습니다. 학습 기록을 확인하세요.")
    p.COMFY_LORAS.mkdir(parents=True, exist_ok=True)
    shutil.copy(found, p.COMFY_LORAS / lora_file(name, style))
    shutil.rmtree(d / "samples", ignore_errors=True)  # 학습 중 만든 확인용 그림
    if (samples := out / "output" / c / "samples").exists():
        shutil.copytree(samples, d / "samples")
    save(state="done", file=lora_file(name, style), trigger=trigger(name), message="")
    print(f"== 학습 완료: {lora_file(name, style)} (트리거 단어 {trigger(name)})"
          + (f" · {info['partial']} 중간본" if info.get("partial") else ""), flush=True)


def _progress(out, cid):
    """학습 결과의 진행 기록 {"step", "steps", "done"}. 진행 기록을 남기기 전 노트북이면 None (끝까지 돌았으면 완료로 본다)."""
    f = next(out.rglob(f"{cid}_progress.json"), None)
    return json.loads(f.read_text()) if f else None


def train(name, api=None, sleep=time.sleep, resume=False, style="3d"):
    """학습 이미지를 Kaggle에 올려 학습을 맡기고, 끝날 때까지 상태를 확인해 결과 LoRA를 ComfyUI에 넣는다.
    이미 맡긴 학습이 진행 중이면(화면을 다시 띄운 경우 등) 올리지 않고 상태 확인부터 이어 한다.
    Kaggle은 한 번에 12시간까지만 돌려서, 노트북이 그 전에 마지막 중간 저장에서 스스로 멈춘다. 그러면 그 중간본을 받아 따로 올리고
    다음 실행에서 이어 학습한다 (KAGGLE_RUNS번까지 자동). resume: 실패한 학습을 마지막 중간본에서 이어 한다 (화면의 이어서 학습).
    style: 학습할 화풍 (2D는 library/<이름>/2d/)."""
    d, work = sdir(name, style), sdir(name, style) / "kaggle"
    cid = train_id(name, style)
    info = lora(name, style)
    api = api or kaggle_api()
    user = api.get_config_value(api.CONFIG_NAME_USER)

    def save(**kw):
        info.update(kw, updated=time.strftime("%Y-%m-%d %H:%M"))
        p._save(d / "lora.json", info)

    def launch(ck=None):
        save(state="uploading")
        if ck:  # 이어 할 때 학습 이미지는 그대로다 (이미 올린 데이터셋을 다시 붙인다)
            print(f"{ck[0]}스텝 중간본을 올립니다 (수백 MB라 몇 분 걸릴 수 있다)", flush=True)
            sources = [f"{user}/kidsyt-{cid}", _upload_resume(api, name, user, work, ck[1], sleep, style)]
        else:
            print("Kaggle에 학습 이미지를 올립니다", flush=True)
            sources = [_upload(api, name, user, work, sleep, style)]
        kernel, url = _push(api, name, user, sources, work, style)
        save(state="queued", kernel=kernel, url=url)
        print(f"학습을 맡겼습니다 ({info['run']}번째 실행" + (f", {ck[0]}스텝부터" if ck else "") + f"): {url}", flush=True)

    try:
        if info.get("state") not in ("queued", "running"):
            ck = None
            if resume:
                if not info.get("kernel"):
                    raise RuntimeError("이어서 할 Kaggle 학습 기록이 없습니다. Kaggle로 학습이나 RunPod로 학습을 누르세요.")
                print("Kaggle에서 마지막 중간본을 찾습니다", flush=True)
                ck = _resume_ck(api, info, cid, work)
                if not ck:
                    raise RuntimeError("Kaggle에 이어서 학습할 중간본이 남아 있지 않습니다 (시간 초과로 끊기면서 저장 파일이 남지 않았을 수 "
                                       "있다). Kaggle로 학습(처음부터)이나 RunPod로 학습을 누르세요. 이제 노트북이 12시간 전에 스스로 멈춰 중간본을 남깁니다.")
            run = info.get("run", 1) + 1 if ck else 1
            info.clear()
            save(started=time.strftime("%Y-%m-%d %H:%M"), style=style, run=run, resumed_from=ck[0] if ck else 0)
            launch(ck)
        while True:
            state = _wait(api, info, save, sleep)
            out = work / "output"
            shutil.rmtree(out, ignore_errors=True)
            if state == "complete":
                api.kernels_output(info["kernel"], str(out), file_pattern=rf"^{cid}\.safetensors$|samples/|{cid}_progress\.json$",
                                   force=True)
                prog = _progress(out, cid)
                if not prog or prog.get("done"):
                    break
                print(f"Kaggle 시간 제한 전에 {prog['step']}/{prog['steps']}스텝에서 멈췄습니다", flush=True)
            # 끝나지 못함: 시간 제한 전에 스스로 멈췄거나 Kaggle이 끊었다. 앞으로 나간 중간본이 있으면 다음 실행에서 이어 한다
            ck = checkpoint(api, info["kernel"], cid, work)
            if ck and ck[0] > info.get("resumed_from", 0) and info.get("run", 1) < KAGGLE_RUNS:
                save(run=info.get("run", 1) + 1, resumed_from=ck[0])
                launch(ck)
                continue
            if state == "complete" and next(out.rglob(f"{cid}.safetensors"), None):  # 횟수를 다 썼다: 마지막 중간본이라도 쓴다
                print(f"Kaggle 실행 {info.get('run', 1)}번으로 끝내지 못해 {prog['step']}/{prog['steps']}스텝 중간본을 씁니다", flush=True)
                info["partial"] = f"{prog['step']}/{prog['steps']}스텝"
                break
            if ck and info.get("run", 1) >= KAGGLE_RUNS:
                raise RuntimeError(f"Kaggle 실행 {KAGGLE_RUNS}번으로도 끝나지 않았습니다 (마지막 중간본 {ck[0]}스텝). "
                                   "이어서 학습을 누르면 한 번 더 이어 합니다.")
            raise RuntimeError(f"Kaggle 학습이 끝나지 못했습니다 ({state}). {info.get('failure') or ''}".strip())
        _install(name, out, info, save, style)
    except Exception as e:
        if info.get("kernel"):  # 실패 원인을 볼 수 있게 Kaggle 실행 기록을 받아 둔다
            try:
                api.kernels_output(info["kernel"], str(work / "output"), file_pattern=r"^$", force=True)
            except Exception:
                pass
        save(state="error", message=str(e))
        raise


def _wait(api, info, save, sleep):
    """Kaggle 학습이 끝날 때까지 상태를 확인한다 → 마지막 상태 (complete, error 등). 조회가 잠깐 실패해도 바로 실패로 보지 않는다."""
    fails = 0
    while True:
        try:
            st = api.kernels_status(info["kernel"])
            fails = 0
        except Exception as e:  # Kaggle이 가끔 한동안 403을 준다. 학습은 계속 돌고 있으니 바로 실패로 보지 않는다
            fails += 1
            if fails >= KAGGLE_STATUS_RETRIES:
                raise RuntimeError(f"Kaggle 학습 상태를 {fails}번 연속 확인하지 못했습니다: {e}")
            sleep(KAGGLE_POLL_SEC)
            continue
        state = st.status.name.lower()
        if state != info["state"]:
            print(f"Kaggle 상태: {state}", flush=True)
        save(state=state, failure=getattr(st, "failure_message", "") or "")
        if state not in ("queued", "running"):
            return state
        sleep(KAGGLE_POLL_SEC)


def runpod_ready():
    return RUNPOD_KEY.exists()


def runpod_api(method, path, **kw):
    """RunPod REST API. 실패하면 응답 내용과 함께 알린다 (빌릴 GPU가 없을 때, 잔액이 없을 때 등)."""
    import httpx

    r = httpx.request(method, RUNPOD_API + path, headers={"Authorization": f"Bearer {RUNPOD_KEY.read_text().strip()}"},
                      timeout=60, **kw)
    if r.is_error:
        raise RuntimeError(f"RunPod {method} {path} 실패 ({r.status_code}): {r.text[:300]}")
    return r.json() if r.content else {}


def _sh(args):
    """ssh·scp·ssh-keygen을 실행해 출력을 돌려준다. 시간 초과도 실패(RuntimeError)로 알려 상태 확인이 다시 시도하게 한다."""
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{args[0]}이 30분 안에 끝나지 않았습니다")
    if r.returncode:
        raise RuntimeError(f"{args[0]} 실패: {(r.stderr or r.stdout).strip()[-300:]}")
    return r.stdout


def runpod_script(name, style="3d"):
    """학습 노트북의 코드 칸을 이어 붙인 스크립트. 경로를 Pod에 맞추고, Kaggle 12시간 제한 대신 RunPod 요금 상한까지 돈다."""
    code = "\n\n".join("".join(c["source"]) for c in notebook(name, style)["cells"] if c["cell_type"] == "code")
    code = code.replace("/kaggle/input", f"{RUNPOD_DIR}/input").replace("/kaggle/working", f"{RUNPOD_DIR}/working")
    return re.sub(r"^TIME_LIMIT_H = [\d.]+", f"TIME_LIMIT_H = {float(RUNPOD_HOURS)}", code, flags=re.M)


def train_runpod(name, rp=None, sh=None, sleep=time.sleep, style="3d"):
    """RunPod Pod를 빌려 학습 이미지(끊긴 학습이 있으면 그 마지막 중간본도)와 학습 스크립트를 SSH로 올려 돌리고,
    끝나면 결과 LoRA를 받아 ComfyUI에 넣는다. 끝나든 실패하든 중지하든 Pod는 지운다.
    학습이 도는 중에 이 프로세스만 다시 뜨면(상태 다시 확인) 올리지 않고 상태 확인부터 이어 한다. style: 학습할 화풍."""
    d, work = sdir(name, style), sdir(name, style) / "runpod"
    cid = train_id(name, style)
    info = lora(name, style)
    rp, sh = rp or runpod_api, sh or _sh
    D = RUNPOD_DIR

    def save(**kw):
        info.update(kw, updated=time.strftime("%Y-%m-%d %H:%M"))
        p._save(d / "lora.json", info)

    def opts():
        return ["-i", str(RUNPOD_SSH), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", "-o", "BatchMode=yes"]

    def ssh(cmd):
        ip, port = info["ssh"]
        return sh(["ssh", *opts(), "-p", str(port), f"root@{ip}", cmd])

    def up(files, dst):
        ip, port = info["ssh"]
        sh(["scp", "-r", *opts(), "-P", str(port), *map(str, files), f"root@{ip}:{dst}"])

    def down(src, dst):
        ip, port = info["ssh"]
        sh(["scp", "-r", *opts(), "-P", str(port), f"root@{ip}:{src}", str(dst)])

    try:
        if not (info.get("state") == "running" and info.get("pod")):  # 새로 시작
            ck = None
            if info.get("state") == "error":  # 끊긴 학습: 마지막 중간본부터 (Kaggle에서 찾고, 없으면 로컬 사본)
                try:
                    kapi = kaggle_api() if info.get("kernel") else None
                except RuntimeError:
                    kapi = None
                ck = _resume_ck(kapi, info, cid, d / "kaggle")
            run = info.get("run", 1) + 1 if ck else 1
            if stale := info.get("pod"):  # 준비하다 끊긴 Pod가 남아 있으면 지운다
                rp("DELETE", f"/pods/{stale}")
            info.clear()
            save(state="uploading", started=time.strftime("%Y-%m-%d %H:%M"), style=style, run=run,
                 resumed_from=ck[0] if ck else 0)
            if not RUNPOD_SSH.exists():
                RUNPOD_SSH.parent.mkdir(parents=True, exist_ok=True)
                sh(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "kidsyt", "-f", str(RUNPOD_SSH)])
            body = {"name": f"kidsyt-train-{cid}", "image": RUNPOD_IMAGE, "cloud": "SECURE", "disk": 80, "ports": ["22/tcp"],
                    "env": {"PUBLIC_KEY": Path(f"{RUNPOD_SSH}.pub").read_text().strip()}}
            pod, why = None, []
            for gpu in RUNPOD_GPUS:  # 빌릴 수 있는 것이 없으면 다음 종류로
                try:
                    pod = rp("POST", "/pods", json={**body, "gpu": {"id": gpu, "count": 1}})
                    break
                except RuntimeError as e:
                    why.append(str(e))
            if not pod:
                raise RuntimeError("RunPod에서 빌릴 수 있는 GPU가 없습니다.\n" + "\n".join(why))
            save(pod=pod["id"], url="https://console.runpod.io/pods")
            print(f"RunPod Pod를 빌렸습니다 ({gpu}, 시간당 ${pod.get('cost', '?')}). 준비되기를 기다립니다", flush=True)
            for _ in range(120):  # 이미지 받기 등 최대 20분. SSH 주소는 ssh.direct (22/tcp 공개 포트가 생기면)
                st = rp("GET", f"/pods/{pod['id']}")
                direct = (st.get("ssh") or {}).get("direct") or {}
                if st.get("status") == "RUNNING" and direct.get("host") and direct.get("port"):
                    break
                sleep(10)
            else:
                raise RuntimeError("RunPod Pod가 20분 안에 준비되지 않았습니다.")
            save(ssh=[direct["host"], direct["port"]])
            for i in range(30):  # SSH가 뜰 때까지
                try:
                    ssh(f"mkdir -p {D}/input/resume")
                    break
                except RuntimeError:
                    if i == 29:
                        raise
                    sleep(10)
            stage = work / "upload"
            shutil.rmtree(stage, ignore_errors=True)
            (stage / "data").mkdir(parents=True)
            shutil.copy(train_dir(name, style) / "00.png", stage / "data/00.png")
            for it in images(name, style):
                shutil.copy(it["path"], stage / "data" / it["path"].name)
            (stage / "train.py").write_text(runpod_script(name, style))
            (stage / "cleanup.py").write_text(RUNPOD_CLEANUP)
            print("학습 이미지" + (f"와 {ck[0]}스텝 중간본" if ck else "") + "을 올립니다", flush=True)
            up([stage / "data"], f"{D}/input/")
            if ck:
                up([ck[1], *[f for f in [ck[1].parent / "optimizer.pt"] if f.exists()]], f"{D}/input/resume/")
            up([stage / "train.py", stage / "cleanup.py"], f"{D}/")
            # 학습 → 종료 코드 기록 → (결과를 받아 갈 시간을 두고) Pod가 스스로 지운다.
            # 명령은 nohup 하나만 백그라운드로: 'cd … && nohup … &'이면 & 가 줄 전체에 걸려 학습이 끝날 때까지 SSH가 돌아오지 않는다
            ssh(f"nohup bash -c 'cd {D}; (python -c \"import IPython\" || pip install -q ipython) > /dev/null 2>&1; "
                f"timeout {RUNPOD_HOURS + 1}h python -u train.py > run.log 2>&1; echo $? > exit_code; "
                f"sleep {RUNPOD_GRACE_SEC}; python cleanup.py > cleanup.log 2>&1' > /dev/null 2>&1 < /dev/null &")
            save(state="running")
            print(f"학습을 시작했습니다 ({info['run']}번째 실행" + (f", {ck[0]}스텝부터" if ck else "") + ")", flush=True)
        fails, last = 0, None
        while True:
            sleep(KAGGLE_POLL_SEC)
            try:
                code, _, line = ssh(f"cat {D}/exit_code 2>/dev/null; echo '|'; "
                                    f"tail -c 3000 {D}/run.log 2>/dev/null | tr '\\r' '\\n' | grep . | tail -n 1").partition("|")
                fails = 0
            except RuntimeError as e:  # 잠깐 끊길 수 있다. Pod가 꺼졌거나 오래 안 되면 실패
                fails += 1
                if rp("GET", f"/pods/{info['pod']}").get("status") != "RUNNING" or fails >= KAGGLE_STATUS_RETRIES:
                    raise RuntimeError(f"RunPod Pod에 접속하지 못했습니다 ({fails}번): {e}")
                continue
            if (line := line.strip()) and line != last:
                print(line, flush=True)
                last = line
            if code := code.strip():
                break
        if code != "0":
            raise RuntimeError(f"RunPod 학습이 실패했습니다 (종료 코드 {code}).\n" + ssh(f"tail -n 20 {D}/run.log"))
        out = work / "output"
        shutil.rmtree(out, ignore_errors=True)
        (out / "output" / cid).mkdir(parents=True)
        down(f"{D}/working/{cid}.safetensors", out)
        down(f"{D}/working/{cid}_progress.json", out)
        try:
            down(f"{D}/working/output/{cid}/samples", out / "output" / cid)
        except RuntimeError:  # 확인용 그림은 없어도 된다
            pass
        if (prog := _progress(out, cid)) and not prog.get("done"):
            info["partial"] = f"{prog['step']}/{prog['steps']}스텝"
            print(f"RunPod 요금 상한({RUNPOD_HOURS}시간) 안에 끝내지 못해 {info['partial']} 중간본을 씁니다", flush=True)
        _install(name, out, info, save, style)
    except BaseException as e:  # 중지(SIGTERM → SystemExit)도 실패로 남긴다
        save(state="error", message=str(e) or type(e).__name__)
        raise
    finally:
        if pod_id := info.pop("pod", None):
            info.pop("ssh", None)
            try:
                rp("DELETE", f"/pods/{pod_id}")
                print("RunPod Pod를 지웠습니다", flush=True)
            except Exception as e:
                info["message"] = (f"RunPod Pod({pod_id})를 지우지 못했습니다. 요금이 계속 나가니 console.runpod.io에서 직접 지우세요: {e}\n"
                                   + info.get("message", ""))
                print(info["message"], flush=True)
            save()


def log_tail(name, n=20, style="3d"):
    """마지막 Kaggle 실행 기록에서 실패 원인 부분: 마지막 오류(Traceback·Error·SystemExit)부터, 없으면 끝 n줄.
    기록은 [{"stream_name", "time", "data"}, ...] 형식이고, 끝에는 Kaggle이 노트북을 HTML로 바꾸는 nbconvert 기록이
    붙어 실패 원인을 가리므로 뺀다."""
    logs = sorted((sdir(name, style) / "kaggle" / "output").glob("*.log"))
    if not logs:
        return ""
    text = logs[-1].read_text()
    try:
        text = "".join(e.get("data", "") for e in json.loads(text))
    except (ValueError, AttributeError):  # 형식이 다르면 data 값만 뽑는다
        if parts := re.findall(r'"data":\s*"((?:[^"\\]|\\.)*)"', text):
            text = "".join(json.loads(f'"{x}"') for x in parts)
    lines, skip = [], False
    for line in text.splitlines():
        if skip or not line.strip():  # nbconvert 경고 다음 줄은 그 경고가 가리키는 코드 한 줄
            skip = False
            continue
        if "nbconvert" in line or "NbConvertApp" in line:
            skip = "Warning" in line
            continue
        lines.append(line)
    errs = [i for i, line in enumerate(lines) if re.match(r"[\w.]*(Error|Exception|SystemExit)\b", line.strip())]
    if not errs:
        return "\n".join(lines[-n:])
    tbs = [i for i, line in enumerate(lines[:errs[-1]]) if line.startswith("Traceback")]
    start = tbs[-1] if tbs and errs[-1] - tbs[-1] < 2 * n else max(errs[-1] - 3, 0)  # 오류의 Traceback부터
    return "\n".join(lines[start:][:2 * n])


# ── 작업 실행 ────────────────────────────────────────────────────


def start(name, job, style="3d"):
    """기준 그림 후보(base), 학습 이미지 생성(images), Kaggle 학습(train), 이어서 학습(resume), RunPod 학습(runpod)을 별도
    프로세스로 띄운다. style: 3d·2d (캐릭터 하나에 작업은 화풍과 상관없이 한 번에 하나)."""
    d = char_dir(name)
    if p.running(d):
        return
    cmd = [sys.executable, __file__, job, name, style]
    # 잠자기 방지: 생성은 이 Mac에서 돌고, RunPod 학습은 끝나면 결과를 받아 Pod를 지워야 한다 (Kaggle 학습은 Kaggle에서 돈다)
    if job in ("base", "images", "runpod") and Path("/usr/bin/caffeinate").exists():
        cmd = ["/usr/bin/caffeinate", "-i", *cmd]
    with open(d / "job.log", "a") as log:  # 화면은 마지막 시작 줄부터만 보여준다
        log.write(JOB_TITLE[job].replace("3D ", "") + f" ({p.STYLE_NAMES[style]})\n")
        log.flush()
        subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=p.ROOT)


def job_log(name):
    f = char_dir(name) / "job.log"
    lines = f.read_text().splitlines() if f.exists() else []
    starts = [i for i, line in enumerate(lines) if line.startswith(tuple(JOB_TITLE.values()) + tuple(t.replace("3D ", "") for t in JOB_TITLE.values()))]
    return lines[starts[-1]:] if starts else lines


if __name__ == "__main__":
    job, name = sys.argv[1], sys.argv[2]
    style = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] in p.STYLES else "3d"
    d = char_dir(name)
    for _ in range(20):  # 화면이 실행 여부를 확인하느라 잠깐 잠금을 쥘 수 있다
        if lock := p._lock(d):
            break
        time.sleep(0.1)
    else:
        sys.exit("이미 실행 중입니다.")
    (d / "run.pid").write_text(str(os.getpgrp()))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("중지됨"))
    {"base": lambda n: make_base(n, style), "images": lambda n: make_images(n, style=style),
     "train": lambda n: train(n, style=style), "resume": lambda n: train(n, resume=True, style=style),
     "runpod": lambda n: train_runpod(n, style=style)}[job](name)
