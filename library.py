"""캐릭터 저장소: 여러 프로젝트가 같이 쓰는 캐릭터와 그 학습 이미지·LoRA.

library/<이름>/
  meta.json      {"id": 영문 고유 id, "desc": 설명}. id로 Kaggle 이름·트리거 단어·LoRA 파일 이름을 만든다
  image.png      캐릭터 원본 (2D 그림이어도 된다)
  base/          3D 기준 그림 후보 c_<번호>_<모델>.png (klein·Qwen)
  base.png       사람이 고른 3D 기준 그림. 학습 이미지와 프로젝트의 캐릭터 그림이 모두 이 그림을 쓴다
  training/      학습 이미지: 00.png(3D 기준 그림), <번호>.png(고른 것), <번호>_a<시도>.png(생성 시도), picked.json
  lora.json      Kaggle 학습 상태 {"state", "kernel", "url", "file", "trigger", "message", ...}
  job.log        학습 이미지 생성·학습 작업 기록 (화면에 보여준다)

작업은 프로젝트 실행처럼 별도 프로세스로 돌아서 브라우저를 닫아도 계속된다: python library.py base|images|train <이름>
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
JOB_TITLE = {"base": "== 3D 기준 그림 후보를 만듭니다", "images": "== 학습 이미지를 만듭니다", "train": "== 학습을 시작합니다"}


# ── 저장소 ───────────────────────────────────────────────────────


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
    Image.open(image).save(d / "image.png")
    if base:
        Image.open(base).save(d / "base.png")
    p._save(d / "meta.json", {"id": uuid.uuid4().hex[:8], "desc": desc})


def set_desc(name, desc):
    """설명만 바꾼다. 학습 이미지·LoRA는 설명을 쓰지 않아 그대로 둔다.
    이미 만든 프로젝트는 설명을 복사해 가지고 있어 바뀌지 않는다 (프로젝트 화면의 수정에서 바꾼다)."""
    m = meta(name)
    m["desc"] = desc
    p._save(char_dir(name) / "meta.json", m)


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


def trigger(name):
    return f"kds{meta(name)['id']}"  # 실제 단어와 겹치지 않는 고유 단어


def lora_file(name):
    return f"kidsyt_{meta(name)['id']}.safetensors"


def lora(name):
    return p._load(char_dir(name) / "lora.json") or {}


def lora_2d(name):
    """예전 2D 학습 이미지로 학습을 마친 LoRA인지 (3D 영상에는 쓰지 않는다)."""
    info = lora(name)
    return info.get("state") == "done" and info.get("style") != p.STYLE_ID


# ── 3D 기준 그림 ─────────────────────────────────────────────────


def base(name):
    """고른 3D 기준 그림 (없으면 None)."""
    return f if (f := char_dir(name) / "base.png").exists() else None


def base_candidates(name):
    return sorted((char_dir(name) / "base").glob("c_*.png"))


def make_base(name):
    """원본으로 3D 기준 그림 후보를 새로 만든다 (예전 후보는 지운다)."""
    for f in base_candidates(name):
        f.unlink()
    try:
        p.working(char_dir(name), "base", "3D 기준 그림 후보 만드는 중")
        p.make_bases(char_dir(name) / "image.png", char_dir(name) / "base", "c")
    finally:
        p.comfy_free()
        p.working(char_dir(name))
    print(f"== 3D 기준 그림 후보 {p.BASE_CANDS}장 완료. 화면에서 하나를 고르세요.", flush=True)


def set_base(name, cand=None, data=None):
    """후보(cand: 파일 이름)나 직접 올린 3D 그림(data)을 기준 그림으로. 학습 이미지는 예전 기준 그림으로 만든 것이라 지운다
    (다시 만든다). 이미 학습한 LoRA는 남지만, 기준 그림이 바뀌었으니 다시 학습해야 맞다."""
    src = char_dir(name) / "base" / cand if cand else BytesIO(data)
    ImageOps.exif_transpose(Image.open(src)).save(char_dir(name) / "base.png")
    shutil.rmtree(train_dir(name), ignore_errors=True)


# ── 학습 이미지 ──────────────────────────────────────────────────


def spec():
    return json.loads(PROMPTS.read_text())


def train_dir(name):
    return char_dir(name) / "training"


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


def current(info, it):
    """고른 학습 이미지 기록(info)이 지금 항목(it)·화풍으로 만든 것인지. 예전 2D로 만든 이미지는 다시 만든다."""
    return bool(info) and info.get("name") == it["name"] and info.get("style") == p.STYLE_ID


def make_images(name, score=None):
    """학습 이미지를 만든다. 3D 기준 그림을 참조로 번호마다 1장 만들어 기준 그림과 유사도를 재고, SIM_MIN 미만이면 RETRIES번까지
    다시 만든다. 가장 나은 시도를 <번호>.png로 둔다. 이미 고른 번호(직접 올린 것 포함)는 건너뛴다. score: 시험용 대체 점수 함수.
    prompts.json이 바뀌어 번호의 항목이 달라졌거나 예전 화풍(2D)으로 만든 번호는 예전 시도를 지우고 새로 만든다."""
    if not base(name):
        raise RuntimeError("3D 기준 그림을 먼저 고르세요 (캐릭터 화면 위쪽).")
    d, sp = train_dir(name), spec()
    d.mkdir(parents=True, exist_ok=True)
    ref = p._on_white(base(name))
    ref.save(d / "00.png")  # 기준 그림도 학습에 넣는다 (2D 원본은 넣지 않는다: 화풍이 섞인다)
    picked = p._load(d / "picked.json") or {}
    scores = p._load(d / "scores.json") or {}
    todo = [it for it in sp["items"] if not current(picked.get(it["no"]), it)]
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
            shutil.copy(d / best, d / f"{no}.png")
            picked[no] = {"name": it["name"], "from": best, "sim": scores[best], "ok": ok, "style": p.STYLE_ID}
            p._save(d / "picked.json", picked)
            mark = "" if ok else f" ⚠ {1 + RETRIES}번 모두 {SIM_MIN} 미만"
            print(f"학습 이미지 {n}/{len(todo)}: {no} {it['name']} · 유사도 {scores[best]}{mark}", flush=True)
    finally:
        p.comfy_free()
        p.working(char_dir(name))
    print("== 학습 이미지 완료. 빨간색 이미지는 다시 올리거나 그대로 학습할 수 있습니다.", flush=True)


def reupload(name, no, file):
    """직접 그린 이미지로 바꾼다. 직접 올린 이미지는 유사도를 재지 않는다."""
    d = train_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    p._on_white(file).save(d / f"{no}.png")
    picked = p._load(d / "picked.json") or {}
    picked[no] = {"name": next(it["name"] for it in spec()["items"] if it["no"] == no), "uploaded": True, "style": p.STYLE_ID}
    p._save(d / "picked.json", picked)


def images(name):
    """번호마다 {"no", "name", "path", "sim", "state"}. state: ok, low(기준 미달), uploaded(직접 올림), missing.
    다른 항목(prompts.json이 바뀌기 전)이나 예전 화풍(2D)으로 만든 이미지는 missing으로 본다."""
    d = train_dir(name)
    picked = p._load(d / "picked.json") or {}
    out = []
    for it in spec()["items"]:
        info, f = picked.get(it["no"]), d / f"{it['no']}.png"
        if not current(info, it):
            info = None
        state = ("missing" if not info or not f.exists() else "uploaded" if info.get("uploaded")
                 else "ok" if info["ok"] else "low")
        out.append({"no": it["no"], "name": it["name"], "path": f, "sim": (info or {}).get("sim"), "state": state})
    return out


def low_count(name):
    return sum(i["state"] == "low" for i in images(name))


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


def notebook(name):
    """학습 노트북에 이 캐릭터의 설정(이름·트리거 단어)과 현재 프롬프트의 설명 글을 넣는다."""
    nb = json.loads(NOTEBOOK.read_text())
    caps = "CAPTIONS = {  # training/prompts.json의 번호별 설명 글\n" + "".join(
        f'    "{it["no"]}": "{it["caption"]}",\n' for it in spec()["items"]) + "}\n"
    for c in nb["cells"]:
        src = "".join(c["source"])
        src = re.sub(r'^NAME = "[^"]*"', f'NAME = "{meta(name)["id"]}"', src, flags=re.M)
        src = re.sub(r'^TRIGGER = "[^"]*"', f'TRIGGER = "{trigger(name)}"', src, flags=re.M)
        src = re.sub(r"^CAPTIONS = \{.*?^\}\n", lambda _: caps, src, flags=re.M | re.S)
        c["source"] = src.splitlines(True)
    return nb


def _upload(api, name, user, work, sleep=time.sleep):
    """학습 이미지를 비공개 데이터셋으로 올리고(있으면 새 버전) 준비될 때까지 기다린다."""
    cid = meta(name)["id"]
    ds = f"{user}/kidsyt-{cid}"
    data = work / "data"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    shutil.copy(train_dir(name) / "00.png", data / "00.png")
    for it in images(name):  # 지금 목록의 이미지만 (예전 목록에서 남은 번호 파일은 올리지 않는다)
        shutil.copy(it["path"], data / it["path"].name)
    p._save(data / "dataset-metadata.json", {"title": f"kidsyt {cid}", "id": ds, "licenses": [{"name": "CC0-1.0"}]})
    try:
        api.dataset_status(ds)
        resp = api.dataset_create_version(str(data), "학습 이미지 갱신", quiet=True)
    except Exception:  # 아직 없는 데이터셋
        resp = api.dataset_create_new(str(data), public=False, quiet=True)
    if getattr(resp, "error", None):
        raise RuntimeError(f"Kaggle 데이터셋 올리기 실패: {resp.error}")
    # 만든 직후 잠깐은 상태 조회가 403(없는 것처럼)으로 실패한다. 준비될 때까지 기다리되,
    # 진짜 권한 문제가 숨지 않게 10분이 지나면 마지막 에러를 함께 보여준다.
    last = None
    for _ in range(60):
        try:
            if api.dataset_status(ds) == "ready":
                return ds
        except Exception as e:
            last = e
        sleep(10)
    raise RuntimeError("Kaggle 데이터셋이 10분 안에 준비되지 않았습니다." + (f" 마지막 에러: {last}" if last else ""))


def _push(api, name, user, ds, work):
    """학습 노트북을 비공개로 올린다. 올리면 Kaggle이 GPU에서 바로 실행한다."""
    cid = meta(name)["id"]
    kernel = work / "kernel"
    shutil.rmtree(kernel, ignore_errors=True)
    kernel.mkdir(parents=True)
    (kernel / "train.ipynb").write_text(json.dumps(notebook(name), ensure_ascii=False))
    p._save(kernel / "kernel-metadata.json", {
        "id": f"{user}/kidsyt-train-{cid}", "title": f"kidsyt train {cid}", "code_file": "train.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [ds], "competition_sources": [], "kernel_sources": [],
    })
    resp = api.kernels_push(str(kernel), acc=KAGGLE_GPU)
    if getattr(resp, "error", None):
        raise RuntimeError(f"Kaggle 노트북 올리기 실패: {resp.error}")
    return f"{user}/kidsyt-train-{cid}", getattr(resp, "url", "")


def train(name, api=None, sleep=time.sleep):
    """학습 이미지를 Kaggle에 올려 학습을 맡기고, 끝날 때까지 상태를 확인해 결과 LoRA를 ComfyUI에 넣는다.
    이미 맡긴 학습이 진행 중이면(화면을 다시 띄운 경우 등) 올리지 않고 상태 확인부터 이어 한다."""
    d, work = char_dir(name), char_dir(name) / "kaggle"
    info = lora(name)
    api = api or kaggle_api()
    user = api.get_config_value(api.CONFIG_NAME_USER)

    def save(**kw):
        info.update(kw, updated=time.strftime("%Y-%m-%d %H:%M"))
        p._save(d / "lora.json", info)

    try:
        if info.get("state") not in ("queued", "running"):
            info.clear()
            save(state="uploading", started=time.strftime("%Y-%m-%d %H:%M"), style=p.STYLE_ID)
            print("Kaggle에 학습 이미지를 올립니다", flush=True)
            ds = _upload(api, name, user, work, sleep)
            kernel, url = _push(api, name, user, ds, work)
            save(state="queued", kernel=kernel, url=url)
            print(f"학습을 맡겼습니다: {url}", flush=True)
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
            save(state=state)
            if state == "complete":
                break
            if state not in ("queued", "running"):
                raise RuntimeError(f"Kaggle 학습이 끝나지 못했습니다 ({state}). {st.failure_message or ''}")
            sleep(KAGGLE_POLL_SEC)
        out = work / "output"
        shutil.rmtree(out, ignore_errors=True)
        cid = meta(name)["id"]
        api.kernels_output(info["kernel"], str(out), file_pattern=rf"^{cid}\.safetensors$|samples/", force=True)
        found = next(out.rglob(f"{cid}.safetensors"), None)
        if not found:
            raise RuntimeError("Kaggle 결과에 LoRA 파일이 없습니다. 학습 기록을 확인하세요.")
        p.COMFY_LORAS.mkdir(parents=True, exist_ok=True)
        shutil.copy(found, p.COMFY_LORAS / lora_file(name))
        shutil.rmtree(d / "samples", ignore_errors=True)  # 학습 중 만든 확인용 그림
        if (samples := out / "output" / cid / "samples").exists():
            shutil.copytree(samples, d / "samples")
        save(state="done", file=lora_file(name), trigger=trigger(name), message="")
        print(f"== 학습 완료: {lora_file(name)} (트리거 단어 {trigger(name)})", flush=True)
    except Exception as e:
        if info.get("kernel"):  # 실패 원인을 볼 수 있게 Kaggle 실행 기록을 받아 둔다
            try:
                api.kernels_output(info["kernel"], str(work / "output"), file_pattern=r"^$", force=True)
            except Exception:
                pass
        save(state="error", message=str(e))
        raise


def log_tail(name, n=20):
    """마지막 Kaggle 실행 기록에서 실패 원인 부분: 마지막 오류(Traceback·Error·SystemExit)부터, 없으면 끝 n줄.
    기록은 [{"stream_name", "time", "data"}, ...] 형식이고, 끝에는 Kaggle이 노트북을 HTML로 바꾸는 nbconvert 기록이
    붙어 실패 원인을 가리므로 뺀다."""
    logs = sorted((char_dir(name) / "kaggle" / "output").glob("*.log"))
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


def start(name, job):
    """3D 기준 그림 후보(base), 학습 이미지 생성(images), Kaggle 학습(train)을 별도 프로세스로 띄운다."""
    d = char_dir(name)
    if p.running(d):
        return
    cmd = [sys.executable, __file__, job, name]
    if job in ("base", "images") and Path("/usr/bin/caffeinate").exists():  # 생성 중 잠자기 방지 (학습은 Kaggle에서 돈다)
        cmd = ["/usr/bin/caffeinate", "-i", *cmd]
    with open(d / "job.log", "a") as log:  # 화면은 마지막 시작 줄부터만 보여준다
        log.write(JOB_TITLE[job] + "\n")
        log.flush()
        subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=p.ROOT)


def job_log(name):
    f = char_dir(name) / "job.log"
    lines = f.read_text().splitlines() if f.exists() else []
    starts = [i for i, line in enumerate(lines) if line.startswith(tuple(JOB_TITLE.values()))]
    return lines[starts[-1]:] if starts else lines


if __name__ == "__main__":
    job, name = sys.argv[1], sys.argv[2]
    d = char_dir(name)
    for _ in range(20):  # 화면이 실행 여부를 확인하느라 잠깐 잠금을 쥘 수 있다
        if lock := p._lock(d):
            break
        time.sleep(0.1)
    else:
        sys.exit("이미 실행 중입니다.")
    (d / "run.pid").write_text(str(os.getpgrp()))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("중지됨"))
    {"base": make_base, "images": make_images, "train": train}[job](name)
