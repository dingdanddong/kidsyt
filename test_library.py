"""캐릭터 저장소 확인 (모델·Kaggle 없이). 실행: .venv/bin/python test_library.py"""

import contextlib
import io
import json
import os
import tempfile
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import library as lib
import pipeline as p

p.CALIB_LOG = Path(tempfile.mkdtemp()) / "calibration.jsonl"  # 보정 기록·기준값은 시험용 폴더에 (진짜 기록을 더럽히지 않게)
p.THRESHOLDS = p.CALIB_LOG.with_name("thresholds.json")

tmp = Path(tempfile.mkdtemp())
lib.LIBRARY = p.LIBRARY = tmp / "library"
p.COMFY_LORAS = tmp / "loras"
Image.new("RGBA", (64, 48), (255, 0, 0, 0)).save(tmp / "pup.png")

# 저장소: 만들기·고유 id로 만든 트리거 단어와 LoRA 파일 이름·프로젝트로 복사
lib.create("뽀삐", tmp / "pup.png", "주황 강아지")
assert lib.names() == ["뽀삐"] and lib.meta("뽀삐")["desc"] == "주황 강아지"
mid = lib.meta("뽀삐")["id"]
cid = lib.train_id("뽀삐")  # 학습 이름(Kaggle·LoRA): id 뒤에 2d (예전 학습과 섞이지 않게)
lib.set_desc("뽀삐", "주황 강아지, 파란 목줄")  # 설명만 바뀌고 id(Kaggle·LoRA 이름)는 그대로
assert lib.meta("뽀삐") == {"id": mid, "desc": "주황 강아지, 파란 목줄"}
lib.set_desc("뽀삐", "주황 강아지")
assert lib.trigger("뽀삐") == f"kds{mid}" and lib.lora_file("뽀삐") == f"kidsyt_{cid}_{p.LORA_MODEL}.safetensors" and cid == mid + "2d"
assert lib.sdir("뽀삐") == lib.char_dir("뽀삐") / "2d" and lib.train_dir("뽀삐") == lib.char_dir("뽀삐") / "2d/training"
assert lib.clean_name(' 뽀/삐. ') == "뽀삐"
proj = tmp / "proj"
lib.copy_to_project("뽀삐", proj, 1)
assert p.char_name(proj, 1) == "뽀삐" and (proj / "characters/1.txt").read_text() == "주황 강아지"
lib.set_desc("뽀삐", "주황 강아지, 빨간 모자")  # 캐릭터 화면에서 고친 설명은 이미 만든 프로젝트에도 바로 따라간다
assert p.characters(proj)[0][1] == "주황 강아지, 빨간 모자"
assert p.char_height(proj, 1) == 1.0
lib.set_height("뽀삐", 1.3)  # 키도 캐릭터 화면 값을 따라간다
assert lib.meta("뽀삐")["height"] == 1.3 and p.char_height(proj, 1) == 1.3
lib.set_desc("뽀삐", "주황 강아지")
assert p.char_name(proj, 2) is None and p.char_lora(proj, 1) is None  # 학습 전에는 LoRA 없음

# 고르기: 원본을 거의 그대로 낸 시도는 0점, 가장 나은 것과 기준 통과 여부
assert lib.best_attempt({"01_a0.png": 0.9}) == ("01_a0.png", True)
assert lib.best_attempt({"02_a0.png": 0.6, "02_a1.png": 0.99, "02_a2.png": 0.75}) == ("02_a2.png", False)

# 학습 이미지: 기준 통과하면 그 번호는 멈추고, 미달이면 RETRIES번까지 다시 만들어 가장 나은 것을 남긴다
plan = {"01": [0.9], "02": [0.5, 0.6, 0.99, 0.7, 0.75, 0.65]}  # 나머지 번호는 0.85
calls, prompts_used = [], {}


def fake_comfy(workflow, image, out, **values):
    calls.append(out.name)
    prompts_used[out.name] = values.get("prompt", "")
    Image.new("RGB", (8, 8)).save(out)


def fake_score(f):
    no, a = f.stem.split("_a")
    return plan.get(no, [0.85] * 6)[int(a)]


p.comfy, p.comfy_free = fake_comfy, lambda: None

# 2D 기준 그림: 고르기 전에는 학습 이미지를 만들지 않는다. 후보는 klein 4장 (2D 문장으로)
try:
    lib.make_images("뽀삐", score=fake_score)
    raise AssertionError("기준 그림 없이 만들었다")
except RuntimeError:
    pass
used = []
p.comfy = lambda workflow, image, out, **v: (used.append((workflow, out.name, v["prompt"])), Image.new("RGB", (8, 8), "blue").save(out))
with contextlib.redirect_stdout(io.StringIO()):
    lib.make_base("뽀삐")
assert [(w, n) for w, n, _ in used] == [("keyframe.json", f"c_{i}.png") for i in range(4)] and used[0][2] == p.FLAT_PROMPT
used.clear()
with contextlib.redirect_stdout(io.StringIO()):
    lib.make_base("뽀삐")  # 다시 만들기: 예전 후보는 지운다
assert len(used) == 4 and len(lib.base_candidates("뽀삐")) == 4
p.comfy = fake_comfy
lib.set_base("뽀삐", "c_2.png")
assert Image.open(lib.base("뽀삐")).getpixel((0, 0)) == (0, 0, 255) and lib.base("뽀삐") == lib.char_dir("뽀삐") / "2d/base.png"
# 저장소 캐릭터를 프로젝트에 넣으면 원본이 캐릭터 그림. 2D 기준 그림은 실행할 때 저장소에서 가져온다 (sync_flats)
proj3 = tmp / "proj3"
lib.copy_to_project("뽀삐", proj3, 1)
assert Image.open(proj3 / "characters/1.png").size == (64, 48) and not p.char_2d(proj3, 1).exists() and not p.bases_ready(proj3)
p.sync_flats(proj3)
assert Image.open(p.char_flat(proj3, 1)).getpixel((0, 0))[:3] == (0, 0, 255) and p.bases_ready(proj3)

lib.make_images("뽀삐", score=fake_score)
n = len(lib.spec()["items"])
assert n == 25 and len(calls) == 1 + 6 + (n - 2), calls
assert calls[:3] == ["01_a0.png", "02_a0.png", "02_a1.png"]
# 배경 컷(19~21)은 흰 배경 문장 없는 common_bg를 쓴다
assert "Plain pure white background" in prompts_used["01_a0.png"]
assert "Plain pure white background" not in prompts_used["19_a0.png"] and "Even soft lighting" in prompts_used["19_a0.png"]
imgs = {i["no"]: i for i in lib.images("뽀삐")}
assert imgs["01"]["state"] == "ok" and imgs["02"]["state"] == "low" and imgs["02"]["sim"] == 0.75
# 00.png는 2D 기준 그림 (원본은 넣지 않는다)
assert lib.low_count("뽀삐") == 1 and Image.open(tmp / "library/뽀삐/2d/training/00.png").getpixel((0, 0)) == (0, 0, 255)
lib.make_images("뽀삐", score=fake_score)  # 다 만든 뒤에는 다시 만들지 않는다
assert len(calls) == 1 + 6 + (n - 2)

# 목록이 바뀌어 번호의 항목이 달라지면: 예전 이미지는 없는 것으로 보고, 예전 시도를 지우고 새로 만든다
d = lib.train_dir("뽀삐")
picked = p._load(d / "picked.json")
picked["03"]["name"] = "3/4 오른쪽"  # 예전 목록의 03번
p._save(d / "picked.json", picked)
(d / "03_a1.png").write_text("old")
(d / "99.png").write_text("old")  # 예전 목록에만 있던 번호
assert {i["no"]: i for i in lib.images("뽀삐")}["03"]["state"] == "missing"
calls.clear()
lib.make_images("뽀삐", score=fake_score)
assert calls == ["03_a0.png"] and not (d / "03_a1.png").exists()
assert {i["no"]: i for i in lib.images("뽀삐")}["03"]["state"] == "ok"

# 직접 올리기: 그 번호를 바꾸고 유사도는 재지 않는다
lib.reupload("뽀삐", "02", tmp / "pup.png")
assert {i["no"]: i for i in lib.images("뽀삐")}["02"]["state"] == "uploaded" and lib.low_count("뽀삐") == 0

# 노트북: 이 캐릭터의 이름·트리거 단어와 현재 프롬프트의 설명 글 (00 + 01~21)
src = "".join("".join(c["source"]) for c in lib.notebook("뽀삐")["cells"])
assert f'NAME = "{cid}"' in src and f'TRIGGER = "{lib.trigger("뽀삐")}"' in src
assert '"00": "A 2D cartoon illustration' in src and 'full-body front view' in src and '"21": ' in src and 'medium shot' in src and '"99":' not in src

# 학습 설정 파일: id가 '45e86782'처럼 소수로 읽힐 수 있는 글자여도 글자 그대로 들어가야 한다 (학습 도구가 YAML을 그렇게 읽는다)
code = ["".join(c["source"]) for c in lib.notebook("뽀삐")["cells"] if c["cell_type"] == "code"]
setup = next(c for c in code if c.startswith("# ── 설정")).replace(f'NAME = "{cid}"', 'NAME = "45e86782"')
make = next(c for c in code if "CONFIG = " in c).replace('Path("/tmp")', f'Path("{tmp}")')
ns = {"Path": Path}
with contextlib.redirect_stdout(io.StringIO()):
    exec(setup + "\n" + make, ns)
assert ns["CONFIG"].suffix == ".json" and json.loads(ns["CONFIG"].read_text())["config"]["name"] == "45e86782"


# Kaggle 학습: 데이터셋 올리기 → 노트북 올리기 → 상태 확인 → 결과 LoRA를 ComfyUI에 넣기
class Status(Enum):
    QUEUED = 0
    RUNNING = 1
    COMPLETE = 2
    ERROR = 3


class FakeApi:
    CONFIG_NAME_USER = "username"

    def __init__(self, statuses, dataset_exists=False, forbidden_after_create=0, status_errors=0):
        self.statuses, self.exists, self.log = list(statuses), dataset_exists, []
        self.status_errors = status_errors  # 실제 Kaggle: 학습 상태 조회도 한동안 403으로 실패할 때가 있다
        self.forbidden = forbidden_after_create  # 실제 Kaggle: 만든 직후 잠깐 상태 조회가 403으로 실패한다

    def get_config_value(self, k):
        return "me"

    def dataset_status(self, ds):
        if not self.exists:
            self.exists = True
            raise RuntimeError("404")
        if self.forbidden:
            self.forbidden -= 1
            raise RuntimeError("403 Client Error: Forbidden")
        return "ready"

    def dataset_create_new(self, folder, public, quiet):
        self.log.append(("new", sorted(f.name for f in Path(folder).iterdir()), public))
        return SimpleNamespace(error=None)

    def dataset_create_version(self, folder, notes, quiet):
        self.log.append(("version",))
        return SimpleNamespace(error=None)

    def kernels_push(self, folder, acc):
        meta = json.loads((Path(folder) / "kernel-metadata.json").read_text())
        self.log.append(("push", meta["id"], meta["dataset_sources"], meta["enable_gpu"], meta["is_private"], acc))
        return SimpleNamespace(error=None, url="https://kaggle.com/x")

    def kernels_status(self, kernel):
        if self.status_errors:
            self.status_errors -= 1
            raise RuntimeError("403 Client Error: Forbidden")
        return SimpleNamespace(status=self.statuses.pop(0), failure_message="boom")

    def kernels_output(self, kernel, path, file_pattern, force):
        out = Path(path)
        (out / f"output/{cid}/samples").mkdir(parents=True, exist_ok=True)
        (out / f"{cid}.safetensors").write_text("lora")
        (out / f"output/{cid}/samples/s1.jpg").write_text("x")
        (out / "kidsyt-train.log").write_text("line1\nline2")
        self.log.append(("output", file_pattern))


(d / "18.txt").write_text("crouching low, looking up")  # 개별 설명 글이 있으면 이미지와 함께 올린다
api = FakeApi([Status.QUEUED, Status.RUNNING, Status.COMPLETE])
lib.train("뽀삐", api=api, sleep=lambda s: None)
assert api.log[0] == ("new", sorted(["00.png", *[f"{i:02d}.png" for i in range(1, 26)], "18.txt", "dataset-metadata.json"]), False)
assert api.log[1] == ("push", f"me/kidsyt-train-{cid}", [f"me/kidsyt-{cid}"], True, True, "NvidiaTeslaT4")
info = lib.lora("뽀삐")
assert info["state"] == "done" and info["file"] == lib.lora_file("뽀삐") and info["url"] == "https://kaggle.com/x"
assert (p.COMFY_LORAS / lib.lora_file("뽀삐")).read_text() == "lora" and (tmp / "library/뽀삐/2d/samples/s1.jpg").exists()
assert p.char_lora(proj, 1) == (lib.lora_file("뽀삐"), lib.trigger("뽀삐"))  # 이제 프로젝트 키프레임에 걸린다
assert info["style"] == "2d"

# 다시 학습: 데이터셋은 새 버전으로 올린다
api = FakeApi([Status.COMPLETE], dataset_exists=True)
lib.train("뽀삐", api=api, sleep=lambda s: None)
assert api.log[0] == ("version",)

# 진행 중인 학습이 있으면(화면을 다시 띄운 경우) 올리지 않고 상태 확인부터 이어 한다
p._save(tmp / "library/뽀삐/2d/lora.json", {"state": "running", "kernel": "me/k"})
api = FakeApi([Status.COMPLETE])
lib.train("뽀삐", api=api, sleep=lambda s: None)
assert api.log[0][0] == "output" and lib.lora("뽀삐")["state"] == "done"

# 실패: 상태와 원인을 남기고 Kaggle 실행 기록을 받아 둔다
# 만든 직후 상태 조회가 403으로 두 번 실패해도 기다렸다가 학습을 이어 간다
api = FakeApi([Status.COMPLETE], forbidden_after_create=2)
lib.train("뽀삐", api=api, sleep=lambda s: None)
assert lib.lora("뽀삐")["state"] == "done", lib.lora("뽀삐")
assert [e[0] for e in api.log][:2] == ["new", "push"], api.log

# 학습 상태 조회가 몇 번 실패해도 학습 실패로 보지 않고 이어서 확인한다. 계속 실패하면 그때 실패로 본다
api = FakeApi([Status.RUNNING, Status.COMPLETE], status_errors=3)
lib.train("뽀삐", api=api, sleep=lambda s: None)
assert lib.lora("뽀삐")["state"] == "done", lib.lora("뽀삐")
api = FakeApi([Status.RUNNING], status_errors=lib.KAGGLE_STATUS_RETRIES)
try:
    lib.train("뽀삐", api=api, sleep=lambda s: None)
    raise AssertionError("계속 실패하면 학습 실패로 봐야 한다")
except RuntimeError as e:
    assert "연속 확인하지 못했습니다" in str(e) and lib.lora("뽀삐")["state"] == "error", e

api = FakeApi([Status.RUNNING, Status.ERROR])
try:
    lib.train("뽀삐", api=api, sleep=lambda s: None)
    raise AssertionError("실패해야 한다")
except RuntimeError:
    pass
info = lib.lora("뽀삐")
assert info["state"] == "error" and "error" in info["message"] and "boom" in info["message"]
assert lib.log_tail("뽀삐") == "line1\nline2"

# Kaggle 실행 기록: 끝에 붙는 nbconvert(노트북→HTML) 기록은 빼고, 실패한 곳(Traceback부터)을 보여준다
log = sorted((tmp / "library/뽀삐/2d/kaggle/output").glob("*.log"))[-1]
entries = [
    {"stream_name": "stdout", "time": 3.0, "data": "설치 중\n"},
    {"stream_name": "stderr", "time": 150.1, "data": "Traceback (most recent call last):\n"},
    {"stream_name": "stderr", "time": 150.1, "data": '  File "<cell>", line 5, in <module>\n'},
    {"stream_name": "stderr", "time": 150.2, "data": "subprocess.CalledProcessError: Command 'pip' returned non-zero exit status 1.\n"},
    {"stream_name": "stderr", "time": 155.1, "data": "/usr/local/lib/python3.13/dist-packages/nbconvert/filters/markdown_mistune.py:12: "
                                                       "SyntaxWarning: invalid escape sequence '\\|'\n"},
    {"stream_name": "stderr", "time": 155.1, "data": "  cells[i][c] = re.sub('\\\\|', '|', cell)\n"},
    {"stream_name": "stderr", "time": 155.9, "data": "[NbConvertApp] Converting notebook __notebook__.ipynb to notebook\n"},
    {"stream_name": "stderr", "time": 159.0, "data": "[NbConvertApp] Writing 344117 bytes to __results__.html\n"},
]
want = ("Traceback (most recent call last):\n  File \"<cell>\", line 5, in <module>\n"
        "subprocess.CalledProcessError: Command 'pip' returned non-zero exit status 1.")
log.write_text(json.dumps(entries))
assert lib.log_tail("뽀삐") == want, lib.log_tail("뽀삐")
log.write_text("[" + "\n,".join(json.dumps(e, ensure_ascii=False, separators=(",", ":")) for e in entries) + "\n]")
assert lib.log_tail("뽀삐") == want
log.write_text("\n".join("," + json.dumps(e) for e in entries) + "\n]")  # 앞이 잘린 기록
assert lib.log_tail("뽀삐") == want

# 이어서 학습: Kaggle은 한 번에 12시간까지. 노트북이 시간 제한 전에 멈추거나(진행 기록 done=False) Kaggle이 끊으면(error),
# 마지막 중간본(LoRA + optimizer.pt)을 받아 따로 올리고 다음 실행에서 이어 한다 (KAGGLE_RUNS번까지 자동)
import re as _re


class FakeKaggle(FakeApi):
    """실행(버전)마다 상태 목록과 결과 파일·실행 기록을 따로 가진 Kaggle. kernels_output은 마지막 실행의 결과에서 file_pattern에 맞는 것만 준다."""

    def __init__(self, runs, dataset_exists=True):
        super().__init__([], dataset_exists)
        self.runs, self.run, self.uploads = runs, -1, []

    def kernels_push(self, folder, acc):
        self.run += 1
        self.statuses = list(self.runs[self.run]["statuses"])
        return super().kernels_push(folder, acc)

    def dataset_create_version(self, folder, notes, quiet):
        self.uploads.append(sorted(f.name for f in Path(folder).iterdir()))
        return super().dataset_create_version(folder, notes, quiet)

    def kernels_output(self, kernel, path, file_pattern, force):
        r = self.runs[max(self.run, 0)]
        if r.get("gone"):  # 실제 Kaggle: 지운 노트북은 이렇게 실패한다
            raise ValueError(f"Cannot access kernel '{kernel}' (Permission 'kernels.get' was denied).")
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        for name, data in r.get("files", {}).items():
            if _re.search(file_pattern, name):
                (out / name).parent.mkdir(parents=True, exist_ok=True)
                (out / name).write_text(data)
        (out / f"kidsyt-train-{cid}.log").write_text(r.get("log", ""))
        self.log.append(("output", file_pattern))


def ck(step):
    return f"output/{cid}/{cid}_{step:09d}.safetensors"


C, R, E = Status.COMPLETE, Status.RUNNING, Status.ERROR
stopped = {"statuses": [R, C], "files": {
    f"{cid}_progress.json": json.dumps({"step": 1750, "steps": 3000, "done": False}), f"{cid}.safetensors": "partial",
    ck(1500): "old", ck(1750): "lora1750", f"output/{cid}/optimizer.pt": "opt1750", f"output/{cid}/samples/a.jpg": "x"}}
killed = {"statuses": [R, E], "log": f'{{"data": "Saved checkpoint to /kaggle/working/{ck(2500)}\\n"}}',
          "files": {ck(2500): "lora2500", f"output/{cid}/optimizer.pt": "opt2500"}}
finished = {"statuses": [C], "files": {f"{cid}_progress.json": json.dumps({"step": 3000, "steps": 3000, "done": True}),
                                       f"{cid}.safetensors": "final", f"output/{cid}/samples/z.jpg": "x"}}
api = FakeKaggle([stopped, killed, finished])
with contextlib.redirect_stdout(io.StringIO()) as printed:
    lib.train("뽀삐", api=api, sleep=lambda s: None)
pushes = [e for e in api.log if e[0] == "push"]
assert [e[2] for e in pushes] == [[f"me/kidsyt-{cid}"]] + [[f"me/kidsyt-{cid}", f"me/kidsyt-{cid}-resume"]] * 2, pushes
# 학습 이미지는 처음 한 번만 올리고, 이어 할 때는 가장 늦은 중간본 하나와 optimizer.pt만 올린다
assert api.uploads[1:] == [sorted([f"{cid}_000001750.safetensors", "dataset-metadata.json", "optimizer.pt"]),
                           sorted([f"{cid}_000002500.safetensors", "dataset-metadata.json", "optimizer.pt"])], api.uploads
assert "00.png" in api.uploads[0]
assert (tmp / "library/뽀삐/2d/kaggle/resume_data/optimizer.pt").read_text() == "opt2500"
info = lib.lora("뽀삐")
assert info["state"] == "done" and info["run"] == 3 and info["resumed_from"] == 2500 and "partial" not in info, info
assert (p.COMFY_LORAS / lib.lora_file("뽀삐")).read_text() == "final" and (tmp / "library/뽀삐/2d/samples/z.jpg").exists()
assert "1750/3000스텝에서 멈췄습니다" in printed.getvalue()

# 실행 횟수를 다 썼는데도 끝나지 않으면: 마지막 실행이 남긴 중간본이라도 쓰고 화면에 알린다
def stop_at(step):
    return {**stopped, "files": {**stopped["files"], ck(step): f"lora{step}", f"{cid}.safetensors": f"partial{step}",
                                 f"{cid}_progress.json": json.dumps({"step": step, "steps": 3000, "done": False})}}


last = 1750 + 250 * (lib.KAGGLE_RUNS - 1)
api = FakeKaggle([stop_at(1750 + 250 * i) for i in range(lib.KAGGLE_RUNS)])
with contextlib.redirect_stdout(io.StringIO()):
    lib.train("뽀삐", api=api, sleep=lambda s: None)
info = lib.lora("뽀삐")
assert info["state"] == "done" and info["partial"] == f"{last}/3000스텝" and info["run"] == lib.KAGGLE_RUNS, info
assert (p.COMFY_LORAS / lib.lora_file("뽀삐")).read_text() == f"partial{last}"

# Kaggle이 끊었는데 중간본 파일이 안 남았으면 이어 할 수 없다 → 실패로 남기고, 화면의 이어서 학습도 같은 이유로 실패한다
api = FakeKaggle([{**killed, "files": {}}])
try:
    with contextlib.redirect_stdout(io.StringIO()):
        lib.train("뽀삐", api=api, sleep=lambda s: None)
    raise AssertionError("실패해야 한다")
except RuntimeError as e:
    assert "끝나지 못했습니다 (error)" in str(e) and "boom" in str(e), e
assert lib.lora("뽀삐")["state"] == "error" and lib.lora("뽀삐")["kernel"] == f"me/kidsyt-train-{cid}"
try:
    with contextlib.redirect_stdout(io.StringIO()):
        lib.train("뽀삐", api=api, sleep=lambda s: None, resume=True)
    raise AssertionError("중간본이 없으면 실패해야 한다")
except RuntimeError as e:
    assert "중간본이 남아 있지 않습니다" in str(e)

# 화면의 이어서 학습: 실행 기록에서 마지막 저장 스텝을 찾아 그 중간본부터
p._save(tmp / "library/뽀삐/2d/lora.json", {"state": "error", "model": p.LORA_MODEL, "kernel": f"me/kidsyt-train-{cid}", "run": 1, "message": "x"})
api = FakeKaggle([finished])
api.run, api.runs = 0, [killed, finished]  # 마지막 실행 = Kaggle이 끊은 실행
with contextlib.redirect_stdout(io.StringIO()):
    lib.train("뽀삐", api=api, sleep=lambda s: None, resume=True)
info = lib.lora("뽀삐")
assert info["state"] == "done" and info["run"] == 2 and info["resumed_from"] == 2500, info
assert [e[2] for e in api.log if e[0] == "push"] == [[f"me/kidsyt-{cid}", f"me/kidsyt-{cid}-resume"]]
assert lib.JOB_TITLE["resume"]

# 이어 맡긴 실행이 중간본을 남기기 전에 실패했으면 (한 주 GPU 한도가 끝난 뒤 등): 그 실행이 이어받으려던 중간본(올릴 때 남긴 사본)에서 다시
# Kaggle에서 노트북을 지웠어도 같다 (같은 이름으로 새로 올린다)
for last in ({"statuses": [E]}, {"statuses": [E], "gone": True}):  # 마지막 실행: 결과 파일도 저장 기록도 없다 / 노트북을 지웠다
    p._save(tmp / "library/뽀삐/2d/lora.json", {"state": "error", "model": p.LORA_MODEL, "kernel": f"me/kidsyt-train-{cid}", "run": 3, "resumed_from": 2500})
    api = FakeKaggle([finished])
    api.run, api.runs = 0, [last, finished]
    with contextlib.redirect_stdout(io.StringIO()):
        lib.train("뽀삐", api=api, sleep=lambda s: None, resume=True)
    info = lib.lora("뽀삐")
    assert info["state"] == "done" and info["run"] == 4 and info["resumed_from"] == 2500, info
    assert api.uploads == [sorted([f"{cid}_000002500.safetensors", "dataset-metadata.json", "optimizer.pt"])], api.uploads
    assert (tmp / "library/뽀삐/2d/kaggle/resume_data/optimizer.pt").read_text() == "opt2500"

# RunPod 학습: Pod를 빌려 SSH로 학습 이미지·스크립트(끊긴 학습이면 중간본도)를 올려 돌리고 결과를 받는다. 끝나든 실패하든 중지하든 Pod를 지운다
class FakeRunPod:
    """RunPod REST API와 ssh·scp·ssh-keygen. 학습은 두 번째 상태 확인에서 exit_code로 끝난다."""

    def __init__(self, exit_code="0", done=True, full=0):
        self.exit_code, self.done, self.full = exit_code, done, full  # full: 앞쪽 GPU 몇 종류가 다 빌려졌는지
        self.calls, self.cmds, self.ups, self.gets = [], [], [], 0

    def api(self, method, path, json=None):
        self.calls.append((method, path))
        if method == "POST":
            self.body = json
            if self.full:
                self.full -= 1
                raise RuntimeError("RunPod POST /pods 실패 (400): no instances available")
            return {"id": "pod1", "cost": 0.69}
        if method == "GET":  # REST API v2: 상태는 status, SSH 주소는 ssh.direct (처음에는 아직 없다)
            self.gets += 1
            return {"status": "RUNNING", **({"ssh": {"direct": {"host": "1.2.3.4", "port": 2222}}} if self.gets > 1 else {})}
        return {}

    def sh(self, args):
        if args[0] == "ssh-keygen":
            Path(args[-1]).write_text("key")
            Path(f"{args[-1]}.pub").write_text("ssh-ed25519 AAA kidsyt\n")
        elif args[0] == "ssh":
            assert args[args.index("-p") + 1] == "2222" and args[-2] == "root@1.2.3.4", args
            self.cmds.append(args[-1])
            if args[-1].startswith("cat "):  # 상태 확인
                polls = sum(c.startswith("cat ") for c in self.cmds)
                return "\n|모델 받는 중\n" if polls == 1 else f"{self.exit_code}\n|{cid}: 100%|██| 3000/3000 [1:40:00]\n"
            if args[-1].startswith("tail "):
                return "Traceback (most recent call last):\nboom\n"
        elif args[-2].startswith("root@"):  # 받기
            src, dst = args[-2].split(":", 1)[1], Path(args[-1])
            f = src.rsplit("/", 1)[1]
            if f == "samples":
                (dst / "samples").mkdir(parents=True)
                (dst / "samples/s.jpg").write_text("x")
            elif "*" in f:
                (dst / f"{cid}_000002500.safetensors").write_text("mid-lora")
            elif f.endswith("_progress.json"):
                (dst / f).write_text(json.dumps({"step": 3000 if self.done else 2500, "steps": 3000, "done": self.done}))
            else:
                (dst / f).write_text("rp-lora")
        else:  # 올리기: scp -r <옵션> -P <포트> <파일들> root@<ip>:<경로>
            self.ups.append(([Path(a) for a in args[args.index("-P") + 2:-1]], args[-1].split(":", 1)[1]))
        return ""


lib.RUNPOD_SSH = tmp / "runpod/key"
real_hf_paths, old_hf_env = lib.HF_TOKEN_PATHS, os.environ.pop("HF_TOKEN", None)
hf_file = tmp / "hf_token"
lib.HF_TOKEN_PATHS = (hf_file,)
# HF_TOKEN이 없으면 Pod를 빌리기 전에 바로 멈춘다
rp = FakeRunPod()
try:
    lib.train_runpod("뽀삐", rp=rp.api, sh=rp.sh, sleep=lambda s: None)
    raise AssertionError("HF_TOKEN 없이 실행되면 안 된다")
except RuntimeError as e:
    assert "HF_TOKEN" in str(e) and not rp.calls, (e, rp.calls)
hf_file.write_text("hf_test\n")
assert lib.hf_ready() and lib.hf_token() == "hf_test"
# 48GB GPU가 RTX 4090(24GB)보다 앞선다
assert lib.RUNPOD_GPUS[:3] == ["NVIDIA L40S", "NVIDIA RTX A6000", "NVIDIA A40"] and lib.RUNPOD_GPUS[-1] == "NVIDIA GeForce RTX 4090"
# 끊긴 학습(같은 FLUX 3 모델, Kaggle 노트북을 지운 경우 포함): 로컬 사본의 마지막 중간본부터
p._save(tmp / "library/뽀삐/2d/lora.json", {"state": "error", "model": p.LORA_MODEL, "run": 1, "resumed_from": 2500, "message": "x"})
rp = FakeRunPod(full=1)  # 첫 종류(L40S)가 다 빌려졌으면 다음 종류로
with contextlib.redirect_stdout(io.StringIO()) as printed:
    lib.train_runpod("뽀삐", rp=rp.api, sh=rp.sh, sleep=lambda s: None)
assert lib.RUNPOD_API == "https://api.runpod.io/v2"  # v1(rest.runpod.io)은 2026-11-15에 없어졌다
assert rp.body["image"] == lib.RUNPOD_IMAGE and rp.body["gpu"] == {"id": lib.RUNPOD_GPUS[1], "count": 1} and rp.body["ports"] == ["22/tcp"]
assert [c for c in rp.calls if c[0] == "POST"] == [("POST", "/pods")] * 2 and "gpuTypeIds" not in rp.body
assert rp.body["env"] == {"PUBLIC_KEY": "ssh-ed25519 AAA kidsyt", "HF_TOKEN": "hf_test"}
(data, to_data), (resume, to_resume), (script, to_script) = rp.ups
assert to_data == "/workspace/input/" and {"00.png", "18.txt", *(i["path"].name for i in lib.images("뽀삐"))} == {f.name for f in data[0].iterdir()}
assert [f.name for f in resume] == [f"{cid}_000002500.safetensors", "optimizer.pt"] and to_resume == "/workspace/input/resume/"
code = script[0].read_text()
assert "/kaggle/" not in code and '"/workspace/input"' in code and "TIME_LIMIT_H = 8.0" in code and f'NAME = "{cid}"' in code
assert all(s in code for s in ("STEPS = 3000", "ALPHA = 32", "SAVE_EVERY = 250", "MAX_SAVES = 8", "AUTO_VRAM = True",
                               '"arch": "flux3"', '"qtype": "convrot8"', '"timestep_type": "shift"', '"neg": ""'))
assert 'HF_TOKEN = dict(x.split("=", 1) for x in open("/proc/1/environ").read().split("\\0")' in code  # SSH에는 Pod 환경 변수가 없다
compile(code, "train.py", "exec")
start = next(c for c in rp.cmds if "nohup" in c)  # 학습이 끝나면 결과를 받아 갈 시간을 두고 Pod가 스스로 지운다
assert "timeout 9h python -u train.py" in start and "sleep 3600; python cleanup.py" in start
# 백그라운드는 nohup 하나만 ('cd … && nohup … &'이면 & 가 줄 전체에 걸려 SSH가 학습이 끝날 때까지 안 돌아온다: 실제 Pod에서 겪음)
assert start.startswith("nohup bash -c 'cd /workspace; ") and start.endswith("< /dev/null &") and "&&" not in start
assert script[1].name == "cleanup.py" and "podTerminate" in script[1].read_text()
compile(script[1].read_text(), "cleanup.py", "exec")
info = lib.lora("뽀삐")
assert info["state"] == "done" and info["model"] == p.LORA_MODEL and info["run"] == 2 and info["resumed_from"] == 2500 and "pod" not in info and "partial" not in info, info
assert (p.COMFY_LORAS / lib.lora_file("뽀삐")).read_text() == "rp-lora" and (tmp / "library/뽀삐/2d/samples/s.jpg").exists()
assert (tmp / f"library/뽀삐/2d/runpod/output/output/{cid}/{cid}_000002500.safetensors").read_text() == "mid-lora"
assert rp.calls.count(("DELETE", "/pods/pod1")) == 1 and "모델 받는 중" in printed.getvalue()

# 다 끝난 캐릭터는 처음부터. Pod 안에서 학습이 실패하면 실행 기록 끝을 알리고 Pod를 지운다
rp = FakeRunPod(exit_code="1")
try:
    with contextlib.redirect_stdout(io.StringIO()):
        lib.train_runpod("뽀삐", rp=rp.api, sh=rp.sh, sleep=lambda s: None)
    raise AssertionError("실패해야 한다")
except RuntimeError as e:
    assert "종료 코드 1" in str(e) and "boom" in str(e), e
assert len(rp.ups) == 2 and rp.calls.count(("DELETE", "/pods/pod1")) == 1  # 중간본 없이 이미지·스크립트만
info = lib.lora("뽀삐")
assert info["state"] == "error" and "boom" in info["message"] and "pod" not in info and info["resumed_from"] == 0, info

# 중지(SIGTERM → SystemExit): 학습 중이어도 Pod를 지우고 실패로 남긴다
rp = FakeRunPod()
stop = lambda s: (_ for _ in ()).throw(SystemExit("중지됨")) if any("nohup" in c for c in rp.cmds) else None  # noqa: E731
try:
    with contextlib.redirect_stdout(io.StringIO()):
        lib.train_runpod("뽀삐", rp=rp.api, sh=rp.sh, sleep=stop)
    raise AssertionError("멈춰야 한다")
except SystemExit:
    pass
assert rp.calls.count(("DELETE", "/pods/pod1")) == 1 and lib.lora("뽀삐")["state"] == "error"
assert lib.lora("뽀삐")["message"] == "중지됨"

# 요금 상한 안에 끝나지 않으면 마지막 중간본을 쓰고 알린다
p._save(tmp / "library/뽀삐/2d/lora.json", {"state": "done", "model": p.LORA_MODEL})
rp = FakeRunPod(done=False)
with contextlib.redirect_stdout(io.StringIO()):
    lib.train_runpod("뽀삐", rp=rp.api, sh=rp.sh, sleep=lambda s: None)
assert lib.lora("뽀삐")["partial"] == "2500/3000스텝" and lib.lora("뽀삐")["state"] == "done"
lib.HF_TOKEN_PATHS = real_hf_paths
if old_hf_env is not None:
    os.environ["HF_TOKEN"] = old_hf_env

# 예전 2D로 만든 학습 이미지(화풍 표시 없음)는 없는 것으로 보고 다시 만든다. 기준 그림을 바꾸면 학습 이미지를 지운다
d = lib.train_dir("뽀삐")
picked = p._load(d / "picked.json")
picked["04"].pop("style")
p._save(d / "picked.json", picked)
assert {i["no"]: i for i in lib.images("뽀삐")}["04"]["state"] == "missing"
calls.clear()
lib.make_images("뽀삐", score=fake_score)
assert calls == ["04_a0.png"]
buf = io.BytesIO()
Image.new("RGB", (8, 8), "green").save(buf, "PNG")
lib.set_base("뽀삐", data=buf.getvalue())
assert Image.open(lib.base("뽀삐")).getpixel((0, 0)) == (0, 128, 0) and not d.exists()
assert all(i["state"] == "missing" for i in lib.images("뽀삐"))

# 작업 기록: 마지막 시작 줄부터
(tmp / "library/뽀삐/job.log").write_text("== 학습 이미지를 만듭니다\nold\n== 2D 기준 그림 후보를 만듭니다\nnew\n")
assert lib.job_log("뽀삐") == ["== 2D 기준 그림 후보를 만듭니다", "new"]

# 학습 노트북·학습 이미지 문장은 2D (3D 화풍은 지웠다)
src2 = "".join("".join(c["source"]) for c in lib.notebook("뽀삐")["cells"])
assert f'NAME = "{cid}"' in src2 and f'TRIGGER = "kds{mid}"' in src2 and 'DOP_CLASS = "2D cartoon character"' in src2 and "3D" not in src2
assert "2D cartoon look" in lib.spec()["common"] and "3D" not in lib.PROMPTS.read_text()
# 작업은 별도 프로세스로 띄운다
started, real_popen = [], lib.subprocess.Popen
lib.subprocess.Popen = lambda cmd, **kw: started.append(cmd)
lib.start("뽀삐", "images")
lib.subprocess.Popen = real_popen
assert started[0][-2:] == ["images", "뽀삐"] and lib.job_log("뽀삐")[0] == "== 학습 이미지를 만듭니다"

# 키프레임 LoRA: 모델을 불러오는 노드 뒤에 LoRA를 차례로 붙이고, 모델을 쓰던 노드는 마지막 LoRA를 쓴다
wf = p._add_loras(json.loads((p.WORKFLOWS / "keyframe.json").read_text()), [("a.safetensors", 0.6), ("b.safetensors", 0.8)])
sampler = next(v for v in wf.values() if v["class_type"] == "KSampler")["inputs"]
chain, k = [], sampler["model"][0]
while wf[k]["class_type"] == "LoraLoaderModelOnly":
    chain.append((wf[k]["inputs"]["lora_name"], wf[k]["inputs"]["strength_model"]))
    k = wf[k]["inputs"]["model"][0]
assert chain == [("b.safetensors", 0.8), ("a.safetensors", 0.6)] and wf[k]["class_type"] == "UNETLoader"


# 캐릭터 삭제: 폴더·설치한 LoRA를 지우고, 쓰던 프로젝트는 그림·설명을 두고 연결만 끊는다. 학습 중·쓰는 프로젝트 실행 중이면 안 지운다
real_projects, real_running = p.PROJECTS, p.running
p.PROJECTS = tmp / "projects"
img = tmp / "del.png"
Image.new("RGB", (64, 64), "red").save(img)
lib.create("지울캐릭터", img, "빨간 공")
lib.create("남길캐릭터", img, "파란 공")
p._save(lib.char_dir("지울캐릭터") / "lora.json", {"state": "done", "file": "kidsyt_old.safetensors", "trigger": "x", "style": "3d"})
p.COMFY_LORAS.mkdir(parents=True, exist_ok=True)
(p.COMFY_LORAS / lib.lora_file("지울캐릭터")).write_text("lora")
(p.COMFY_LORAS / "kidsyt_old.safetensors").write_text("lora 3d")  # 예전 학습 LoRA도 함께 지운다
deleted_2d = "kidsyt_old.safetensors"
(p.COMFY_LORAS / lib.lora_file("남길캐릭터")).write_text("lora")
for proj_name, k in (("가", 2), ("나", 1)):
    cd = p.PROJECTS / proj_name / "characters"
    cd.mkdir(parents=True)
    lib.copy_to_project("지울캐릭터", p.PROJECTS / proj_name, k)
lib.copy_to_project("남길캐릭터", p.PROJECTS / "가", 1)
assert [(x.name, k) for x, k in lib.users("지울캐릭터")] == [("가", 2), ("나", 1)]
p.running = lambda d: d == lib.char_dir("지울캐릭터")
assert "학습·생성 중" in lib.delete("지울캐릭터") and lib.char_dir("지울캐릭터").exists()
p.running = lambda d: d == p.PROJECTS / "나"
assert "나" in lib.delete("지울캐릭터") and lib.char_dir("지울캐릭터").exists()
p.running = real_running
deleted_lora = lib.lora_file("지울캐릭터")
assert lib.delete("지울캐릭터") is None
assert "지울캐릭터" not in lib.names() and not lib.char_dir("지울캐릭터").exists()
assert not (p.COMFY_LORAS / deleted_lora).exists() and (p.COMFY_LORAS / lib.lora_file("남길캐릭터")).exists()  # 그 캐릭터 LoRA만
assert not (p.COMFY_LORAS / deleted_2d).exists()
cg = p.PROJECTS / "가" / "characters"
assert not (cg / "2.name").exists() and (cg / "2.png").exists() and (cg / "2.txt").read_text() == "빨간 공"
assert (cg / "1.name").read_text() == "남길캐릭터" and p.char_name(p.PROJECTS / "가", 2) is None
assert not (p.PROJECTS / "나" / "characters" / "1.name").exists() and lib.delete("지울캐릭터") == "없는 캐릭터입니다."
p.PROJECTS = real_projects

# 그림은 한 번에 바꾼다 (임시 파일에 다 쓴 뒤 이름 바꾸기): 생성 중 캐릭터 화면이 잘린 PNG를 읽어 멈췄다
w = tmp / "atomic"
w.mkdir()
lib._save_png(Image.new("RGB", (32, 32), "blue"), w / "00.png")
lib._copy(w / "00.png", w / "01.png")
assert sorted(f.name for f in w.iterdir()) == ["00.png", "01.png"] and Image.open(w / "01.png").getpixel((0, 0)) == (0, 0, 255)
# 캐릭터 화면: 못 읽는 그림(잘린 PNG)이 있어도 그 칸에만 안내를 띄우고 멈추지 않는다
import characters_page  # noqa: E402

(w / "02.png").write_bytes((w / "00.png").read_bytes()[:60])  # 잘린 파일
shown = []


class Where:
    def image(self, path, **kw):
        with Image.open(path) as im:
            im.load()
        shown.append(("image", Path(path).name))

    def caption(self, text):
        shown.append(("caption", text))


characters_page.show(Where(), w / "00.png", caption="00 2D 기준 그림")
characters_page.show(Where(), w / "02.png", caption="02 옆")
assert shown[0] == ("image", "00.png") and shown[1][0] == "caption" and shown[1][1].startswith("02 옆: 읽는 중")
print("ok")
