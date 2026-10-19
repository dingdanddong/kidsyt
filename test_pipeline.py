"""모델 없이 도는 계산 로직 확인. 실행: .venv/bin/python test_pipeline.py"""

import os
import tempfile
from pathlib import Path

import numpy as np

import pipeline as p

# 씬 경계: 줄 시작을 우선하고, 모든 씬이 SCENE_MIN~SCENE_MAX 안 (끝의 5~6초 나머지는 반으로)
cuts = p.cut_points([4.3, 6.9, 9.2, 13.4], [x * 0.5 for x in range(60)], 30.0)
assert cuts[0] == 0 and cuts[-1] == 30.0
assert all(p.SCENE_MIN <= b - a <= p.SCENE_MAX for a, b in zip(cuts, cuts[1:])), cuts
assert 4.3 in cuts and 9.2 in cuts, cuts
assert p.cut_points([], [], 5.5) == [0.0, 2.75, 5.5]

# 프레임: 씬 경계를 타임라인 기준으로 반올림하면 씬 프레임 합 = 전체 프레임
scenes = [{"start": a, "end": b} for a, b in zip(cuts, cuts[1:])]
assert sum(p.scene_frames(s) for s in scenes) == round(30.0 * p.FPS)
assert p.gen_frames(96) == 97 and p.gen_frames(97) == 97 and p.gen_frames(98) == 101

# 노래방 자막: 쉬는 시간은 \k, 글자는 \kf, 공백은 태그 없이
line = {"chars": [{"char": "반", "start": 1.0, "end": 1.2}, {"char": " "}, {"char": "짝", "start": 1.5, "end": 1.6}]}
assert p.karaoke(line, 0.7) == r"{\k30}{\kf20}반 {\k30}{\kf10}짝", p.karaoke(line, 0.7)

# 깜빡임: 꾸준히 움직이는 영상은 낮고, 한 프레임만 번쩍하면 높다
moving = np.stack([np.full((8, 8, 3), i * 5, np.uint8) for i in range(30)])
flash = moving.copy()
flash[15] = 255
assert p.flicker(moving) < 2 < p.FLICKER_MAX < p.flicker(flash), (p.flicker(moving), p.flicker(flash))

# 워크플로 자리표시자: 값 전체면 숫자 그대로, 문장 속이면 문자열로
wf = {"3": {"inputs": {"seed": "{{SEED}}", "text": "{{PROMPT}}, 2d", "model": ["4", 0]}}}
assert p._fill(wf, {"{{SEED}}": 7, "{{PROMPT}}": "a chick"}) == {
    "3": {"inputs": {"seed": 7, "text": "a chick, 2d", "model": ["4", 0]}}
}

# 배경: 캐릭터 설명에서 옮겨 온 흰·단색 배경 표현은 씬 배경으로 바꾸고, 배경 문장을 끝에 붙인다
kf = p.keyframe_text({"background": "a sunny prehistoric valley.",
                      "keyframe_prompt": "The puff sits against a plain white background, smiling, with no environment."})
assert kf == ("The puff sits against a sunny prehistoric valley background, smiling. "
              "The background is a sunny prehistoric valley, filling the whole frame."), kf
assert p.keyframe_text({"keyframe_prompt": "x"}) == "x"  # 예전 기획(배경 없음)은 그대로

# 배치: 캐릭터는 번호순으로 왼쪽부터. 키프레임 프롬프트에 배치 문장이 배경 문장 앞에 들어간다
assert p.layout(["the chick", "the rabbit", "the bear"], [1, 3]) == "From left to right: the chick, the bear."
assert p.layout(["the chick"], [1]) == ""
kf = p.keyframe_text({"background": "a farm", "keyframe_prompt": "They wave.", "layout": "From left to right: a, b."})
assert kf == "They wave. From left to right: a, b. The background is a farm, filling the whole frame.", kf

# 콘티 고치기: 첫 씬·장소 변경·등장 캐릭터 변경·SHOT_MAX 초과는 새 컷, 이상한 번호는 앞 씬 값, 빠진 씬이 있으면 None
raw = {"characters": ["the chick"], "locations": ["a farm", "a pond"], "scenes": [
    {"scene": 1, "cut": False, "location": 1, "characters": [1, 2], "description": "a"},
    {"scene": 2, "cut": False, "location": 1, "characters": [2, 1], "description": "b"},
    {"scene": 3, "cut": False, "location": 9, "characters": [], "description": "c"},
    {"scene": 4, "cut": False, "location": 1, "characters": [1, 2], "description": "d"},
    {"scene": 5, "cut": False, "location": 2, "characters": [1, 2], "description": "e"},
    {"scene": 6, "cut": False, "location": 2, "characters": [1], "description": "f"},
    {"scene": 7, "cut": True, "location": 2, "characters": [1], "description": "g"},
]}
story, per = p.fix_story(raw, 7, 2)
assert story == {"characters": ["the chick", "character 2"], "locations": ["a farm", "a pond"]}
assert [x["shot"] for x in per] == [True, False, False, True, True, True, True], per  # 4번: 3씬 이어져서
assert per[2]["location"] == 1 and per[2]["cast"] == [1, 2] and per[1]["cast"] == [1, 2]
assert p.fix_story({"scenes": raw["scenes"][:6]}, 7, 2) is None

# 기획: 콘티 한 번 + 씬마다 프롬프트. 새 컷만 키프레임 프롬프트를 받고, 같은 장소는 같은 배경 문장을 쓴다
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
for k in (1, 2):
    (d / f"characters/{k}.png").write_bytes(b"")
    (d / f"characters/{k}.txt").write_text(f"캐릭터 {k}")
(d / "scenario.txt").write_text("농장 이야기")
p._save(d / "manifest.json", {"scenes": [{"id": i, "start": i * 4.0, "end": i * 4.0 + 4, "lyrics": "x"} for i in range(7)]})
asked = []


class Resp:
    def __init__(self, data):
        self.message = type("M", (), {"content": __import__("json").dumps(data)})


def fake_chat(model, messages, format, **kw):
    asked.append(sorted(format["properties"]))
    if "scenes" in format["properties"]:
        return Resp(raw)
    return Resp({k: f"{k} {len(asked)}" for k in format["required"]})


p.ollama.chat, p.unload = fake_chat, lambda model: None
p.plan(d)
m = p._load(d / "manifest.json")
assert asked[0] == ["characters", "locations", "scenes"] and len(asked) == 8
assert [("keyframe_prompt" in s) for s in m["scenes"]] == [x["shot"] for x in per]
assert all(s["motion_prompt"] for s in m["scenes"]) and m["scenes"][4]["background"] == "a pond"
assert m["scenes"][0]["layout"] == "From left to right: the chick, character 2."
p.plan(d)  # 다 끝난 기획은 다시 부르지 않는다
assert len(asked) == 8
p._save(d / "manifest.json", {"scenes": [{"id": 0, "start": 0, "end": 4, "lyrics": "x", "motion_prompt": "old"}]})
p.plan(d)  # 예전 방식으로 기획이 끝난 프로젝트는 그대로 둔다
assert len(asked) == 8 and "story" not in p._load(d / "manifest.json")
assert p.is_shot({"id": 0}) and not p.is_shot({"id": 3}) and p.cast({"id": 3}, 2) == [1, 2]

# 다중 참조: {{IMAGE}} 쪽 노드(불러오기·크기 조정·인코딩)를 이미지마다 복제하고 ReferenceLatent를 이어 붙인다
wf = p._add_refs(__import__("json").loads((p.WORKFLOWS / "keyframe.json").read_text()), 3)
loads = sorted(v["inputs"]["image"] for v in wf.values() if v["class_type"] == "LoadImage")
assert loads == ["{{IMAGE2}}", "{{IMAGE3}}", "{{IMAGE}}"], loads


def chain(k):
    """CFGGuider 입력에서 거꾸로 따라가며 참조 이미지 이름을 모은다."""
    names = []
    while wf[k]["class_type"] == "ReferenceLatent":
        x = wf[k]["inputs"]["latent"][0]
        while wf[x]["class_type"] != "LoadImage":
            x = next(v[0] for v in wf[x]["inputs"].values() if isinstance(v, list))
        names.append(wf[x]["inputs"]["image"])
        k = wf[k]["inputs"]["conditioning"][0]
    return names, wf[k]["class_type"]


guider = next(v for v in wf.values() if v["class_type"] == "CFGGuider")["inputs"]
assert chain(guider["positive"][0]) == (["{{IMAGE3}}", "{{IMAGE2}}", "{{IMAGE}}"], "CLIPTextEncode")
assert chain(guider["negative"][0]) == (["{{IMAGE3}}", "{{IMAGE2}}", "{{IMAGE}}"], "ConditioningZeroOut")

# 다시 만들기: 그 씬은 시작 이미지만 남기고, 뒤 씬은 모두 앞 씬 마지막 프레임에서 이어지므로 통째로 지운다
d = Path(tempfile.mkdtemp())
p._save(d / "manifest.json", {"scenes": [{"id": i} for i in range(3)]})
for i, names in enumerate([("keyframe.png", "clip.mp4"), ("start.png", "c0_0.mp4", "clip.mp4"), ("start.png", "clip.mp4")]):
    (d / f"scenes/{i:03d}").mkdir(parents=True)
    for f in names:
        (d / f"scenes/{i:03d}/{f}").write_text("x")
p.reset_scene(d, 1)
assert [f.name for f in (d / "scenes/001").iterdir()] == ["start.png"] and not (d / "scenes/002").exists()
assert sorted(f.name for f in (d / "scenes/000").iterdir()) == ["clip.mp4", "keyframe.png"]
p.reset_scene(d, 0, keyframe=True)
assert not any((d / "scenes/000").iterdir()) and not (d / "scenes/001").exists()
# 컷이 있으면 같은 컷의 뒤 씬만 지우고, 다음 컷(자기 키프레임에서 시작)은 그대로 둔다
p._save(d / "manifest.json", {"scenes": [{"id": 0, "shot": True}, {"id": 1, "shot": False}, {"id": 2, "shot": True}]})
for i, names in enumerate([("keyframe.png", "clip.mp4"), ("start.png", "clip.mp4"), ("keyframe.png", "clip.mp4")]):
    (d / f"scenes/{i:03d}").mkdir(parents=True, exist_ok=True)
    for f in names:
        (d / f"scenes/{i:03d}/{f}").write_text("x")
p.reset_scene(d, 0)
assert not (d / "scenes/001").exists() and sorted(f.name for f in (d / "scenes/002").iterdir()) == ["clip.mp4", "keyframe.png"]

# 입력 수정: 바뀐 항목에 따라 그 단계부터 다시 하도록 결과를 지우고, 이전 완성 영상은 남긴다
d = Path(tempfile.mkdtemp())
for f in ("vocals.wav", "align.json", "lyrics.ass", "final.mp4"):
    (d / f).write_text("x")
(d / "scenes/000").mkdir(parents=True)
p._save(d / "manifest.json", {"story": {}, "scenes": [{"id": 0, "start": 0, "end": 4, "description": "a", "shot": True,
                                                      "cast": [1], "keyframe_prompt": "b"}]})
p.invalidate(d, set())
assert (d / "final.mp4").exists() and (d / "scenes").exists()  # 바뀐 게 없으면 그대로
p.invalidate(d, {"plan"})
assert p._load(d / "manifest.json") == {"scenes": [{"id": 0, "start": 0, "end": 4}]}  # 씬 시간만 남음
assert not (d / "scenes").exists() and not (d / "final.mp4").exists() and len(list(d.glob("final_이전_*.mp4"))) == 1
assert (d / "align.json").exists() and (d / "vocals.wav").exists()
p.invalidate(d, {"lyrics"})
assert not any((d / f).exists() for f in ("align.json", "lyrics.ass", "manifest.json")) and (d / "vocals.wav").exists()
p.invalidate(d, {"song"})
assert not (d / "vocals.wav").exists()

# 학습용 그림: 원본을 거의 그대로 낸 후보는 빼고 가장 비슷한 것. 다시·빼기·zip
assert p.pick_train({"01_c0.png": 0.8, "01_c1.png": 0.99, "01_c2.png": 0.7}) == "01_c0.png"
assert p.pick_train({"01_c0.png": 0.98}) is None
spec = p.train_spec()
assert len(spec["items"]) == 26 and all(set(it) == {"no", "group", "name", "prompt", "caption"} for it in spec["items"])
d = Path(tempfile.mkdtemp())
td = p.train_dir(d, 1)
td.mkdir(parents=True)
for f in ("00.png", "01.png", "01_c0.png", "01_c1.png", "02.png", "02_c0.png"):
    (td / f).write_text("x")
p._save(td / "scores.json", {"01_c0.png": 0.8, "01_c1.png": 0.7, "02_c0.png": 0.9})
p._save(td / "picked.json", {"01": {"from": "01_c0.png", "sim": 0.8}, "02": {"from": "02_c0.png", "sim": 0.9}})
p.redo_train_image(d, 1, "01")
assert sorted(f.name for f in td.glob("*.png")) == ["00.png", "02.png", "02_c0.png"]
assert p._load(td / "scores.json") == {"02_c0.png": 0.9} and list(p._load(td / "picked.json")) == ["02"]
p.skip_train_image(d, 1, "02")
assert not (td / "02.png").exists() and (td / "02.skip").exists()
(td / "03.png").write_text("x")
import zipfile, io
assert zipfile.ZipFile(io.BytesIO(p.train_zip(d, 1))).namelist() == ["00.png", "03.png"]

# 실행 잠금: 누가 쥐고 있으면 실행 중이고 두 번째 잠금은 실패, 놓으면 실행 중 아님
d = Path(tempfile.mkdtemp())
assert not p.running(d)
fd = p._lock(d)
assert p.running(d) and p._lock(d) is None
os.close(fd)
assert not p.running(d)

print("ok")
