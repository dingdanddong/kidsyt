"""모델 없이 도는 계산 로직 확인. 실행: .venv/bin/python test_pipeline.py"""

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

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
              "The background is a sunny prehistoric valley, filling the whole frame. " + p.NO_TEXT), kf
# 따옴표 대사는 지운다 (키프레임 모델이 그 글자를 그림에 그린다). children's 같은 '는 그대로
kf = p.keyframe_text({"background": "a meadow", "keyframe_prompt":
                      "The pup stands, shouting 'Eyes nose mouth' with excitement, smiling and saying \"Hi!\". children's style."})
assert kf.startswith("The pup stands with excitement, smiling and. children's style. The background"), kf
assert p.keyframe_text({"keyframe_prompt": "x"}) == "x"  # 예전 기획(배경 없음)은 그대로

# 배치: 캐릭터는 번호순으로 왼쪽부터. 키프레임 프롬프트에 배치 문장이 배경 문장 앞에 들어간다
assert p.layout(["the chick", "the rabbit", "the bear"], [1, 3]) == "From left to right: the chick, the bear."
assert p.layout(["the chick"], [1]) == ""
kf = p.keyframe_text({"background": "a farm", "keyframe_prompt": "They wave.", "layout": "From left to right: a, b."})
assert kf == "They wave. From left to right: a, b. The background is a farm, filling the whole frame. " + p.NO_TEXT, kf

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
assert p.SHOT_MAX == 2
assert [x["shot"] for x in per] == [True, False, True, False, True, True, True], per  # 3번: 2씬 이어져서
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

# 입 동작(노래·말·웃음)이 든 씬 프롬프트는 다시 요청한다. 웃는 표정·노래에 맞춰 춤추기는 괜찮다
assert not p.MOUTH.search("The chick smiles, dancing to the song and nodding.")
assert [p.MOUTH.search(x) is not None for x in ("singing happily", "opens its mouth", "Laughing", "lip sync")] == [True] * 4
sm = {"story": {"characters": ["the chick"]}, "scenes": [
    {"id": i, "start": 0, "end": 4, "lyrics": "", "shot": i == 0, "location": 1, "cast": [1], "description": "x",
     "background": "a farm"} for i in range(2)]}
replies = iter(["The chick is singing happily.", "The chick sways side to side."])
p.ollama.chat = lambda model, messages, format, **kw: Resp({"motion_prompt": next(replies)})
p._plan_scene(sm["scenes"][1], sm, "농장")
assert sm["scenes"][1]["motion_prompt"] == "The chick sways side to side."
replies = iter(["The chick sings."] * p.PLAN_TRIES)
p._plan_scene(sm["scenes"][1], sm, "농장")  # 끝내 들어 있으면 그대로 쓴다 (실행은 멈추지 않는다)
assert sm["scenes"][1]["motion_prompt"] == "The chick sings."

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
# 참조 0장(LoRA 캐릭터 혼자, 참조 없는 키프레임 후보): 불러오기~ReferenceLatent를 빼고 프롬프트 조건을 바로 쓴다
wf = p._add_refs(__import__("json").loads((p.WORKFLOWS / "keyframe.json").read_text()), 0)
assert not any(v["class_type"] in ("LoadImage", "VAEEncode", "ReferenceLatent") for v in wf.values())
assert all(x[0] in wf for v in wf.values() for x in v["inputs"].values() if isinstance(x, list))  # 끊긴 연결 없음
guider = next(v for v in wf.values() if v["class_type"] == "CFGGuider")["inputs"]
assert chain(guider["positive"][0]) == ([], "CLIPTextEncode") and chain(guider["negative"][0]) == ([], "ConditioningZeroOut")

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
p.reset_keyframes(d)  # 키프레임 재생성: 씬 결과만 지우고 기획은 둔다
old, = d.glob("final_이전_*.mp4")
assert not (d / "scenes").exists() and p._load(d / "manifest.json")["scenes"][0]["keyframe_prompt"] == "b"
old.rename(d / "final.mp4")  # 아래 시험을 위해 되돌린다
(d / "scenes/000").mkdir(parents=True)
p.invalidate(d, {"plan"})
assert p._load(d / "manifest.json") == {"scenes": [{"id": 0, "start": 0, "end": 4}]}  # 씬 시간만 남음
assert not (d / "scenes").exists() and not (d / "final.mp4").exists() and len(list(d.glob("final_이전_*.mp4"))) == 1
assert (d / "align.json").exists() and (d / "vocals.wav").exists()
p.invalidate(d, {"lyrics"})
assert not any((d / f).exists() for f in ("align.json", "lyrics.ass", "manifest.json")) and (d / "vocals.wav").exists()
p.invalidate(d, {"song"})
assert not (d / "vocals.wav").exists()

# 키프레임 후보: 학습한 캐릭터가 있으면 LoRA 세기·참조 조합을 달리해 3장, 유사도 순으로 VLM 검수해 처음 통과한 것을 고른다.
# 모두 미달이면 한 번 더 만들고, 그래도 미달이면 가장 비슷한 것을 쓰고 기록한다
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
for k in (1, 2):
    Image.new("RGB", (8, 8), "white").save(d / f"characters/{k}.png")
    (d / f"characters/{k}.txt").write_text(f"캐릭터 {k}")
p._save(d / "manifest.json", {"story": {"characters": ["the pup", "the chick"]}, "scenes": [
    {"id": 0, "shot": True, "cast": [1, 2], "keyframe_prompt": "They play.", "background": "a farm", "layout": ""},
    {"id": 1, "shot": True, "cast": [2], "keyframe_prompt": "It naps.", "background": "a farm", "layout": ""},
    {"id": 2, "shot": True, "cast": [1], "location": "park", "keyframe_prompt": "It runs.", "background": "a park", "layout": ""},
    {"id": 3, "shot": True, "cast": [1], "location": "park", "keyframe_prompt": "It sits.", "background": "a park", "layout": ""}]})
made, sims, vlm = [], {}, {}
real = (p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe, p.unload)


def fake_comfy(workflow, images, out, loras=(), **values):
    made.append((out.parent.name, out.name, len(images), list(loras), values["prompt"]))
    Image.new("RGB", (8, 8)).save(out)


def fake_sub(stage, proj):
    assert stage == "kfscore"
    for c in sorted(proj.glob("scenes/*/kf*_*.png")):
        f = c.parent / "kf_scores.json"
        sc = p._load(f) or {}
        sc.setdefault(c.name, sims[(c.parent.name, c.name)])
        p._save(f, sc)


p.comfy, p.comfy_free, p._sub, p.unload = fake_comfy, lambda: None, fake_sub, lambda m: None
p.char_lora = lambda proj, k: ("pup.safetensors", "kdspup") if k == 1 else None
p.vlm_keyframe = lambda proj, s, c: {"ok": vlm.get((c.parent.name, c.name), False), "reason": "-"}
sims.update({("000", "kf0_0.png"): 0.7, ("000", "kf0_1.png"): 0.8, ("000", "kf0_2.png"): 0.5})
vlm.update({("000", "kf0_0.png"): True})  # 0.8짜리는 VLM 미달, 그다음 0.7짜리가 통과
sims.update({("001", f"kf{r}_{i}.png"): v for r in (0, 1) for i, v in enumerate([0.3, 0.6, 0.4] if r == 0 else [0.2, 0.5, 0.1])})
sims.update({(sc, f"kf0_{i}.png"): 0.7 for sc in ("002", "003") for i in range(3)})
vlm.update({("002", "kf0_0.png"): True, ("003", "kf0_0.png"): True})
p.keyframes(d)
s0 = [m for m in made if m[0] == "000"]
assert [(n, imgs, loras) for _, n, imgs, loras, _ in s0] == [
    ("kf0_0.png", 2, [("pup.safetensors", 0.6)]),  # LoRA 0.6 + 참조 2장
    ("kf0_1.png", 1, [("pup.safetensors", 0.8)]),  # LoRA 0.8, LoRA 캐릭터 참조 뺌
    ("kf0_2.png", 2, [])], s0                      # 참조만
assert "the pup is kdspup." in s0[0][4] and "kdspup" not in s0[2][4]
qa = p._load(d / "scenes/000/kf_qa.json")
assert qa["selected"] == "kf0_0.png" and qa["variants"]["kf0_0.png"] == "LoRA 0.6 + 참조" and "fallback" not in qa
assert list(qa["vlm"]) == ["kf0_1.png", "kf0_0.png"] and (d / "scenes/000/keyframe.png").exists()
# 학습한 캐릭터가 없는 컷: LoRA 없이 3장, 두 번 모두 미달이면 가장 비슷한 것(0.6)을 쓰고 기록
s1 = [m for m in made if m[0] == "001"]
assert [n for _, n, *_ in s1] == [f"kf{r}_{i}.png" for r in (0, 1) for i in range(3)] and all(not m[3] for m in s1)
qa = p._load(d / "scenes/001/kf_qa.json")
assert qa["selected"] == "kf0_1.png" and "모두 검수 미달" in qa["fallback"] and qa["round"] == 1
# 학습한 캐릭터 혼자 나오는 컷: 참조 없는 후보는 참조 0장(처음 나온 장소) 또는 배경 한 장(앞 컷과 같은 장소)
s2 = [m for m in made if m[0] == "002"]
assert [(n, imgs, loras) for _, n, imgs, loras, _ in s2] == [
    ("kf0_0.png", 1, [("pup.safetensors", 0.6)]), ("kf0_1.png", 0, [("pup.safetensors", 0.8)]), ("kf0_2.png", 1, [])], s2
s3 = [m for m in made if m[0] == "003"]
assert [imgs for _, _, imgs, _, _ in s3] == [2, 1, 2] and "only for the place" in s3[1][4] and "other reference" not in s3[1][4]
# 영상만 다시: 키프레임과 후보·기록은 남긴다. 키프레임부터 다시: 모두 지운다
(d / "scenes/000/clip.mp4").write_text("x")
p.reset_scene(d, 0)
assert sorted(f.name for f in (d / "scenes/000").iterdir()) == \
    ["keyframe.png", "kf0_0.png", "kf0_1.png", "kf0_2.png", "kf_qa.json", "kf_scores.json"]
p.reset_scene(d, 0, keyframe=True)
assert not any((d / "scenes/000").iterdir())
p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe, p.unload = real

# VLM 판정: 답이 비거나 형식이 틀리면 다시 묻고, 끝내 못 읽으면 미달로 본다 (밤새 돌던 실행이 멈추지 않게)
real_chat = p.ollama.chat
replies = iter(["", '{"original": "줄무늬 목도리", "reason": "목도리가 조끼로 바뀜", "ok": false}'])
p.ollama.chat = lambda **kw: SimpleNamespace(message=SimpleNamespace(content=next(replies)))
assert p._vlm("q", []) == {"ok": False, "reason": "목도리가 조끼로 바뀜"}
p.ollama.chat = lambda **kw: SimpleNamespace(message=SimpleNamespace(content='{"ok": "yes"'))
assert p._vlm("q", []) == {"ok": False, "reason": "VLM 답을 읽지 못했습니다 (미달로 처리)"}
p.ollama.chat = real_chat

# 실행 잠금: 누가 쥐고 있으면 실행 중이고 두 번째 잠금은 실패, 놓으면 실행 중 아님
d = Path(tempfile.mkdtemp())
assert not p.running(d)
fd = p._lock(d)
assert p.running(d) and p._lock(d) is None
os.close(fd)
assert not p.running(d)

print("ok")
