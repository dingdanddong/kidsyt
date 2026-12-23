"""모델 없이 도는 계산 로직 확인. 실행: .venv/bin/python test_pipeline.py"""

import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

import pipeline as p
p.UPSCALE = False  # 작은 시험 클립이라 확대 모델(Real-ESRGAN)은 끈다 (확대는 test_quality.py)

# ffmpeg는 .venv/bin에만 있다: PATH에 없는 데서 띄워도 찾는다 (앱 밖에서 띄운 실행이 첫 영상에서 멈췄다)
import subprocess as _sp  # noqa: E402
import sys as _sys  # noqa: E402

_r = _sp.run([_sys.executable, "-c", "import pipeline, shutil; print(shutil.which('ffmpeg'))"], capture_output=True, text=True,
             env={"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"]}, cwd=Path(p.__file__).parent)
assert _r.stdout.strip().endswith("ffmpeg"), (_r.stdout, _r.stderr[-300:])

# 둘 이상 나오는 컷은 캐릭터별 문장·자리를 받아 따로 그려 붙인다
assert p.needs_cast({"id": 0, "shot": True, "cast": [1, 2], "keyframe_prompt": "x"})
assert not p.needs_cast({"id": 0, "shot": True, "cast": [1, 2], "keyframe_prompt": "x", "keyframe_cast": ["a", "b"], "spots": [0.3, 0.7]})

p.CALIB_LOG = Path(tempfile.mkdtemp()) / "calibration.jsonl"  # 보정 기록·기준값은 시험용 폴더에 (진짜 기록을 더럽히지 않게)
p.THRESHOLDS = p.CALIB_LOG.with_name("thresholds.json")

cuts = [0.0, 4.3, 6.9, 9.2, 13.4, 30.0]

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
assert kf == ("The puff sits against a softly lit prehistoric valley background, smiling. "  # 센 빛 표현(sunny)은 부드럽게
              "The background is a softly lit prehistoric valley, filling the whole frame. " + p.SOFT_LIGHT + " " + p.NO_TEXT), kf
# 조명: 센 빛 낱말만 부드러운 말로 (밝은 색·눈은 그대로), 키프레임 끝에 부드러운 간접광 문장 (눈부심)
assert p.soft_light("Bright sunlight and sun rays through a sunny window, bright blue sky, bright eyes, direct light") == \
    "Soft sunlight and soft light through a softly lit window, bright blue sky, bright eyes, soft light"
assert "bright sunlight, sunny" in p.TALE_STORY_PROMPT and "soft diffused" in p.TALE_STORY_PROMPT
# 따옴표 대사는 지운다 (키프레임 모델이 그 글자를 그림에 그린다). children's 같은 '는 그대로
kf = p.keyframe_text({"background": "a meadow", "keyframe_prompt":
                      "The pup stands, shouting 'Eyes nose mouth' with excitement, smiling and saying \"Hi!\". children's style."})
assert kf.startswith("The pup stands with excitement, smiling and. children's style. The background"), kf
assert p.keyframe_text({"keyframe_prompt": "x"}) == "x"  # 예전 기획(배경 없음)은 그대로

# 배치: 캐릭터는 번호순으로 왼쪽부터. 키프레임 프롬프트에 배치 문장이 배경 문장 앞에 들어간다
assert p.layout(["the chick", "the rabbit", "the bear"], [1, 3]) == "From left to right: the chick, the bear."
assert p.layout(["the chick"], [1]) == ""
kf = p.keyframe_text({"background": "a farm", "keyframe_prompt": "They wave.", "layout": "From left to right: a, b."})
assert kf == ("They wave. From left to right: a, b. The background is a farm, filling the whole frame. " + p.SOFT_LIGHT + " "
              + p.NO_TEXT), kf

# 콘티 고치기: 첫 씬·장소 변경·등장 캐릭터 변경은 새 컷, 이상한 번호는 앞 씬 값, 빠진 씬이 있으면 None
raw = {"characters": ["the chick"], "locations": ["a farm", "a pond"], "scenes": [
    {"scene": 1, "cut": False, "location": 1, "characters": [1, 2], "description": "a"},
    {"scene": 2, "cut": False, "location": 1, "characters": [2, 1], "description": "b"},
    {"scene": 3, "cut": False, "location": 9, "characters": [], "description": "c"},
    {"scene": 4, "cut": False, "location": 1, "characters": [1, 2], "description": "d"},
    {"scene": 5, "cut": False, "location": 2, "characters": [1, 2], "description": "e"},
    {"scene": 6, "cut": False, "location": 2, "characters": [1], "description": "f"},
    {"scene": 7, "cut": True, "location": 2, "characters": [1], "description": "g"},
]}
story, per = p.fix_story(raw, 7, 2, p.TALE_SHOT_MAX, ["."] * 7)
assert {k: story[k] for k in ("characters", "locations")} == {"characters": ["the chick", "character 2"], "locations": ["a farm", "a pond"]}
# 대표 동작이 없으면 기본 동작으로 채운다 (캐릭터마다 3개 이상)
assert story["moves"] == [p.DEFAULT_MOVES[:3]] * 2 and "chorus_dance" not in story
# 1인 컷 (먼저 적은 번호). 3번: 캐릭터 없으면 앞 씬 캐릭터. 7번: 같은 장소·캐릭터로 이어지면 LLM이 cut이라고 해도 새 컷이 아니다
assert [x["shot"] for x in per] == [True, True, False, True, True, False, False], per
assert per[2]["location"] == 1 and per[2]["cast"] == [2] and per[1]["cast"] == [2]
assert p.fix_story({"scenes": raw["scenes"][:6]}, 7, 2, p.TALE_SHOT_MAX, ["."] * 7) is None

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
    if list(format["properties"]) == ["scenes"]:  # 화면 그래픽 (콘티 전체를 보고 한 번)
        return Resp({"scenes": [{"scene": 1, "text": "출발!", "effect": "stars", "transition": "cloud"}]})
    if "scenes" in format["properties"]:
        return Resp(raw)
    if "cast" in format["properties"]:  # 따로 그려 붙이기용 캐릭터별 장면 설명·자리 (등장 캐릭터 둘인 컷)
        return Resp({"cast": [{"text": f"pose {i}", "x": 0.3 + 0.4 * i} for i in range(2)]})
    return Resp({k: f"{k} {len(asked)}" for k in format["required"]})


p.ollama.chat, p.unload = fake_chat, lambda model: None
p.plan(d)
m = p._load(d / "manifest.json")
# 콘티 1 + 씬 7 + 화면 그래픽 1 (1인 컷이라 캐릭터별 설명은 묻지 않는다)
assert asked[0] == ["characters", "locations", "moves", "scenes"] and len(asked) == 9 and ["cast"] not in asked
assert asked[-1] == ["scenes"] and not p.needs_fx(m)
# 효과는 LLM이 골라도 넣지 않는다 (사람이 편집기에서 넣는다)
assert [(s["overlay_text"], s["effect"], s["transition"]) for s in m["scenes"][:2]] == [("", "none", "cut"), ("", "none", "cut")]
# 새 컷은 첫 장면, 이어지는 씬도 시작 장면(FLF)을 키프레임 프롬프트로 받는다. 기획 요청마다 둘 다 받는다
assert all("keyframe_prompt" in s for s in m["scenes"])
assert asked[1:-1] == [["keyframe_prompt", "motion_prompt"]] * 7
assert not p.needs_anchor(m["scenes"][2])
# 예전 기획(이어지는 씬에 시작 장면 없음)은 시작 장면만 더 받고 움직임은 그대로 둔다
m["scenes"][2].pop("keyframe_prompt")
motion2 = m["scenes"][2]["motion_prompt"]
p._save(d / "manifest.json", m)
assert p.needs_anchor(m["scenes"][2])
p.plan(d)
m = p._load(d / "manifest.json")
assert asked[-1] == ["keyframe_prompt"] and m["scenes"][2]["motion_prompt"] == motion2 and len(asked) == 10
asked.pop()
assert all(s.get("keyframe_cast") is None and s.get("spots") is None for s in m["scenes"])
assert all(s["motion_prompt"] for s in m["scenes"]) and m["scenes"][4]["background"] == "a pond"
# 1인 컷 자리 (face_off): 같은 장소에서 번갈아 나오면 1번은 왼쪽·2번은 오른쪽, 상대가 없으면 가운데. 카메라는 full shot·eye level 기본값
assert [s["positions"] for s in m["scenes"]] == [["left"], ["right"], ["right"], ["left"], ["center"], ["center"], ["center"]]
assert m["scenes"][0]["layout"] == "The chick on the left side of the picture." and m["scenes"][0]["camera"] == "full shot, eye level"
p.plan(d)  # 다 끝난 기획은 다시 부르지 않는다
assert len(asked) == 9
p._save(d / "manifest.json", {"scenes": [{"id": 0, "start": 0, "end": 4, "lyrics": "x", "motion_prompt": "old"}]})
p.plan(d)  # 예전 방식으로 기획이 끝난 프로젝트는 그대로 둔다
assert len(asked) == 9 and "story" not in p._load(d / "manifest.json")
# 캐릭터별 설명: 다른 캐릭터 이름이 섞이거나 수가 틀리면 다시 묻고, 끝내 못 받으면 영역 분할 없이 그린다
cs = {"id": 0, "shot": True, "cast": [1, 2], "keyframe_prompt": "They hug."}
cm = {"story": {"characters": ["the chick", "the rabbit"]}, "scenes": [cs]}
cast_ = lambda *texts, xs=(0.3, 0.7): [{"text": x, "x": v} for x, v in zip(texts, xs)]  # noqa: E731
replies = iter([cast_("The chick waves."), cast_("The chick hugs the Rabbit.", "The rabbit leans in.", xs=(1.4, 0.6))])
p.ollama.chat = lambda model, messages, format, **kw: Resp({"cast": next(replies)})
assert p.needs_cast(cs)
p._plan_cast(cs, cm)  # 수가 틀리면 다시 묻고, 다른 캐릭터 이름은 그 캐릭터가 선 쪽으로 (혼자 그리는 그림에 그 캐릭터가 나오지 않게)
assert cs["keyframe_cast"] == ["The chick hugs the left side.", "The rabbit leans in."] and not p.needs_cast(cs)
assert cs["spots"] == [0.92, 0.6]  # 화면 밖 자리는 안으로
cs.pop("keyframe_cast")
p.ollama.chat = lambda model, messages, format, **kw: Resp({"cast": cast_("The chick sings.", "The rabbit sits.")})
p._plan_cast(cs, cm)
assert "keyframe_cast" not in cs
assert p.is_shot({"id": 0}) and not p.is_shot({"id": 3}) and p.cast({"id": 3}, 2) == [1, 2]

# 입 동작(노래·말·웃음)이 든 씬 프롬프트는 다시 요청한다. 웃는 표정·노래에 맞춰 춤추기는 괜찮다
assert not p.MOUTH.search("The chick smiles, dancing to the song and nodding.")
assert [p.MOUTH.search(x) is not None for x in ("singing happily", "opens its mouth", "Laughing", "lip sync", "says hi")] == [True] * 5
# 대사는 says 등 입 동작으로 걸리고, 따옴표는 다시 묻지 않고 표시만 지운다 (소유격 아포스트로피는 그대로)
assert p.prompt_problems(["The pup says 'hello, poop!'"], "The pup waits.") == "입 동작(says), 정지 동작(waits)"
# 이를 드러낸 웃음·씹기·물기·하품·비명도 입 동작 (계획서 1-5). 탁 트인 풀밭(wide open meadow)·조금(a bit)은 아니다
assert [p.MOUTH.search(x) is not None for x in ("a happy grin", "grinning", "chews the leaves", "bites the apple", "yawns", "screams")] == [True] * 6
assert not p.MOUTH.search("A wide open meadow, a bit of grass.")
# 편집기 메모 '새 장면 그리기'에도 걷는 방식 문장 (예전엔 이름·걷는 방식 없이 프롬프트를 만들어 빠졌다)
memo_s = {"id": 0, "cast": [1], "keyframe_prompt": "The pup walks to the tree.", "memo": {"mode": "new"}}
assert p.GAIT_TEXT["two"].format(name="The pup") in p.memo_text(memo_s, ["the pup"], {1: "two"})
assert p.unquote("A 'pushing' motion and a \"bloop bloop\" sound, the fluffball's tail.") == \
    "A pushing motion and a bloop bloop sound, the fluffball's tail."
sm = {"story": {"characters": ["the chick"]}, "scenes": [
    {"id": i, "start": 0, "end": 4, "lyrics": "", "shot": i == 0, "location": 1, "cast": [1], "description": "x",
     "background": "a farm"} for i in range(2)]}
replies, got = iter(["The chick is singing happily.", "The chick sways side to side in a 'happy' dance."]), []
p.ollama.chat = lambda model, messages, format, **kw: (got.append(messages[0]["content"]), Resp({"motion_prompt": next(replies)}))[1]
p._plan_scene(sm["scenes"][1], sm, "농장")
assert sm["scenes"][1]["motion_prompt"] == "The chick sways side to side in a happy dance."  # 따옴표는 지운다
assert "앞 답에" not in got[0] and got[1].endswith(p.RETRY_NOTE.format(why="입 동작(singing)"))
replies = iter(["The chick sings."] * p.PLAN_TRIES)
p._plan_scene(sm["scenes"][1], sm, "농장")  # 끝내 들어 있으면 그대로 쓴다 (실행은 멈추지 않는다)
assert sm["scenes"][1]["motion_prompt"] == "The chick sings."
# 크기: 캐릭터 설명의 'Size: …'를 둘 이상 나오는 컷의 키프레임 프롬프트에 코드가 붙인다 ('character N'은 영어 이름으로)
chs = [(None, "A fluffy puppy."), (None, "A shiny golden poop. Size: about half as tall as character 1. Very cute.")]
two = {"cast": [1, 2]}
assert p.size_text(two, chs, ["the fluffball", "the golden poop"]) == " The golden poop is about half as tall as the fluffball."
assert p.size_text({"cast": [2]}, chs, ["the fluffball", "the golden poop"]) == "" and p.size_text(two, chs, None) == ""
assert p.size_text(two, [(None, "a"), (None, "b")], ["x", "y"]) == ""

# 다중 참조 (FLUX 3): {{IMAGE}} LoadImage를 이미지마다 복제해 ReferenceMultiLatent의 images.image0, image1, image2에 연결한다
wf = p._add_refs(__import__("json").loads((p.WORKFLOWS / "keyframe.json").read_text()), 3)
loads = sorted(v["inputs"]["image"] for v in wf.values() if v["class_type"] == "LoadImage")
assert loads == ["{{IMAGE2}}", "{{IMAGE3}}", "{{IMAGE}}"], loads
rml = next(v for v in wf.values() if v["class_type"] == "ReferenceMultiLatent")["inputs"]
assert [wf[rml[f"images.image{i}"][0]]["inputs"]["image"] for i in range(3)] == ["{{IMAGE}}", "{{IMAGE2}}", "{{IMAGE3}}"]
sampler = next(v for v in wf.values() if v["class_type"] == "KSampler")["inputs"]
assert wf[sampler["positive"][0]]["class_type"] == "ReferenceMultiLatent" and sampler["positive"][1] == 0
assert wf[sampler["negative"][0]]["class_type"] == "ReferenceMultiLatent" and sampler["negative"][1] == 1
assert all(x[0] in wf for v in wf.values() for x in v["inputs"].values() if isinstance(x, list))
# 참조 0장(배경 단독 생성 등): LoadImage·ReferenceMultiLatent를 빼고 긍정·부정 조건을 KSampler에 바로 잇는다
wf = p._add_refs(__import__("json").loads((p.WORKFLOWS / "keyframe.json").read_text()), 0)
assert not any(v["class_type"] in ("LoadImage", "ReferenceMultiLatent") for v in wf.values())
assert all(x[0] in wf for v in wf.values() for x in v["inputs"].values() if isinstance(x, list))  # 끊긴 연결 없음
sampler = next(v for v in wf.values() if v["class_type"] == "KSampler")["inputs"]
assert wf[sampler["positive"][0]]["class_type"] == "CLIPTextEncode" and wf[sampler["negative"][0]]["class_type"] == "ConditioningZeroOut"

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
narr = ["song.wav", p.NARRATION_META, "narration_plan.json", f"{p.TTS_DIR}/a.mp3"]  # 동화 내레이션
(d / p.TTS_DIR).mkdir()
for f in narr:
    (d / f).write_text("x")
p.invalidate(d, {"plan"})
assert p._load(d / "manifest.json") == {"scenes": [{"id": 0, "start": 0, "end": 4}]}  # 씬 시간만 남음
assert not (d / "scenes").exists() and not (d / "final.mp4").exists() and len(list(d.glob("final_이전_*.mp4"))) == 1
assert (d / "align.json").exists() and (d / "vocals.wav").exists()
# 줄거리·캐릭터를 고쳐 기획·키프레임부터 다시 해도 내레이션은 그대로 (대본을 고칠 때만 다시 읽는다)
assert all((d / f).read_text() == "x" for f in [*narr, "align.json"]) and (d / "lyrics.ass").exists()
p._save(d / "settings.json", {})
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
    {"id": 0, "shot": True, "cast": [1], "keyframe_prompt": "They play.", "background": "a farm", "layout": ""},
    {"id": 1, "shot": True, "cast": [2], "keyframe_prompt": "It naps.", "background": "a farm", "layout": ""},
    {"id": 2, "shot": True, "cast": [1], "location": "park", "keyframe_prompt": "It runs.", "background": "a park", "layout": ""},
    {"id": 3, "shot": True, "cast": [1], "location": "park", "keyframe_prompt": "It sits.", "background": "a park", "layout": ""}]})
made, sims, vlm, seeds = [], {}, {}, {}
real = (p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe, p.unload)


def fake_comfy(workflow, images, out, loras=(), **values):
    made.append((out.parent.name, out.name, len(images), list(loras), values["prompt"]))
    seeds[out.parent.name, out.name] = values["seed"]
    Image.new("RGB", (8, 8)).save(out)


kfsubs = []


def fake_sub(stage, proj):
    assert stage == "kfscore"
    kfsubs.append(stage)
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
sims.update({("001", f"kf{r}_{i}.png"): v for r, vals in enumerate(([0.3, 0.6, 0.4], [0.2, 0.5, 0.1], [0.1, 0.4, 0.2])) for i, v in enumerate(vals)})
sims.update({(sc, f"kf0_{i}.png"): 0.7 for sc in ("002", "003") for i in range(3)})
vlm.update({("002", "kf0_0.png"): True, ("003", "kf0_0.png"): True})
p.keyframes(d)
# 묶음 처리: 첫 컷 → 나머지 컷 한 번에 → 씬 2 다시 만들기 2번 = 검수 4번 (씬마다 내렸다 올리면 6번)
assert len(kfsubs) == 4, kfsubs
assert all(p.STYLE in m[4] for m in made)  # 화풍 문장은 기획 LLM이 빠뜨려도 늘 붙는다 (2D 프로젝트가 3D로 나왔다)
s0 = [m for m in made if m[0] == "000"]
# 학습한 캐릭터는 후보 모두 LoRA 0.75 + 참조 (시드만 다르게)
assert [(n, imgs, loras) for _, n, imgs, loras, _ in s0] == [(f"kf0_{i}.png", 1, [("pup.safetensors", p.KF_LORA)]) for i in range(3)], s0
assert all("the pup is kdspup." in m[4] for m in s0)
qa = p._load(d / "scenes/000/kf_qa.json")
assert qa["selected"] == "kf0_0.png" and qa["variants"]["kf0_0.png"] == f"LoRA {p.KF_LORA} + 참조" and "fallback" not in qa
assert list(qa["vlm"]) == ["kf0_1.png", "kf0_0.png"] and (d / "scenes/000/keyframe.png").exists()
# 학습한 캐릭터가 없는 컷: LoRA 없이 3장, 3회 모두 미달이면 가장 비슷한 것(0.6)을 쓰고 기록
s1 = [m for m in made if m[0] == "001"]
assert [n for _, n, *_ in s1] == [f"kf{r}_{i}.png" for r in range(3) for i in range(3)] and all(not m[3] for m in s1)
qa = p._load(d / "scenes/001/kf_qa.json")
assert qa["selected"] == "kf0_1.png" and "가장 근접한 후보" in qa["fallback"] and qa["round"] == 2
assert len({seeds[k] for k in seeds if k[0] == "001"}) == 9  # 재생성까지 시드가 모두 달라야 후보가 달라진다
# 다음 컷은 첫 컷에서 고른 후보의 시드에서 이어 간다
s2 = [m for m in made if m[0] == "002"]
base = seeds["000", "kf0_0.png"]
assert [(n, imgs, loras) for _, n, imgs, loras, _ in s2] == [(f"kf0_{i}.png", 1, [("pup.safetensors", p.KF_LORA)]) for i in range(3)], s2
assert [seeds["002", f"kf0_{i}.png"] for i in range(3)] == [base, base + 1, base + 2]
# 배경 목록에서 그림을 고른 배경(공원)의 컷은 첫 컷부터 캐릭터 참조(<ref_image_0>) + 그 그림(<ref_image_1>은 장소만)
made.clear()
for i in (2, 3):
    shutil.rmtree(p.scene_dir(d, i))
m_ = p._load(d / "manifest.json")
assert p.sync_backgrounds(d, m_) and [s["bg"] for s in m_["scenes"]] == [1, 1, 2, 2] and len(p.bg_list(d)) == 2  # 같은 글끼리 하나
p._save(d / "manifest.json", m_)
assert not p.bgs_ready(d) and p.bgs_used(d) == [1, 2]
(d / "backgrounds").mkdir()
Image.new("RGB", (8, 8)).save(p.bg_image(d, 2))
p.keyframes(d)
assert [imgs for sc, _, imgs, _, _ in made if sc == "002"] == [2, 2, 2] and {m[3][0] for m in made} == {("pup.safetensors", p.KF_LORA)}
s3 = [m for m in made if m[0] == "003"]
assert [imgs for _, _, imgs, _, _ in s3] == [2, 2, 2] and "Use <ref_image_1> only for the place" in s3[1][4] and "<ref_image_0>" in s3[1][4]
# 영상만 다시: 키프레임과 후보·기록은 남긴다
(d / "scenes/000/clip.mp4").write_text("x")
p.reset_scene(d, 0)
assert sorted(f.name for f in (d / "scenes/000").iterdir()) == \
    ["keyframe.png", "kf0_0.png", "kf0_1.png", "kf0_2.png", "kf_qa.json", "kf_scores.json"]
# 첫 컷에 학습 캐릭터가 없어 참조만으로 그렸어도 뒤 학습 캐릭터 컷은 LoRA + 참조로 그리고, 시드는 첫 컷에서 고른 것에서 잇는다 (계획서 1-2)
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
for k in (1, 2):
    Image.new("RGB", (8, 8), "white").save(d / f"characters/{k}.png")
    (d / f"characters/{k}.txt").write_text(f"캐릭터 {k}")
p._save(d / "manifest.json", {"story": {"characters": ["the pup", "the chick"]}, "scenes": [
    {"id": i, "shot": True, "cast": [k], "keyframe_prompt": "It plays.", "background": "a farm", "layout": ""}
    for i, k in enumerate((2, 1, 1))]})
made.clear(), sims.clear(), vlm.clear()
sims.update({(f"{i:03d}", f"kf0_{j}.png"): 0.7 for i in range(3) for j in range(3)})
vlm.update({(f"{i:03d}", "kf0_1.png"): True for i in range(3)})
p.keyframes(d)
loras_of = lambda sc: [m[3] for m in made if m[0] == sc]  # noqa: E731
assert loras_of("000") == [[]] * 3
assert loras_of("001") == loras_of("002") == [[("pup.safetensors", p.KF_LORA)]] * 3, loras_of("001")
lock = p.kf_lock(d, p._load(d / "manifest.json")["scenes"])
assert lock == [p.LORA_MODEL, None, True, seeds["000", "kf0_1.png"]], lock
assert [seeds[sc, f"kf0_{i}.png"] for sc in ("001", "002") for i in range(3)] == [lock[3] + i for i in range(3)] * 2
# 둘 이상: 새 컷이든 앞 키프레임을 고쳐 그리는 이어지는 씬이든 전역 LoRA 없음 (새 포즈에서 한 캐릭터 LoRA가 다른 캐릭터에 번진다,
# 2026-12 퐁퐁이+파랑이 하이파이브 시험). 1인 씬과 따로 그리기(solo)만 자기 LoRA를 건다
p.char_lora = lambda proj, k: (f"c{k}.safetensors", f"kds{k}")
shutil.rmtree(d / "scenes")
p._save(d / "manifest.json", {"story": {"characters": ["the pup", "the chick"]}, "scenes": [
    {"id": 0, "shot": True, "cast": [1, 2], "keyframe_prompt": "They play.", "background": "a farm", "layout": ""},
    {"id": 1, "shot": False, "cast": [1, 2], "keyframe_prompt": "They hug.", "background": "a farm", "layout": ""}]})
made.clear(), sims.clear(), vlm.clear()
sims.update({(f"{i:03d}", f"kf0_{j}.png"): 0.7 for i in range(2) for j in range(3)})
vlm.update({(f"{i:03d}", "kf0_0.png"): True for i in range(2)})
p.keyframes(d)
assert loras_of("000") == [[]] * 3 and not any("kds" in m[4] for m in made if m[0] == "000")
assert loras_of("001") == [[]] * 3 and not any("kds" in m[4] for m in made if m[0] == "001")
assert all(m[2] == 2 for m in made if m[0] == "001")  # 첫 키프레임 + 합친 캐릭터 참조 시트 (3장 이상 42GB 스왑 방지)
p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe, p.unload = real

# VLM 판정: 답이 비거나 형식이 틀리면 다시 묻고, 마크다운 펜스는 벗겨 읽으며, 끝내 못 읽으면 미달로 본다
real_chat = p.ollama.chat
replies = iter(["", '{"original": "줄무늬 목도리", "reason": "목도리가 조끼로 바뀜", "ok": false}'])
p.ollama.chat = lambda **kw: SimpleNamespace(message=SimpleNamespace(content=next(replies)))
assert p._vlm("q", []) == {"ok": False, "reason": "목도리가 조끼로 바뀜"}
p.ollama.chat = lambda **kw: SimpleNamespace(message=SimpleNamespace(content='```json\n{"original": "-", "reason": "-", "ok": true}\n```'))
assert p._vlm("q", []) == {"ok": True, "reason": "-"}
p.ollama.chat = lambda **kw: SimpleNamespace(message=SimpleNamespace(content='{"ok": "yes"'))
assert p._vlm("q", []) == {"ok": False, "reason": "VLM 답을 읽지 못했습니다 (미달로 처리)"}
# 영상 검수는 의도한 동작을 하는지(action)도 받는다 (깨짐 ok와 따로). 키프레임 검수 형식에는 없다
asked = []
p.ollama.chat = lambda **kw: (asked.append(kw["format"]), SimpleNamespace(message=SimpleNamespace(
    content='{"original": "-", "reason": "-", "ok": true, "action_reason": "깡충만 뜀", "action": false}')))[1]
assert p._vlm("q", [], p.CLIP_VLM_SCHEMA) == {"ok": True, "reason": "-", "action": False, "action_reason": "깡충만 뜀"}
assert "action" in asked[0]["required"] and "action" not in p.VLM_SCHEMA["properties"]
# 키프레임 VLM 검수: 3기준 가중평균(0.40/0.35/0.25 >= 8.0) + 각 7점 이상 + 치명적 결함 없음 + fix_guide_ko + 1024px 리사이즈
import io, json
assert Image.open(io.BytesIO(p._jpeg(Image.new("RGB", (2048, 1024))))).size == (1024, 512)
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
Image.new("RGB", (8, 8)).save(d / "characters/1.png")
(d / "characters/1.txt").write_text("-")
Image.new("RGB", (8, 8)).save(d / "kf.png")
s_ = {"id": 0, "cast": [1]}
kf_cases = [
    ({"character_consistency": 9, "anatomy_fingers": 8, "toddler_friendliness": 8, "has_fatal_defect": False,
      "detected_defects": [], "reason_ko": "양호", "fix_guide_ko": ""}, True, 8.4, ""),
    ({"character_consistency": 10, "anatomy_fingers": 6, "toddler_friendliness": 10, "has_fatal_defect": False,
      "detected_defects": ["여섯 손가락"], "reason_ko": "손가락 오류", "fix_guide_ko": "손가락 5개로 수정"}, False, 8.6, "손가락 5개로 수정"),
    ({"character_consistency": 9, "anatomy_fingers": 9, "toddler_friendliness": 9, "has_fatal_defect": True,
      "detected_defects": ["팔 분리"], "reason_ko": "치명적 결함", "fix_guide_ko": "팔 연결 수정"}, False, 9.0, "팔 연결 수정"),
    ({"character_consistency": 8, "anatomy_fingers": 7, "toddler_friendliness": 7, "has_fatal_defect": False,
      "detected_defects": [], "reason_ko": "기준 미달", "fix_guide_ko": "세부 묘사 보강"}, False, 7.4, "세부 묘사 보강"),
]
for payload, ok, wscore, guide in kf_cases:
    p.ollama.chat = lambda payload=payload, **kw: (asked.append(kw["format"]), SimpleNamespace(message=SimpleNamespace(
        content=json.dumps(payload, ensure_ascii=False))))[1]
    got = p.vlm_keyframe(d, s_, d / "kf.png")
    assert got["ok"] is ok and abs(got["weighted_score"] - wscore) < 1e-6 and got["fix_guide_ko"] == guide, got
assert asked[-1] is p.KF_VLM_SCHEMA
note = p.action_note({"description": "퐁퐁이가 배를 문지른다", "motion_prompt": "The pup rubs its belly slowly."})
assert "해야 하는 동작: 퐁퐁이가 배를 문지른다 / The pup rubs its belly slowly." in note and p.action_note({}) == ""
# 영상 꼬리 검사: 설명에 꼬리 없는 캐릭터만 프레임마다(원본+프레임 2장) 묻고, 한 프레임이라도 꼬리면 미달. 설명에 꼬리가 있으면 묻지 않는다
real_frames, real_ask, tails = p._frames, p._ask_vlm, [False, False, True]
p._frames = lambda clip, w=256, h=144: np.zeros((12, h, w, 3), np.uint8)
p._ask_vlm = lambda images, prompt, schema, key, num_predict=256: (asked.append(len(images)), tails.pop(0))[1]
p.ollama.chat = lambda **kw: SimpleNamespace(message=SimpleNamespace(content='{"original": "-", "reason": "양호", "ok": true}'))
asked.clear()
got = p.vlm_check(d, s_, d / "c.mp4")
assert not got["ok"] and got["reason"] == "캐릭터 1: 원본에 없는 꼬리가 생김 (3번째 프레임) / 양호" and asked == [2, 2, 2], got
(d / "characters/1.txt").write_text("a pup with a fluffy tail")
asked.clear()
assert p.vlm_check(d, s_, d / "c.mp4")["ok"] and asked == []
(d / "characters/1.txt").write_text("-")
p._frames, p._ask_vlm = real_frames, real_ask
p.ollama.chat = real_chat

# ── 화질 개선: 샘플러·무손실 마지막 프레임·참조 패널·영역 분할·뼈대 영상·캐릭터별 검수 ─────────────────
import json  # noqa: E402


def links_ok(wf):
    """모든 연결이 있는 노드를 가리키는지."""
    return all(x[0] in wf for v in wf.values() for x in v["inputs"].values() if isinstance(x, list) and len(x) == 2
               and isinstance(x[0], str))


def wf_of(name):
    return json.loads((p.WORKFLOWS / name).read_text())


# 영상 샘플러: FastWan 궤적을 약하게 (lcm, LoRA 0.6, 8단계, cfg 2). 기본 KSampler는 쓰지 않는다. 마지막 프레임은 PNG로도 저장.
# cfg·부정 프롬프트는 pipeline이 채운다 (cfg 2라 젤리 낱말을 더한 부정 프롬프트가 걸린다)
for name in ("i2v.json", "i2v_ref.json"):
    wf = wf_of(name)
    kinds = {v["class_type"]: v["inputs"] for v in wf.values()}
    assert "KSampler" not in kinds and kinds["KSamplerSelect"]["sampler_name"] == "lcm", name
    assert [float(x) for x in kinds["ManualSigmas"]["sigmas"].split(",")] == [1.0, 0.9397, 0.8452, 0.75, 0.6, 0.45, 0.3, 0.15, 0.0]
    assert "FastWan" in kinds["LoraLoaderModelOnly"]["lora_name"] and kinds["LoraLoaderModelOnly"]["strength_model"] == 0.6
    assert kinds["CFGGuider"]["cfg"] == "{{CFG}}" and "{{NEGATIVE}}" in [v["inputs"].get("text") for v in wf.values()]
    assert kinds["ImageFromBatch"]["batch_index"] == "{{LAST}}" and "SaveImage" in kinds and links_ok(wf), name
assert (p.CLIP_CFG, p.SEEDS, p.CLIP_TRIES) == (2.0, 1, 2) and "倒着走" in p.WAN_NEGATIVE and "jelly-like" in p.WAN_NEGATIVE
assert wf_of("i2v_ref.json")["8"]["inputs"]["gutter_width"] == "{{GUTTER}}" and p.GUTTER_W % 16 == 0
# 참조 패널: 패널 latent → 디코드 → 잘라낸 화면이 영상·마지막 프레임으로. 토큰별 시간값 노드가 LoRA와 샘플링 사이에
wf = wf_of("i2v_ref.json")
crop = next(k for k, v in wf.items() if v["class_type"] == "ImageCrop")
assert [v["inputs"]["images" if v["class_type"] == "CreateVideo" else "image"][0] for v in wf.values()
        if v["class_type"] in ("CreateVideo", "ImageFromBatch")] == [crop, crop]
tt = next(k for k, v in wf.items() if v["class_type"] == "KidsytWanTokenTimesteps")
assert wf[next(k for k, v in wf.items() if v["class_type"] == "ModelSamplingSD3")]["inputs"]["model"] == [tt, 0]
assert wf[wf[tt]["inputs"]["model"][0]]["class_type"] == "LoraLoaderModelOnly"  # 가속 LoRA 뒤에
assert any(v["inputs"].get("image") == "{{REF}}" for v in wf.values())
# Animate 2: GGUF를 animate2 종류로 불러오는 노드, 참조 이미지·뼈대 영상 자리표시자
wf = wf_of("animate.json")
assert links_ok(wf) and wf["1"]["class_type"] == "KidsytUnetLoaderGGUFType" and wf["1"]["inputs"]["model_type"] == "animate2"
assert {"{{IMAGE}}", "{{VIDEO}}", "{{POSE}}", "{{PROMPT}}", "{{LAST}}"} <= set(
    x for v in wf.values() for x in v["inputs"].values() if isinstance(x, str) and x.startswith("{{"))

# 캐릭터별 검수(SAM2)에 걸린 후보는 VLM에 보내지 않는다
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
for k in (1, 2):
    Image.new("RGB", (8, 8), "white").save(d / f"characters/{k}.png")
    (d / f"characters/{k}.txt").write_text(f"캐릭터 {k}")
s = {"id": 0, "shot": True, "cast": [1, 2], "keyframe_prompt": "They play.", "background": "a farm"}
p._save(d / "manifest.json", {"story": {"characters": ["the pup", "the chick"]}, "scenes": [s]})
real = (p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe, p.unload)
p.comfy = lambda workflow, images, out, loras=(), **kw: Image.new("RGB", (8, 8)).save(out)
p.comfy_free, p.unload, p.char_lora = lambda: None, lambda m: None, lambda proj, k: None
p._sub = lambda stage, proj: (p._save(proj / "scenes/000/kf_scores.json", {c.name: 0.7 for c in proj.glob("scenes/000/kf*_*.png")}),
                              p._save(proj / "scenes/000/kf_chars.json", {"kf0_0.png": {"problems": ["the pup·the chick: 합쳐짐"]}}))
p.vlm_keyframe = lambda proj, s, c: {"ok": True, "reason": "-", "weighted_score": 9.1 if c.name == "kf0_2.png" else 8.2}
p.keyframes(d)
qa = p._load(d / "scenes/000/kf_qa.json")
assert qa["selected"] == "kf0_2.png" and "kf0_0.png" not in qa["vlm"] and list(qa["vlm"]) == ["kf0_1.png", "kf0_2.png"]
p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe, p.unload = real

# 클립: 뼈대 영상이 있으면 Animate 2, 없으면 참조 패널(노드가 있을 때), 아니면 기본. 모두 마지막 프레임 PNG를 함께 받는다
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
Image.new("RGB", (8, 8), "white").save(d / "characters/1.png")
(d / "characters/1.txt").write_text("캐릭터")
s = {"id": 0, "start": 0, "end": 4, "shot": True, "cast": [1], "motion_prompt": "The pup hops.", "background": "a farm"}
p._save(d / "manifest.json", {"story": {"characters": ["the pup"]}, "scenes": [s]})
(d / "scenes/000").mkdir(parents=True)
Image.new("RGB", (p.W, p.H), "white").save(d / "scenes/000/keyframe.png")
calls, real = [], (p.comfy, p.comfy_has, p._drive_clip)
p.comfy = lambda workflow, images, out, files=None, also=(), **kw: calls.append(
    (workflow, sorted(k for k, v in (files or {}).items() if v is not None), also, kw))
p._drive_clip = lambda src, out, frames: out.write_text("x")
p.comfy_has = lambda node, *inputs: True
out = d / "scenes/000/c0_0.mp4"
assert p.REF_PANEL is False  # 기본은 꺼 둠 (2026-11 비교). 아래는 켰을 때 경로도 확인한다
default_panel, p.REF_PANEL = p.REF_PANEL, True
p._clip(d, s, out, None, ["the pup"], 1, 96)
p._clip(d, s, out, d / "drive.mp4", ["the pup"], 1, 96)
p._clip(d, s, out, None, ["the pup"], 1, 96, end=d / "scenes/000/keyframe.png")  # 끝 프레임 고정 (FLF)
real_panel, p.REF_PANEL = p.REF_PANEL, False
p._clip(d, s, out, None, ["the pup"], 1, 96, end=d / "scenes/000/keyframe.png")  # 패널 없이 끝만
p._clip(d, s, out, None, ["the pup"], 1, 96)  # 패널도 끝도 없으면 기본 워크플로
p.REF_PANEL = real_panel
p.comfy_has = lambda node, *inputs: not inputs  # 노드는 있지만 예전 판 (끝 프레임 입력 없음): 끝 없이 패널만
p._clip(d, s, out, None, ["the pup"], 1, 96, end=d / "scenes/000/keyframe.png")
p.comfy_has = lambda node, *inputs: False
p._clip(d, s, out, None, ["the pup"], 1, 96)
assert [(w, f) for w, f, *_ in calls] == [
    ("i2v_ref.json", ["REF"]), ("animate.json", ["VIDEO"]), ("i2v_ref.json", ["END", "REF"]), ("i2v_ref.json", ["END"]),
    ("i2v.json", []), ("i2v_ref.json", ["REF"]), ("i2v.json", [])], calls
assert all(a == [d / "scenes/000/c0_0_last.png"] and kw["last"] == 95 and kw["frames"] == 97 for _, _, a, kw in calls)
assert calls[0][3]["panel"] == p.PANEL_W and "the pup" in calls[1][3]["prompt"] and calls[1][3]["pose"] == "The pup hops."
assert calls[3][3]["panel"] == 0
assert p.panel_image(d, [1, 1]).size == (p.PANEL_W, p.H)
p.REF_PANEL = default_panel
# 긴 씬(5초, 120프레임): 한 번에 CLIP_FRAMES_MAX(101)까지만 (넘으면 메모리가 모자라 스왑), 그 마지막 프레임에서 나머지를 한 번 더
# 만들어(끝 프레임 고정은 뒤 조각에) 이어 붙인다. 마지막 프레임 PNG는 완성 영상의 n-1번째 = 뒤 조각의 rest-1번째
calls.clear()


def fake_comfy(workflow, images, out, files=None, also=(), **kw):
    calls.append((workflow, sorted(k for k, v in (files or {}).items() if v is not None), also, kw, images))
    _sp.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=red:s=64x32:r=24:d={kw['frames'] / 24}",
             "-frames:v", str(kw["frames"]), "-pix_fmt", "yuv420p", str(out)], check=True)
    for a in also:
        Image.new("RGB", (8, 8), "blue").save(a)


p.comfy, p.comfy_has = fake_comfy, lambda node, *inputs: True
p._clip(d, s, out, None, ["the pup"], 1, 120, end=d / "scenes/000/keyframe.png")
assert p.CLIP_FRAMES_MAX == 101 and [(c[1], c[3]["frames"], c[3]["last"]) for c in calls] == [([], 101, 100), (["END"], 21, 19)]  # 패널 끔(기본)
assert calls[1][4].getpixel((0, 0)) == (0, 0, 255)  # 뒤 조각은 앞 조각의 마지막 프레임에서 시작
assert len(p._frames(out)) == 101 + 21 - 1 and (d / "scenes/000/c0_0_last.png").exists()
assert not list((d / "scenes/000").glob("part*"))  # 조각은 지운다
calls.clear()
p._clip(d, s, out, None, ["the pup"], 1, 101)  # 한계 이하는 한 번에
assert [(c[3]["frames"], c[3]["last"]) for c in calls] == [(101, 100)]
p.comfy, p.comfy_has, p._drive_clip = real
# 뼈대 영상: 넣으면 그 씬부터 컷 끝까지 다시, 가사가 바뀌면(씬 경계가 바뀌면) 지운다
(d / "scenes/000/clip.mp4").write_text("x")
# 동작 라이브러리: 사람이 찍은 영상을 이름을 붙여 넣는다. 시작·끝 초를 주면 그 구간만 (소리는 뺀다). 씬에서 고르면 뼈대 영상으로 복사
real_motions, p.MOTIONS = p.MOTIONS, d / "motions"
raw = d / "raw.mov"
_sp.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x32:r=24:d=3", "-f", "lavfi", "-i", "sine=d=3", "-shortest",
         "-pix_fmt", "yuv420p", str(raw)], check=True)
m1 = p.add_motion("손 흔들기 / 안녕?", raw.read_bytes(), ".MOV", start=1.0, end=2.5)
assert m1 == d / "motions/손 흔들기  안녕.mp4" and p.motions() == [m1] and not list(p.MOTIONS.glob(".upload*"))
assert len(p._frames(m1)) == 36  # 1.5초 × 24
assert "Audio:" not in _sp.run(["ffmpeg", "-i", str(m1)], capture_output=True, text=True).stderr  # 소리는 뺐다
p.set_drive_video(d, 0, m1.read_bytes(), ".mp4")
assert p.drive_video(d, 0).read_bytes() == m1.read_bytes()
p.delete_motion(m1.stem)
assert p.motions() == [] and p.drive_video(d, 0).exists()  # 라이브러리에서 지워도 씬에 넣은 사본은 남는다
p.MOTIONS = real_motions
p.set_drive_video(d, 0, b"video", ".MOV")
assert p.drive_video(d, 0) == d / "drive/000.mov" and not (d / "scenes/000/clip.mp4").exists()
p.set_drive_video(d, 0)
assert p.drive_video(d, 0) is None
p.set_drive_video(d, 0, b"video")
p.invalidate(d, {"plan"})
assert p.drive_video(d, 0)  # 기획만 다시면 씬 경계가 그대로라 남긴다
p.invalidate(d, {"lyrics"})
assert p.drive_video(d, 0) is None

# 검수: 캐릭터별 검수에 걸린 후보는 버린다. 고른 후보의 무손실 마지막 프레임을 last.png로, 대체 클립이면 시작 이미지를
d = Path(tempfile.mkdtemp())
s = {"id": 0, "start": 0, "end": 4, "shot": True}
p._save(d / "manifest.json", {"scenes": [s]})
sd = d / "scenes/000"
sd.mkdir(parents=True)
Image.new("RGB", (8, 8), "red").save(sd / "keyframe.png")
for k in range(3):
    (sd / f"c0_{k}.mp4").write_text(f"clip {k}")
    Image.new("RGB", (8, 8), (k, 0, 0)).save(sd / f"c0_{k}_last.png")
p._save(sd / "scores.json", {"c0_0.mp4": {"dino": 0.9, "flicker": 1, "problems": ["the pup: 몸이 여러 조각으로 나뉨"]},
                             "c0_1.mp4": {"dino": 0.8, "flicker": 1, "problems": []}, "c0_2.mp4": {"dino": 0.7, "flicker": 1}})
real = p.vlm_check
p.vlm_check = lambda proj, s, c: {"ok": True, "reason": "-"}
p.judge(d, s)
assert p._load(sd / "qa.json")["selected"] == "c0_1.mp4" and (sd / "clip.mp4").read_text() == "clip 1"
assert Image.open(sd / "last.png").getpixel((0, 0)) == (1, 0, 0)
# 배경 때문에 화면 전체 유사도(dino)가 낮아도 캐릭터를 따라가 잰 점수가 있으면 후보가 된다. 없으면 dino 기준으로 떨어진다
(sd / "clip.mp4").unlink()
p._save(sd / "qa.json", {"attempt": 0, "vlm": {}})
p._save(sd / "scores.json", {"c0_0.mp4": {"dino": 0.2, "flicker": 1}, "c0_1.mp4": {"dino": 0.2, "flicker": 1, "chars": {"the pup": 0.8}},
                             "c0_2.mp4": {"dino": 0.2, "flicker": 1}})
p.judge(d, s)
assert p._load(sd / "qa.json")["selected"] == "c0_1.mp4" and list(p._load(sd / "qa.json")["vlm"]) == ["c0_1.mp4"]
# 움직임: 깨지지 않은 후보 중 알맞은 빠르기(MOTION_MAX 이하)에서 움직임이 큰 것부터 VLM에 보낸다 (원본과 더 닮은 정지 후보가
# 뽑히지 않게). 너무 빠른 후보는 그 뒤에 느린 것부터 (유아용)
(sd / "clip.mp4").unlink()
p._save(sd / "qa.json", {"attempt": 0, "vlm": {}})
p._save(sd / "scores.json", {"c0_0.mp4": {"dino": 0.9, "flicker": 1, "motion": 2.5}, "c0_1.mp4": {"dino": 0.6, "flicker": 1, "motion": 4.0},
                             "c0_2.mp4": {"dino": 0.95, "flicker": 1, "motion": 0.3, "problems": ["움직임 적음 (변화량 0.3 < 2.0)"]}})
p.judge(d, s)
assert p._load(sd / "qa.json")["selected"] == "c0_1.mp4" and "fast" not in p._load(sd / "qa.json")
assert p.MOTION_MAX == 5.0
assert sorted([7.5, 2.5, 6.0, 4.0], key=p.pace_rank) == [4.0, 2.5, 6.0, 7.5]
(sd / "clip.mp4").unlink()
p._save(sd / "qa.json", {"attempt": 0, "vlm": {}})
p._save(sd / "scores.json", {"c0_0.mp4": {"dino": 0.9, "flicker": 1, "motion": 7.5}, "c0_1.mp4": {"dino": 0.9, "flicker": 1, "motion": 6.0}})
p.judge(d, s)  # 모두 빠르면 덜 빠른 것을 쓰고 알린다
qa = p._load(sd / "qa.json")
assert qa["selected"] == "c0_1.mp4" and qa["fast"].startswith("동작이 빠른 후보") and not qa.get("fallback")
# 시도는 두 번(CLIP_TRIES), 시도마다 후보 1개(SEEDS): 첫 후보가 미달이면 시드를 바꿔 한 번 더, 그것도 미달이면 대체 화면
(sd / "clip.mp4").unlink()
p._save(sd / "qa.json", {"attempt": 0, "vlm": {}})
p._save(sd / "scores.json", {"c0_0.mp4": {"dino": 0.1, "flicker": 1}})
stills, real_still = [], p.still_clip
p.still_clip = lambda kf, out, frames, end=None, move=None: (stills.append(out.name), out.write_text("still"))
p.judge(d, s)
qa = p._load(sd / "qa.json")
assert p.CLIP_TRIES == 2 and p.SEEDS == 1 and qa["attempt"] == 1 and stills == [] and "fallback" not in qa, qa
(sd / "c1_0.mp4").write_text("clip1 0")
p._save(sd / "scores.json", {"c0_0.mp4": {"dino": 0.1, "flicker": 1}, "c1_0.mp4": {"dino": 0.1, "flicker": 1}})
p.judge(d, s)
qa = p._load(sd / "qa.json")
assert qa["attempt"] == 1 and stills == ["clip.mp4"] and "모두 기준 미달" in qa["fallback"], qa
p.still_clip = real_still
# 두 번 모두 움직임만 모자라면(예전 설정으로 두 번 만든 씬): 정지 화면 줌 대신 그중 가장 움직이는 후보 (VLM 통과)를 쓰고 알린다.
# 다른 미달이 섞인 후보는 쓰지 않는다
(sd / "clip.mp4").unlink()
for k in range(3):
    (sd / f"c1_{k}.mp4").write_text(f"clip1 {k}")
low = {"dino": 0.9, "flicker": 1, "problems": ["움직임 적음 (변화량 1.0 < 2.0)"]}
p._save(sd / "qa.json", {"attempt": 1, "vlm": {}})
p._save(sd / "scores.json", {"c0_0.mp4": {**low, "motion": 1.0}, "c0_1.mp4": {**low, "motion": 1.6},
                             "c0_2.mp4": {"dino": 0.9, "flicker": 1, "motion": 1.9, "problems": ["the pup: 원본과 달라짐", "움직임 적음"]},
                             "c1_0.mp4": {**low, "motion": 0.2}, "c1_1.mp4": {**low, "motion": 1.2}, "c1_2.mp4": {**low, "motion": 0.0}})
p.judge(d, s)
qa = p._load(sd / "qa.json")
assert qa["selected"] == "c0_1.mp4" and "가장 움직이는 후보" in qa["fallback"] and (sd / "clip.mp4").read_text() == "clip 1"
p.vlm_check = real
# 움직임 재기: 1초에 상자 폭의 몇 % 움직이는지. 정지는 0, 단색 원이 옆으로 가면 크다 (밝기 변화량만 보면 단색은 작게 나온다)
yy, xx = np.mgrid[0:72, 0:128]
blob = lambda cx: np.repeat(((xx - cx) ** 2 + (yy - 36) ** 2 < 15 ** 2)[..., None] * 200.0 + 30, 3, -1)
still = np.stack([blob(64)] * 24)
moving = np.stack([blob(40 + 2 * t) for t in range(24)])
assert p.motion_amount(still) == 0 and p.motion_amount(moving) > 20
assert p.motion_amount(moving, box=[20, 10, 110, 62]) > p.motion_amount(moving)  # 캐릭터 둘레만 보면 배경에 묻히지 않는다
assert p.motion_amount(still[:1]) == 0 and p.motion_amount(moving, box=[0, 0, 0, 0]) == 0
# 움직임 잴 자리: 시작 그림에서 찾은 캐릭터 상자마다 넓혀서, 없으면 기획의 가로 자리, 부분 클로즈업은 화면 전체
p._save(sd / "chars.json", {"boxes": {"the pup": [400, 100, 600, 500]}})
assert p.motion_boxes(d, s, 0.25) == [[(400 - 50) * 0.25, (100 - 100) * 0.25, (600 + 50) * 0.25, (500 + 100) * 0.25]]
assert p.motion_boxes(d, {**s, "camera": "extreme close-up, eye level"}, 0.25) == []
(sd / "chars.json").unlink()
# 시작 그림의 캐릭터 자리(chars.json)는 JSON만: find가 돌려주는 mask·줄인 그림(frame) 배열은 뺀다 (frame이 남아 영상 점수가 멈췄다)
real_refs, p.char_refs = p.char_refs, lambda proj, who: []
found_ = {"boxes": {"the pup": [1, 2, 3, 4]}, "masks": [np.zeros((2, 2), bool)], "frame": np.zeros((2, 2, 3)), "ratio": 1.0}
assert p._start_chars(d, s, [1], SimpleNamespace(find=lambda *a: dict(found_)))["boxes"] == {"the pup": [1, 2, 3, 4]}
assert set(p._load(sd / "chars.json")) == {"boxes", "ratio"}
(sd / "chars.json").unlink()
p.char_refs = real_refs
box = p.motion_boxes(d, {**s, "positions": ["center"]}, 1.0)[0]
assert box[0] < 0.5 * p.W < box[2] and len(p.motion_boxes(d, {**s, "positions": ["left", "right"]}, 1.0)) == 2
assert p.motion_boxes(d, s, 1.0) == []
# 둘이 나오면 캐릭터마다 따로 재서 가장 많이 움직인 캐릭터 기준: 두 상자를 한 상자로 감싸면 같은 동작이 작게 나왔다
two = np.stack([np.maximum(blob(30 + 2 * t), blob(100)) for t in range(24)])  # 왼쪽 원만 옆으로 간다
left, right = [5, 10, 60, 62], [80, 10, 125, 62]
assert p.clip_motion(two, [left, right]) == p.motion_amount(two, left) > p.motion_amount(two, [5, 10, 125, 62])
assert p.clip_motion(two, []) == p.motion_amount(two)
# 확정한 씬 영상의 움직임 (편집 화면 '정지' 표시): 고른 후보 점수, 정지 화면 대체는 0, 영상이 없으면 None
assert p.scene_motion(d, s) == 1.6
p._save(sd / "qa.json", {"attempt": 1, "vlm": {}, "fallback": "줌으로 대체"})
assert p.scene_motion(d, s) == 0.0
(sd / "clip.mp4").unlink()
assert p.scene_motion(d, s) is None

# comfy(): 이름 붙인 파일({{REF}}), 영역 분할, 함께 받을 출력(also)
sent, uploads = {}, []


class FakeHttp:
    @staticmethod
    def post(url, files=None, json=None, **kw):
        if url.endswith("/upload/image"):
            uploads.append(files["image"][0])
            return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(json=lambda: {"name": f"up{len(uploads)}"}))
        sent.update(json["prompt"])
        return SimpleNamespace(status_code=200, json=lambda: {"prompt_id": "x"})

    @staticmethod
    def get(url, params=None, **kw):
        if "/history/" in url:
            outs = {"o": {"images": [{"filename": "a_last.png"}, {"filename": "a.mp4"}]}}
            return SimpleNamespace(json=lambda: {"x": {"status": {"status_str": "success"}, "outputs": outs}})
        return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(content=params["filename"].encode()))


FakeHttp.TimeoutException, FakeHttp.HTTPError = p.httpx.TimeoutException, p.httpx.HTTPError
real = (p.httpx, p._ffmpeg)
p.httpx = FakeHttp
p._ffmpeg = lambda *a, **kw: Path(a[-1]).write_bytes(Path(a[1]).read_bytes())  # 소리 빼기 대신 그대로 복사
d = Path(tempfile.mkdtemp())
p.comfy("i2v_ref.json", Image.new("RGB", (8, 8)), d / "c.mp4", files={"REF": Image.new("RGB", (8, 8))},
        also=[d / "c_last.png"], prompt="hop", seed=1, width=64, height=32, frames=9, fps=24, last=7, panel=32, gutter=32,
        cfg=p.CLIP_CFG, negative=p.WAN_NEGATIVE)
assert (d / "c.mp4").read_bytes() == b"a.mp4" and (d / "c_last.png").read_bytes() == b"a_last.png"
assert not list(d.glob("*.part")) and len(uploads) == 2
kinds = {v["class_type"]: v["inputs"] for v in sent.values()}
assert kinds["LoadImage"]["image"] in ("up1", "up2") and kinds["ImageFromBatch"]["batch_index"] == 7
assert kinds["KidsytWanRefPanelLatent"]["panel_width"] == 32 and "{{" not in json.dumps(sent)
assert kinds["KidsytWanRefPanelLatent"]["gutter_width"] == 32
assert kinds["CFGGuider"]["cfg"] == 2.0 and p.WAN_NEGATIVE in [v["inputs"].get("text") for v in sent.values()]
# 진행 상황 질문에 ComfyUI가 늦게 답해도(메모리 부족) 멈추지 않고 다시 묻는다
late, real_get = [], FakeHttp.get
FakeHttp.get = staticmethod(lambda url, params=None, **kw: (late.append(kw.get("timeout")), (_ for _ in ()).throw(FakeHttp.TimeoutException("늦음")))[1]
                            if "/history/" in url and len(late) < 2 else real_get(url, params, **kw))
real_sleep, p.time.sleep = p.time.sleep, lambda s: None
p.comfy("keyframe.json", [Image.new("RGB", (8, 8))], d / "late.png", seed=1, width=64, height=32)
p.time.sleep, FakeHttp.get = real_sleep, staticmethod(real_get)
assert late == [p.COMFY_HTTP_SEC] * 2 and (d / "late.png").exists()
# 1시간 안에 안 끝나면: ComfyUI에서 이 작업만 지우고 중단한 뒤 멈춘다 (다른 작업은 건드리지 않게 작업 번호로)
stops, real_to, real_get = [], p.COMFY_TIMEOUT_SEC, FakeHttp.get
FakeHttp.post_orig = FakeHttp.post
FakeHttp.post = staticmethod(lambda url, json=None, **kw: stops.append((url.rsplit("/", 1)[1], json))
                             if url.endswith(("/queue", "/interrupt")) else FakeHttp.post_orig(url, json=json, **kw))
FakeHttp.get = staticmethod(lambda url, params=None, **kw: SimpleNamespace(json=lambda: {}) if "/history/" in url else real_get(url, params))
p.COMFY_TIMEOUT_SEC, real_sleep, p.time.sleep = -1, p.time.sleep, lambda s: None
try:
    p.comfy("keyframe.json", [Image.new("RGB", (8, 8))], d / "t.png", seed=1, width=64, height=32)
    raise AssertionError("타임아웃이면 멈춘다")
except TimeoutError:
    pass
p.COMFY_TIMEOUT_SEC, p.time.sleep, FakeHttp.get, FakeHttp.post = real_to, real_sleep, staticmethod(real_get), staticmethod(FakeHttp.post_orig)
assert stops == [("queue", {"delete": ["x"]}), ("interrupt", {"prompt_id": "x"})], stops
# 중지(SIGTERM → SystemExit)로 기다리다 빠져나가도 ComfyUI의 이 작업을 지우고 중단한다 (중지 뒤에도 작업이 끝까지 GPU를 썼다)
stops.clear()
FakeHttp.post = staticmethod(lambda url, json=None, **kw: stops.append((url.rsplit("/", 1)[1], json))
                             if url.endswith(("/queue", "/interrupt")) else FakeHttp.post_orig(url, json=json, **kw))
FakeHttp.get = staticmethod(lambda url, params=None, **kw: SimpleNamespace(json=lambda: {}) if "/history/" in url else real_get(url, params))
real_sleep, p.time.sleep = p.time.sleep, lambda s: (_ for _ in ()).throw(SystemExit("중지됨"))
try:
    p.comfy("keyframe.json", [Image.new("RGB", (8, 8))], d / "stop.png", seed=1, width=64, height=32)
    raise AssertionError("중지는 그대로 빠져나간다")
except SystemExit:
    pass
p.time.sleep, FakeHttp.get, FakeHttp.post = real_sleep, staticmethod(real_get), staticmethod(FakeHttp.post_orig)
assert stops == [("queue", {"delete": ["x"]}), ("interrupt", {"prompt_id": "x"})], stops
p.httpx, p._ffmpeg = real

# 캐릭터별 검수 계산 (checks.py, 모델 없이): 원에 팔이 뻗으면 꽉 찬 정도가 떨어지고, 둘로 나뉘면 조각 2
import checks  # noqa: E402


def disc(cx=150, cy=100, r=40, h=200, w=300):
    y, x = np.mgrid[:h, :w]
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


body = disc()
arm = body.copy()
arm[95:105, 190:280] = True
two = disc(cx=80) | disc(cx=220)
st_body, st_arm, st_two = checks.mask_stats(body), checks.mask_stats(arm), checks.mask_stats(two)
assert st_body["solidity"] > 0.95 and st_body["solidity"] - st_arm["solidity"] > p.CHAR_LIMITS["solidity_drop"]
assert (st_body["parts"], st_two["parts"]) == (1, 2)
speck = body.copy()
speck[5, 5] = True  # 멀리 떨어진 부스러기는 껍질에 넣지 않는다
assert abs(checks.mask_stats(speck)["solidity"] - st_body["solidity"]) < 0.01
assert checks.shape_problems("a", [st_body] * 3, p.CHAR_LIMITS) == []
probs = checks.shape_problems("a", [st_body, st_body, st_arm], p.CHAR_LIMITS)
assert len(probs) == 1 and "팔다리" in probs[0]
probs = checks.shape_problems("a", [st_body, st_two, checks.mask_stats(disc(r=5))], p.CHAR_LIMITS)
assert any("사라지" in x for x in probs) and any("갑자기" in x for x in probs) and any("조각" in x for x in probs)
# 덩어리 고르기: 캐릭터마다 겹치지 않는 가장 닮은 덩어리. 다른 캐릭터 자리와 같은 덩어리만 닮았으면 합쳐짐, 다른 자리에 또 있으면 두 번
blobs = [disc(cx=80), disc(cx=220), disc(cx=80, r=20)]
assert checks.assign(np.array([[0.8, 0.3, 0.6], [0.3, 0.7, 0.2]]), blobs, ["a", "b"], 0.5, 0.05) == ([0, 1], [0.8, 0.7], [])
_, _, probs = checks.assign(np.array([[0.8, 0.3, 0.6], [0.75, 0.3, 0.2]]), blobs, ["a", "b"], 0.5, 0.05)
assert probs == ["b·a: 섞이거나 합쳐짐 (따로 찾은 유사도 0.30)"]
_, _, probs = checks.assign(np.array([[0.8, 0.78]]), blobs[:2], ["a"], 0.5, 0.05)
assert probs == ["a: 두 번 나옴 (다른 자리 유사도 0.78)"]
assert checks.assign(np.zeros((1, 0)), [], ["a"], 0.5, 0.05)[2] == ["a: 화면에서 찾지 못함"]
assert checks.attached(two, disc(cx=80)).sum() == disc(cx=80).sum()  # 닿아 있는 조각만
# 작은 캐릭터: 몸 전체가 아니라 조각만 잡히면, 가장 닮은 조각을 SAM2에 다시 물어 키운 윤곽으로 찾는다 (가짜 모델: 넓을수록 원본과 닮음)
import torch  # noqa: E402

ck = object.__new__(checks.Checker)
ck.torch, ck.limits = torch, {"dup_margin": 0.05}
ck.embed = lambda ims: torch.tensor([[min(im.width, 40) / 40, (1 - (min(im.width, 40) / 40) ** 2) ** 0.5] for im in ims])
frame = np.full((100, 100, 3), 255, np.uint8)
frame[30:70, 30:70] = (200, 160, 40)
part, whole = np.zeros((100, 100), bool), np.zeros((100, 100), bool)
part[30:40, 30:40], whole[30:70, 30:70] = True, True
ck.amg = lambda image, **kw: {"masks": [part]}
asked = []
ck._point_masks = lambda fr, masks: (asked.append(len(masks)), [(0, [part, whole, whole])])[1]
ref = Image.new("RGB", (60, 60), "white")
ref.paste((200, 160, 40), (10, 10, 50, 50))
f = ck.find(Image.fromarray(frame), [("poop", ref)], 0.5, work=100)
assert f["sims"]["poop"] == 1.0 and f["boxes"]["poop"] == [30, 30, 70, 70] and not f["problems"] and asked == [1], f
ck.amg = lambda image, **kw: {"masks": [whole]}  # 이미 찾았으면 다시 묻지 않는다
assert ck.find(Image.fromarray(frame), [("poop", ref)], 0.5, work=100)["sims"]["poop"] == 1.0 and asked == [1]
assert len(checks.interior_points(body)) == 3 and checks.interior_points(np.zeros((4, 4), bool)) == []
im = Image.new("RGB", (100, 80), "white")
im.paste((250, 220, 40), (20, 10, 51, 71))
assert checks.content_box(im) == (20, 10, 51, 71) and checks.ref_crop(im).size == (61, 61)

# 씬 그래프: 장소마다 장소·빛·색감을 받아 한 문장으로 고정한다. 예전 콘티(문장 하나)도 받는다. 장소가 비면 버린다
assert p.location_text({"place": "a farm.", "lighting": "bright midday sunlight", "colors": "pastel greens"}) == \
    "a farm, soft midday sunlight, pastel greens"  # 센 빛 표현은 부드럽게 (soft_light)
assert p.location_text(" a pond ") == "a pond" and p.location_text({"place": "", "lighting": "x"}) == ""
story, _ = p.fix_story({"characters": ["the chick"], "locations": [{"place": "a farm", "lighting": "dusk", "colors": "warm"}, {}],
                        "scenes": [{"scene": 1, "location": 1, "characters": [1], "description": "a"}]}, 1, 1, p.TALE_SHOT_MAX, ["."])
assert story["locations"] == ["a farm, dusk, warm"]
assert p.STORY_SCHEMA["properties"]["locations"]["items"]["required"] == ["place", "lighting", "colors", "props"]
# 소품: 장소 문장에 "with …"로 들어가 그 장소의 모든 컷에 같은 물건이 나온다
assert p.location_text({"place": "a farm", "props": ["a red barn", "a fence", "sunflowers."], "lighting": "dusk",
                        "colors": "warm"}) == "a farm, with a red barn, a fence and sunflowers, dusk, warm"
assert p.location_text({"place": "a pond", "props": ["a lily pad"], "lighting": "", "colors": ""}) == "a pond, with a lily pad"
# 자리: 번호가 작은 캐릭터가 더 왼쪽 (받은 자리를 정렬해 번호순으로), 겹치거나 모자라면 기본 배치, 넷 이상은 자리 없이
assert p.fix_positions([2, 1], ["left", "center"], [1, 2]) == ["left", "center"]
assert p.fix_positions([1, 2], ["right", "left"], [1, 2]) == ["left", "right"]
assert p.fix_positions([1, 2], ["left", "left"], [1, 2]) == ["left", "right"]
assert p.fix_positions([1], ["right"], [1]) == ["right"] and p.fix_positions([1], [], [1]) == ["center"]
assert p.fix_positions([1, 2, 3], ["left"], [1, 2, 3]) == ["left", "center", "right"]
assert p.fix_positions([1, 2, 3, 4], [], [1, 2, 3, 4]) is None
assert p.layout(["the chick"], [1], ["right"]) == "The chick on the right side of the picture."
assert p.layout(["the chick", "the rabbit"], [1, 2], ["left", "center"]) == \
    "From left to right: the chick on the left side, the rabbit in the middle."
assert p.layout(["the chick", "the rabbit"], [1, 2]) == "From left to right: the chick, the rabbit."  # 예전 기획
# 카메라: 정해진 낱말만, 틀리면 기본값. 키프레임·영역 프롬프트에 들어간다
_, per1 = p.fix_story({"characters": ["the chick"], "locations": ["a farm"], "scenes": [
    {"scene": 1, "location": 1, "characters": [1], "description": "a", "camera_shot": "close-up", "camera_angle": "low angle",
     "positions": ["left"]},
    {"scene": 2, "location": 1, "characters": [1], "description": "b", "camera_shot": "drone", "camera_angle": "?"}]}, 2, 1,
    p.TALE_SHOT_MAX, ["."] * 2)
# 1인 컷 자리는 face_off가 정한다 (대화 상대가 없으면 가운데)
assert [(x["camera"], x["positions"]) for x in per1] == [("close-up, low angle", ["center"]), ("full shot, eye level", ["center"])]
ks = {"keyframe_prompt": "It hops.", "background": "a farm", "camera": "close-up, low angle", "layout": "", "cast": [1, 2],
      "keyframe_cast": ["The chick hops.", "The rabbit sits."]}
assert "It hops. Camera: close-up, low angle. The background" in p.keyframe_text(ks)
assert "Camera" not in p.keyframe_text({"keyframe_prompt": "x", "background": "a farm"})  # 예전 기획

# FLF: 컷 안 이어지는 씬은 자기 키프레임(앞 씬 키프레임을 고쳐 그림)에서 시작하고, END_ANCHOR면 각 씬 영상은 다음 씬 키프레임에서
# 끝난다 (기본은 끔). 뼈대 영상(Animate) 씬 다음은 끝을 고정할 수 없어 예전처럼 마지막 프레임에서 잇는다
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
Image.new("RGB", (8, 8), "white").save(d / "characters/1.png")
(d / "characters/1.txt").write_text("캐릭터")
sc = [{"id": i, "start": i * 4.0, "end": i * 4.0 + 4, "shot": i in (0, 3), "cast": [1], "location": 1, "background": "a farm",
       "keyframe_prompt": f"pose {i}", "motion_prompt": f"move {i}", "layout": ""} for i in range(5)]
p._save(d / "manifest.json", {"story": {"characters": ["the pup"]}, "scenes": sc})
assert [p.anchored(d, s) for s in sc] == [False, True, True, False, True]
assert [p.start_image(d, s).name for s in sc] == ["keyframe.png"] * 5
assert p.END_ANCHOR is False and [p.end_image(d, s) for s in sc] == [None] * 5
p.END_ANCHOR = True
assert [p.end_image(d, s) and p.end_image(d, s).parent.name for s in sc] == ["001", "002", None, "004", None]
p.set_drive_video(d, 1, b"v")  # 1번 씬을 뼈대 영상으로: 2번은 1번 마지막 프레임에서 잇고 1번은 끝을 고정하지 않는다
assert [p.anchored(d, s) for s in sc] == [False, True, False, False, True] and p.end_image(d, sc[1]) is None
assert p.start_image(d, sc[2]).name == "start.png" and p.end_image(d, sc[0]).parent.name == "001"
p.set_drive_video(d, 1)
real_anchors, p.ANCHORS = p.ANCHORS, False
assert [p.start_image(d, s).name for s in sc] == ["keyframe.png", "start.png", "start.png", "keyframe.png", "start.png"]
p.ANCHORS = real_anchors
# 키프레임: 차례대로, 이어지는 씬은 앞 씬 키프레임을 첫 참조로 고쳐 그린다 (영역 분할 없이)
made, real = [], (p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe, p.unload)
p.comfy = lambda workflow, images, out, loras=(), **kw: (
    made.append((out.parent.name, images[0].size if images else None, kw.get("prompt", ""))),
    Image.new("RGB", (16, 9) if out.parent.name == "000" else (8, 8), (int(out.parent.name), 0, 0)).save(out))
p.comfy_free, p.unload, p.char_lora = (lambda: None), (lambda m: None), (lambda proj, k: None)
p._sub = lambda stage, proj: [p._save(f / "kf_scores.json", {c.name: 0.7 for c in f.glob("kf*_*.png")}) for f in proj.glob("scenes/*")]
p.vlm_keyframe = lambda proj, s, c: {"ok": True, "reason": "-"}
p.keyframes(d)
order = []
for name, *_ in made:
    if name not in order:
        order.append(name)
assert order == ["000", "001", "002", "003", "004"], order
m1 = [m for m in made if m[0] == "001"]
assert all(m[1] == (16, 9) for m in m1)  # 첫 참조 = 0번 씬 키프레임 (16×9로 그린 그림)
assert m1[0][2].startswith("Edit <ref_image_0>. pose 1") and "Keep the same place" in m1[0][2]
# 구도 번갈아: 컷 첫 씬에서 홀수 번째(1·4번)는 카메라를 가까이, 짝수 번째(2번)는 구도 그대로
prompt_of = {m[0]: m[2] for m in made}
assert [p.closer(s, sc) for s in sc] == [False, True, False, False, True]
for k, close in (("001", True), ("002", False), ("004", True)):
    assert ("close-up shot" in prompt_of[k] and "the pup's head" in prompt_of[k]) == close, k
    assert ("camera framing" in prompt_of[k]) != close, k
assert all((d / f"scenes/{i:03d}/keyframe.png").exists() for i in range(5))
p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe, p.unload = real
# 영상: 키프레임이 모두 있으니 한 바퀴에 모든 씬을 만들고, 컷 안에서는 다음 씬 키프레임을 끝으로 준다
ends, real = {}, (p._clip, p.comfy_free, p._sub, p.judge, p.unload)
p._clip = lambda proj, s, out, drive, names, n_chars, n, end=None: (ends.setdefault(s["id"], end and end.parent.name),
                                                                     out.write_text("x"))
p.comfy_free, p._sub, p.unload = (lambda: None), (lambda stage, proj: None), (lambda m: None)
rounds = []
p.judge = lambda proj, s: (rounds.append(s["id"]), (p.scene_dir(proj, s["id"]) / "clip.mp4").write_text("x"))
p.clips(d)
assert rounds == [0, 1, 2, 3, 4] and ends == {0: "001", 1: "002", 2: None, 3: "004", 4: None}
p.END_ANCHOR = False
# 시도를 다 쓴 씬(시도 횟수를 줄이기 전에 다시 만들기로 했던 씬)은 더 만들지 않고 바로 검수(구제·대체)로
(d / "scenes/002/clip.mp4").unlink()
p._save(d / "scenes/002/qa.json", {"attempt": p.CLIP_TRIES, "vlm": {}})
ends.clear(), rounds.clear()
p.clips(d)
assert rounds == [2] and ends == {} and not list((d / "scenes/002").glob(f"c{p.CLIP_TRIES}_*"))
p._clip, p.comfy_free, p._sub, p.judge, p.unload = real
# 다시 만들기: 그 씬 영상만 (뒤 씬은 자기 키프레임에서 시작)
p.reset_scene(d, 1)
assert not (d / "scenes/001/clip.mp4").exists() and (d / "scenes/001/keyframe.png").exists()
assert (d / "scenes/002/clip.mp4").exists() and (d / "scenes/000/clip.mp4").exists()
# 대체 클립: 끝이 있으면 줌 대신 시작 그림 → 끝 그림으로 서서히 바뀌고, 다음 씬 시작용 마지막 그림은 끝 그림
args, real = [], p._ffmpeg
p._ffmpeg = lambda *a, **kw: (args.append(a), Path(a[-1]).write_text("x"))
p.still_clip(d / "scenes/000/keyframe.png", d / "x.mp4", 97, d / "scenes/001/keyframe.png")
assert "xfade" in " ".join(args[0]) and args[0].count("-loop") == 2 and (d / "x.mp4").exists()
p._ffmpeg = real
# 정지 컷 카메라 워크 (구도 규칙, 시작·끝 부드럽게): 왼쪽 자리 미디엄은 오른쪽으로 이동 → 밝아지는 가로 그라데이션에서 끝 화면이 더 밝다.
# 정지 컷·후보정 파일은 BT.709로 쓰고 표시한다
cam = lambda c, cast=(1,), pos=("center",), em=None: {"camera": f"{c}, eye level", "cast": list(cast), "positions": list(pos), "emotions": em}  # noqa: E731
assert [p.still_move(cam("close-up")), p.still_move(cam("full shot")), p.still_move(cam("medium shot", pos=("left",))),
        p.still_move(cam("medium shot", pos=("right",))), p.still_move(cam("medium shot")), p.still_move(cam("medium shot", cast=()))] == \
    ["zoom_in_slow", "zoom_in", "pan_right", "pan_left", "zoom_out", "zoom_in"]
# 같은 컷의 AI 영상과 맞닿은 쪽은 원래 크기: 다음이 이어지면 줌아웃(1.1→1), 앞에서 이어지면 1에서 시작, 둘 다면 미세 줌 왕복(None)
run = [dict(cam("full shot"), id=0, shot=True, static="auto"), dict(cam("medium shot"), id=1, shot=False),
       dict(cam("medium shot", pos=("left",)), id=2, shot=False, static="auto"), dict(cam("close-up"), id=3, shot=False),
       dict(cam("full shot"), id=4, shot=True, static="auto")]
assert [p.still_move(run[i], run) for i in (0, 2, 4)] == ["zoom_out", None, "zoom_in"]
run[3]["static"] = True  # 뒤가 정지 컷이면 앞에서만 이어진다: 이동(1.1 시작) 대신 원래 크기에서 시작하는 줌인
assert p.still_move(run[2], run) == "zoom_in" and p.STILL_MOVES["zoom_in"][0] == 1.0 and p.STILL_MOVES["zoom_out"][1] == 1.0
sd = Path(tempfile.mkdtemp())
Image.fromarray(np.tile(np.linspace(0, 255, p.W).astype(np.uint8), (p.H, 1))).convert("RGB").save(sd / "g.png")
p.still_clip(sd / "g.png", sd / "pan.mp4", 9, move="pan_right")
fr = p.grade.read_frames(sd / "pan.mp4", p.W, p.H)
info = _sp.run(["ffmpeg", "-hide_banner", "-i", str(sd / "pan.mp4")], capture_output=True, text=True).stderr
assert len(fr) == 9 and fr[0].mean() + 10 < fr[-1].mean() and "bt709" in info, (len(fr), fr[0].mean(), fr[-1].mean())
p.grade.write_frames(np.asarray(Image.open(sd / "g.png"))[None].repeat(2, 0), sd / "gr.mp4", "24")
assert "bt709" in _sp.run(["ffmpeg", "-hide_banner", "-i", str(sd / "gr.mp4")], capture_output=True, text=True).stderr
# 동화 정지 컷 자동 배정: 새 장소 첫 풀샷·활짝 웃음/졸림 클로즈업·인서트는 정지 컷, 이어지는 미디엄은 AI 영상
assert p.auto_still({**cam("full shot"), "shot": True, "location": 1}, None)
assert not p.auto_still({**cam("full shot"), "shot": True, "location": 1}, {"location": 1})
assert p.auto_still({**cam("close-up", em=["sleepy"]), "shot": False, "location": 1}, {"location": 1})
assert not p.auto_still({**cam("medium shot", em=["grumpy"]), "shot": True, "location": 1}, {"location": 1})
assert p.auto_still({**cam("medium shot", cast=()), "shot": True, "location": 1}, {"location": 1})

# comfy(): 끝 프레임 없이 i2v_ref.json을 돌리면 그 불러오기 노드와 입력을 뺀다
real = (p.httpx, p._ffmpeg)
p.httpx, sent, uploads = FakeHttp, {}, []
p._ffmpeg = lambda *a, **kw: Path(a[-1]).write_bytes(Path(a[1]).read_bytes())
d2 = Path(tempfile.mkdtemp())
p.comfy("i2v_ref.json", Image.new("RGB", (8, 8)), d2 / "c.mp4", files={"REF": None, "END": Image.new("RGB", (8, 8))},
        also=[d2 / "c_last.png"], prompt="hop", seed=1, width=64, height=32, frames=9, fps=24, last=7, panel=0, gutter=32,
        cfg=p.CLIP_CFG, negative=p.WAN_NEGATIVE)
latent = next(v["inputs"] for v in sent.values() if v["class_type"] == "KidsytWanRefPanelLatent")
assert "ref_image" not in latent and "end_image" in latent and links_ok(sent) and "{{" not in json.dumps(sent)
p.httpx, p._ffmpeg = real

# 부분 클로즈업: 한 캐릭터만 (캐릭터 없는 인서트면 close-up으로), 들어가고 나올 때 새 컷, 배치 문장 없이 카메라 문장으로
_, per2 = p.fix_story({"characters": ["the pup", "the T-rex"], "locations": ["a forest"], "scenes": [
    {"scene": 1, "location": 1, "characters": [2], "description": "a", "camera_shot": "full shot"},
    {"scene": 2, "location": 1, "characters": [2], "description": "b", "camera_shot": "extreme close-up"},
    {"scene": 3, "location": 1, "characters": [2], "description": "c", "camera_shot": "extreme close-up"},
    {"scene": 4, "location": 1, "characters": [2], "description": "d", "camera_shot": "full shot"},
    {"scene": 5, "location": 1, "characters": [], "description": "e", "camera_shot": "extreme close-up"}]}, 5, 2,
    p.TALE_SHOT_MAX, ["."] * 5, True)
assert [x["shot"] for x in per2] == [True, True, False, True, True], per2
assert [p.detail(x) for x in per2] == [False, True, True, False, False] and per2[4]["camera"].startswith("close-up")
ds = {"keyframe_prompt": "An extreme close-up of the T-rex's teeth.", "background": "a forest", "camera": "extreme close-up, eye level",
      "layout": "The T-rex in the middle of the picture.", "cast": [2]}
assert "only one part of the character's body fills the whole frame" in p.keyframe_text(ds)
assert "middle of the picture" not in p.keyframe_text(ds) and not p.detail({}) and not p.detail(None)

# 화면 그래픽 기획: 전환만 정한다 (정해진 값만, 새 컷의 첫 씬에만, 1번 씬 제외). 화면 글자·효과는 넣지 않는다(LLM이 써도 버림:
# 하트·느낌표가 장면과 상관없이 떠다녔다. 사람이 편집기에서 넣는다), 빠진 씬은 없음
fs = [{"id": 0, "shot": True}, {"id": 1, "shot": False}, {"id": 2, "shot": True}, {"id": 3, "shot": True}]
fx = p.fix_fx({"scenes": [{"scene": 1, "text": '"출발!"', "effect": "stars", "transition": "cloud"},
                          {"scene": 2, "text": "", "effect": "boom", "transition": "cloud"},
                          {"scene": 3, "text": "3/2/1", "effect": "none", "transition": "iris"}]}, fs)
assert fx == [{"overlay_text": "", "effect": "none", "transition": "cut"},
              {"overlay_text": "", "effect": "none", "transition": "cut"},
              {"overlay_text": "", "effect": "none", "transition": "iris"},
              {"overlay_text": "", "effect": "none", "transition": "cut"}], fx
assert p.fix_fx(None, fs)[0] == {"overlay_text": "", "effect": "none", "transition": "cut"}
assert p.needs_fx({"story": {}, "scenes": [{"effect": "none"}, {}]}) and not p.needs_fx({"scenes": [{}]})
assert set(p.FX_SCHEMA["properties"]["scenes"]["items"]["properties"]) == {"scene", "transition"}
assert "글자" not in p.FX_PROMPT and "hearts" not in p.FX_PROMPT and "exclamation" not in p.FX_PROMPT
assert {"overlay_text", "effect", "transition"} <= set(p.PLAN_FIELDS)  # 기획부터 다시 하면 그래픽도 다시 정한다

# 씬 그래픽: 전환은 새 컷으로 들어올 때(trans_in)와 다음 씬이 새 컷일 때(trans_out). 타이틀이 떠 있는 동안 시작하는 씬은 글자를 뺀다.
# 효과 자리: 검수 때 찾은 캐릭터 상자(생성 해상도 → 최종 화면) > 기획의 가로 자리 > 없음
d = Path(tempfile.mkdtemp())
fs = [{"id": 0, "start": 0, "end": 4, "shot": True, "overlay_text": "출발!", "effect": "sparkles", "transition": "cut",
       "positions": ["left", "right"]},
      {"id": 1, "start": 4, "end": 8, "shot": False, "overlay_text": "", "effect": "none", "transition": "cut"},
      {"id": 2, "start": 8, "end": 11, "shot": True, "overlay_text": "", "effect": "none", "transition": "cloud",
       "camera": "extreme close-up, eye level"}]
sp0 = p.fx_spec(d, fs[0], fs)
assert sp0["trans_in"] == "cut" and sp0["trans_out"] == "cut" and sp0["text"] == "출발!" and sp0["frames"] == 4 * p.FPS
assert sp0["area"] == [round(0.07 * p.OUT_W), round(0.3 * p.OUT_H), round(0.93 * p.OUT_W), round(0.9 * p.OUT_H)]
assert p.fx_spec(d, fs[0], fs, title_end=3.0)["text"] == ""
assert p.fx_spec(d, fs[1], fs)["trans_out"] == "cloud" and p.fx_spec(d, fs[2], fs)["trans_in"] == "cloud"
assert p.fx_spec(d, fs[2], fs)["area"] is None  # 부분 클로즈업: 화면 가운데
p.scene_dir(d, 0).mkdir(parents=True)
p._save(p.scene_dir(d, 0) / "chars.json", {"boxes": {"the pup": [100, 200, 300, 500], "the T-rex": [600, 100, 900, 520]}})
assert p.fx_area(d, fs[0]) == [round(100 * p.OUT_W / p.W), round(100 * p.OUT_H / p.H), round(900 * p.OUT_W / p.W),
                               round(520 * p.OUT_H / p.H)]
fs[1]["effect"] = "none"
assert not p.overlays.needed(p.fx_spec(d, {**fs[1], "id": 1}, [fs[0], fs[1]]))  # 그릴 것이 없으면 그래픽 영상을 만들지 않는다
# 겹치는 전환: 새 컷의 첫 씬만 (1번 씬 제외)
assert p.xfade_in({**fs[2], "transition": "push_left"}) == "push_left" and p.xfade_in(fs[2]) is None
assert p.xfade_in({**fs[1], "transition": "fade"}) is None and p.xfade_in({**fs[0], "transition": "fade"}) is None
# 타이틀: 첫 가사 자막 전까지, TITLE_SEC 사이
p._save(d / "align.json", {"lines": [{"start": 4.0}]})
assert p.title_span(d) == 4.0 - p.SUB_LEAD_SEC
p._save(d / "align.json", {"lines": [{"start": 0.5}]})
assert p.title_span(d) == p.TITLE_SEC[0]
p._save(d / "align.json", {"lines": [{"start": 30.0}]})
assert p.title_span(d) == p.TITLE_SEC[1]

# 사람이 고치기 (편집기): 그래픽을 바꾸면 영상은 그대로, 미리보기·최종 영상도 지우지 않고 오래된 것으로 남는다 (재생성 때 합성만).
# 새 컷이 아닌 씬의 전환은 바뀌지 않는다. 되돌리기로 돌릴 수 있다. 타이틀·로고는 완성 영상을 지운다
import editor  # noqa: E402

p._save(d / "manifest.json", {"scenes": fs})
(d / "final.mp4").write_text("x")
os.utime(d / "final.mp4", (0, 0))
editor.set_fx(d, 1, text="짠!/ ", effect="hearts", transition="iris")
got = p._load(d / "manifest.json")["scenes"][1]
assert (got["overlay_text"], got["effect"], got["transition"]) == ("짠!", "hearts", "cut")
assert (d / "final.mp4").exists() and not p.fresh(d, p.FINAL)
editor.set_fx(d, 2, transition="flash", effect="boom")
assert p._load(d / "manifest.json")["scenes"][2]["transition"] == "flash" and p._load(d / "manifest.json")["scenes"][2]["effect"] == "none"
editor.undo(d)
assert p._load(d / "manifest.json")["scenes"][2]["transition"] == "cloud" and p._load(d / "manifest.json")["scenes"][1]["effect"] == "hearts"
editor.clear_history(d)
assert p.brand(d, "logo") == p.DEFAULT_BRAND["logo"] and p.brand(d, "title") is None  # 기본 채널 로고
buf = __import__("io").BytesIO()
Image.new("RGB", (40, 20), "red").save(buf, "JPEG")
(d / "final.mp4").write_text("x")
p.set_brand(d, "logo", buf.getvalue())
assert p.brand(d, "logo") == d / "logo.png" and Image.open(d / "logo.png").mode == "RGBA" and not (d / "final.mp4").exists()
p.set_brand(d, "logo")
assert p.brand(d, "logo") is None and p.brand(d, "title") is None

# 자막: 기본은 흰 글자 + 검은 테두리 (노래방 채우기 없음)
p._save(d / "align.json", {"lines": [{"text": "반짝 반짝", "start": 1.0, "end": 2.0, "chars": line["chars"]}]})
p.write_ass(d)
ass = (d / "lyrics.ass").read_text()
assert "\\k" not in ass and "Lyric,,0,0,0,,반짝 반짝" in ass and "Pretendard-ExtraBold,84,&H00FFFFFF," in ass

# 합성: 그래픽이 있는 씬만 그래픽 영상을 얹고, 타이틀·로고를 얹은 뒤 자막, 마지막에 BT.709 YUV로 한 번만 바꾼다
(d / "song.wav").write_text("x")
p.set_setting(d, "bgm", "off")  # 배경음악 깔기는 test_quality에서 따로 시험한다
p.GRADE_ON = False  # 가짜 클립이라 후보정은 끈다
for i in range(3):
    p.scene_dir(d, i).mkdir(parents=True, exist_ok=True)
    (p.scene_dir(d, i) / "clip.mp4").write_text("x")
logo = Image.new("RGBA", (200, 100), (0, 0, 255, 255))
buf = __import__("io").BytesIO()
logo.save(buf, "PNG")
p.set_brand(d, "logo", buf.getvalue())
(d / "fx").mkdir(exist_ok=True)
(d / "fx/1080p").mkdir(parents=True)
(d / "fx/1080p/old_123.mov").write_text("x")
(d / "fx/720p").mkdir()
(d / "fx/720p/keep.mov").write_text("x")  # 다른 화질의 그래픽은 지우지 않는다
args, real, real_loud, real_enc = [], p._ffmpeg, p.measure_loudness, p._has_encoder
p._ffmpeg = lambda *a, **kw: (args.append(a), (d / a[-1]).write_text("x"))
loud = []
p.measure_loudness = lambda proj, ins, chain: (loud.append((ins, chain)), {
    "input_i": "-20.1", "input_tp": "-3.2", "input_lra": "6.0", "input_thresh": "-30.4", "target_offset": "0.3"})[1]
p._has_encoder = lambda name: name == "libx264"
p.compose(d, p.FINAL)
a = args[0]
graph = a[a.index("-filter_complex") + 1]
fx_in = [x for x in a if str(x).startswith("fx/")]
# 씬 0(글자·반짝이), 1(하트·구름 나감), 2(구름 들어옴), 로고, 효과음 (그래픽 시각에 맞춘 소리)
assert len(fx_in) == 5 and fx_in[3].startswith("fx/1080p/logo_") and fx_in[4].startswith("fx/1080p/sfx_"), fx_in
assert graph.count("overlay=format=gbrp:eof_action=pass") == 3 and f"overlay=x={p.LOGO_MARGIN}:y={p.LOGO_MARGIN}" in graph
assert graph.index("overlay=x=") < graph.index("ass=lyrics.ass") < graph.index("out_color_matrix=bt709")
# 소리: 클립 3 + 그래픽 3 + 로고 → 노래는 8번째(7), 효과음 9번째(8) 입력. 섞고 재 둔 음량으로 -14 LUFS 맞추기 (2패스)
assert a[a.index("-map", a.index("[out]")) + 1] == "[aout]" and a[a.index("-i", a.index(fx_in[3])) + 1] == "song.wav"
assert ("[7:a]aformat=channel_layouts=stereo[song];[song][8:a]amix=inputs=2:normalize=0:duration=first,"
        "loudnorm=I=-14:TP=-1.5:LRA=11:measured_I=-20.1") in graph
assert "offset=0.3:linear=true,alimiter=limit=0.891:attack=5:release=50:level=disabled,aresample=48000[aout]" in graph
# 효과음 크기는 노래 음량을 따라간다 (먼저 노래만 잰다), 그다음 섞은 소리를 잰다
assert loud[0] == (["-i", "song.wav"], "[0:a]anull") and loud[1][0] == ["-i", "song.wav", "-i", fx_in[4]]
assert loud[1][1].startswith("[0:a]aformat=channel_layouts=stereo[song];[song][1:a]amix") and len(loud) == 2
assert not (d / "fx/1080p/old_123.mov").exists() and (d / "fx/720p/keep.mov").exists() and (d / "final.mp4").exists()
assert (d / fx_in[4]).exists()  # 효과음은 쓰는 파일이라 정리할 때 지우지 않는다
# 최종: x264 고화질 (느리지만 같은 크기에서 더 깨끗). 만든 영상은 화면을 채우고(양옆 조금 자름) 여백을 붙이지 않는다
assert Image.open(d / fx_in[3]).height == round(p.OUT_H * p.LOGO_H) and "-b:v" not in a
assert a[a.index("-c:v") + 1] == "libx264" and a[a.index("-crf") + 1] == "16" and a[a.index("-b:a") + 1] == "320k"
assert "force_original_aspect_ratio=increase" in graph and "crop=1920:1080" in graph and "pad=1920" not in graph
# 효과음 끄기: 효과음 입력 없이 노래만. 음량을 못 재면 1패스로 맞춘다
p.set_setting(d, "sfx", "off")
p.measure_loudness = lambda *a: None
args.clear()
p.compose(d, p.FINAL)
a = args[0]
graph = a[a.index("-filter_complex") + 1]
assert not any(str(x).startswith("fx/1080p/sfx_") for x in a) and "[7:a]aformat=channel_layouts=stereo,loudnorm=I=-14:TP=-1.5:LRA=11,alimiter=limit=0.891:attack=5:release=50:level=disabled,aresample" in graph
assert not list((d / "fx/1080p").glob("sfx_*"))
p.set_setting(d, "sfx", "normal")
# 미리보기(편집 화면, 기본): 720p, 그래픽·로고도 720p에 맞춰 따로, 미리보기 파일로. 빠른 하드웨어 인코더
args.clear()
p.compose(d)
a = args[0]
graph = a[a.index("-filter_complex") + 1]
assert "scale=1280:720:force_original_aspect_ratio=increase" in graph and "crop=1280:720" in graph and a[-1] == "preview.tmp.mp4"
assert (d / "preview.mp4").exists() and (d / "final.mp4").exists() and a[a.index("-b:v") + 1] == "8M"
assert a[a.index("-c:v") + 1] == "h264_videotoolbox"
assert f"overlay=x={round(p.LOGO_MARGIN * 720 / 1080)}" in graph and any(str(x).startswith("fx/720p/logo_") for x in a)
# x264가 없는 ffmpeg면 최종도 하드웨어 인코더 (높은 비트레이트)
p._has_encoder = lambda name: False
args.clear()
p.compose(d, p.FINAL)
assert args[0][args[0].index("-c:v") + 1] == "h264_videotoolbox" and args[0][args[0].index("-b:v") + 1] == "30M"
p._ffmpeg, p.measure_loudness, p._has_encoder = real, real_loud, real_enc
p.drop_videos(d)
assert not (d / "preview.mp4").exists() and not (d / "final.mp4").exists()

# 겹치는 전환 (진짜 ffmpeg로 합성): 길이는 씬 길이 합 그대로. 밀어내기 한가운데(컷 순간)는 왼쪽이 앞 컷·오른쪽이 뒤 컷,
# 겹쳐 바뀜은 컷 순간 두 색이 반씩. 뒤 씬 글자는 겹치는 동안이 아니라 씬 처음(앞에 붙인 프레임 뒤)부터 나온다.
# 전환 없는 경계(씬 3)는 0.2초(SOFT_LAP) 겹친다. 영상이 없는 씬 3은 시작 그림 정지 컷(fill.mp4)으로 채운다 (clip.mp4는 비워 둔다)
import subprocess  # noqa: E402

p.GRADE_ON = False  # 단색 클립으로 전환 모양을 보는 시험이라 후보정(grade.py)은 끈다 (후보정은 test_quality.py)
d = Path(tempfile.mkdtemp())
xs = [{"id": i, "start": 2 * i, "end": 2 * i + 2, "shot": True, "overlay_text": "", "effect": "none", "transition": t}
      for i, t in enumerate(("cut", "push_left", "fade", "cut"))]
xs[1]["overlay_text"], xs[3]["shot"] = "짠", False
p._save(d / "manifest.json", {"scenes": xs})
p._save(d / "align.json", {"lines": []})
for i, c in enumerate(("red", "blue", "lime")):
    p.scene_dir(d, i).mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={c}:s=1280x704:r=24:d=2", "-pix_fmt", "yuv420p",
                    str(p.scene_dir(d, i) / "clip.mp4")], check=True)
p.scene_dir(d, 3).mkdir()
Image.new("RGB", (1280, 704), "magenta").save(p.scene_dir(d, 3) / "start.png")
subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=8", str(d / "song.wav")], check=True)
p.set_setting(d, "bgm", "off")
p.set_brand(d, "logo")  # 단색 픽셀 전환 검사라 기본 로고는 끈다
p.compose(d, {"size": (320, 180), "file": "x.mp4", "audio": "64k", "x264": ["-preset", "ultrafast"]})
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(d / "x.mp4"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     capture_output=True, check=True).stdout
v = np.frombuffer(raw, np.uint8).reshape(-1, 180, 320, 3).astype(int)
assert len(v) == 8 * p.FPS, len(v)
assert (p.scene_dir(d, 3) / "fill.mp4").exists() and not (p.scene_dir(d, 3) / "clip.mp4").exists()
c6 = 6 * p.FPS  # 초록 → 자홍: 0.2초 앞뒤는 한 색, 컷 순간은 두 색이 섞인다
assert v[c6 - 3, 90, 160, 0] < 30 < 225 < v[c6 + 3, 90, 160, 0] and 40 < v[c6, 90, 160, 0] < 215, v[c6 - 3:c6 + 4, 90, 160]
mid = v[2 * p.FPS].mean(0)  # 밀어내기 한가운데: 빨강이 왼쪽으로 반쯤 밀려나 있고 파랑이 오른쪽에서 반쯤 들어와 있다
assert mid[:150, 0].min() > 200 > mid[:150, 2].max() and mid[170:, 2].min() > 200 > mid[170:, 0].max(), mid[::20]
px = v[4 * p.FPS, 90, 160]  # 겹쳐 바뀜 한가운데: 파랑 반 + 초록(lime) 반
assert all(abs(x - 128) < 30 for x in (px[1], px[2])) and px[0] < 30, px


def yellow(f):  # 화면 위쪽 노란 글자 픽셀 수
    return int(((f[:70, :, 0] > 180) & (f[:70, :, 1] > 160) & (f[:70, :, 2] < 120)).sum())


assert yellow(v[2 * p.FPS - 2]) == yellow(v[2 * p.FPS + 5]) == 0 and yellow(v[3 * p.FPS]) > 50
assert not list((d / "fx/180p").glob("002_*"))  # 겹치는 전환만 있는 씬은 그래픽 영상을 만들지 않는다
p.GRADE_ON = True

# 3D 기준 그림 (프로젝트): 고르기 전에는 후보만 만들고 기획·키프레임으로 넘어가지 않는다. 고르면 원본은 2d/에 두고 키프레임부터 다시
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
for k, color in ((1, "red"), (2, "green")):
    Image.new("RGB", (16, 16), color).save(d / f"characters/{k}.png")
    (d / f"characters/{k}.txt").write_text("캐릭터")
for f in ("vocals.wav", "align.json", "lyrics.ass"):
    (d / f).write_text("{}")
p._save(d / "manifest.json", {"scenes": []})
made, real = [], (p.comfy, p.comfy_free, p.comfy_has, p.plan)
p.comfy = lambda wf, img, out, **v: (made.append((wf, out.name)), Image.new("RGB", (8, 8), "blue").save(out))
p.comfy_free, p.comfy_has = lambda: None, lambda *a: True
p.plan = lambda proj: (_ for _ in ()).throw(AssertionError("기준 그림 전에 기획"))
p.run(d)
assert made == [("keyframe.json", f"{k}_{i}.png") for k in (1, 2) for i in range(4)]
assert not p.bases_ready(d) and len(p.flat_candidates(d, 1)) == 4  # 2D 기준 그림 후보
p.scene_dir(d, 0).mkdir(parents=True)
(d / "final.mp4").write_text("x")
p.pick_flat(d, 1, "1_2.png")
assert Image.open(p.char_flat(d, 1)).getpixel((0, 0))[:3] == (0, 0, 255)
assert Image.open(d / "characters/1.png").getpixel((0, 0)) == (255, 0, 0)  # 원본은 그대로
assert not (d / "scenes").exists() and not (d / "final.mp4").exists() and list(d.glob("final_이전_*.mp4"))
assert [k for k, _ in enumerate(p.characters(d), 1)] == [1, 2]  # flat/·flat_cands/ 폴더 그림은 캐릭터로 세지 않는다
p.pick_flat(d, 2)  # 이미 2D 그림: 원본 그대로
assert p.bases_ready(d)
p.comfy, p.comfy_free, p.comfy_has, p.plan = real
# 화풍은 2D 하나: 기획 지시·기준 그림 모두 2D 문장 (3D 화풍은 지웠다)
assert "watercolor and gouache" in p.STYLE and "{style}" in p.TALE_KEYFRAME_FIELD
assert "2D 애니메이션" in p.TALE_STORY_PROMPT and "3D" not in p.TALE_STORY_PROMPT
assert p.STYLE in p.FLAT_PROMPT and "3D" not in p.FLAT_PROMPT

# ── 예전 3D 프로젝트: 3D 기준 그림을 고른 캐릭터(원본이 2d/)도 원본으로 2D 기준 그림을 고른다. 2D 학습 LoRA만 건다 ─────────
d = Path(tempfile.mkdtemp())
(d / "characters/2d").mkdir(parents=True)
Image.new("RGB", (8, 8), "blue").save(d / "characters/1.png")  # 예전에 고른 3D 기준 그림: 원본은 2d/
Image.new("RGB", (8, 8), "yellow").save(d / "characters/2d/1.png")
Image.new("RGB", (8, 8), "red").save(d / "characters/2.png")  # 사진으로 넣은 캐릭터
for k in (1, 2):
    (d / f"characters/{k}.txt").write_text("a pup")
sc = [{"id": 0, "start": 0.0, "end": 3.3, "shot": True, "cast": [1], "location": 1, "background": "a farm",
       "keyframe_prompt": f"A 3D animated scene showing the pup. {p.OLD_3D}", "motion_prompt": "The pup hops in 3D style."}]
p._save(d / "manifest.json", {"story": {"characters": ["the pup", "the dino"]}, "scenes": sc})
p._save(d / "settings.json", {"style": "3d"})  # 예전 화풍 표시는 무시한다
# 2D 기준 그림을 고르기 전에는 원본(3D 기준 그림을 고르기 전 그림), 고르면 그 그림. 기준 그림을 다 골라야 기획으로 넘어간다
assert [str(f.relative_to(d)) for f, _ in p.characters(d)] == ["characters/2d/1.png", "characters/2.png"] and not p.bases_ready(d)
made, real = [], (p.comfy, p.comfy_free)
p.comfy = lambda wf, images, out, **kw: (made.append((out.name, kw["prompt"][:30], images.getpixel((0, 0)))),
                                         Image.new("RGB", (8, 8), "green").save(out))
p.comfy_free = lambda: None
p.char_bases(d)  # 2D 후보는 원본으로 만든다
assert sorted(m[0] for m in made) == sorted(f"{k}_{i}.png" for k in (1, 2) for i in range(p.BASE_CANDS))
assert all(m[1] == p.FLAT_PROMPT[:30] for m in made) and {m[2] for m in made} == {(255, 255, 0), (255, 0, 0)}
p.pick_flat(d, 1)  # 원본 그대로 (원본이 2D 그림일 때)
p.pick_flat(d, 2, "2_1.png")
assert p.bases_ready(d) and Image.open(p.characters(d)[0][0]).getpixel((0, 0))[:3] == (255, 255, 0)
assert p.characters(d)[1][0].name == "2.png" and p.characters(d)[1][0].parent.name == "flat"
p.unpick_flat(d, 2)
assert not p.bases_ready(d) and p.flat_candidates(d, 2)
p.redo_flats(d, 2)
assert not p.flat_candidates(d, 2)
p.comfy, p.comfy_free = real
# 저장소 캐릭터: 현재 모델(FLUX 3) 2D 학습 LoRA만 건다. 예전 FLUX.2-4B 학습(model 없음)이나 3D 학습은 호환되지 않아 쓰지 않는다.
# 저장소에서 고른 2D 기준 그림은 그대로 가져온다
real_lib, p.LIBRARY = p.LIBRARY, d / "library"
(p.LIBRARY / "pup/2d").mkdir(parents=True)
(d / "characters/1.name").write_text("pup")
p._save(p.LIBRARY / "pup/lora.json", {"state": "done", "style": "3d", "file": "k3.safetensors", "trigger": "kdsx"})
assert p.char_lora(d, 1) is None
p._save(p.LIBRARY / "pup/2d/lora.json", {"state": "done", "style": "2d", "file": "k2.safetensors", "trigger": "kdsx"})  # 예전 FLUX.2
assert p.char_lora(d, 1) is None and p.lib_lora("pup") == {}
p._save(p.LIBRARY / "pup/2d/lora.json", {"state": "done", "style": "2d", "model": p.LORA_MODEL, "file": "k3f.safetensors", "trigger": "kdsx"})
assert p.char_lora(d, 1) == ("k3f.safetensors", "kdsx") and p.lib_lora("pup")["file"] == "k3f.safetensors"
Image.new("RGB", (8, 8), "white").save(p.LIBRARY / "pup/2d/base.png")
p.unpick_flat(d, 1)
p.sync_flats(d)
assert Image.open(p.char_flat(d, 1)).getpixel((0, 0))[:3] == (255, 255, 255)
p.LIBRARY = real_lib
# 예전 3D 화풍으로 기획한 프롬프트의 화풍 문장·낱말은 2D로
assert p.restyle(sc[0]["keyframe_prompt"]) == f"A 2D animated scene showing the pup. {p.STYLE}"
assert p.restyle("The pup hops.") == "The pup hops."
assert p.restyle("A room. " + p.OLD_2D) == "A room. " + p.STYLE  # 그 전 2D 화풍 문장도 지금 문장으로
assert p.restyle("A room. " + p.OLD_2D_FLAT) == "A room. " + p.STYLE  # 직전 평면 셀 2D 문장도 지금 문장으로
# 초당 프레임이 다른 클립(예전 2D 12fps): 씬 길이를 영상 모델의 초당 프레임으로 센다 (3.3초 → 24fps 79, 12fps 40), 움직임은 초당 값이라 초당 프레임과 상관없이 같다
assert p.scene_frames(sc[0]) == 79 and p.scene_frames(sc[0], 12) == 40
moving24 = np.stack([blob(40 + 2 * t) for t in range(24)])
moving12 = moving24[::2]
assert abs(p.motion_amount(moving12, fps=12) - p.motion_amount(moving24)) < 0.15 * p.motion_amount(moving24)
clip12 = d / "c12.mp4"
_sp.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x32:r=12:d=0.5", "-pix_fmt", "yuv420p", str(clip12)], check=True)
assert p.clip_fps(clip12) == 12 and p.clip_fps(d / "없는 영상.mp4") == p.FPS

# 다시 만들기 범위: 영상만 (컷 안 뒤 씬은 자기 키프레임에서 시작)
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
Image.new("RGB", (8, 8), "white").save(d / "characters/1.png")
(d / "characters/1.txt").write_text("노란 병아리")
sc = [{"id": i, "start": i * 4.0, "end": i * 4.0 + 4, "shot": i in (0, 3), "cast": [1], "location": 1, "background": "a farm",
       "keyframe_prompt": f"pose {i}", "motion_prompt": f"move {i}", "layout": "", "keyframe_cast": ["x"]} for i in range(5)]
sc[1]["motion_prompt"] = "병아리가 날개를 파닥인다"  # 메모 원문처럼 한국어가 남은 프롬프트
p._save(d / "manifest.json", {"story": {"characters": ["the chick"]}, "scenes": sc})
assert [p.redo_targets(d, i) for i in range(5)] == [[0], [1], [2], [3], [4]]
got = p._load(d / "manifest.json")["scenes"]
# 번역: 한국어가 섞인 프롬프트만 영어로, 고친 원문은 _ko에 남는다. 영어로 옮기지 못하면 다시 묻는다
assert p.needs_translate(got[1]) and not p.needs_translate(got[0])
asked = []
replies = iter(["병아리가 파닥", "The chick flaps its wings."])
p.ollama.chat = lambda model, messages, format, **kw: (asked.append(messages[0]["content"]), Resp({"prompt": next(replies)}))[1]
m = p._load(d / "manifest.json")
p._translate(m["scenes"][1], m)
assert m["scenes"][1]["motion_prompt"] == "The chick flaps its wings." and m["scenes"][1]["motion_prompt_ko"] == "병아리가 날개를 파닥인다"
assert len(asked) == 2 and "the chick" in asked[0] and not p.needs_translate(m["scenes"][1])
assert "노란 병아리" not in asked[0]  # 캐릭터 설명을 넘기면 LLM이 설명(흰 배경·정면·웃는 얼굴)을 프롬프트에 통째로 붙였다
asked.clear()  # 배경에는 등장인물 이름도 넘기지 않는다 (배경 문장 끝에 캐릭터 이름을 붙여 배경 그림에 캐릭터가 그려졌다)
p.ollama.chat = lambda model, messages, format, **kw: (asked.append(messages[0]["content"]), Resp({"prompt": "a farm"}))[1]
s_ = {"id": 9, "cast": [1], "background": "농장"}
p._translate(s_, m)
assert "영어 이름: -" in asked[0] and s_["background"] == "a farm"  # 프롬프트 예시에는 the chick이 있다
assert {"motion_prompt_ko", "keyframe_prompt_ko", "edited"} <= set(p.PLAN_FIELDS)
# 컷별 영상까지: 영상을 만들고 합성하지 않고 멈춘다
ran, real = [], (p.bases_ready, p.plan, p.keyframes, p.clips, p.compose)
for f_ in ("vocals.wav", "align.json", "lyrics.ass"):
    (d / f_).write_text("{}")
p.bases_ready = lambda proj: True
p.plan, p.keyframes, p.clips, p.compose = (lambda proj: ran.append("plan"), lambda proj: ran.append("kf"),
                                           lambda proj: ran.append("clips"), lambda proj: ran.append("compose"))
p.run(d, "clips")
assert ran == ["plan", "kf", "clips"]
p.run(d)
assert ran[3:] == ["plan", "kf", "clips", "compose"]
p.bases_ready, p.plan, p.keyframes, p.clips, p.compose = real
assert p.RUN_UNTIL["clips"] in p.RUN_START and p.RUN_UNTIL[None] == p.RUN_START[0]

# 정지 동작 낱말: 움직임 프롬프트에 나오면 다시 요청한다. 움직이는 동작은 걸리지 않는다
for still in ("The puppy stands still and looks around.", "It waits by the tree.", "the chick gazes at the sky", "remains still"):
    assert p.STATIC.search(still), still
for moving in ("The puppy hops twice to the beat, then spins around.", "the forest sways", "it restarts dancing"):
    assert not p.STATIC.search(moving), moving
# 몸동작: 캐릭터마다 3~5개, 입 동작·빠른 동작·뛰기·돌기는 빼고 모자라면 기본 동작(느린 동작)으로
fm = p.fix_moves({"moves": [["wags its tail", "sings a song", "hops", "spins around once", "sticks its tongue out"],
                            ["a", "b", "c", "d", "e", "f"]]}, ["the pup", "the chick", "the cat"])
assert fm["moves"][0] == ["wags its tail", p.DEFAULT_MOVES[0], p.DEFAULT_MOVES[1]] and len(fm["moves"][1]) == 5
assert fm["moves"][2] == p.DEFAULT_MOVES[:3] and list(fm) == ["moves"]
assert not any(rx.search(" ".join(p.DEFAULT_MOVES)) for rx in (p.FAST, p.SPIN, p.JUMP, p.MOUTH))
assert p.moves_text({"story": {"characters": ["the pup", "the chick"], "moves": [["hops"], ["flaps"]]}}, [2]) == "the chick: flaps"

# 움직임 다시 기획: 움직임 프롬프트와 이어지는 씬의 시작 장면·모든 영상을 지우고, 새 컷의 첫 장면 키프레임은 남긴다
d = Path(tempfile.mkdtemp())
sc = [{"id": i, "start": i * 4.0, "end": i * 4.0 + 4, "shot": i in (0, 2), "cast": [1], "keyframe_prompt": f"pose {i}",
       "motion_prompt": f"move {i}", "motion_prompt_ko": "x"} for i in range(4)]
sc[2]["memo"] = {"id": "m", "mode": "edit", "text": "밤", "planned": True}
p._save(d / "manifest.json", {"story": {}, "scenes": sc})
for i in range(4):
    sd = p.scene_dir(d, i)
    sd.mkdir(parents=True)
    for f_ in ("keyframe.png", "kf0_0.png", "clip.mp4", "c0_0.mp4", "qa.json"):
        (sd / f_).write_text("x")
(d / "preview.mp4").write_text("x")
p.replan_motion(d)
got = p._load(d / "manifest.json")["scenes"]
assert not any("motion_prompt" in x or "motion_prompt_ko" in x for x in got)
assert [("keyframe_prompt" in x) for x in got] == [True, False, True, False] and got[2]["memo"]["planned"] is False
assert sorted(f.name for f in (d / "scenes/000").iterdir()) == ["keyframe.png", "kf0_0.png"] and not (d / "scenes/001").exists()
assert not (d / "preview.mp4").exists()

# 실행 잠금: 누가 쥐고 있으면 실행 중이고 두 번째 잠금은 실패, 놓으면 실행 중 아님
d = Path(tempfile.mkdtemp())
assert not p.running(d)
fd = p._lock(d)
assert p.running(d) and p._lock(d) is None
os.close(fd)
assert not p.running(d)

# 판정은 이미 만든 후보 전부로 (다시 검수할 때: 2차까지 만든 씬도 1차 후보를 본다). 이미 VLM에 떨어진 후보는 다시 보내지 않는다
d = Path(tempfile.mkdtemp())
s = {"id": 0, "start": 0, "end": 4, "shot": True}
p._save(d / "manifest.json", {"scenes": [s]})
sd = p.scene_dir(d, 0)
sd.mkdir(parents=True)
Image.new("RGB", (8, 8)).save(sd / "keyframe.png")
for c in ("c0_0", "c0_1", "c1_0"):
    (sd / f"{c}.mp4").write_text(c)
ok = {"dino": 0.9, "flicker": 1, "motion": 3.0}
p._save(sd / "scores.json", {"c0_0.mp4": {**ok, "motion": 9.0}, "c0_1.mp4": ok, "c1_0.mp4": {**ok, "problems": ["x: 원본과 달라짐"]}})
p._save(sd / "qa.json", {"attempt": 1, "vlm": {"c0_0.mp4": {"ok": False, "reason": "-"}}})
sent, real = [], p.vlm_check
p.vlm_check = lambda proj, s, c: (sent.append(c.name), {"ok": True, "reason": "-"})[1]
p.judge(d, s)
p.vlm_check = real
assert sent == ["c0_1.mp4"] and p._load(sd / "qa.json")["selected"] == "c0_1.mp4"
# 깨지지 않았어도 의도한 동작을 안 한 후보보다, 동작을 한 후보를 고른다. 둘 다 안 했으면 깨지지 않은 첫 후보에 기록을 남긴다
for (acts, want, note) in (([False, True], "c0_1.mp4", False), ([False, False], "c0_0.mp4", True)):
    (sd / "clip.mp4").unlink(missing_ok=True)
    p._save(sd / "scores.json", {"c0_0.mp4": {**ok, "motion": 4.0}, "c0_1.mp4": {**ok, "motion": 3.0}, "c1_0.mp4": {**ok, "problems": ["x"]}})
    p._save(sd / "qa.json", {"attempt": 0, "vlm": {}})
    verdict = dict(zip(["c0_0.mp4", "c0_1.mp4"], acts))
    p.vlm_check = lambda proj, s, c: {"ok": True, "reason": "-", "action": verdict[c.name], "action_reason": "깡충만 뜀"}
    p.judge(d, s)
    p.vlm_check = real
    qa = p._load(sd / "qa.json")
    assert qa["selected"] == want and ("no_action" in qa) == note, qa

# 메모 배경 유지: 배경 목록의 그림을 배경 참조로, 유지가 아니면 넣지 않는다.
# 기획 LLM이 배경을 바꿔 답해도 그대로 둔다
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
Image.new("RGB", (8, 8)).save(d / "characters/1.png")
(d / "characters/1.txt").write_text("강아지")
memo = {"id": "m1", "mode": "new", "text": "강아지가 배를 문지른다", "keep_bg": True}
sc = [{"id": 0, "start": 0, "end": 4, "shot": True, "location": 1, "cast": [1], "background": "a bathroom", "memo": memo,
       "memo_id": "m1", "description": "", "lyrics": "배가 살살"},
      {"id": 1, "start": 4, "end": 8, "shot": True, "location": 1, "cast": [1], "background": "a bathroom"}]
m = {"story": {"characters": ["the pup"], "moves": [["hops"]]}, "scenes": sc}
p.sync_backgrounds(d, m)
p._save(d / "manifest.json", m)
(d / "backgrounds").mkdir()
Image.new("RGB", (8, 8)).save(p.bg_image(d, 1))
p.scene_dir(d, 1).mkdir(parents=True)
Image.new("RGB", (8, 8)).save(p.scene_dir(d, 1) / "keyframe.png")
bgs, real = [], (p._keyframe, p.comfy_free)
p._keyframe = lambda proj, s, chars, names, bg, lock=None, prev=None, close=False: (bgs.append(bg and bg.parent.name),
                                                                        Image.new("RGB", (8, 8)).save(p.start_image(proj, s)))
p.comfy_free = lambda: None
p.keyframes(d)
memo["keep_bg"] = False
sc[0]["memo"] = memo
p._save(d / "manifest.json", m)
(p.scene_dir(d, 0) / "keyframe.png").unlink()
p.keyframes(d)
p._keyframe, p.comfy_free = real
assert bgs == ["backgrounds", None], bgs
asked, real = [], p._ask
p._ask = lambda prompt, schema, n: (asked.append(prompt), {"background": "a forest", "scenes": [{"keyframe_prompt": "k", "motion_prompt": "m"}]})[1]
for keep, want in ((True, "a bathroom"), (False, "a forest")):
    sc[0]["background"], memo["keep_bg"] = "a bathroom", keep
    sc[0].update(emotions=["effort"], pace="동화")  # 콘티의 표정·자동 기획 표시: 메모가 장면을 바꾸므로 지운다
    p._plan_memo(sc[0], m, "응가송")
    assert sc[0]["background"] == want and ("(배경·장소는 지금 그대로 둔다)" in asked[-1]) == keep
    assert "emotions" not in sc[0] and "pace" not in sc[0] and p.motion_text(sc[0], ["the pup"]) == "m"
p._ask = real

# ── 유아용 연기: 가사 행동 하나·표정·느린 빠르기 ─────────────────────────
# 씬 가사: 줄마다 이 씬에서 불리는 시간, 가장 길게 불리는 줄이 주 가사(★). 0.4초보다 짧게 걸친 줄은 뺀다
ln = [{"text": "화장실로 슥슥 달려가자", "start": 18.68, "end": 24.12}, {"text": "변기 위에 쏙 앉아볼까", "start": 25.18, "end": 29.79},
      {"text": "똑똑 노크를 해볼까요", "start": 30.12, "end": 33.95}, {"text": "변기 위에 쏙 앉아볼까", "start": 40.0, "end": 43.0}]
vs = p.lyric_views([{"id": 0, "start": 24.08, "end": 28.03}, {"id": 1, "start": 28.03, "end": 31.97},
                    {"id": 2, "start": 50.0, "end": 54.0}], ln)
assert vs[0] == {"text": "변기 위에 쏙 앉아볼까 (2.9초)", "main": "변기 위에 쏙 앉아볼까"}, vs[0]
assert vs[1]["main"] == "똑똑 노크를 해볼까요" and vs[1]["text"] == "변기 위에 쏙 앉아볼까 (1.8초) / ★똑똑 노크를 해볼까요 (1.8초)"
assert vs[2] == {"text": "", "main": ""}
assert p.lyric_views([{"id": 0, "start": 0, "end": 4, "lyrics": "a / b"}], [])[0]["main"] == "a"  # 정렬 시간이 없는 예전 프로젝트
assert all(e in p.EMOTIONS for _, e in p.LYRIC_HINTS)
# 표정: 콘티의 characters 순서 → 번호순. 못 받은 캐릭터는 같은 씬 다른 캐릭터 표정, 하나도 없으면 None (예전 콘티)
assert p.fix_emotions([2, 1], ["excited", "effort"], [1, 2]) == ["effort", "excited"]
assert p.fix_emotions([1, 2], ["effort", "angry"], [1, 2]) == ["effort", "effort"] and p.fix_emotions([1], [], [1]) is None
assert not any(k in p.EMOTIONS for k in ("angry", "scared", "crying"))  # 무서운 표정은 고를 수 없다
# 퐁퐁이 LoRA가 학습한 표정 4종. 입을 벌린 활짝 웃음도 움직임 문장에는 입 말이 없다 (영상 모델이 입을 움직여 이를 그리지 않게)
assert {"grumpy", "neutral", "sleepy", "beaming"} <= set(p.EMOTIONS) and not p.MOUTH.search(p.EMOTIONS["beaming"]["mood"])
assert all(not p.MOUTH.search(v["face"].replace("mouth", "")) and "teeth" not in v["face"] for v in p.EMOTIONS.values())
# 콘티: 장면 설명에 입 동작·정지·돌기가 있으면 어느 씬인지 알려 주며 다시 묻고, 끝내 남으면 가장 적은 답을 쓴다
names2 = ["the pup", "the poop"]
base = {"characters": names2, "locations": ["a bathroom"], "moves": []}
bad_story = {**base, "scenes": [{"scene": 1, "location": 1, "characters": [1], "description": "the pup sings 'la la'",
                                 "emotions": ["excited"]},
                                {"scene": 2, "location": 1, "characters": [2, 1], "description": "둘이 가만히 서서 둘러본다",
                                 "emotions": ["proud", "effort"]}]}
good_story = {**base, "scenes": [{**bad_story["scenes"][0], "description": "강아지가 배를 문지른다"},
                                 {**bad_story["scenes"][1], "description": "둘이 박수를 친다"}]}
sm = {"scenes": [{"id": i, "start": i * 4.0, "end": i * 4.0 + 4, "lyrics": "x"} for i in range(2)]}
replies, asked = iter([bad_story, good_story]), []
real = p._ask
p._ask = lambda prompt, schema, n: (asked.append(prompt), next(replies))[1]
p._plan_story(sm, [(None, "a"), (None, "b")], "응가송")
assert "앞 답의 description" not in asked[0] and "1번(입 동작: sings)" in asked[1] and "2번(정지 동작: 가만히, 둘러본)" in asked[1]
# 1인 컷: 2번 씬은 먼저 적은 2번 캐릭터만, 표정도 그 캐릭터 것
assert sm["scenes"][0]["description"] == "강아지가 배를 문지른다" and sm["scenes"][1]["cast"] == [2] and sm["scenes"][1]["emotions"] == ["proud"]
assert "effort(힘주기): 힘을 쓸 때" in asked[0]  # 고를 수 있는 표정 목록
replies = iter([bad_story] * 3)
p._plan_story(sm, [(None, "a"), (None, "b")], "응가송")  # 끝내 남으면 그대로 (실행은 멈추지 않는다)
assert sm["scenes"][0]["description"] == "the pup sings 'la la'"
assert p.story_problems([{"description": "the pup spins around"}], {0: {"text": "빙글빙글 돌아라"}}) == []  # 가사가 돌기를 말하면 괜찮다
assert p.story_problems([{"description": "the pup takes quick steps"}, {"description": "강아지가 빨리 달린다"}], {}) == \
    ["1번(빠른 동작: quick)", "2번(빠른 동작: 빨리)"]
# 한글 활용형: '말하'가 '말한다'에 안 맞는다 (하≠한)
assert [bool(p.DESC_MOUTH_KO.search(x)) for x in ("노래를 부른다", "말한다", "소리를 낸다", "노래에 맞춰 춤춘다")] == [True] * 3 + [False]
assert [bool(p.DESC_STILL_KO.search(x)) for x in ("둘러본다", "거울을 바라본다", "멈춘다", "배를 문지른다")] == [True] * 3 + [False]
# 몸동작: 앞 캐릭터 목록을 거의 복사했으면 기본 동작 (꼬리 없는 캐릭터에 꼬리 흔들기를 주지 않게)
fm = p.fix_moves({"moves": [["wiggle the tail", "twitch the ears"], ["wiggle the tail", "twitch the ears", "raise one arm"]]}, ["a", "b"])
assert fm["moves"][1] == p.DEFAULT_MOVES[:3]
assert p.fix_moves({"moves": [["wags its tail", "nods"], ["waves its arms", "taps its feet", "nods"]]}, ["a", "b"])["moves"][1][0] == \
    "waves its arms"
# 다시 물어도 남은 빠른 말은 부드러운 말로
assert p.soften("The pup takes a few quick steps. Quickly it waves, energetic.") == "The pup takes a few gentle steps. Gently it waves, gentle."
p._ask = real
assert p.emotion_counts(sm["scenes"]) == {"excited": 1, "proud": 1}
# 표정 문장은 코드가 키프레임 프롬프트에 붙인다 (이어지는 씬은 '자세와 표정만 바뀐다'), 부분 클로즈업·표정 없는 씬은 붙이지 않는다
es = {"cast": [1, 2], "emotions": ["effort", "excited"], "keyframe_prompt": "They squat.", "background": "a bathroom",
      "layout": "From left to right: the pup, the poop.", "motion_prompt": "The pup pushes slowly.", "pace": "동화"}
face = p.expression_text(es, names2)
assert face.startswith("The pup has a look of straining effort") and "The poop has a big delighted smile" in face
assert p.keyframe_text(es, names2) == (f"They squat. {face} {es['layout']} The background is a bathroom, filling the whole frame. "
                                       f"{p.SOFT_LIGHT} {p.NO_TEXT}")
assert p.keyframe_text(es) == f"They squat. {es['layout']} The background is a bathroom, filling the whole frame. {p.SOFT_LIGHT} {p.NO_TEXT}"
assert face in p.anchor_text(es, names2) and "(only the pose and the facial expression change)." in p.anchor_text(es, names2)
assert "facial expression" not in p.anchor_text({**es, "emotions": None}, names2)
assert p.expression_text({**es, "camera": "extreme close-up, eye level"}, names2) == ""
assert p.expression_text({**es, "emotions": ["effort"]}, names2) == ""  # 수가 안 맞으면 (등장 캐릭터가 바뀐 예전 값)
# 영상 프롬프트: 자동 기획 씬은 주 동작 + 표정 유지 + 빠르기 + 고정 카메라, 예전 기획·메모 씬은 그대로
assert p.motion_text(es, names2) == ("The pup pushes slowly. The pup is straining with its eyes squeezed shut and cheeks puffed. "
                                     "The poop is beaming with delight. " + p.PACE["동화"][1] + " " + p.CAMERA_STILL)
assert p.motion_text({**es, "pace": None}, names2) == "The pup pushes slowly."
assert p.motion_text({**es, "emotions": None}, names2).endswith(p.PACE["동화"][1] + " " + p.CAMERA_STILL)
assert p.motion_text({**es, "pace": "신남"}, names2) == "The pup pushes slowly."  # 지운 동요 빠르기 (예전 동요 콘티)
assert not p.FAST.search(" ".join(v[1] for v in p.PACE.values()))
# 씬 기획: 빠른 동작·도는 동작은 다시 묻고(가사가 돌기를 말하면 괜찮다), 카메라 문장은 지운다
sm = {"story": {"characters": ["the pup"], "moves": [["wags its tail"]]}, "scenes": [
    {"id": i, "start": 0, "end": 4, "lyrics": "", "shot": i == 0, "location": 1, "cast": [1], "description": "x",
     "background": "a farm", "emotions": ["calm"]} for i in range(3)]}
sm["scenes"][0].update(motion_prompt="The pup rubs its tummy slowly.", keyframe_prompt="k")
ln = [{"text": "배가 살살", "start": 0, "end": 3}, {"text": "배가 살살", "start": 4, "end": 7}, {"text": "빙글빙글 돌아요", "start": 8, "end": 11}]
for i, s_ in enumerate(sm["scenes"]):
    s_["start"], s_["end"] = i * 4.0, i * 4.0 + 4
vs = p.lyric_views(sm["scenes"], ln)
replies = iter([{"keyframe_prompt": "a", "motion_prompt": "The pup spins around quickly."},
                {"keyframe_prompt": "a", "motion_prompt": "The pup rubs its tummy gently. The camera slowly pushes in."}])
got = []
p.ollama.chat = lambda model, messages, format, **kw: (got.append(messages[0]["content"]), Resp(next(replies)))[1]
p._plan_scene(sm["scenes"][1], sm, "응가송", vs)
assert "빠른 동작(quickly), 도는 동작(spins)" in got[1] and sm["scenes"][1]["motion_prompt"] == "The pup rubs its tummy gently."
assert sm["scenes"][1]["pace"] == "동화" and "표정: the pup 편안함" in got[0]
assert "얼굴 표정은 쓰지 않는다" in got[0]  # 표정 문장은 코드가 붙인다
replies, got = iter([{"keyframe_prompt": "a", "motion_prompt": "The pup spins around slowly."}]), []
p._plan_scene(sm["scenes"][2], sm, "응가송", vs)
assert sm["scenes"][2]["motion_prompt"] == "The pup spins around slowly." and len(got) == 1  # 가사가 도는 것을 말한다
assert p.CAMERA_SENT.sub("", "The camera pans.").strip() == ""  # 카메라 문장만 남으면 원래 글을 쓴다 (_plan_scene)
# 콘티 설명에 정지 표현이 남은 씬은 '따르지 말라'고 알려 주고, 끝내 남은 빠른 말은 순화한다
sm["scenes"][1].update(description="the pup stands still", motion_prompt="")
replies, got = iter([{"keyframe_prompt": "a", "motion_prompt": "The pup rubs its tummy quickly."}] * p.PLAN_TRIES), []
p._plan_scene(sm["scenes"][1], sm, "응가송", vs)
assert "the pup stands still (이 설명의 정지 동작 표현은 따르지 말고" in got[0]
assert sm["scenes"][1]["motion_prompt"] == "The pup rubs its tummy gently." and len(got) == p.PLAN_TRIES
# 움직임 다시 기획: 몸동작·빠르기 표시도 지워 다시 받는다 (예전 hops·spins가 섞이지 않게), 표정은 콘티 그대로
d = Path(tempfile.mkdtemp())
p._save(d / "manifest.json", {"story": {"moves": [["hops"]], "characters": ["the pup"]}, "scenes": [
    {"id": 0, "start": 0, "end": 4, "shot": True, "cast": [1], "keyframe_prompt": "k", "motion_prompt": "m", "pace": "동화",
     "emotions": ["calm"]}]})
p.replan_motion(d)
rm = p._load(d / "manifest.json")
assert "moves" not in rm["story"] and "pace" not in rm["scenes"][0]
assert rm["scenes"][0]["emotions"] == ["calm"] and {"emotions", "pace"} <= set(p.PLAN_FIELDS)
# 검수 VLM에 의도한 표정을 알려 준다 (원본은 웃는 얼굴이라 힘주는 얼굴을 찡그린 얼굴로 떨어뜨리지 않게)
p._save(d / "manifest.json", {"story": {"characters": names2}, "scenes": []})
note = p.expression_note(d, es)
assert "the pup: 눈을 꼭 감고 볼이 빨갛게 부푼 힘주는 얼굴" in note and "깨짐이 아니다" in note
assert p.expression_note(d, {**es, "emotions": None}) == "" and p.expression_note(d, {**es, "camera": "extreme close-up"}) == ""

# 동화 모드: 문장마다 씬 하나 (첫 씬은 0초부터, 마지막은 끝까지), TALE_SCENE_MAX(4.2초)보다 긴 문장은 같은 길이로 나누고 part로 표시.
# 12fps로 한 번에 53프레임 이하 (마지막 5.0초 문장도 둘로)
d = Path(tempfile.mkdtemp())
p._save(d / "align.json", {"duration": 16.0, "lines": [{"text": "가", "start": 0.8, "end": 3.5}, {"text": "나", "start": 4.2, "end": 10.0},
                                                       {"text": "다", "start": 11.0, "end": 14.8}]})
p.split_tale(d)
tm = p._load(d / "manifest.json")
assert tm["mode"] == "tale" and [s["lyrics"] for s in tm["scenes"]] == ["가", "나", "나", "다", "다"]
assert [(s["start"], s["end"]) for s in tm["scenes"]] == [(0.0, 4.2), (4.2, 7.6), (7.6, 11.0), (11.0, 13.5), (13.5, 16.0)]
assert [s["part"] for s in tm["scenes"]] == [[1, 1], [1, 2], [2, 2], [1, 2], [2, 2]]
assert all(s["end"] - s["start"] <= p.TALE_SCENE_MAX for s in tm["scenes"])
assert all(p.gen_frames(p.scene_frames(s, p.GEN_FPS)) <= 53 for s in tm["scenes"])
assert not p.tale(d)
p.set_setting(d, "mode", "tale")
assert p.tale(d)
# 동화 콘티·씬 기획은 내레이션 프롬프트를 쓰고(후렴·박자 없음), 움직임은 '동화' 빠르기 문장을 붙인다
tm["scenes"] = tm["scenes"][:2]
replies, asked = iter([good_story]), []
p._ask = lambda prompt, schema, n: (asked.append(prompt), next(replies))[1]
p._plan_story(tm, [(None, "a"), (None, "b")], "퐁퐁이가 공룡 마을에 놀러 간다")
assert "동화 연출가" in asked[0] and "2. 3.4초: 나 [1/2]" in asked[0] and "1. 4.2초: 가\n" in asked[0] and "힌트" not in asked[0]
p._ask = real
replies, got = iter([{"keyframe_prompt": "a", "motion_prompt": "The pup kicks the ball."}]), []
p._plan_scene(tm["scenes"][0], tm, "퐁퐁이가 공룡 마을에 놀러 간다")
assert "이번 씬 내레이션: 가" in got[0] and "후렴" not in got[0] and "가사" not in got[0] and "빠르기" not in got[0]
assert tm["scenes"][0]["pace"] == "동화" and p.motion_text(tm["scenes"][0], names2).endswith(p.PACE["동화"][1] + " " + p.CAMERA_STILL)
# TTS 내레이션 (macOS say가 있을 때만): 문장 시간은 겹치지 않고 차례로, 소리 길이 = align.json duration
import soundfile as sf  # noqa: E402

if shutil.which("say"):
    p.set_setting(d, "tts", "say")
    (d / "lyrics.txt").write_text("퐁퐁이가 왔어요.\n\n티라노가 손을 흔들었어요.\n")
    p.narrate(d)
    al, info = p._load(d / "align.json"), sf.info(d / "song.wav")
    assert [x["text"] for x in al["lines"]] == ["퐁퐁이가 왔어요.", "티라노가 손을 흔들었어요."]
    a0, a1 = al["lines"]
    assert a0["start"] == p.TALE_LEAD and 0.5 < a0["end"] - a0["start"] < 4 and abs(a1["start"] - a0["end"] - p.TALE_GAP) < 0.01
    assert abs(info.duration - al["duration"]) < 0.01 and a0["chars"][0]["start"] == a0["start"] and "start" not in a0["chars"][4]
    assert info.samplerate == p.TALE_SR and p._load(d / p.NARRATION_META)["engine"] == "say"

# ElevenLabs 내레이션 (가짜 API): 앞뒤 문장을 같이 보내고, 공유 목소리는 못 찾으면 계정에 추가하고 다시, 문장별로 저장해
# 다시 만들지 않는다 (대본을 고치면 그 문장과 앞뒤 문장만), 키는 요청 머리에만
import subprocess as _sp2  # noqa: E402

d = Path(tempfile.mkdtemp())
tone = d / "tone.mp3"
_sp2.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=300:d=0.8", "-af", "adelay=200", "-c:a", "libmp3lame", str(tone)],
         check=True)
p.set_setting(d, "mode", "tale")
p.set_setting(d, "voice", {"id": "v1", "name": "지수", "owner": "o1"})
lines4 = ["하나예요.", "둘이에요.", "셋이에요.", "넷이에요."]
(d / "lyrics.txt").write_text("\n".join(lines4) + "\n")
calls, added = [], set()


def fake_request(method, url, headers=None, timeout=None, params=None, json=None):
    calls.append((method, url.removeprefix(p.ELEVEN), params, json, headers))
    if url.endswith("/voices/add/o1/v1"):
        added.add("v1")
        return SimpleNamespace(status_code=200, json=lambda: {"voice_id": "v1"}, content=b"", text="")
    if "/text-to-speech/" in url and "v1" not in added:
        return SimpleNamespace(status_code=404, json=lambda: {"detail": {"status": "voice_not_found", "message": "voice not found"}},
                               content=b"", text="")
    return SimpleNamespace(status_code=200, content=tone.read_bytes(), json=lambda: {}, text="")


real_httpx, real_key, real_plan = p.httpx, p.eleven_key, p.narration_plan
p.httpx, p.eleven_key = SimpleNamespace(request=fake_request), lambda: "sk-test"
TONES4 = ["밝게", "신나게", "궁금하게", "다정하게"]  # 기획 LLM이 고른 말투 (가짜)
p.narration_plan = lambda proj, texts: {"tones": TONES4[:len(texts)], "music": "soft piano"}
assert p.tts_engine(d) == "elevenlabs"
p.narration(d)  # song이 없으니 TTS
tts_calls = [c for c in calls if "/text-to-speech/" in c[1]]
assert [c[1] for c in calls[:3]] == ["/text-to-speech/v1", "/voices/add/o1/v1", "/text-to-speech/v1"], [c[1] for c in calls[:3]]
assert len(tts_calls) == 5 and all(c[2] == {"output_format": p.ELEVEN_FORMAT} and c[4] == {"xi-api-key": "sk-test"} for c in tts_calls)
b0, b1, b3 = tts_calls[1][3], tts_calls[2][3], tts_calls[4][3]
# 말투는 감정 태그로 문장 앞에 (앞뒤 문장은 태그 없이), v4는 목소리에 저장된 설정 그대로
assert b0["text"] == "[cheerfully] 하나예요." and "previous_text" not in b0 and b0["next_text"] == "둘이에요." and b0["model_id"] == "eleven_v4"
assert b1["text"] == "[excited] 둘이에요." and b1["previous_text"] == "하나예요." and b1["next_text"] == "셋이에요."
assert b3["text"] == "[warmly] 넷이에요." and b3["previous_text"] == "셋이에요." and "next_text" not in b3 and "voice_settings" not in b0
al = p._load(d / "align.json")
assert [x["text"] for x in al["lines"]] == lines4 and al["lines"][0]["start"] == p.TALE_LEAD and [x["tone"] for x in al["lines"]] == TONES4
assert all(0.6 < x["end"] - x["start"] < 1.0 for x in al["lines"])  # 앞 무음(0.2초)을 잘라 문장 시간이 소리 길이와 같다
assert abs(sf.info(d / "song.wav").duration - al["duration"]) < 0.01 and len(list((d / p.TTS_DIR).glob("*.mp3"))) == 4
assert p._load(d / p.NARRATION_META) == {"engine": "elevenlabs", "voice": "지수", "model": p.ELEVEN_MODEL, "tones": TONES4}
calls.clear()
(d / "align.json").unlink()
p.narration(d)  # TTS로 만든 song.wav(표시 있음)는 녹음이 아니다: 다시 TTS, 저장한 문장을 써서 요청 없음
assert calls == [] and (d / "align.json").exists()
assert p._load(d / "narration_plan.json")["read"] == dict(zip(lines4, TONES4))  # 읽은 말투를 적어 둔다 (다시 읽을 때 그대로)
assert all(x["planned"] for x in p._load(d / "align.json")["lines"])
(d / "lyrics.txt").write_text("하나예요.\n두울이에요.\n셋이에요.\n넷이에요.\n")
p.narrate(d)  # 2번 문장을 고침: 그 문장과 앞뒤(앞뒤 문장 글이 바뀜)만 새로, 4번은 그대로. 안 쓰는 예전 음성은 지운다
assert [c[3]["text"] for c in calls] == ["[cheerfully] 하나예요.", "[excited] 두울이에요.", "[curious] 셋이에요."]
assert len(list((d / p.TTS_DIR).glob("*.mp3"))) == 4
# 대본에 적은 말투가 먼저 ([신나게] → 태그, 영어로 적으면 그대로). 자막·씬에는 표시를 뗀 문장만. 말투만 바꿔도 그 문장을 다시 읽는다
calls.clear()
(d / "lyrics.txt").write_text("하나예요.\n[놀라서] 두울이에요.\n셋이에요.\n[happily]넷이에요.\n")
assert p.lyric_lines(d) == ["하나예요.", "두울이에요.", "셋이에요.", "넷이에요."]
assert p.script_lines(d)[1] == (None, "놀라서", "두울이에요.") and p.script_lines(d)[3] == (None, "happily", "넷이에요.")
p.narrate(d)
assert [c[3]["text"] for c in calls] == ["[surprised] 두울이에요.", "[happily] 넷이에요."], [c[3]["text"] for c in calls]
assert [x["tone"] for x in p._load(d / "align.json")["lines"]] == ["밝게", "놀라서", "궁금하게", "happily"]
assert [x["planned"] for x in p._load(d / "align.json")["lines"]] == [True, False, True, False]  # 대본에 적은 말투는 기획 말투가 아니다
assert "두울이에요." not in p._load(d / "narration_plan.json")["read"] or p._load(d / "narration_plan.json")["read"]["두울이에요."] != "놀라서"
# 캐릭터 대사: [이름 | 말투]·[이름]은 화자(이름 또는 그 일부). 그 캐릭터 목소리(고르지 않았으면 내레이터)로 읽고,
# 앞뒤 문장 이어 읽기는 같은 화자끼리만. 씬에 화자를 붙이고, 자막에는 표시 없이. 없거나 둘에 걸리는 화자는 멈춘다
(d / "characters").mkdir()
for k, nm in ((1, "퐁퐁이"), (2, "퐁퐁이 엄마")):
    Image.new("RGB", (8, 8)).save(d / "characters" / f"{k}.png")
    (d / "characters" / f"{k}.name").write_text(nm)
p._save(d / "characters/2.voice", {"id": "v2", "name": "엄마 목소리", "owner": None})
before = (d / "lyrics.txt").read_text()
(d / "lyrics.txt").write_text("하나예요.\n[엄마 | 다정하게] 퐁퐁아, 양치하자.\n[퐁퐁이|신나게] 싫어요!\n[엄마] 이가 아파요.\n")
assert p.script_lines(d) == [(None, None, "하나예요."), (2, "다정하게", "퐁퐁아, 양치하자."), (1, "신나게", "싫어요!"),
                             (2, None, "이가 아파요.")]
calls.clear()
p.narrate(d)
tts = {c[3]["text"].split("] ")[-1]: c for c in calls if "/text-to-speech/" in c[1]}
assert tts["퐁퐁아, 양치하자."][1] == "/text-to-speech/v2" and tts["싫어요!"][1] == "/text-to-speech/v1"
assert not {"previous_text", "next_text"} & set(tts["퐁퐁아, 양치하자."][3]) and "next_text" not in tts["하나예요."][3]
p.split_tale(d)
assert [s.get("speaker") for s in p._load(d / "manifest.json")["scenes"]] == [None, 2, 1, 2]
assert p.lyric_lines(d) == ["하나예요.", "퐁퐁아, 양치하자.", "싫어요!", "이가 아파요."]
assert p.speaker_of("퐁퐁이", {1: "퐁퐁이", 2: "퐁퐁이 엄마"}) == 1
for bad in ("[할머니 | 다정하게] 안녕.", "[퐁퐁 | 신나게] 안녕."):
    (d / "lyrics.txt").write_text(bad)
    try:
        p.script_lines(d)
        raise AssertionError(bad)
    except RuntimeError as e:
        assert "화자" in str(e), e
shutil.rmtree(d / "characters")
(d / "lyrics.txt").write_text(before)
# 사람이 녹음한 내레이션으로 바꾸면(invalidate song) TTS 표시를 지워 녹음을 정렬한다
p.invalidate(d, {"song"})
assert not (d / p.NARRATION_META).exists() and not (d / "align.json").exists()
ran, real_sub, real_ff = [], p._sub, p._ffmpeg
p._sub, p._ffmpeg = lambda stage, proj: ran.append(stage), lambda *a, **kw: ran.append("ffmpeg")
p.narration(d)
assert ran == ["ffmpeg", "align"]
p._sub, p._ffmpeg = real_sub, real_ff
# 목소리만 바꾸면 기획·키프레임·영상은 두고 내레이션만 다시 (실행하면 씬 시간만 맞춘다: retime 표시)
p._save(d / "align.json", {}), p._save(d / "manifest.json", {"scenes": [{"id": 0, "description": "x"}], "story": {}})
p.scene_dir(d, 0).mkdir(parents=True), (p.scene_dir(d, 0) / "keyframe.png").write_text("x"), (d / "final.mp4").write_text("x")
p.invalidate(d, {"voice"})
vm = p._load(d / "manifest.json")
assert not (d / "align.json").exists() and vm["retime"] and vm["scenes"][0]["description"] == "x" and "story" in vm
assert (p.scene_dir(d, 0) / "keyframe.png").exists() and not (d / "final.mp4").exists() and list(d.glob("final_이전_*.mp4"))
p.invalidate(d, {"voice", "plan"})  # 기획도 바뀌면 기획부터 (키프레임도 지운다)
assert "story" not in p._load(d / "manifest.json") and not p.scene_dir(d, 0).exists()
# 목소리를 안 고르면 기본 내레이터(Anna Kim). API 오류는 상태와 이유만 (키는 넣지 않는다)
p.set_setting(d, "voice", None)
calls.clear()
p.tts_line(d, "새 문장")
assert calls[-1][1] == f"/text-to-speech/{p.ELEVEN_VOICE['id']}" and p.tale_voice(d) == p.ELEVEN_VOICE
p.httpx = SimpleNamespace(request=lambda *a, **kw: SimpleNamespace(
    status_code=401, json=lambda: {"detail": {"message": "invalid api key"}}, text=""))
try:
    p.eleven("GET", "/voices")
    raise AssertionError("오류면 멈춘다")
except RuntimeError as e:
    assert str(e) == "ElevenLabs 401: invalid api key" and "sk-test" not in str(e)
# 목소리 목록: 내 계정 목소리 + 공유 라이브러리 한국어 목소리
lists = {"/user/subscription": {"tier": "starter"}, "/voices": {"voices": [{"voice_id": "b", "name": "Sarah", "category": "premade", "labels": {"language": "en"}},
                                {"voice_id": "a", "name": "내목소리", "category": "cloned", "preview_url": "u"},
                                {"voice_id": "k", "name": " 수아 ", "category": "professional",
                                 "labels": {"language": "ko", "gender": "female", "use_case": "narrative_story"}}]},
         "/shared-voices": {"voices": [{"voice_id": "c", "name": "지수", "public_owner_id": "o9", "gender": "female",
                                        "age": "young", "use_case": "narrative_story"},
                                       {"voice_id": "k", "name": "수아", "public_owner_id": "o8"}]}}
got_params = []
p.httpx = SimpleNamespace(request=lambda m, url, **kw: (got_params.append(kw.get("params")), SimpleNamespace(
    status_code=200, json=lambda u=url: lists[u.removeprefix(p.ELEVEN)], text=""))[1])
vs = p.eleven_voices()
# 한국어 계정 목소리(바로 사용) → 공유 한국어 목소리(계정에 추가, 이미 계정에 있으면 빼고) → 다른 언어 기본 목소리
assert [v["label"] for v in vs] == ["내목소리 · 바로 사용", "수아 · 여성 · narrative_story · 바로 사용",
                                   "지수 · 여성 · 젊은 · narrative_story · 계정에 추가", "Sarah · en · 다른 언어 목소리"], vs
assert vs[2]["owner"] == "o9" and vs[1]["owner"] is None and vs[1]["name"] == "수아" and got_params[2]["language"] == "ko"
p.eleven_voices(search="Danbi")  # 이름 검색: 공유 라이브러리 요청에 search
assert got_params[-1]["search"] == "Danbi" and "search" not in got_params[2]
lists["/user/subscription"]["tier"] = "free"  # 무료: API로 라이브러리 목소리를 못 쓴다고 표시 (내가 복제한 목소리·기본 목소리는 그대로)
assert [v["label"].endswith("유료 요금제 필요") for v in p.eleven_voices()] == [False, True, True, False]
p.httpx = SimpleNamespace(request=lambda *a, **kw: SimpleNamespace(
    status_code=402, json=lambda: {"detail": {"message": "Free users cannot use library voices via the API."}}, text=""))
try:
    p.eleven("POST", "/text-to-speech/k")
    raise AssertionError("402면 멈춘다")
except RuntimeError as e:
    assert "Starter 이상" in str(e)
p.httpx, p.eleven_key, p.narration_plan = real_httpx, real_key, real_plan
# 목소리만 바꾼 뒤 실행: 씬 시간만 새 내레이션에 맞추고, 지금 영상보다 RETIME_SLACK 넘게 길어진 씬만 영상을 다시 만든다
d = Path(tempfile.mkdtemp())
old = {"duration": 10.6, "lines": [{"text": "가", "start": 0.8, "end": 3.0}, {"text": "나", "start": 3.6, "end": 6.0},
                                   {"text": "다", "start": 6.6, "end": 9.8}]}  # 동화 씬 4.2초 이하
p._save(d / "align.json", old)
p.split_tale(d)
rm = p._load(d / "manifest.json")
for s_ in rm["scenes"]:
    s_["description"] = f"장면{s_['id']}"
    p.scene_dir(d, s_["id"]).mkdir(parents=True)
    for f in ("keyframe.png", "clip.mp4", "qa.json"):
        (p.scene_dir(d, s_["id"]) / f).write_text("x")
rm["retime"], rm["lyric_times"] = True, {"0": [1, 2]}
p._save(d / "manifest.json", rm)
new = {"duration": 11.8, "lines": [{"text": "가", "start": 0.8, "end": 3.3}, {"text": "나", "start": 3.8, "end": 7.2},
                                   {"text": "다", "start": 7.8, "end": 11.0}]}
p._save(d / "align.json", new)
p.retime_tale(d)
rm = p._load(d / "manifest.json")
assert [(s_["start"], s_["end"]) for s_ in rm["scenes"]] == [(0.0, 3.8), (3.8, 7.8), (7.8, 11.8)]
assert [s_["description"] for s_ in rm["scenes"]] == ["장면0", "장면1", "장면2"] and "retime" not in rm and "lyric_times" not in rm
# 씬0 3.6→3.8초(그대로 씀), 씬1 3.0→4.0초(늘어남: 다시), 씬2 4.0→4.0초(그대로). 다시 만드는 씬도 키프레임은 둔다
assert [(p.scene_dir(d, i) / "clip.mp4").exists() for i in range(3)] == [True, False, True]
assert (p.scene_dir(d, 1) / "keyframe.png").exists() and not (p.scene_dir(d, 1) / "qa.json").exists()
# 문장 나누기가 달라지면(긴 문장이 둘로) 씬 분할부터 다시
rm["retime"] = True
p._save(d / "manifest.json", rm)
p._save(d / "align.json", {"duration": 14.6, "lines": [{"text": "가", "start": 0.8, "end": 3.3},
                                                       {"text": "나", "start": 4.0, "end": 9.8}, {"text": "다", "start": 10.5, "end": 15}]})
p.retime_tale(d)
rm = p._load(d / "manifest.json")
assert [s_["part"] for s_ in rm["scenes"]] == [[1, 1], [1, 2], [2, 2], [1, 1]] and "description" not in rm["scenes"][0]
assert not (d / "scenes").exists()
# 키: 환경 변수가 먼저
os.environ["ELEVENLABS_API_KEY"] = " sk-env \n"
assert p.eleven_key() == "sk-env"
del os.environ["ELEVENLABS_API_KEY"]

# ── 걷는 방식: 걷기·달리기가 나오는 프롬프트에만 문장을, 두 발 캐릭터만 움직이는 씬은 부정 프롬프트에 네 발 걷기를 ─────────
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
for k in (1, 2):
    Image.new("RGB", (8, 8)).save(d / f"characters/{k}.png")
    (d / f"characters/{k}.txt").write_text("a cute puppy-like character")
names = ["the fluffball", "the dino"]
assert p.char_gait(d, 1) is None and p.gaits(d) == {}
p.set_gait(d, 1, "two")
p.set_gait(d, 2, "four")
walk = p.gaits(d)
assert walk == {1: "two", 2: "four"}
run = {"cast": [1], "motion_prompt": "The fluffball runs toward the door, tail wagging.", "keyframe_prompt": "The fluffball sits."}
assert "The fluffball stands, walks and runs upright on its two legs" in p.motion_text(run, names, walk)
assert p.motion_text(run, names, walk).startswith(run["motion_prompt"])  # 주 동작 바로 뒤
assert "upright" not in p.keyframe_text({**run, "background": "a room"}, names, walk)  # 앉아 있는 장면에는 붙이지 않는다
assert "upright" in p.keyframe_text({**run, "keyframe_prompt": "The fluffball stands by the sink.", "background": "a room"}, names, walk)
assert "upright" in p.anchor_text({**run, "keyframe_prompt": "The fluffball walks to the sink.", "background": "a room"}, names, walk)
assert "upright" not in p.motion_text({**run, "motion_prompt": "The fluffball sways gently."}, names, walk)
assert p.motion_text(run, names) == run["motion_prompt"]  # 걷는 방식을 모르면 그대로
assert p.gait_negative(run, walk) == p.GAIT_NEGATIVE
assert p.gait_negative({**run, "cast": [1, 2]}, walk) == ""  # 네 발 캐릭터가 섞이면 넣지 않는다
assert p.gait_negative({**run, "motion_prompt": "The fluffball sways."}, walk) == ""
assert "all four legs" in p.motion_text({**run, "cast": [2], "motion_prompt": "The dino walks slowly."}, names, walk)
assert p.with_gait(d, p.characters(d))[0][1].endswith("It stands, walks and runs upright on its two legs like a person, never on all fours.")
# 저장소 캐릭터는 프로젝트에서 정하지 않았으면 저장소 값, 프로젝트에서 '정하지 않음'으로 바꾸면 저장소 값도 쓰지 않는다
real_lib, p.LIBRARY = p.LIBRARY, d / "library"
(p.LIBRARY / "퐁").mkdir(parents=True)
p._save(p.LIBRARY / "퐁" / "meta.json", {"id": "x", "desc": "-", "gait": "two"})
(d / "characters/1.gait").unlink()
(d / "characters/1.name").write_text("퐁")
assert p.char_gait(d, 1) == "two"
p.set_gait(d, 1, None)
assert p.char_gait(d, 1) is None
p.LIBRARY = real_lib

# ── 씬 배경·상황 고치기 (재생성): 이름 → 영어 별명, 상황은 키프레임·움직임에 같이, 그 씬부터 같은 컷 끝까지·앞 씬 영상만 지운다 ──
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
for k, n in ((1, "퐁퐁이"), (2, "퐁퐁이 엄마")):
    Image.new("RGB", (8, 8)).save(d / f"characters/{k}.png")
    (d / f"characters/{k}.txt").write_text("-")
    (d / f"characters/{k}.name").write_text(n)
sc = [{"id": i, "start": i * 3.0, "end": i * 3.0 + 3, "shot": i in (0, 3), "cast": [1], "location": 1 + (i == 3),
       "background": f"place {i}", "keyframe_prompt": f"pose {i}", "motion_prompt": f"move {i}", "keyframe_prompt_ko": "예전"}
      for i in range(4)]
p._save(d / "manifest.json", {"story": {"characters": ["the fluffball", "the moonball"]}, "scenes": sc})
for i in range(4):
    p.scene_dir(d, i).mkdir(parents=True)
    for f_ in ("keyframe.png", "clip.mp4"):
        (p.scene_dir(d, i) / f_).write_text("x")
p.set_scene_prompts(d, 1, situation="@퐁퐁이 엄마가 퐁퐁이를 안아 준다")
got = p._load(d / "manifest.json")["scenes"]
assert got[1]["keyframe_prompt"] == got[1]["motion_prompt"] == "the moonball가 the fluffball를 안아 준다" and "keyframe_prompt_ko" not in got[1]
assert p.needs_translate(got[1]) and got[0]["keyframe_prompt_ko"] == "예전"  # 한국어는 기획 단계가 영어로 옮긴다
# 나오는 캐릭터는 상황에 이름을 쓴 캐릭터 (처음 나온 차례). 앞 씬과 등장인물이 달라지면 새 컷, 그 뒤 씬도 마찬가지
assert got[1]["cast"] == [2, 1] and "keyframe_cast" not in got[1] and got[1]["shot"] and got[2]["shot"] and not got[0].get("cast") == [2, 1]
assert not p.scene_dir(d, 1).exists() and not p.scene_dir(d, 2).exists() and (p.scene_dir(d, 3) / "clip.mp4").exists()
assert (p.scene_dir(d, 0) / "keyframe.png").exists() and not (p.scene_dir(d, 0) / "clip.mp4").exists()  # 앞 씬은 영상만
(d / "characters/2.name").unlink()  # 사진으로 넣은 캐릭터: 화면에서 넣은 이름으로 부른다
(d / "characters/2.nick").write_text("엄마 토끼")
assert p.name_aliases(d, ["the fluffball", "the moonball"])("엄마 토끼와 퐁퐁이") == "the moonball와 the fluffball"
# 배경 목록: 같은 글은 하나로 묶고, 씬에서는 목록에서 고른다. 배경은 컷 단위 (같은 컷 뒤 씬도), 컷 중간에서 바꾸면 새 컷
m_ = p._load(d / "manifest.json")
p.sync_backgrounds(d, m_)
p._save(d / "manifest.json", m_)
assert [b["prompt"] for b in p.bg_list(d)] == ["place 0", "place 1", "place 2", "place 3"]
p.scene_dir(d, 3).mkdir(parents=True, exist_ok=True)
p.set_scene_prompts(d, 3, bg=1)  # 새 컷: 앞 씬 영상은 그대로
got = p._load(d / "manifest.json")["scenes"]
assert (got[3]["bg"], got[3]["background"]) == (1, "place 0") and not p.scene_dir(d, 3).exists()
assert p.bg_scenes(d, 1) == [0, 3] and p.bg_scenes(d, 4) == []
p.delete_bg(d, 1)  # 쓰는 씬이 있으면 지우지 않는다
p.delete_bg(d, 4)
assert [b["id"] for b in p.bg_list(d)] == [1, 2, 3]
# 배경 그림을 바꾸면 그보다 먼저 그린 키프레임이 다시 그릴 대상 (재생성 → 지운다)
p.scene_dir(d, 0).mkdir(parents=True, exist_ok=True)
(p.scene_dir(d, 0) / "keyframe.png").write_text("x")
(d / "backgrounds/cands").mkdir(parents=True)
Image.new("RGB", (8, 8)).save(d / "backgrounds/cands/1_0.png")
os.utime(p.scene_dir(d, 0) / "keyframe.png", (1, 1))
p.pick_bg(d, 1, "1_0.png")
assert p.bg_stale(d, 1) == [0]
p.redo_bg_scenes(d, 1)
assert not p.scene_dir(d, 0).exists() and p.bg_stale(d, 1) == []
# 글을 고치면 그림·후보를 지운다. 올린 그림은 VLM이 쓴 글을 쓴다. 새 배경 추가
p.set_bg_prompt(d, 1, "큰 나무가 왼쪽에 있는 공원")
assert not p.bg_image(d, 1).exists() and not p.bg_candidates(d, 1) and "en" not in p.bg_item(d, 1)
real_desc, p.describe_bg = p.describe_bg, lambda img: "a park with a big tree on the left"
buf = __import__("io").BytesIO()
Image.new("RGB", (64, 64), "green").save(buf, "PNG")
i_ = p.upload_bg(d, buf.getvalue())
p.describe_bg = real_desc
assert p.bg_item(d, i_) == {"id": i_, "prompt": "a park with a big tree on the left", "en": "a park with a big tree on the left",
                             "upload": True} and Image.open(p.bg_image(d, i_)).size == (p.W, p.H)
assert p.add_bg(d, "바닷가") == i_ + 1 and p.bg_item(d, i_ + 1)["prompt"] == "바닷가"
# 기획 단계: 한국어 배경 글은 배경마다 한 번만 옮기고, 그 배경을 쓰는 씬은 모두 같은 영어 문장
real_ask, p._ask = p._ask, lambda prompt, schema, n: {"prompt": "a seaside"}
m_ = p._load(d / "manifest.json")
for s in m_["scenes"][1:]:
    s["bg"] = i_ + 1
p.sync_backgrounds(d, m_, translate=True)
p._ask = real_ask
assert p.bg_item(d, i_ + 1)["en"] == "a seaside" and [s["background"] for s in m_["scenes"][1:]] == ["a seaside"] * 3
assert "background" in p.TRANSLATE_KINDS and p.RUN_UNTIL["keyframes"] in p.RUN_START
p.set_scene_prompts(d, 3, situation="과자들이 서서히 사라진다")  # 이름이 없으면 캐릭터 없는 장면
s3 = p._load(d / "manifest.json")["scenes"][3]
assert s3["cast"] == [] and p.cast(s3, 2) == [] and p.cast({"id": 0}, 2) == [1, 2]
assert p.vlm_keyframe(d, s3, None)["ok"] and p.mentioned("The Fluffball hugs the moonball", ["the moonball", "the fluffball"]) == [2, 1]

# ── 둘 이상 나오는 컷: 캐릭터마다 혼자(자기 LoRA) 그려 오려서 자리·키대로 붙이고, LoRA 없이 다듬는다 ──
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
for k in (1, 2):
    Image.new("RGB", (8, 8), "white").save(d / f"characters/{k}.png")
    (d / f"characters/{k}.txt").write_text("-")
p.set_height(d, 2, 1.3)
assert (p.char_height(d, 1), p.char_height(d, 2)) == (1.0, 1.3)
lay = p.paste_layout({"spots": [0.3, 0.7], "camera": "full shot"}, [1.0, 1.3])
assert [x for x, _, _ in lay] == [0.3, 0.7] and abs(lay[1][2] / lay[0][2] - 1.3) < 1e-9 and lay[0][1] == p.PASTE_FOOT
assert p.paste_layout({"camera": "full shot"}, [1.0, 3.0])[1][2] == p.PASTE_MAX  # 가장 큰 캐릭터도 화면 안
assert [round(x, 3) for x, _, _ in p.paste_layout({}, [1.0, 1.0, 1.0])] == [0.25, 0.5, 0.75]  # 자리가 없으면 고르게
solo_im = Image.new("RGB", (100, 100), "white")
ImageDraw.Draw(solo_im).rectangle((30, 20, 70, 90), fill="white", outline="black", width=3)  # 흰 몸 + 윤곽선
cut = p._cutout(solo_im)
assert 41 <= cut.width <= 46 and 71 <= cut.height <= 76 and cut.getpixel((22, 37))[3] == 255 and cut.getpixel((0, 0))[3] == 0  # 윤곽선 안의 흰 몸은 남는다
sc = [{"id": 0, "shot": True, "cast": [2, 1], "bg": 1, "background": "a farm", "camera": "full shot",
       "keyframe_prompt": "The moonball hands a toothbrush to the pup.",
       "keyframe_cast": ["The moonball waves.", "The pup sits."], "spots": [0.7, 0.3], "emotions": ["happy", "worried"]}]
p._save(d / "manifest.json", {"story": {"characters": ["the pup", "the moonball"]}, "scenes": sc})
(d / "backgrounds").mkdir()
Image.new("RGB", (64, 32), "skyblue").save(p.bg_image(d, 1))
calls = []


def fake_comfy(workflow, images, out, loras=(), **values):
    calls.append((out.name, len(images), list(loras), values["prompt"], values["width"]))
    im = Image.new("RGB", (values["width"], values["height"]), "white")
    ImageDraw.Draw(im).rectangle((300, 200, 700, 1000), fill="pink", outline="black", width=4)
    im.save(out)


real = (p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe)
p.comfy, p.comfy_free = fake_comfy, lambda: None
p._sub = lambda stage, proj: p._save(p.scene_dir(proj, 0) / "kf_scores.json", {c.name: 0.9 for c in p.scene_dir(proj, 0).glob("kf*_*.png")})
p.char_lora = lambda proj, k: (f"c{k}.safetensors", f"kds{k}")
p.vlm_keyframe = lambda proj, s, c: {"ok": True, "reason": "-"}
p.keyframes(d)
p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe = real
first = calls[:3]  # 후보 1: 엄마 혼자 → 퐁퐁이 혼자 → 다듬기
assert [(n, imgs, loras, w) for n, imgs, loras, _, w in first] == [
    ("solo_kf0_0_2.png", 1, [("c2.safetensors", p.PASTE_LORA)], 1024), ("solo_kf0_0_1.png", 1, [("c1.safetensors", p.PASTE_LORA)], 1024),
    ("kf0_0.png", 1, [], p.W)], first
assert "The moonball waves." in first[0][3] and "kds2" in first[0][3] and "pup" not in first[0][3] and "white background" in first[0][3]
assert "worried" in first[1][3] or "eyebrows" in first[1][3]  # 콘티 표정은 캐릭터마다
assert "The moonball hands a toothbrush to the pup." in first[2][3]  # 다듬기는 그 씬 상황을 알고 닿는 동작을 이어 그린다
qa = p._load(p.scene_dir(d, 0) / "kf_qa.json")
assert qa["variants"]["kf0_0.png"] == "따로 그려 붙이기" and (p.scene_dir(d, 0) / "paste_kf0_0.png").exists()
assert len(calls) == 9 and (p.scene_dir(d, 0) / "keyframe.png").exists()
# 자리가 화면 끝이어도 화면 안에 붙이고, 가까운 카메라에서 키 큰 캐릭터도 머리는 화면 안 (계획서 1-3: 충치 씬 34는 자리 0.08·0.92에서
# 양 끝 캐릭터가 3분의 1쯤 잘려 붙었고, 키 1.3이면 머리 위 29%가 잘렸다)
(d / "characters/2.height").write_text("1.3")
p.comfy = fake_comfy
edge = p.scene_dir(d, 0) / "kfE_0.png"
p._keyframe_paste(d, {**sc[0], "spots": [0.02, 0.98], "camera": "close-up"}, p.characters(d), ["the pup", "the moonball"],
                  p.bg_image(d, 1), {1: None, 2: None}, edge, 1)
p.comfy = real[0]
(d / "characters/2.height").unlink()
pink = (np.abs(np.asarray(Image.open(p.scene_dir(d, 0) / f"paste_{edge.name}").convert("RGB")).astype(int) - [255, 192, 203]).sum(-1) < 30)
cols, rows = np.where(pink.any(0))[0], np.where(pink.any(1))[0]
assert cols.min() > 0 and cols.max() < p.W - 1 and rows.min() > 0, (cols.min(), cols.max(), rows.min())  # 분홍 몸이 왼쪽·오른쪽·위 끝에 닿지 않는다
# 다듬기: LoRA 없는 캐릭터만 원본을 함께 넣고 그 이름을 적는다 (다듬기가 괴물 생김새를 바꿨다. 모두 넣으면 크기·자리가 더 바뀌었다. 계획서 1-3)
calls.clear()
p.comfy = fake_comfy
p._keyframe_paste(d, sc[0], p.characters(d), ["the pup", "the moonball"], p.bg_image(d, 1), {1: ("c1.safetensors", "kds1"), 2: None},
                  p.scene_dir(d, 0) / "kfH_0.png", 1)
p.comfy = real[0]
assert calls[-1][:2] == ("kfH_0.png", 2) and "original look of the moonball" in calls[-1][3] and "the pup," not in calls[-1][3], calls[-1][:2]
# 상황을 고치면 캐릭터별 문장·자리를 다시 받는다
p.set_scene_prompts(d, 0, situation="the pup sits on the left, the moonball stands on the right")
s0 = p._load(d / "manifest.json")["scenes"][0]
assert "keyframe_cast" not in s0 and "spots" not in s0 and p.needs_cast(s0)

# 그림책(동화): 같은 장소·캐릭터면 한 컷에 TALE_SHOT_MAX씬까지. 컷 안 키프레임은 컷 첫 그림을 고쳐 그리고(변형이 쌓이지 않게),
# 컷 안 씬을 고치면 그 씬만 다시 (뒤 씬은 컷 첫 그림에서 그려 상관없다). 컷 첫 씬을 고치면 컷 끝까지
same = {"scenes": [{"scene": i, "location": 1, "characters": [1], "description": "x"} for i in range(1, 7)]}
assert [x["shot"] for x in p.fix_story(same, 6, 1, p.TALE_SHOT_MAX, ["."] * 6)[1]] == [True, False, False, False, True, False]
# 동화 1인 컷: 씬마다 먼저 적은 한 명, 빈 목록(인서트)은 켰을 때만, 이동 문장의 첫 씬은 새 컷(같은 문장 둘째 씬은 이어 감).
# 같은 장소에서 번갈아 나오면 번호 작은 쪽은 왼쪽에서 오른쪽을, 큰 쪽은 오른쪽에서 왼쪽을 본다. 대화 상대가 없으면 가운데 정면
talk = {"characters": ["the fluffball", "the bunny"], "locations": ["a living room"], "scenes": [
    {"scene": i, "location": 1, "characters": c, "description": "x"} for i, c in enumerate([[1], [2, 1], [1, 2], [], [1], [1]], 1)]}
says = ["퐁퐁이는 과자를 좋아해요", "엄마가 칫솔을 들고 오면", "퐁퐁이는 싫다고 했어요", "칫솔이 반짝", "화장실로 달려갔어요",
        "화장실로 달려갔어요"]
_, solo = p.fix_story(talk, 6, 2, p.TALE_SHOT_MAX, says)
assert [x["cast"] for x in solo] == [[1], [2], [1], [1], [1], [1]], solo
assert [x["shot"] for x in solo] == [True, True, True, False, True, False]
assert [x["positions"] for x in solo] == [["left"], ["right"], ["left"], ["left"], ["center"], ["center"]]
assert all("gaze" not in x for x in solo)  # 몸 돌림 시선 문장은 퐁퐁이 귀 색을 뒤집어 넣지 않는다
_, ins = p.fix_story(talk, 6, 2, p.TALE_SHOT_MAX, says, inserts=True)
assert [x["cast"] for x in ins] == [[1], [2], [1], [], [1], [1]] and [x["shot"] for x in ins][3:] == [True, True, False]
assert ins[3]["positions"] == [] and ins[4]["positions"] == ["center"]  # 인서트 건너 앞 컷도 퐁퐁이라 상대 없음
# 대사 씬은 화자 한 명 (LLM이 적은 번호·설명보다 먼저): 3번 씬은 LLM이 퐁퐁이를 먼저 적었어도 엄마 대사라 엄마
assert [x["cast"] for x in p.fix_story(talk, 6, 2, p.TALE_SHOT_MAX, says, speakers=[None, 2, 2, None, None, None])[1]][:3] == \
    [[1], [2], [2]]
# 가상 멀티카메라: 배경 판을 구도별로 잘라 W×H로. 미디엄은 캐릭터 쪽(왼쪽 자리 → 판의 왼쪽), 클로즈업은 더 좁게(더 크게 키움), 와이드는 그대로
pd = Path(tempfile.mkdtemp())
Image.fromarray(np.tile(np.linspace(0, 255, p.W).astype(np.uint8), (p.H, 1))).convert("RGB").save(pd / "grad.png")
Image.fromarray(np.random.default_rng(0).integers(0, 256, (p.H, p.W, 3), dtype=np.uint8)).save(pd / "noise.png")
avg = lambda f: float(np.asarray(Image.open(f))[:, :, 0].mean())  # noqa: E731
assert p.crop_plate(pd / "grad.png", pd / "o.png", "full shot, eye level", "left") == pd / "grad.png"
for pos, lo, hi in (("left", 80, 95), ("center", 120, 135), ("right", 160, 175)):
    out = p.crop_plate(pd / "grad.png", pd / f"{pos}.png", "medium shot, eye level", pos)
    assert Image.open(out).size == (p.W, p.H) and lo < avg(out) < hi, (pos, avg(out))
sharp = lambda f: float(np.abs(np.diff(np.asarray(Image.open(f).convert("L"), dtype=float), axis=1)).mean())  # noqa: E731
med, cu = (p.crop_plate(pd / "noise.png", pd / f"{c}.png", f"{c}, eye level", "center") for c in ("medium shot", "close-up"))
ins = p.crop_plate(pd / "noise.png", pd / "ins.png", "full shot, eye level", "center", insert=True)
assert sharp(cu) < sharp(ins) < sharp(med) < sharp(pd / "noise.png") and Image.open(ins).size == (p.W, p.H)
# 번호를 0부터 세어도 장면 설명에 먼저 나온 캐릭터를 쓴다 (2단계 시험: 25씬이 설명과 다른 캐릭터)
zero = {"characters": ["the fluffball", "the bunny"], "locations": ["a room"], "scenes": [
    {"scene": 1, "location": 1, "characters": [0], "description": "the fluffball waves"},
    {"scene": 2, "location": 1, "characters": [1], "description": "the bunny nods at the fluffball"}]}
assert [x["cast"] for x in p.fix_story(zero, 2, 2, p.TALE_SHOT_MAX, ["a", "b"])[1]] == [[1], [2]]
# 콘티가 동화 정지 컷을 'auto'로 표시한다 (첫 풀샷·졸림 클로즈업). 사람이 고른 정지 컷(True)은 그대로
tm3 = {"mode": "tale", "scenes": [{"id": i, "start": 2.0 * i, "end": 2.0 * i + 2, "lyrics": t} for i, t in enumerate("가나다")]}
tm3["scenes"][1]["static"] = True
st3 = {"characters": ["the fluffball"], "locations": ["a room"], "scenes": [
    {"scene": 1, "location": 1, "characters": [1], "description": "the fluffball waves", "camera_shot": "full shot"},
    {"scene": 2, "location": 1, "characters": [1], "description": "the fluffball nods", "camera_shot": "medium shot"},
    {"scene": 3, "location": 1, "characters": [1], "description": "the fluffball rests", "camera_shot": "close-up", "emotions": ["sleepy"]}]}
real_ask3, p._ask = p._ask, (lambda *a: st3)
p._plan_story(tm3, [(None, "a")], "x")
p._ask = real_ask3
assert [s.get("static") for s in tm3["scenes"]] == ["auto", True, "auto"]
assert p.layout(["the fluffball"], [1], ["left"]) == "The fluffball on the left side of the picture."
# 동화 장면 문장의 좌우·몸 돌림 구절은 지우고 왼발·오른손 같은 말은 둔다 (2026-12 시험에서 LLM이 쓴 문장들)
assert p.strip_sides("The fluffball stands in the bedroom, looking slightly to the left, with its head tilted.") == \
    "The fluffball stands in the bedroom, with its head tilted."
assert p.strip_sides("The fluffball stands, its body turned three-quarters toward the right, arms crossed.") == \
    "The fluffball stands, arms crossed."
assert p.strip_sides("The hero is positioned in the right side of the frame. It smiles.") == "It smiles."
assert p.strip_sides("The fluffball raises its left paw and waves.") == "The fluffball raises its left paw and waves."
assert "3/4" not in p.TALE_KEYFRAME_FIELD and "left, right, turned, facing" in p.TALE_KEYFRAME_FIELD
assert "[]" in p.TALE_STORY_PROMPT.format(scenario="", total=1, n_chars=1, characters="", scene_list="", emotions="",
                                          inserts=p.TALE_INSERT)
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
Image.new("RGB", (8, 8)).save(d / "characters/1.png")
(d / "characters/1.txt").write_text("-")
(d / "characters/1.name").write_text("퐁퐁이")
sc = [{"id": i, "start": i * 3.0, "end": i * 3.0 + 3, "shot": i == 0, "cast": [1], "location": 1, "background": "a kitchen",
       "keyframe_prompt": f"pose {i}", "motion_prompt": f"move {i}"} for i in range(4)]
p._save(d / "manifest.json", {"mode": "tale", "story": {"characters": ["the fluffball"]}, "scenes": sc})
bases, real = [], (p._keyframe, p.comfy_free)
p._keyframe = lambda proj, s, chars, names, bg, lock=None, prev=None, close=False: (bases.append(prev and prev.parent.name),
                                                                        Image.new("RGB", (8, 8)).save(p.start_image(proj, s)))
p.comfy_free = lambda: None
p.keyframes(d)
assert bases == [None, "000", "000", "000"], bases
for i in range(4):
    (p.scene_dir(d, i) / "clip.mp4").write_text("x")
p.set_scene_prompts(d, 2, situation="퐁퐁이가 두 앞발로 볼을 감싼다")
assert [p.scene_dir(d, i).exists() for i in range(4)] == [True, True, False, True]
assert not (p.scene_dir(d, 1) / "clip.mp4").exists() and (p.scene_dir(d, 3) / "clip.mp4").exists()  # 앞 씬은 영상만
p.set_scene_prompts(d, 0, situation="퐁퐁이가 사탕을 먹는다")
assert not any(p.scene_dir(d, i).exists() for i in range(4))
p._keyframe, p.comfy_free = real
# 배경 글을 바꾸면 기획이 쓴 키프레임 프롬프트는 지워 새 배경으로 다시 쓴다 (예전 장소 묘사가 남아 새 배경 위에 사탕 가게를 그렸다).
# 사람이 쓴 상황(한국어 원문)은 그대로
m_ = p._load(d / "manifest.json")
for s_ in m_["scenes"]:
    s_.pop("bg", None)
    s_["background"] = "a candy shop"
m_["scenes"][1]["keyframe_prompt"] = "the fluffball in the candy shop"
m_["scenes"][2].update(keyframe_prompt="the fluffball waves", keyframe_prompt_ko="퐁퐁이가 손을 흔든다")
p.sync_backgrounds(d, m_)
b_ = next(b for b in p.bg_list(d) if b["prompt"] == "a candy shop")
p.set_bg_prompt(d, b_["id"], "a cozy kitchen")
p.sync_backgrounds(d, m_)
assert [s_["background"] for s_ in m_["scenes"]] == ["a cozy kitchen"] * 4
assert "keyframe_prompt" not in m_["scenes"][1] and m_["scenes"][2]["keyframe_prompt"] == "the fluffball waves"
# 키프레임 프롬프트를 지운 컷 첫 씬도 기획 단계가 다시 받는다 (움직임이 있어도)
assert p.needs_plan({"id": 3, "shot": True, "motion_prompt": "m"})
assert not p.needs_plan({"id": 3, "shot": True, "motion_prompt": "m", "keyframe_prompt": "k"})
# 따로 그려 붙이기: 두 캐릭터 자리가 같으면(둘 다 가운데) 콘티 위치(왼쪽·오른쪽) 순서로 편다. 가까운 자리(안기)는 그대로
assert [x for x, _, _ in p.paste_layout({"spots": [0.5, 0.5], "positions": ["right", "left"]}, [1, 1])] == [2 / 3, 1 / 3]
assert [x for x, _, _ in p.paste_layout({"spots": [0.45, 0.55]}, [1, 1])] == [0.45, 0.55]

# 키프레임 모두 미달 대체 시 VLM 보정 가이드(fix_guide_ko) 기록
d = Path(tempfile.mkdtemp())
(d / "characters").mkdir()
Image.new("RGB", (8, 8)).save(d / "characters/1.png")
(d / "characters/1.txt").write_text("-")
p._save(d / "manifest.json", {"story": {"characters": ["the pup"]}, "scenes": [{"id": 0, "shot": True, "cast": [1], "keyframe_prompt": "x"}]})
real = (p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe, p.unload)
p.comfy = lambda workflow, images, out, loras=(), **kw: Image.new("RGB", (8, 8)).save(out)
p.comfy_free, p.unload, p.char_lora = lambda: None, lambda m: None, lambda proj, k: None
p._sub = lambda stage, proj: p._save(proj / "scenes/000/kf_scores.json", {c.name: 0.7 for c in proj.glob("scenes/000/kf*_*.png")})
p.vlm_keyframe = lambda proj, s, c: {
    "ok": False, "weighted_score": 7.5 if c.name == "kf0_0.png" else 6.0, "reason": "r",
    "fix_guide_ko": "배경 단순화" if c.name == "kf0_0.png" else "기타"}
p.keyframes(d)
qa = p._load(d / "scenes/000/kf_qa.json")
p.comfy, p.comfy_free, p._sub, p.char_lora, p.vlm_keyframe, p.unload = real
assert qa["selected"] == "kf0_0.png" and qa["fix_guide_ko"] == "배경 단순화"

# 자막: 프로젝트별 노래방 효과(SUB_KARAOKE) 토글 및 .srt 생성
d = Path(tempfile.mkdtemp())
p._save(d / "align.json", {"duration": 3.0, "lines": [{
    "text": "안녕 토끼", "start": 0.5, "end": 2.0,
    "chars": [{"char": "안", "start": 0.5, "end": 0.9}, {"char": "녕", "start": 0.9, "end": 1.2},
              {"char": " "}, {"char": "토", "start": 1.2, "end": 1.6}, {"char": "끼", "start": 1.6, "end": 2.0}]}]})
p._save(d / "manifest.json", {"scenes": []})
p.set_setting(d, "karaoke", False)
assert p.sub_karaoke(d) is False
p.write_ass(d)
assert "{\\kf" not in (d / "lyrics.ass").read_text()
srt = (d / "lyrics.srt").read_text()
assert f"1\n{p._srt_time(max(0.5 - p.SUB_LEAD_SEC, 0.0))} --> {p._srt_time(2.0 + p.SUB_HOLD_SEC)}\n안녕 토끼\n" == srt
p.set_setting(d, "karaoke", True)
assert p.sub_karaoke(d) is True
p.write_ass(d)
assert "{\\kf" in (d / "lyrics.ass").read_text()

# 내레이션: 앞뒤 긴 무음을 자르되 TALE_TRIM_PAD 여백을 보존한다
import soundfile as sf
d = Path(tempfile.mkdtemp())
(d / "lyrics.txt").write_text("안녕\n")
p.set_setting(d, "tts", "say")
sr = p.TALE_SR
tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(round(0.20 * sr)) / sr)).astype("float32")
sig = np.concatenate([np.zeros(round(0.30 * sr), dtype="float32"), tone, np.zeros(round(0.30 * sr), dtype="float32")])
sf.write(d / "fake_tts.wav", sig, sr)
real_tts = (p.tts_line, p._pcm)
p.tts_line = lambda proj, text, prev="", nxt="", tag="", voice=None: (d / "fake_tts.wav", True)
p._pcm = lambda path: sf.read(path, dtype="float32")[0]
p.narrate(d)
p.tts_line, p._pcm = real_tts
aln_dur = p._load(d / "align.json")["lines"][0]["end"] - p._load(d / "align.json")["lines"][0]["start"]
assert 0.28 <= aln_dur <= 0.34, aln_dur  # 0.20s 본음 + 앞뒤 ~50ms(TALE_TRIM_PAD) 여백

# STATIC(정지 컷): set_scene_static 토글 및 clips()에서 _clip·judge 없이 still_clip + last.png + qa.json 생성
d = Path(tempfile.mkdtemp())
p.scene_dir(d, 0).mkdir(parents=True)
Image.new("RGB", (64, 36), "green").save(p.scene_dir(d, 0) / "keyframe.png")
p._save(d / "manifest.json", {"scenes": [{"id": 0, "start": 0.0, "end": 2.0, "shot": True}]})
(p.scene_dir(d, 0) / "clip.mp4").write_text("old")
p.set_scene_static(d, 0, True)
assert p._load(d / "manifest.json")["scenes"][0].get("static") is True and not (p.scene_dir(d, 0) / "clip.mp4").exists()
called = []
real_st = (p._clip, p.judge, p._sub, p.comfy_free)
p._clip, p.judge, p._sub, p.comfy_free = (lambda *a, **kw: called.append("c")), (lambda *a, **kw: called.append("j")), (lambda *a, **kw: called.append("s")), (lambda: None)
p.clips(d)
p._clip, p.judge, p._sub, p.comfy_free = real_st
assert called == [] and (p.scene_dir(d, 0) / "clip.mp4").exists() and (p.scene_dir(d, 0) / "last.png").exists()
assert p._load(p.scene_dir(d, 0) / "qa.json") == {"static": True, "selected": "static", "vlm": {}}
p.set_scene_static(d, 0, False)
assert "static" not in p._load(d / "manifest.json")["scenes"][0] and not (p.scene_dir(d, 0) / "clip.mp4").exists()

# 실제 FFmpeg compose(): offset(2.5초)이 업로드 영상 길이(1.0초)를 넘겨도 0프레임 소실 없이 전체 5.0초(120프레임) 합성
d = Path(tempfile.mkdtemp())
(d / "scenes/000").mkdir(parents=True)
(d / "edits").mkdir()
p._ffmpeg("-f", "lavfi", "-i", "color=c=blue:s=64x36:d=2.5:r=24", "-c:v", "libx264", "-pix_fmt", "yuv420p", "scenes/000/clip.mp4", cwd=d)
p._ffmpeg("-f", "lavfi", "-i", "color=c=red:s=64x36:d=1.0:r=24", "-c:v", "libx264", "-pix_fmt", "yuv420p", "edits/up.mp4", cwd=d)
sf.write(d / "song.wav", (0.2 * np.sin(2 * np.pi * 440 * np.arange(5 * 44100) / 44100)).astype("float32"), 44100)
p._save(d / "align.json", {"duration": 5.0, "lines": []})
p.set_setting(d, "bgm", "off")
p._save(d / "manifest.json", {"scenes": [
    {"id": 0, "start": 0.0, "end": 2.5},
    {"id": 1, "start": 2.5, "end": 5.0, "source": {"file": "edits/up.mp4", "offset": 2.5}},
]})
q_ = p.PREVIEW if p._has_encoder("h264_videotoolbox") else p.PREVIEW | {"x264": ["-preset", "ultrafast", "-crf", "23"]}
p.compose(d, q_)
import re  # noqa: E402

nb = re.findall(r"frame=\s*(\d+)", subprocess.run(["ffmpeg", "-i", str(d / q_["file"]), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
                                                   capture_output=True, text=True).stderr)[-1]  # 맥에는 ffprobe가 없다
assert int(nb) == 120, nb

# 프로젝트 수정 저장(app.save_slots): 그대로 둔 캐릭터의 2D 기준 그림(flat/)·후보(flat_cands/)는 칸을 옮겨도 따라가고, 사진을 바꾼 칸만 지운다
# (사진 캐릭터는 고른 그림을 다시 만들 수 없다. 계획서 2-1: 가사·시나리오·설명만 고쳐도 지워졌다)
import ast  # noqa: E402
from io import BytesIO  # noqa: E402
from PIL import ImageOps  # noqa: E402
app_src = (Path(p.__file__).parent / "app.py").read_text()
fn = next(n for n in ast.parse(app_src).body if isinstance(n, ast.FunctionDef) and n.name == "save_slots")
app_ns = {"p": p, "lib": None, "shutil": shutil, "Path": Path, "Image": Image, "ImageOps": ImageOps}
exec(compile(ast.Module([fn], []), "app.py", "exec"), app_ns)
d = Path(tempfile.mkdtemp())
(d / "characters/flat").mkdir(parents=True)
(d / "characters/flat_cands").mkdir()
for k, color in ((1, "blue"), (2, "red")):
    Image.new("RGB", (8, 8), "white").save(d / f"characters/{k}.png")
    (d / f"characters/{k}.txt").write_text(f"캐릭터 {k}")
    Image.new("RGB", (8, 8), color).save(p.char_flat(d, k))
    for i in range(2):
        Image.new("RGB", (8, 8), color).save(d / f"characters/flat_cands/{k}_{i}.png")
flat_color = lambda k: Image.open(p.char_flat(d, k)).getpixel((0, 0))[:3]  # noqa: E731
slot = lambda k, desc=None: {"old": str(d / f"characters/{k}.png"), "lib": None, "img": None, "photo": False,  # noqa: E731
                             "desc": desc or f"캐릭터 {k}"}
app_ns["save_slots"](d, [slot(1), slot(2)])  # ①② 가사·시나리오만 고쳐 저장 (캐릭터 칸은 그대로)
assert flat_color(1) == (0, 0, 255) and flat_color(2) == (255, 0, 0) and len(p.flat_candidates(d, 1)) == 2
app_ns["save_slots"](d, [slot(1, "파란 강아지"), slot(2)])  # ③ 설명만
assert flat_color(1) == (0, 0, 255) and (d / "characters/1.txt").read_text() == "파란 강아지"
app_ns["save_slots"](d, [slot(2), slot(1)])  # ④ 순서 바꾸기: 그림도 칸을 따라간다
assert flat_color(1) == (255, 0, 0) and flat_color(2) == (0, 0, 255) and len(p.flat_candidates(d, 2)) == 2
assert Image.open(p.flat_candidates(d, 1)[0]).getpixel((0, 0))[:3] == (255, 0, 0)
new = BytesIO()
Image.new("RGB", (8, 8), "green").save(new, "PNG")
app_ns["save_slots"](d, [{"old": None, "lib": None, "img": new, "photo": True, "desc": "새 사진"}, slot(2)])  # ⑤ 1번 사진 교체
assert not p.char_flat(d, 1).exists() and not p.flat_candidates(d, 1) and flat_color(2) == (0, 0, 255)

# ComfyUI에 올리는 이름은 내용의 해시: 같은 그림(캐릭터 참조 등)은 후보마다 다시 올려도 파일 하나를 덮어쓴다 (계획서 2-6:
# 시각으로 이름을 지어 input 폴더에 8601장 11GB가 쌓였고 그중 838장만 서로 달랐다)
posted, real_post = [], p.httpx.post
p.httpx.post = lambda url, files, data, timeout: (posted.append(files["image"][0]), SimpleNamespace(
    raise_for_status=lambda: SimpleNamespace(json=lambda: {"name": files["image"][0]})))[1]
red, blue = Image.new("RGB", (8, 8), "red"), Image.new("RGB", (8, 8), "blue")
assert p._upload(red) == p._upload(red.copy()) != p._upload(blue) and len(set(posted)) == 2 and posted[0].endswith(".png")
p.httpx.post = real_post


# 키프레임 검수는 한 번에 모든 후보를 본다 (SAM2 마스크 거르기를 CPU로 옮겨 메모리가 쌓이지 않는다)
d = Path(tempfile.mkdtemp())
for i in (0, 1):
    (d / f"scenes/{i:03d}").mkdir(parents=True)
    for j in range(3):
        Image.new("RGB", (8, 8)).save(d / f"scenes/{i:03d}/kf0_{j}.png")
p._save(d / "manifest.json", {"scenes": [{"id": 0, "cast": [1]}, {"id": 1, "cast": [1]}]})
seen, real_kf = [], (p._dino, p._checker, p.characters, p.ref_image, p.char_refs)


class _FakeChecker:
    def find(self, img, refs, sim_min):
        seen.append(1)
        return {"sims": {"a": 0.9}, "problems": [], "masks": [None]}


p._dino, p._checker = (lambda: (lambda ims: None)), (lambda embed: _FakeChecker())
p.characters, p.ref_image = (lambda proj: [None]), (lambda proj, who: None)
p.char_refs = lambda proj, who: [("a", Image.new("RGB", (8, 8), (200, 100, 50)))]  # 좌우가 같아 색 검사는 안 한다
p.keyframe_score(d)
assert len(seen) == 6 and all(len(p._load(d / f"scenes/{i:03d}/kf_scores.json")) == 3 for i in (0, 1))
p.keyframe_score(d)
assert len(seen) == 6  # 채점한 후보는 다시 보지 않는다
p._dino, p._checker, p.characters, p.ref_image, p.char_refs = real_kf


# 귀·무늬 좌우 색 검사 (checks.lr_*): 오른쪽 귀만 보라인 캐릭터. 같은 그림은 ok, 좌우로 뒤집으면 flip, 보라가 안 보이면 unknown
from PIL import ImageDraw  # noqa: E402


def _pup(right_ear=(190, 160, 220), left_ear=(240, 170, 120)):
    im = Image.new("RGB", (200, 300), "white")
    dr = ImageDraw.Draw(im)
    dr.ellipse((60, 130, 140, 290), fill=(250, 235, 210))  # 몸
    dr.ellipse((50, 40, 150, 140), fill=(255, 190, 140))  # 머리
    dr.ellipse((25, 50, 60, 130), fill=left_ear)
    dr.ellipse((140, 50, 175, 130), fill=right_ear)
    return im


ref_lr = checks.lr_reference(_pup())
assert ref_lr is not None and "R" in ref_lr[1].values()
pup = np.asarray(_pup()); pmask = (pup < 235).any(-1)
assert checks.lr_verdict(pup, pmask, ref_lr) == "ok"
assert checks.lr_verdict(pup[:, ::-1], pmask[:, ::-1], ref_lr) == "flip"
both = np.asarray(_pup(left_ear=(190, 160, 220)))
assert checks.lr_verdict(both, (both < 235).any(-1), ref_lr) == "flip"  # 양쪽 귀 다 보라
swap = np.asarray(_pup(right_ear=(240, 170, 120)))
assert checks.lr_verdict(swap, (swap < 235).any(-1), ref_lr) == "flip"  # 왼쪽 귀 색이 오른쪽에도
noears = np.asarray(_pup(right_ear=(255, 190, 140), left_ear=(255, 190, 140)))
assert checks.lr_verdict(noears, (noears < 235).any(-1), ref_lr) == "unknown"  # 귀가 영역에 안 들어옴
plain = Image.new("RGB", (100, 100), "white"); ImageDraw.Draw(plain).ellipse((20, 20, 80, 80), fill=(250, 200, 0))
assert checks.lr_reference(plain) is None  # 좌우가 같은 캐릭터는 검사하지 않는다
x0, y0, x1, y1 = checks.head_box(pmask)
assert x0 < 25 and x1 > 175 and y0 <= 40 and 150 < y1 < 170  # 윗부분 45% + 여백


# 귀 모양 (VLM): 기준에 없는 고양이 귀가 있거나 귀가 기준보다 많으면 문제. 기준 그림 답은 한 번만 묻고, 귀가 없는 캐릭터는 묻지 않는다
d = Path(tempfile.mkdtemp())
_pup().save(d / "pup.png"); _pup().save(d / "cand.png")
answers, real_ear = [], p.ear_look
p.ear_look = lambda img: answers.pop(0)
p._ref_ears.clear()
pup = lambda: p.ear_problems(d, [1], ["the pup"], [(d / "pup.png", "")], d / "cand.png", {"the pup": {"lr": "ok", "head": [0, 0, 200, 150]}})
answers[:] = [{"count": 2, "cat": False}, {"count": 2, "cat": True}]
assert (bad := pup()) and "고양이" in bad[0], bad
answers[:] = [{"count": 4, "cat": False}]  # 기준 답은 캐시에서, 후보만 묻는다. 귀가 더 생김
assert (bad := pup()) and "귀 4개, 기준 2개" in bad[0], bad
answers[:] = [{"count": 1, "cat": False}]  # 고개를 돌려 한쪽 귀가 가려짐: 문제 아님
assert pup() == []
p._ref_ears.clear()
answers[:] = [{"count": 0, "cat": False}]  # 귀가 없는 캐릭터 (칫솔 용사): 후보는 묻지 않는다
assert p.ear_problems(d, [1], ["the pup"], [(d / "pup.png", "")], d / "cand.png", {"the pup": {"lr": None, "head": [0, 0, 200, 150]}}) == []
assert answers == [] and p.ear_problems(d, [1], ["the pup"], [(d / "pup.png", "")], d / "cand.png", {}) == []
p.ear_look = real_ear


# 하품·웃음은 몸짓 예를 들어 다시 묻고, 깔깔·하하는 활짝 웃음 힌트 (동화 내레이션)
assert "yawn" in p.RETRY_NOTE and "laugh" in p.RETRY_NOTE
assert p.emotion_hint("퐁퐁이가 깔깔 웃었어요") == "beaming(활짝 웃음)" and "beaming" in p.emotion_hint("하하 웃어요")
assert p.emotion_hint("퐁퐁이는 칫솔을 들었어요") == ""
# 캐릭터 설명에 없는 몸 부위: 'no visible tail'은 없는 것, 'a long tail'은 있는 것. 다시 물어도 남으면 그 구절을 지운다
pup_desc = "A fluffy round animal with floppy ears and it has no visible tail."
assert p.missing_parts("The fluffball stands, its tail wagging gently.", [pup_desc]) == ["tail"]
assert p.missing_parts("The germ swishes its tail.", [pup_desc, "A germ with two horns and a long tail."]) == []
assert p.missing_parts("The fluffball waves both paws.", [pup_desc]) == []
assert p.drop_parts("The fluffball stands, tail wagging gently. It smiles.", ["tail"]) == "The fluffball stands. It smiles."


# 문장 음량 맞추기: 작게 읽은 문장은 올리고 크게 읽은 문장은 내린다. 올려도 최대 크기 0.98을 넘지 않는다
y = (0.1 * np.sin(np.linspace(0, 200, 4410))).astype("float32")
assert abs(np.abs(p.level(y, p.TALE_LUFS - 6)).max() - 0.1 * 10 ** (6 / 20)) < 1e-3  # 6 dB 작다 → 2배
assert abs(np.abs(p.level(y, p.TALE_LUFS + 6)).max() - 0.1 / 10 ** (6 / 20)) < 1e-3
assert np.abs(p.level(y * 9, p.TALE_LUFS - 12)).max() <= 0.98 + 1e-6 and np.abs(p.level(y, p.TALE_LUFS - 40)).max() < 0.41

# 미디엄 샷은 화면에 들어오는 몸(허리 위)을 적는다
assert p.camera_text({"camera": "medium shot, eye level"}).startswith("Camera: medium shot, eye level, framed from the waist up")
assert p.camera_text({"camera": "full shot, eye level"}) == "Camera: full shot, eye level."


# 배경 흐림: 동화 1인 미디엄·클로즈업만, 캐릭터 영역(bgmask.npz)이 없거나 영상이 바뀌면 다시
d = Path(tempfile.mkdtemp())
(d / "scenes/000").mkdir(parents=True)
p.set_setting(d, "mode", "tale")
mid, wide, two = ({"id": 0, "cast": [1], "camera": "medium shot, eye level"}, {"id": 0, "cast": [1], "camera": "full shot"},
                  {"id": 0, "cast": [1, 2], "camera": "medium shot"})
assert p.BG_BLUR == {} and p.bg_blur(d, mid) is None  # 지금은 끔 (2026-12-10). 아래는 다시 켰을 때의 동작
p.BG_BLUR["medium shot"] = 3.0
assert [p.bg_blur(d, x) for x in (mid, wide, two)] == [3.0, None, None]
(d / "scenes/000/clip.mp4").write_bytes(b"x")
assert p.bg_mask_todo(d, [mid]) == [mid] and p.bg_mask_todo(d, [wide]) == []
np.savez_compressed(d / "scenes/000" / p.BG_MASK, mask=np.ones((4, 4), bool), key=(d / "scenes/000/clip.mp4").stat().st_mtime_ns)
assert p.bg_mask_todo(d, [mid]) == []
g1 = p.graded_path(d, mid, [mid]); g0 = p.graded_path(d, wide, [wide])
assert g1 != g0  # 흐림이 후보정 파일 이름에 들어간다
p.BG_BLUR.clear()
# 후보정: 캐릭터 영역 밖만 흐린다 (안은 그대로)
fr = np.zeros((2, 100, 200, 3), np.uint8); fr[:, :, ::2] = 255
bm = np.zeros((50, 100), bool); bm[10:40, 10:40] = True
bb = p.grade.blur_background(fr, bm, 2.0)
assert (bb[:, 30:70, 30:70] == fr[:, 30:70, 30:70]).all() and bb[:, 60:95, 140:195].std() < 0.3 * fr[:, 60:95, 140:195].std()

# ① 신체 규칙(anatomy) + 프롬프트 금지어·모순·미등장 캐릭터 가드
paw_desc = "A cute round animal with two short front paws and no visible tail."
man_desc = "A tall elderly man in a dark coat."
assert set(p.missing_parts("It raises both hands and points a finger.", [paw_desc])) == {"hands", "fingers"}
assert p.missing_parts("He raises both hands.", [man_desc]) == []  # 사람 캐릭터는 hands 허용
assert p.missing_parts("He points a finger.", [man_desc + " It has no fingers."]) == ["fingers"]
ad = Path(tempfile.mkdtemp())
(ad / "characters").mkdir()
Image.new("RGB", (8, 8)).save(ad / "characters/1.png")
(ad / "characters/1.txt").write_text(paw_desc)
assert p.char_anatomy(ad, 1) == ""
p.set_anatomy(ad, 1, "two rounded paws without human fingers, no tail")
assert p.char_anatomy(ad, 1).startswith("two rounded paws") and p.anatomies(ad) == {1: "two rounded paws without human fingers, no tail"}
assert "two rounded paws without human fingers, no tail." in p.with_gait(ad, p.characters(ad))[0][1]
assert p.anatomy_text({"cast": [1]}, ["the fluffball"], p.anatomies(ad)) == "The fluffball has two rounded paws without human fingers, no tail."
assert p.off_cast_names("The bunny watches the fluffball.", ["the fluffball", "the bunny"], [1]) == ["the bunny"]
assert p.off_cast_names("The fluffball waves.", ["the fluffball", "the bunny"], [1]) == []
g_arm = p.scene_prompt_guards({"cast": [1], "camera": "medium shot, eye level"},
                              {"keyframe_prompt": "The pup stands with arms crossed.", "motion_prompt": "The pup points forward."},
                              ["keyframe_prompt", "motion_prompt"], ["the pup", "the bunny"])
assert any("모순된 팔" in x for x in g_arm), g_arm
g_cu = p.scene_prompt_guards({"cast": [1], "camera": "close-up, eye level"},
                             {"keyframe_prompt": "The pup frowns closely.", "motion_prompt": "The pup raises its paw slowly."},
                             ["keyframe_prompt", "motion_prompt"], ["the pup", "the bunny"])
assert any("클로즈업 화면 밖 팔 들기" in x for x in g_cu), g_cu
assert p.scene_prompt_guards({"cast": [1], "camera": "close-up, eye level"},
                             {"keyframe_prompt": "The pup holds its paws up.", "motion_prompt": "The pup raises its paw slowly."},
                             ["keyframe_prompt", "motion_prompt"], ["the pup"]) == []
assert p.scene_prompt_guards({"cast": [1], "camera": "medium shot, eye level"},
                             {"keyframe_prompt": "The pup waves at the bunny.", "motion_prompt": "The pup nods slowly."},
                             ["keyframe_prompt", "motion_prompt"], ["the pup", "the bunny"]) == ["미등장 캐릭터 언급(the bunny)"]

# ② 영상 클립 좌우 비대칭 귀 색 자동 검수 (lr_clip_problems)
ok_f, ok_m = np.asarray(_pup()), (np.asarray(_pup()) < 235).any(-1)
assert checks.lr_clip_problems("the pup", [ok_f, ok_f, ok_f], [ok_m, ok_m, ok_m], _pup()) == []
flip_f, flip_m = ok_f[:, ::-1], ok_m[:, ::-1]
assert any("좌우 귀·무늬 색이 바뀜" in x for x in checks.lr_clip_problems("the pup", [ok_f, flip_f], [ok_m, flip_m], _pup()))
both_p = np.asarray(_pup(left_ear=(190, 160, 220)))
assert any("좌우 귀·무늬 색이 바뀜" in x for x in checks.lr_clip_problems("the pup", [ok_f, both_p], [ok_m, (both_p < 235).any(-1)], _pup()))
vanish = np.asarray(_pup(right_ear=(255, 190, 140), left_ear=(255, 190, 140)))
assert any("색이 사라짐" in x for x in checks.lr_clip_problems("the pup", [ok_f, vanish], [ok_m, (vanish < 235).any(-1)], _pup()))
assert checks.lr_clip_problems("plain", [ok_f, vanish], [ok_m, (vanish < 235).any(-1)], plain) == []  # 대칭 캐릭터 건너뜀

# ⑥ 동화 표정 확장(stern·tearful) + 2인 상호작용 컷 허용
assert {"stern", "tearful"} <= set(p.EMOTIONS)
assert p.emotion_hint("엄마가 엄하게 말했어요.") == "stern(엄함)"
assert p.emotion_hint("눈물이 글썽한 퐁퐁이가 죄송하다고 했어요.") == "tearful(글썽임)"
duo_raw = {"characters": ["the fluffball", "the mom"], "locations": ["a living room"], "scenes": [
    {"scene": 1, "location": 1, "characters": [1, 2], "description": "엄마 품에 폭 안긴다", "emotions": ["tearful", "calm"]},
    {"scene": 2, "location": 1, "characters": [1, 2], "description": "장난감을 가지고 논다", "emotions": ["happy", "happy"]},
]}
_, duo_per = p.fix_story(duo_raw, 2, 2, p.TALE_SHOT_MAX, ["엄마에게 폭 안겼어요.", "거실에서 놀아요."])
assert duo_per[0]["cast"] == [1, 2] and duo_per[0]["positions"] == ["left", "right"] and duo_per[0]["emotions"] == ["tearful", "calm"]
assert duo_per[1]["cast"] == [1]

# ⑦ 반복 동작 2장 플립북 자동 지정 및 생성 (static='flipbook')
assert p.auto_flipbook({"cast": [1], "lyrics": "퐁퐁이는 고개를 절레절레 흔들었어요.", "description": "고개를 흔든다"})
assert not p.auto_flipbook({"cast": [1, 2], "lyrics": "고개를 절레절레", "description": ""})
assert not p.auto_flipbook({"cast": [1], "lyrics": "장난감을 정리했어요.", "description": "정리한다"})
fd = Path(tempfile.mkdtemp())
(fd / "characters").mkdir()
Image.new("RGB", (16, 16), (255, 200, 150)).save(fd / "characters/1.png")
(fd / "characters/1.txt").write_text("-")
p._save(fd / "manifest.json", {"mode": "tale", "story": {"characters": ["the pup"]}, "scenes": [
    {"id": 0, "start": 0.0, "end": 1.2, "shot": True, "cast": [1], "static": "flipbook", "lyrics": "절레절레",
     "keyframe_prompt": "k", "motion_prompt": "m"}]})
p.scene_dir(fd, 0).mkdir(parents=True)
Image.new("RGB", (64, 36), (240, 220, 200)).save(p.scene_dir(fd, 0) / "keyframe.png")
fb_calls, real_comfy_fb, real_free_fb = [], p.comfy, p.comfy_free
p.comfy = lambda wf, refs, out, **kw: (fb_calls.append(kw["prompt"]), Image.new("RGB", (64, 36), (200, 220, 240)).save(out))
p.comfy_free = lambda: None
p.clips(fd)
p.comfy, p.comfy_free = real_comfy_fb, real_free_fb
assert len(fb_calls) == 2 and "left" in fb_calls[0] and "right" in fb_calls[1]
assert (p.scene_dir(fd, 0) / "flip_a.png").exists() and (p.scene_dir(fd, 0) / "flip_b.png").exists()
assert (p.scene_dir(fd, 0) / "clip.mp4").exists() and p._load(p.scene_dir(fd, 0) / "qa.json") == {"static": "flipbook", "selected": "flipbook", "vlm": {}}
p.set_scene_static(fd, 0, "flipbook")
assert p._load(fd / "manifest.json")["scenes"][0]["static"] == "flipbook"

# ⑧ 키프레임 검수용 자막 사본(kfsub.png·시트) 분리 + 대본 수정 시 키프레임 유지(sync_tale_script)
sd = Path(tempfile.mkdtemp())
(sd / "characters").mkdir()
Image.new("RGB", (16, 16), "white").save(sd / "characters/1.png")
(sd / "characters/1.name").write_text("퐁퐁이")
(sd / "lyrics.txt").write_text("[밝게] 첫 문장입니다.\n[퐁퐁이 | 놀라서] 두 번째 문장!\n")
p._save(sd / "align.json", {"duration": 9.0, "lines": [
    {"text": "첫 문장입니다.", "start": 0.8, "end": 4.0, "chars": []},
    {"text": "두 번째 문장!", "start": 4.7, "end": 7.8, "chars": []}]})
p._save(sd / "manifest.json", {"mode": "tale", "scenes": [
    {"id": 0, "start": 0.0, "end": 2.35, "lyrics": "옛 첫 문장", "part": [1, 2], "shot": True, "sfx": [{"at": 1.0, "name": "pop"}]},
    {"id": 1, "start": 2.35, "end": 4.7, "lyrics": "옛 첫 문장", "part": [2, 2]},
    {"id": 2, "start": 4.7, "end": 9.0, "lyrics": "옛 둘째", "part": [1, 1], "shot": True}]})
raw_bytes = {}
for i in range(3):
    sc_d = p.scene_dir(sd, i)
    sc_d.mkdir(parents=True)
    Image.new("RGB", (320, 176), (240, 220, 200)).save(sc_d / "keyframe.png")
    raw_bytes[i] = (sc_d / "keyframe.png").read_bytes()
(p.scene_dir(sd, 0) / "clip.mp4").write_text("x")
changed_ids = p.sync_tale_script(sd)
assert changed_ids == [0, 1, 2]
sm = p._load(sd / "manifest.json")
assert [s["lyrics"] for s in sm["scenes"]] == ["첫 문장입니다.", "첫 문장입니다.", "두 번째 문장!"]
assert [s.get("speaker") for s in sm["scenes"]] == [None, None, 1]
assert sm["scenes"][0].get("sfx") == [{"at": 1.0, "name": "pop"}]  # 수동 효과음 유지
assert (sd / "lyrics.ass").exists() and (sd / "keyframes_review_1.png").exists()
for i in range(3):
    sc_d = p.scene_dir(sd, i)
    assert (sc_d / "keyframe.png").read_bytes() == raw_bytes[i]  # 원본 키프레임 무손상
    assert (sc_d / "kfsub.png").exists() and (sc_d / "kfsub.png").read_bytes() != raw_bytes[i]
    assert list(sc_d.glob("kf*_*.png")) == []  # 후보 glob과 충돌 없음
p._clear(sd, 0)
assert (p.scene_dir(sd, 0) / "keyframe.png").exists() and (p.scene_dir(sd, 0) / "kfsub.png").exists() and not (p.scene_dir(sd, 0) / "clip.mp4").exists()

print("ok")
