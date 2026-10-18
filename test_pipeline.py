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

# 입력 수정: 바뀐 항목에 따라 그 단계부터 다시 하도록 결과를 지우고, 이전 완성 영상은 남긴다
d = Path(tempfile.mkdtemp())
for f in ("vocals.wav", "align.json", "lyrics.ass", "final.mp4"):
    (d / f).write_text("x")
(d / "scenes/000").mkdir(parents=True)
p._save(d / "manifest.json", {"scenes": [{"id": 0, "start": 0, "end": 4, "description": "a", "keyframe_prompt": "b"}]})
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

# 실행 잠금: 누가 쥐고 있으면 실행 중이고 두 번째 잠금은 실패, 놓으면 실행 중 아님
d = Path(tempfile.mkdtemp())
assert not p.running(d)
fd = p._lock(d)
assert p.running(d) and p._lock(d) is None
os.close(fd)
assert not p.running(d)

print("ok")
