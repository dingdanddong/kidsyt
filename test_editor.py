"""편집기(editor.py)와 그 결과를 쓰는 파이프라인 부분 확인. 모델 없이 돈다. 실행: .venv/bin/python test_editor.py"""

import contextlib
import io
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

import editor
import pipeline as p

p.UPSCALE = False  # 작은 시험 클립이라 확대 모델(Real-ESRGAN)은 끈다 (확대는 test_quality.py)

p.CALIB_LOG = Path(tempfile.mkdtemp()) / "calibration.jsonl"  # 보정 기록·기준값은 시험용 폴더에 (진짜 기록을 더럽히지 않게)
p.THRESHOLDS = p.CALIB_LOG.with_name("thresholds.json")

d = Path(tempfile.mkdtemp())
(d / "characters/2d").mkdir(parents=True)
for k in (1, 2):
    Image.new("RGB", (16, 16), "orange").save(d / f"characters/{k}.png")
    shutil.copy(d / f"characters/{k}.png", d / f"characters/2d/{k}.png")
    (d / f"characters/{k}.txt").write_text("캐릭터")
(d / "scenario.txt").write_text("공룡 나라")
times = [0, 3.5, 7.2, 10.8, 14.0, 17.6, 21.0]
sc = [{"id": i, "start": times[i], "end": times[i + 1], "lyrics": f"가사 {i}", "shot": i in (0, 2, 4), "cast": [1],
       "location": 1, "background": "a jungle", "description": f"장면 {i}", "keyframe_prompt": f"pose {i}",
       "motion_prompt": f"move {i}", "keyframe_cast": ["x"]} for i in range(6)]
p._save(d / "manifest.json", {"story": {"characters": ["the puppy", "the T-rex"]}, "scenes": sc})


def fill():
    for i in range(6):
        sd = p.scene_dir(d, i)
        sd.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 18), (40 * i, 100, 200)).save(sd / "keyframe.png")
        (sd / "clip.mp4").write_text("x")


def scenes():
    return p._load(d / "manifest.json")["scenes"]


def tiny(suffix=".mov", hdr=False, fps=30, duration=1):
    """올릴 영상 (작은 테스트 영상, 소리 포함). hdr: 아이폰 HDR처럼 BT.2020 PQ 표시"""
    out = Path(tempfile.mkdtemp()) / f"v{suffix}"
    # 출력 옵션(-color_trc 등)은 이 ffmpeg에서 원색·전달 함수가 파일에 안 남아 프레임에 붙인다
    tags = ["-vf", "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc"] if hdr else []
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=66x40:rate={fps}:duration={duration}",
                    "-f", "lavfi", "-i", f"sine=duration={duration}", "-c:v", "libx264", "-pix_fmt", "yuv420p", *tags, "-shortest",
                    str(out)], check=True)
    return out.read_bytes()


def probe(f):
    """스트림마다 (종류, 정보 줄). Mac 설치에는 ffprobe가 없어 ffmpeg가 찍는 정보를 읽는다."""
    err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(f)], capture_output=True, text=True).stderr
    return re.findall(r"Stream #\S+: (\w+): (.*)", err)


fill()
# 경계 옮기기: 앞뒤 씬이 MIN_SLOT보다 짧아지지 않게, 같은 자리면 기록도 남기지 않는다
assert editor.move_bound(d, 1, 4.0) == 4.0 and scenes()[0]["end"] == scenes()[1]["start"] == 4.0
assert editor.move_bound(d, 1, 0.2) == editor.MIN_SLOT and editor.move_bound(d, 1, 9.0) == 7.2 - editor.MIN_SLOT
for bad in (0, 6):
    try:
        editor.move_bound(d, bad, 1.0)
        raise AssertionError("첫 씬 앞·끝에는 경계가 없다")
    except ValueError:
        pass
# 되돌리기: 한 번에 하나씩
editor.undo(d)
editor.undo(d)
assert scenes()[1]["start"] == 4.0
editor.undo(d)
assert scenes()[1]["start"] == 3.5 and not editor.can_undo(d)

# 순서 바꾸기·복사해 붙이기: 자리(시간)는 그대로, 들어가는 영상만. 제자리로 돌아오면 표시가 없어진다
editor.swap(d, 0, 2)
assert [s.get("source") for s in scenes()][:3] == [{"scene": 2}, None, {"scene": 0}]
editor.swap(d, 2, 0)
assert all("source" not in s for s in scenes())
assert editor.paste(d, (1, 2), 4) == [4, 5] and scenes()[4]["source"] == {"scene": 1} and scenes()[5]["source"] == {"scene": 2}
assert editor.paste(d, (0, 2), 5) == [5] and scenes()[5]["source"] == {"scene": 0}  # 끝을 넘는 것은 버린다
assert p.clip_source(d, scenes()[4]) == ("scenes/001/clip.mp4", 0.0) and p.clip_source(d, scenes()[1]) == ("scenes/001/clip.mp4", 0.0)
# 내 영상: 구간 첫 자리부터 이어지는 시점으로
# 올릴 때 확인·바꾸기: 영상이 아니면 막고(편집 상태 그대로), 영상이면 24fps H.264 BT.709, 소리 없이, 짝수 크기로
before = p._load(d / "manifest.json")
try:
    editor.put_video(d, 2, 3, b"video", ".MOV")
    raise AssertionError("영상이 아닌 파일은 막는다")
except ValueError as e:
    assert "영상을 읽을 수 없습니다" in str(e)
assert p._load(d / "manifest.json") == before and not list(editor.edits_dir(d).glob("up_*"))
f = editor.put_video(d, 2, 3, tiny(".mov"), ".MOV")
assert f.suffix == ".mp4" and [x.name for x in editor.edits_dir(d).glob("up_*")] == [f.name]  # 원본은 지운다
st = probe(f)
assert [k for k, _ in st] == ["Video"] and st[0][1].startswith("h264") and f" {p.FPS} fps" in st[0][1], st
assert "yuv420p(tv, bt709" in st[0][1] and " 66x40" in st[0][1], st
# 아이폰 HDR(PQ·BT.2020) 영상은 SDR(BT.709)로 톤 매핑한다
hdr_in = Path(tempfile.mkdtemp()) / "hdr.mov"
hdr_in.write_bytes(tiny(".mov", hdr=True))
assert editor.normalize_video(hdr_in, hdr_in.with_name("sdr.mp4")) is True
st = probe(hdr_in.with_name("sdr.mp4"))[0][1]
assert re.search(r"\(tv, bt709[,)]", st), st  # 행렬·원색·전달 함수가 모두 bt709면 하나로 찍힌다 (다르면 bt709/bt2020/... 처럼)
sdr_in = hdr_in.with_name("plain.mp4")
sdr_in.write_bytes(tiny(".mp4"))
assert editor.normalize_video(sdr_in, sdr_in.with_name("plain_out.mp4")) is False
assert scenes()[2]["source"] == {"file": f"edits/{f.name}", "offset": 0.0} and scenes()[3]["source"]["offset"] == 3.6
assert p.clip_source(d, scenes()[3]) == (f"edits/{f.name}", 3.6)
assert editor.summary(d) == (0, 4) and [x["src"] for x in editor.slots(d)] == ["", "", "내 영상", "내 영상", "씬 2 영상", "씬 1 영상"]
editor.revert(d, 2, 5)
assert all("source" not in s for s in scenes())

# 썸네일: 그 자리에 들어가는 씬의 시작 그림, 바뀌면 새로 만든다
th = editor.slots(d)
assert th[0]["thumb"] and Image.open(th[0]["thumb"]).size[0] <= editor.THUMB_W
editor.swap(d, 0, 3)
th2 = editor.slots(d)
assert abs(Image.open(th2[0]["thumb"]).getpixel((5, 5))[0] - 120) < 10 and th2[0]["thumb"] != th[0]["thumb"]  # 3번 씬 그림 (JPEG라 대략)
editor.swap(d, 0, 3)

# 메모: 저장(대기) → 겹치면 바꾸기 → 재생성할 때 반영
buf = io.BytesIO()
Image.new("RGB", (400, 400), "navy").save(buf, "PNG")
m1 = editor.save_memo(d, 2, 3, "edit", "배경을 밤하늘로")
assert editor.memo_at(d, 3)[0] == m1 and editor.memo_at(d, 4) is None
# 씬 0~4를 고르면 첫 씬(0)에 없는 씬 2~3 메모도 찾는다: 새 메모를 저장하면 지워지니 화면에 보여 준다 (계획서 2-5)
assert editor.memo_at(d, 0) is None and [k for k, _ in editor.memos_in(d, 0, 4)] == [m1] and not editor.memos_in(d, 4, 4)
m2 = editor.save_memo(d, 3, 3, "new", "강아지가 별을 본다", start=buf.getvalue(), end=buf.getvalue())
assert set(editor.pending(d)) == {m2}  # 겹친 앞 메모는 바뀌었다
mm = editor.pending(d)[m2]
assert Image.open(d / mm["start"]).size == (p.W, p.H) and mm["end"]  # 시작·끝 그림은 생성 해상도 16:9로 잘라 둔다
for bad in (("edit", "  "), ("x", "글")):
    try:
        editor.save_memo(d, 0, 0, *bad)
        raise AssertionError("빈 프롬프트·틀린 방식은 안 된다")
    except ValueError:
        pass
editor.delete_memo(d, m2)
assert not editor.pending(d)
# 메모 이유(캐릭터 깨짐·움직임 적음 등)를 고르면 재생성할 때 지우는 원래 영상의 검수 점수를 '나쁨'으로 남긴다 (기준값 자동 보정)
m3 = editor.save_memo(d, 2, 3, "edit", "배경을 밤하늘로", reasons=["still", "x"])  # 지금 장면 고치기 (2·3번 씬, 3번은 2번의 이어지는 씬)
assert editor.pending(d)[m3]["reasons"] == ["still"]
m4 = editor.save_memo(d, 5, 5, "new", "모두 손을 흔든다", start=buf.getvalue(), end=buf.getvalue(), keep_bg=True)
for k, mo in ((2, 0.4), (5, 3.0)):
    p._save(p.scene_dir(d, k) / "qa.json", {"selected": "c0_0.mp4"})
    p._save(p.scene_dir(d, k) / "scores.json", {"c0_0.mp4": {"dino": 0.6, "motion": mo, "chars": {"1": 0.7, "2": 0.5}}})
editor.paste(d, (0, 0), 3)  # 메모 구간에 넣은 영상 표시는 재생성할 때 지운다
assert editor.summary(d) == (2, 1)
assert editor.apply_memos(d) == 2 and editor.apply_memos(d) == 0
bad = [json.loads(x) for x in p.CALIB_LOG.read_text().splitlines()]
# 2번 씬만 (3번은 바꿔 넣은 영상, 5번 메모는 이유 없음)
assert [(r["label"], r["scene"], r["reasons"], r["motion"], r["char_min"]) for r in bad] == [("bad", 2, ["still"], 0.4, 0.5)]
s = scenes()
assert [x["shot"] for x in s] == [True, False, True, False, True, True]
assert s[2]["memo"]["id"] == m3 and s[2]["memo"]["mode"] == "edit" and s[2]["memo"]["keyframe"] == "pose 2"
assert s[2]["memo"]["base"] and (d / s[2]["memo"]["base"]).exists()  # 고쳐 그릴 바탕 (지우기 전 시작 그림)
assert s[3]["memo_id"] == m3 and "memo" not in s[3] and "source" not in s[3]
assert s[5]["memo"]["keep_bg"] and not s[2]["memo"]["keep_bg"]  # 배경 유지는 기획·키프레임 단계까지 넘어간다
assert not any(k in s[2] for k in ("keyframe_prompt", "motion_prompt", "keyframe_cast"))
assert not p.scene_dir(d, 2).exists() and not p.scene_dir(d, 3).exists() and (p.scene_dir(d, 4) / "clip.mp4").exists()
assert s[5]["start_override"] and s[5]["end_override"] and s[5]["memo"]["base"] is None  # 시작 그림이 있으면 바탕이 필요 없다
assert {v["state"] for v in p._load(d / "manifest.json")["memos"].values()} == {"applied"} and not editor.can_undo(d)
# 끝 그림: 구간 마지막 씬 영상이 그 그림에서 끝난다
assert p.end_image(d, s[5], s) == d / s[5]["end_override"]

# 기획: 메모를 영어 프롬프트로 (구간 씬 수만큼, 첫 씬은 고치기 지시). 배경을 바꾸면 구간 배경 문장도
asked = []


class Resp:
    def __init__(self, data):
        self.message = type("M", (), {"content": json.dumps(data)})


def chat(model, messages, format, **kw):
    asked.append(messages[0]["content"])
    if "scenes" in format["properties"] and "background" in format["properties"]:
        n = 2 if "씬 2개" in messages[0]["content"] else 1
        if len(asked) == 1:  # 처음에는 수가 틀린 답 → 다시 묻는다
            return Resp({"background": "", "scenes": [{"keyframe_prompt": "a", "motion_prompt": "b"}] * (n + 1)})
        return Resp({"background": "a starry night meadow" if n == 2 else "",
                     "scenes": [{"keyframe_prompt": f"kf{i}", "motion_prompt": f"mo{i}"} for i in range(n)]})
    if "prompt" in format["properties"]:
        return Resp({"prompt": "translated"})
    return Resp({k: "x" for k in format["required"]})


p.ollama.chat, real_unload = chat, p.unload
p.unload = lambda model: None
with contextlib.redirect_stdout(io.StringIO()):
    p.plan(d)
s = scenes()
assert [s[i]["keyframe_prompt"] for i in (2, 3, 5)] == ["kf0", "kf1", "kf0"] and s[3]["motion_prompt"] == "mo1"
assert s[2]["background"] == s[3]["background"] == "a starry night meadow" and s[5]["background"] == "a jungle"
assert s[2]["memo"]["planned"] and s[2]["description"] == "(메모) 배경을 밤하늘로"
memo_q = next(q for q in asked if "메모 방식" in q)  # 그 전에 대표 동작이 없는 콘티라 대표 동작을 먼저 정한다
assert "지금 화면 고치기" in memo_q and "배경을 밤하늘로" in memo_q and "장면 2" in memo_q
assert any("모두 손을 흔든다 (배경·장소는 지금 그대로 둔다)" in q for q in asked)
assert "안무가" in asked[0] and p._load(d / "manifest.json")["story"]["moves"]
n_asked = len(asked)
with contextlib.redirect_stdout(io.StringIO()):
    p.plan(d)  # 다 반영한 메모는 다시 묻지 않는다
assert len(asked) == n_asked
# 키프레임 프롬프트: 고치기는 원래 시작 그림을 고치라는 지시, 새 장면은 보통 키프레임 문장
assert p.memo_text(s[2]).startswith("Edit <ref_image_0>. kf0") and "Keep everything else" in p.memo_text(s[2])
assert p.memo_text(s[5]) == p.keyframe_text(s[5])

# 키프레임: 메모 시작 그림은 그대로 쓰고, 고치기는 원래 시작 그림(base)을 첫 참조로 다시 그린다
calls, real = [], (p._keyframe, p.comfy_free)


def fake_keyframe(proj, s, chars, names, bg, lock=None, prev=None, close=False):
    calls.append((s["id"], prev and prev.name, bg))
    Image.new("RGB", (8, 8)).save(p.start_image(proj, s))


p._keyframe, p.comfy_free = fake_keyframe, lambda: None
p.keyframes(d)
p._keyframe, p.comfy_free = real
assert calls == [(2, Path(s[2]["memo"]["base"]).name, None), (3, "keyframe.png", None)], calls  # 5번은 시작 그림 그대로
assert (p.scene_dir(d, 5) / "keyframe.png").read_bytes() == (d / s[5]["start_override"]).read_bytes()
assert p._load(p.scene_dir(d, 5) / "kf_qa.json")["selected"] == "memo"

# 미리보기·최종: manifest보다 나중에 만든 것만 지금 편집을 담은 것
(d / "song.wav").write_text("x")
p._save(d / "align.json", {"lines": []})
p.set_setting(d, "bgm", "off")  # 배경음악 깔기는 test_quality에서 시험한다
(d / "preview.mp4").write_text("x")
assert p.fresh(d, p.PREVIEW) and not p.fresh(d, p.FINAL)
import os, time  # noqa: E401
os.utime(d / "preview.mp4", (time.time() - 100, time.time() - 100))
assert not p.fresh(d, p.PREVIEW)
# 최종 생성: 영상이 없는 자리가 있으면 거절, 다 있으면 1080p 합성만
try:
    p.run(d, "final")
    raise AssertionError("영상이 없는 씬이 있으면 최종 생성을 하지 않는다")
except RuntimeError as e:
    assert "3, 4, 6" in str(e) or "[3, 4, 6]" in str(e), e
fill()
got, real_compose = [], p.compose
p.compose = lambda proj, q=None: got.append(q)
with contextlib.redirect_stdout(io.StringIO()):
    p.run(d, "final")
p.compose = real_compose
assert got == [p.FINAL]
# 합성: 바꿔 넣은 영상은 그 시점부터(-ss), 자리 길이에 맞춘다 (짧은 영상은 EOF 이후 탐색이 되지 않게 마지막 프레임으로 제한)
editor.put_video(d, 4, 5, tiny(".mp4", duration=5))
args, real_ff = [], p._ffmpeg
p._ffmpeg = lambda *a, **kw: (args.append(a), (d / a[-1]).write_text("x"))
p.compose(d)
a = list(args[-1])
up = [i for i, x in enumerate(a) if str(x).startswith("edits/up_")]
assert len(up) == 2 and a[up[0] - 1] == "-i" and a[up[1] - 3:up[1]] == ["-ss", "3.600", "-i"], a[up[1] - 3:up[1] + 1]
assert p.fresh(d, p.PREVIEW)

editor.put_video(d, 4, 5, tiny(".mp4", duration=1))
p.compose(d)
p._ffmpeg = real_ff
a2 = list(args[-1])
up2 = [i for i, x in enumerate(a2) if str(x).startswith("edits/up_")]
assert a2[up2[1] - 3:up2[1]] == ["-ss", "0.900", "-i"], a2[up2[1] - 3:up2[1] + 1]
assert editor.thumb(d, scenes()[5]) is not None

p._save(p.scene_dir(d, 0) / "kf_qa.json", {"fallback": "미달", "fix_guide_ko": "손가락 보정"})
p._save(p.scene_dir(d, 1) / "qa.json", {"fallback": "대체", "fast": "빠름", "selected": "c0_0.mp4"})
assert editor.risk_summary(d) == [(1, ["키프레임 미달 (손가락 보정)"]), (2, ["영상 대체(기준 미달)", "동작 빠름"])]

# 패키징된 final.mp4(인트로·표지 포함) 재생 시 타임라인 오프셋 보정
import editor_page, timeline
pkg_d = Path(tempfile.mkdtemp())
(pkg_d / "fx/final_pkg").mkdir(parents=True)
(pkg_d / "final.mp4").write_bytes(tiny(".mp4", duration=10))
(pkg_d / "fx/final_pkg/intro_1080p.mp4").write_bytes(tiny(".mp4", duration=2))
(pkg_d / "fx/final_pkg/cover_1080p.mp4").write_bytes(tiny(".mp4", duration=3))
assert abs(editor_page._video_offset(pkg_d, pkg_d / "final.mp4", [{"end": 5.0}]) - 5.0) < 0.2
assert editor_page._video_offset(pkg_d, pkg_d / "preview.mp4", [{"end": 5.0}]) == 0.0
assert "const offset = data.offset || 0;" in timeline.JS
print("ok")
