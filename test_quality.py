"""품질 개선 묶음 확인: 효과음, 같은 배경 색 맞추기, 자막 시간 고치기, 검수 기준 자동 보정, 검수 VLM 고르기, 영상 후보정(키프레임에 맞추기).
모델 없이 돈다 (ffmpeg만). 실행: .venv/bin/python test_quality.py"""

import json
import subprocess
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import pipeline as p

p.UPSCALE = False  # 작은 시험 클립이라 확대 모델(Real-ESRGAN)은 끈다 (확대는 test_quality.py)

p.CALIB_LOG = Path(tempfile.mkdtemp()) / "calibration.jsonl"  # 보정 기록·기준값은 시험용 폴더에 (진짜 기록을 더럽히지 않게)
p.THRESHOLDS = p.CALIB_LOG.with_name("thresholds.json")

import calibrate  # noqa: E402
import editor  # noqa: E402
import grade  # noqa: E402
import overlays  # noqa: E402
import sfx  # noqa: E402

# ── 효과음 ──────────────────────────────────────────────────────
# 소리는 코드로 만든다: 이름마다 짧은 소리, -1~1 (0.9로 맞춤)
for name in sfx.NAMES:
    y = sfx.synth(name)
    assert y.dtype == np.float32 and 0.05 * sfx.SR < len(y) < sfx.SR and abs(np.abs(y).max() - 0.9) < 1e-3, name
assert set(sfx.EFFECT_SFX.values()) | set(sfx.TRANS_SFX.values()) <= set(sfx.NAMES) | {None}
assert set(sfx.EFFECT_SFX) == set(overlays.EFFECTS) - {"none"} and set(sfx.TRANS_SFX) == set(overlays.TRANSITIONS) - {"cut"}
try:
    sfx.synth("없는 소리")
    raise AssertionError("모르는 이름")
except ValueError:
    pass
# 그래픽 시간표: 전환이 있으면 글자·효과가 그만큼 늦게 나온다. 글자 덩어리는 차례로
tm = overlays.timing({"frames": 96, "fps": 24, "text": "3/2/1", "effect": "hearts", "trans_in": "iris", "trans_out": "flash"})
assert tm["a"] == overlays.TRANS_SEC / 2 + 0.05 and [t for _, t in tm["tokens"]] == ["3", "2", "1"]
assert tm["tokens"][0][0] == tm["a"] and tm["tokens"][1][0] < tm["tokens"][2][0] < 4 - overlays.TRANS_SEC / 2
assert overlays.timing({"frames": 48, "fps": 24, "effect": "boom", "trans_in": "x"}) == {
    "a": 0.05, "tokens": [], "trans_in": "cut", "trans_out": "cut", "effect": "none"}
# 효과음 시각: 타이틀 '반짝', 전환은 컷보다 0.15초 먼저, 효과는 나타날 때, 글자 덩어리마다 '뿅'
ev = sfx.events([(0.0, overlays.timing({"frames": 96, "fps": 24, "trans_in": "iris"})), (4.0, tm)], title=True)
assert ev[0] == (0.0, "whoosh") and (0.1, "chime") in ev and (3.85, "whoosh") in ev and (4.0 + tm["a"], "pop") in ev
assert (4.0 + tm["a"], "pop") in ev and sum(1 for _, n in ev if n == "pop") == 4 and ev == sorted(ev)  # 하트(뿅) + 글자 3
assert sfx.events([(1.0, overlays.timing({"frames": 24, "fps": 24}))]) == []
# 겹치는 전환: 밀어내기는 '슝', 겹쳐 바뀜·까맣게는 조용히
assert sfx.events([(2.0, overlays.timing({"frames": 24, "fps": 24, "trans_in": "push_up"}))]) == [(1.85, "whoosh")]
assert all(sfx.events([(2.0, overlays.timing({"frames": 24, "fps": 24, "trans_in": t}))]) == [] for t in ("fade", "fadeblack"))
# 트랙: 노래 길이, 스테레오 16비트. 크기 설정만큼 작게
dd = Path(tempfile.mkdtemp())
peaks = {}
for lv in ("small", "big"):
    sfx.render([(0.5, "ding"), (2.9, "pop")], 3.0, dd / f"{lv}.wav", sfx.LEVELS[lv])
    with wave.open(str(dd / f"{lv}.wav")) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (2, 2, sfx.SR, 3 * sfx.SR)
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    peaks[lv] = np.abs(pcm).max()
    assert np.abs(pcm[:int(0.5 * sfx.SR) * 2]).max() == 0  # 첫 소리 전에는 조용
assert abs(20 * np.log10(peaks["big"] / peaks["small"]) - (sfx.LEVELS["big"] - sfx.LEVELS["small"])) < 0.5
# assets/sfx/<이름>.wav를 넣으면 그 소리를 쓴다
real_assets, sfx.ASSETS = sfx.ASSETS, dd / "assets"
sfx.ASSETS.mkdir()
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.25:sample_rate=22050",
                str(sfx.ASSETS / "pop.wav")], check=True)
y = sfx.load("pop")
assert abs(len(y) - sfx.SR // 4) < 200 and abs(np.abs(y).max() - 0.9) < 1e-3 and len(sfx.load("ding")) == len(sfx.synth("ding"))
sfx.ASSETS = real_assets

# 합성용 효과음 트랙: 설정이 꺼짐이면 없음, 같은 내용이면 다시 만들지 않는다
d = Path(tempfile.mkdtemp())
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=8,volume=-20dB",
                str(d / "song.wav")], check=True)
sc = [{"id": 0, "start": 0.0, "end": 4.0}, {"id": 1, "start": 4.0, "end": 8.0}]
specs = [None, {"frames": 96, "fps": 24, "effect": "stars"}]
f = p.sfx_track(d, sc, specs, None, d / "fx/720p")
assert f.name.startswith("sfx_") and f.exists()
mt = f.stat().st_mtime_ns
assert p.sfx_track(d, sc, specs, None, d / "fx/720p") == f and f.stat().st_mtime_ns == mt
p.set_setting(d, "sfx", "big")
assert p.sfx_track(d, sc, specs, None, d / "fx/720p") != f  # 크기가 바뀌면 새 파일
p.set_setting(d, "sfx", "off")
assert p.sfx_track(d, sc, specs, None, d / "fx/720p") is None
p.set_setting(d, "sfx", "normal")
assert p.sfx_track(d, sc, [None, None], None, d / "fx/720p") is None  # 그래픽이 없으면 효과음도 없다
# 크기는 노래 대비: 노래가 기준(-14 LUFS)보다 6dB 작으면 효과음도 6dB 작게 (SFX_FOLLOW 범위 안), 못 재면 그대로


def peak(f):
    with wave.open(str(f)) as w:
        return np.abs(np.frombuffer(w.readframes(w.getnframes()), np.int16)).max()


real_loud = p.measure_loudness
assert float(real_loud(d, ["-i", "song.wav"], "[0:a]anull")["input_i"]) < -20  # 실제로 잰다
pk = {}
for lufs in ("-14.0", "-20.0", "-60.0", None, "-inf", "x"):
    p.measure_loudness = lambda proj, ins, chain, v=lufs: v and {"input_i": v}
    pk[lufs] = peak(p.sfx_track(d, sc, specs, None, d / "fx/720p"))
p.measure_loudness = real_loud
db = lambda a, b: 20 * np.log10(pk[a] / pk[b])  # noqa: E731
assert abs(db("-20.0", "-14.0") + 6) < 0.2 and abs(db("-60.0", "-14.0") - p.SFX_FOLLOW[0]) < 0.2
assert pk[None] == pk["-14.0"] and pk["-inf"] == pk["-60.0"]  # 못 재면 그대로, 무음이면 가장 작게
assert pk["x"] == pk["-14.0"]

# ── 같은 배경 컷 색·밝기 맞추기 ───────────────────────────────────
stats = {0: [100, 100, 100, 20, 20, 20], 1: [130, 100, 70, 30, 20, 10], 2: [100, 100, 100, 20, 20, 20],
         3: [10, 10, 10, 5, 5, 5], 4: [200, 200, 200, 40, 40, 40], 5: [10, 200, 10, 40, 40, 40]}
real_cc = p.clip_color
p.clip_color = lambda proj, s: stats[s["id"]]
sc = [{"id": 0, "background": "숲"}, {"id": 1, "background": "숲"}, {"id": 2, "background": "숲"},
      {"id": 3, "background": "바다"},  # 그 배경에 혼자: 그대로
      {"id": 4, "background": "숲", "source": {"scene": 1}},  # 바꿔 넣은 영상: 그대로
      {"id": 5}]  # 배경 문장 없음: 그대로
assert p.COLOR_STRENGTH == 0 and p.color_fixes(d, sc) == {}  # 기본은 꺼 둠 (컷 경계 색 차이는 키프레임끼리 내용 차이)
real_strength, p.COLOR_STRENGTH = p.COLOR_STRENGTH, 0.7  # 켰을 때 계산은 그대로 확인한다
fx = p.color_fixes(d, sc)
assert set(fx) == {1}, fx  # 0·2는 가운뎃값 그대로
(gr, orr), (gg, og), (gb, ob) = fx[1]
assert gr < 1 < gb and abs(gg - 1) < 0.01  # 빨강은 퍼짐이 크니 줄이고 파랑은 늘린다 (COLOR_GAIN 안)
for g, o, m, s, med in ((gr, orr, 130, 30, 100), (gb, ob, 70, 10, 100)):
    assert p.COLOR_GAIN[0] <= 1 + (g - 1) / p.COLOR_STRENGTH <= p.COLOR_GAIN[1] + 1e-6
    assert abs(g * m + o - m) <= p.COLOR_SHIFT + 1e-6 and (g * m + o - m) * (med - m) > 0  # 가운뎃값 쪽으로, 최대 COLOR_SHIFT
lut = p._lut(fx[1])
assert lut.startswith("lutrgb=r='clip(val*") and lut.endswith("',") and ":g='clip(val*" in lut and ",0,255)'" in lut
p.clip_color = real_cc
p.COLOR_STRENGTH = real_strength
# 실제 영상의 색 통계: 작게 줄인 프레임 평균·표준편차, 영상이 바뀌지 않으면 color.json 값
sd = p.scene_dir(d, 0)
sd.mkdir(parents=True)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0xC83232:size=128x72:rate=24:duration=1",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(sd / "clip.mp4")], check=True)
st = p.clip_color(d, {"id": 0})
assert abs(st[0] - 200) < 8 and abs(st[1] - 50) < 8 and max(st[3:]) < 3 and p._load(sd / "color.json")["stats"] == st
real_frames, p._frames = p._frames, None  # 다시 읽지 않는다
assert p.clip_color(d, {"id": 0}) == st and p.clip_color(d, {"id": 9}) is None
p._frames = real_frames

# ── 자막 시간 고치기 ─────────────────────────────────────────────
d = Path(tempfile.mkdtemp())
chars = lambda a, b: [{"char": "가", "start": a, "end": (a + b) / 2}, {"char": "나", "start": (a + b) / 2, "end": b}]  # noqa: E731
p._save(d / "align.json", {"lines": [{"text": "가나", "start": 1.0, "end": 2.0, "chars": chars(1.0, 2.0)},
                                     {"text": "다라", "start": 3.0, "end": 4.0, "chars": chars(3.0, 4.0)},
                                     {"text": "마바", "start": 6.0, "end": 7.0, "chars": chars(6.0, 7.0)}]})
p._save(d / "manifest.json", {"scenes": [{"id": 0, "start": 0.0, "end": 4.0}, {"id": 1, "start": 4.0, "end": 9.0}]})
assert [(x["start"], x["end"], x["edited"]) for x in p.subtitle_lines(d)] == [(1.0, 2.0, False), (3.0, 4.0, False), (6.0, 7.0, False)]
# 앞뒤 줄과 겹치지 않게, 최소 0.3초
assert editor.set_lyric_time(d, 1, 2.5, 5.0) == (2.5, 5.0)
assert editor.set_lyric_time(d, 1, 1.5, 9.0) == (2.0, 6.0)  # 앞 줄 끝(2.0)~뒷 줄 시작(6.0)
assert editor.set_lyric_time(d, 1, 5.9, 5.9) == (5.7, 6.0)  # 뒤가 막히면 시작을 당겨 0.3초
assert editor.set_lyric_time(d, 2, 6.5, 20.0) == (6.5, 9.0)  # 마지막 줄은 노래 끝까지
for bad in (-1, 3):
    try:
        editor.set_lyric_time(d, bad, 1, 2)
        raise AssertionError("없는 줄")
    except ValueError:
        pass
lines = p.subtitle_lines(d)
assert [x["edited"] for x in lines] == [False, True, True] and (lines[1]["start"], lines[1]["end"]) == (5.7, 6.0)
# 고친 시간은 자막 파일에, 글자 시간(노래방 효과)도 같은 비율로
ln = p._retime(p._load(d / "align.json")["lines"][1], 5.0, 7.0)
assert [(c["start"], c["end"]) for c in ln["chars"]] == [(5.0, 6.0), (6.0, 7.0)] and ln["text"] == "다라"
editor.reset_lyric_time(d, 1)
editor.set_lyric_time(d, 1, 2.5, 5.0)
p.write_ass(d)
ass = (d / "lyrics.ass").read_text()
assert f"{p._ass_time(2.5 - p.SUB_LEAD_SEC)}" in ass and "다라" in ass
editor.reset_lyric_time(d, 1)
assert not p.subtitle_lines(d)[1]["edited"] and editor.can_undo(d)
editor.undo(d)
assert p.subtitle_lines(d)[1]["start"] == 2.5  # 되돌리기
# 앞뒤 줄 간격이 0.3초보다 짧으면 그 사이를 다 쓴다 (시작이 앞 줄 끝보다 앞으로 가면 자막이 겹쳤다. 계획서 2-5)
d2 = Path(tempfile.mkdtemp())
p._save(d2 / "align.json", {"lines": [{"text": "가나", "start": 1.0, "end": 2.0, "chars": chars(1.0, 2.0)},
                                      {"text": "다라", "start": 2.0, "end": 2.1, "chars": chars(2.0, 2.1)},
                                      {"text": "마바", "start": 2.15, "end": 3.0, "chars": chars(2.15, 3.0)}]})
p._save(d2 / "manifest.json", {"scenes": [{"id": 0, "start": 0.0, "end": 4.0}]})
assert editor.set_lyric_time(d2, 1, 1.0, 3.0) == (2.0, 2.15), editor.set_lyric_time(d2, 1, 1.0, 3.0)

# ── 검수 기준 자동 보정 ──────────────────────────────────────────
assert calibrate.suggest([0.5, 1.0, 1.2], [3.0, 4.0, 5.0, 6.0, 2.8]) == (2.04, "잘 나뉩니다")  # 나쁨 80%(1.12)와 좋음 20%(2.96) 가운데
v, note = calibrate.suggest([1.0, 2.0, 3.0], [1.5, 2.5, 4.0, 5.0, 6.0])
assert v == 2.6 and "겹칩니다" in note and "40%" in note  # 겹치면 나쁨 대부분을 거르는 값. 좋음 5개 중 둘(1.5, 2.5)이 떨어진다
assert calibrate.suggest([1, 2], [3] * 9)[0] is None and "2/3" in calibrate.suggest([1, 2], [3] * 9)[1]
assert calibrate.suggest([1, 2, 3], [5] * 4)[0] is None
# 기록: 같은 영상의 같은 판정은 하나로. 나쁨은 그 기준의 메모 이유가 있을 때만 센다
rows = ([{"label": "bad", "kind": "scene", "project": "a", "scene": k, "clip": "c", "mtime": 1, "reasons": ["still"], "motion": 0.3 * k,
          "char_min": 0.9} for k in range(4)] +
        [{"label": "bad", "kind": "scene", "project": "a", "scene": 9 + k, "clip": "c", "mtime": 1, "reasons": ["broken"], "motion": 5.0,
          "char_min": 0.3 + 0.05 * k, "dino": 0.2, "kf_sim": None} for k in range(4)] +
        [{"label": "good", "kind": "scene", "project": "b", "scene": k, "clip": "c", "mtime": 1, "motion": 3.0 + k,
          "char_min": 0.8, "dino": 0.6} for k in range(6)])
p.log_samples(rows + rows[:2])  # 같은 것 두 번
p.CALIB_LOG.write_text(p.CALIB_LOG.read_text() + "깨진 줄\n")
assert len(calibrate.samples()) == len(rows)
sg = {x["name"]: x for x in calibrate.suggestions()}
assert set(sg) == {m[0] for m in calibrate.METRICS} and set(sg) <= set(p.TUNABLE)
# '움직임 적음' 기록(char_min 0.9)은 캐릭터 기준에 세지 않는다
assert (sg["CHAR_SIM_MIN"]["n_bad"], sg["CHAR_SIM_MIN"]["n_good"], sg["CHAR_SIM_MIN"]["current"]) == (4, 6, p.CHAR_SIM_MIN)
assert 0.45 < sg["CHAR_SIM_MIN"]["value"] < 0.8
assert sg["CUT_CHAR_SIM_MIN"]["value"] is None and sg["CUT_CHAR_SIM_MIN"]["n_bad"] == 0  # 키프레임 점수 기록이 없다
# 편집기 '정지' 표시: 정지 기준 없음 (영상 검수와 같게, TALE_MOTION_MIN). 검수 미달로 정지 화면을 넣은 씬만 표시
d_mo = Path(tempfile.mkdtemp())
p._save(d_mo / "manifest.json", {"mode": "tale", "scenes": [{"id": 0, "start": 0.0, "end": 3.0, "shot": True}]})
real_mo, p.scene_motion = p.scene_motion, (lambda proj, s: 1.9)
assert not editor.slots(d_mo)[0]["still"] and not editor.slots(d_mo)[0]["fast"]
p.scene_dir(d_mo, 0).mkdir(parents=True)
p._save(p.scene_dir(d_mo, 0) / "qa.json", {"fallback": "후보 2개 모두 기준 미달 → 시작 프레임 줌인·줌아웃으로 대체"})
assert editor.slots(d_mo)[0]["still"]  # 검수 미달로 정지 화면을 넣은 씬은 표시 (메모로 다시 만들 곳)
(p.scene_dir(d_mo, 0) / "qa.json").unlink()
# 적용: thresholds.json에 쓰고 다음 실행(가져올 때)부터. 고칠 수 있는 이름만
# 편집기 '빠름' 표시는 적용한 보정값을 바로 쓴다 (화면 프로세스의 p 값은 시작할 때 읽은 것. 계획서 3-2)
calibrate.apply({"MOTION_MAX": 1.8, "DINO_MIN": None, "SCENE_MAX": 9})
assert calibrate.overrides() == {"MOTION_MAX": 1.8}
# 화면 '지금' 값은 다음 실행에 쓸 값 (화면 프로세스의 pipeline 값은 시작할 때 읽은 그대로라 쓰지 않는다)
assert calibrate.current("MOTION_MAX") == 1.8 and p.MOTION_MAX == p.DEFAULTS["MOTION_MAX"] == 5.0
assert editor.slots(d_mo)[0]["fast"]  # 보정값 1.8 (p.MOTION_MAX는 아직 5.0)
p.scene_motion = real_mo
calibrate.apply({"DINO_MIN": 0.4})
assert calibrate.overrides() == {"MOTION_MAX": 1.8, "DINO_MIN": 0.4}
assert {x["name"]: x["current"] for x in calibrate.suggestions()}["DINO_MIN"] == 0.4
before = {k: getattr(p, k) for k in p.TUNABLE}
assert p.load_thresholds() == {"MOTION_MAX": 1.8, "DINO_MIN": 0.4} and p.MOTION_MAX == 1.8 and p.DINO_MIN == 0.4
bad_file = p.THRESHOLDS.with_name("bad.json")
for txt in ("{", "[1, 2]", '{"MOTION_MAX": "많이"}', '{"MOTION_MIN": 1.0}'):  # 마지막: 지운 동요 기준값
    bad_file.write_text(txt)
    assert p.load_thresholds(bad_file) == {} and p.MOTION_MAX == 1.8
for k, v in before.items():
    setattr(p, k, v)
calibrate.reset()
assert calibrate.overrides() == {} and p.load_thresholds() == {} and calibrate.current("MOTION_MAX") == 5.0
# 최종 생성: 남아 있는 씬(바꿔 넣은 영상·정지 화면 대체·영상 없음 빼고)을 좋음으로
d = Path(tempfile.mkdtemp())
p._save(d / "manifest.json", {"scenes": [{"id": k, **({"source": {"scene": 0}} if k == 1 else {})} for k in range(4)]})
for k in range(4):
    sd = p.scene_dir(d, k)
    sd.mkdir(parents=True)
    (sd / "clip.mp4").write_text("x")
    if k != 2:  # 2: 정지 화면 대체 (선정 후보 없음)
        p._save(sd / "qa.json", {"selected": "c0_1.mp4"})
    p._save(sd / "scores.json", {"c0_1.mp4": {"dino": 0.7, "motion": 4.0 + k, "chars": {"1": 0.8, "2": 0.6}}})
    p._save(sd / "kf_scores.json", {"kf0_0.png": 0.75})
    p._save(sd / "kf_qa.json", {"selected": "kf0_0.png"})
(p.scene_dir(d, 3) / "clip.mp4").unlink()
n0 = len(p.CALIB_LOG.read_text().splitlines())
assert calibrate.record_final(d) == 1
r = json.loads(p.CALIB_LOG.read_text().splitlines()[-1])
assert (r["label"], r["scene"], r["motion"], r["dino"], r["char_min"], r["kf_sim"], r["clip"]) == ("good", 0, 4.0, 0.7, 0.6, 0.75, "c0_1.mp4")
assert len(p.CALIB_LOG.read_text().splitlines()) == n0 + 1 and p.scene_metrics(d, {"id": 2}) is None

# ── 검수 VLM: 큰 모델이 있으면 그것, 없고 8B만 있으면 8B ───────────────────
real_list = p.ollama.list
for have, want in (({p.VLM_MODEL, p.VLM_FALLBACK}, p.VLM_MODEL), ({p.VLM_FALLBACK}, p.VLM_FALLBACK),
                   (set(), p.VLM_MODEL), (None, p.VLM_MODEL)):
    p._vlm_cache.clear()
    p.ollama.list = (lambda h=have: SimpleNamespace(models=[SimpleNamespace(model=x) for x in h])) if have is not None else (
        lambda: (_ for _ in ()).throw(ConnectionError()))
    assert p.vlm_model() == want, (have, p.vlm_model())
p.ollama.list = lambda: SimpleNamespace(models=[])
assert p.vlm_model() == want  # 한 번 정하면 다시 묻지 않는다
p.ollama.list = real_list
p._vlm_cache.clear()
# 무서운 표정은 미달 (키프레임 2.md 영어 프롬프트 · 영상 검수 한국어 프롬프트 모두)
assert "toddler_friendliness" in p.KF_VLM_PROMPT and "has_fatal_defect" in p.KF_VLM_PROMPT and "bared teeth/tongue" in p.KF_VLM_PROMPT
assert "아이가 무서워할" in p.VLM_PROMPT and "이빨·혀" in p.VLM_PROMPT and "화난" in p.VLM_PROMPT
# 유아 저자극 효과음(고주파 롤오프) 및 flash 전환 밝기 완화
chime = sfx.synth("chime")
spec_c = np.abs(np.fft.rfft(chime))
freq_c = np.fft.rfftfreq(len(chime), 1 / sfx.SR)
assert spec_c[freq_c > 5000].mean() < spec_c[(freq_c > 800) & (freq_c < 2000)].mean() * 0.1
flash_f = np.asarray(overlays.SceneLayer({"frames": 48, "fps": 24, "size": [64, 36], "trans_in": "flash"}).frame(0))
assert flash_f[0, 0, 3] == 255 and flash_f[0, 0, :3].max() <= 235
# 부분 클로즈업은 이빨을 보여 주려는 컷이 있어(티라노) 이빨이 보이는 것만으로는 미달이 아니다
assert "아이가 무서워할" in p.DETAIL_RULE and "이빨이면 이빨이\n보이는 것은 정상" in p.DETAIL_RULE

# ── 영상 후보정 (grade.py: 키프레임에 맞추기) ─────────────────────────
rng = np.random.default_rng(0)
px = rng.integers(0, 256, (1, 64, 64, 3), dtype=np.uint8)
assert np.abs(grade.from_lab(grade.to_lab(px)).astype(int) - px).max() <= 1  # Lab 왕복
# 키프레임(크림·하늘색 파스텔)에서 시작해 영상 모델 버릇대로 0.25초 만에 어두워지고(L −10) 진해지는(채도 1.5배) 클립
kf = np.zeros((64, 128, 3), np.uint8)
kf[:, :64], kf[:, 64:] = (235, 205, 180), (190, 220, 240)
kf_lab = grade.to_lab(kf)


def drifted(t):
    lab = kf_lab.copy()
    lab[..., 0] -= 10 * t
    lab[..., 1:] *= 1 + 0.5 * t
    return grade.from_lab(lab)


clip = np.stack([drifted(min(1.0, i / 6)) for i in range(48)])
ref = grade.stats(kf_lab)
g = grade.grade_frames(clip, ref)
Lm = lambda x: grade.to_lab(x)[..., 0].mean()  # noqa: E731
chroma = lambda x: np.hypot(*np.moveaxis(grade.to_lab(x)[..., 1:], -1, 0)).mean()  # noqa: E731
assert Lm(clip[30]) < Lm(kf) - 9 and abs(Lm(g[30]) - Lm(kf)) < 1.5, (Lm(clip[30]), Lm(g[30]), Lm(kf))  # 밝기를 되돌린다
assert chroma(clip[30]) > chroma(kf) * 1.4 and abs(chroma(g[30]) / chroma(kf) - 1) < 0.1, (chroma(g[30]), chroma(kf))  # 채도도
assert abs(Lm(g[0]) - Lm(kf)) < 3  # 첫 프레임(키프레임과 같다)은 거의 그대로
same = np.repeat(clip[30:31], 8, 0)
assert (np.diff(grade.grade_frames(same, ref).astype(int), axis=0) == 0).all()  # 같은 프레임은 같은 결과 (깜빡이지 않는다)
# 끝 그림(다음 씬 키프레임)이 있으면 목표가 시간에 따라 그쪽으로 간다
kf2 = kf_lab.copy()
kf2[..., 0] -= 10
g2 = grade.grade_frames(np.repeat(kf[None], 24, 0), ref, grade.stats(kf2))
assert abs(Lm(g2[0]) - Lm(kf)) < 2 and abs(Lm(g2[-1]) - (Lm(kf) - 10)) < 2, (Lm(g2[0]), Lm(g2[-1]), Lm(kf))
# 시작 그림이 없으면 하이라이트 어깨만 (흰색이 없는 화면은 그대로)
assert np.abs(grade.grade_frames(clip[:4]).astype(int) - clip[:4]).max() <= 1
# 어두운 쪽 맞추기: 영상이 키프레임의 갈색 선(밝기 약 35)을 거의 검정으로 짙게 만들면 키프레임 값으로 되돌린다.
# 대비만 줄이면(어두운 쪽 맞추기 없이) 한도 0.5에서 선이 키프레임보다 밝게 뜬다
kfd = np.full((48, 64, 3), 235, np.uint8); kfd[::6] = (100, 70, 50)  # 밝은 면 + 갈색 선
vid = np.repeat(np.where(kfd < 200, kfd // 6, 250).astype(np.uint8)[None], 12, 0)  # 선은 거의 검정, 면은 더 밝게
dk = grade.dark_level(grade.to_lab(kfd)[..., 0])
on = grade.dark_level(grade.to_lab(grade.grade_frames(vid, grade.stats(grade.to_lab(kfd)), dark=(dk, dk))[6])[..., 0])
off = grade.dark_level(grade.to_lab(grade.grade_frames(vid, grade.stats(grade.to_lab(kfd)))[6])[..., 0])
assert abs(on - dk) < 2 < abs(off - dk), (on, off, dk)
# 경계: 영상 어두운 쪽(od)이 knee에 붙음(위·아래) / 어두운 키프레임(kd 10) / 파스텔(kd 65). 회색 계단을 통과시켜
# NaN 없음·단조·이웃 단계 점프 3 이하(절벽 없음)·기울기 0.4 이상(눌림 없음, 검정으로 잘린 곳 빼고)·knee를 넘어도 튀지 않음
gl = grade.to_lab(np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, 1)[None])[0, :, 0]  # 회색 단계마다 밝기
curves = {}
for name, l0, kd_of in (("붙음 아래", 54.5, lambda od: od + 0.1 - grade.DARK_KNEE), ("붙음 위", 54.5, lambda od: od - 0.1 - grade.DARK_KNEE),
                        ("어두운 키프레임", 29.0, lambda od: 10.0), ("파스텔", 40.0, lambda od: 65.0)):
    ramp = np.repeat(np.repeat(np.arange(256, dtype=np.uint8)[None, :], 8, 0)[..., None], 3, 2)
    f = np.concatenate([ramp, np.full((400, 256, 3), np.abs(gl - l0).argmin(), np.uint8)])  # 어두운 2%가 l0에 걸리게
    od = grade.dark_level(grade.to_lab(f[::grade.STEP, ::grade.STEP])[..., 0])
    out = grade.to_lab(grade.grade_frames(np.stack([f] * 4), dark=(kd_of(od),) * 2)[2][:8])[..., 0].mean(0)
    band = (gl[1:] > 2) & (gl[1:] < 90)
    slope6 = (out[6:] - out[:-6]) / (gl[6:] - gl[:-6])
    assert not np.isnan(out).any() and (np.diff(out)[band] >= -0.05).all() and np.diff(out)[band].max() <= 3, name
    assert slope6[(gl[6:] > 2) & (gl[6:] < 90) & (out[:-6] > 1)].min() >= 0.4, name
    curves[name] = out
assert np.abs(curves["붙음 아래"] - curves["붙음 위"]).max() < 1.5  # 예전엔 knee를 넘는 순간 보정이 통째로 꺼져 20 넘게 튀었다
# 확대(Lanczos + CAS 0.25): 높이를 맞추고 폭은 비율대로 짝수. 단색 면 색은 그대로, 경계는 순수 Lanczos보다 또렷하다
big = grade.upscale(np.full((2, 36, 64, 3), (200, 120, 60), np.uint8), 72)
assert big.shape == (2, 72, 128, 3) and np.abs(big.reshape(-1, 3).mean(0) - (200, 120, 60)).max() < 1
step = np.zeros((1, 36, 64, 3), np.uint8); step[:, :, 32:] = 200
up_cas, up_raw = grade.upscale(step, 72), grade.upscale(step, 72, cas=0)
assert np.abs(np.diff(up_cas[0, 18, :, 0].astype(float))).max() > np.abs(np.diff(up_raw[0, 18, :, 0].astype(float))).max()
# 흰 화면은 키프레임도 흰색이어도 눈부시게 날아가지 않는다
white = np.full((4, 32, 32, 3), 255, np.uint8)
assert grade.to_lab(grade.grade_frames(white, grade.stats(grade.to_lab(white[0]))))[..., 0].max() < 98

# 합성 전 후보정: 생성 영상마다 한 번(복사해 넣은 씬은 같은 파일), 영상이 바뀌면 다시, 안 쓰는 파일은 지운다, 실패하면 원본
d = Path(tempfile.mkdtemp())
sc = [{"id": 0, "shot": True}, {"id": 1, "shot": True, "source": {"scene": 0}}, {"id": 2, "shot": True, "source": {"file": "edits/up.mp4"}},
      {"id": 3, "shot": True}]
p._save(d / "manifest.json", {"scenes": sc})
for i, c in ((0, "0xF08030"), (3, "0xFFFFFF")):
    p.scene_dir(d, i).mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c={c}:s=128x72:r=24:d=0.5", "-pix_fmt", "yuv420p",
                    str(p.scene_dir(d, i) / "clip.mp4")], check=True)
p.scene_dir(d, 2).mkdir(parents=True)
Image.new("RGB", (128, 72), (200, 120, 60)).save(p.scene_dir(d, 0) / "keyframe.png")
got = p.grade_clips(d, sc)
assert set(got) == {"scenes/000/clip.mp4", "scenes/003/clip.mp4"} and len(list((d / p.GRADED).glob("*.mp4"))) == 2, got
g0 = d / got["scenes/000/clip.mp4"]
assert g0.name.startswith("000_") and grade.probe(g0)[:2] == (128, 72)
assert len(grade.read_frames(g0, 128, 72)) == len(grade.read_frames(d / "scenes/000/clip.mp4", 128, 72))
white = grade.read_frames(d / got["scenes/003/clip.mp4"], 128, 72)
assert grade.to_lab(white)[..., 0].max() < 98  # 흰 화면도 눈부시지 않게
raw0 = grade.read_frames(d / "scenes/000/clip.mp4", 128, 72)[5].reshape(-1, 3).mean(0)
assert np.abs(grade.read_frames(g0, 128, 72)[5].reshape(-1, 3).mean(0) - (200, 120, 60)).sum() < np.abs(raw0 - (200, 120, 60)).sum()
# 끝 그림이 바뀌어도 다시 만든다 (편집기 메모의 끝 그림)
Image.new("RGB", (128, 72), (90, 60, 40)).save(d / "end.png")
assert p.graded_path(d, {**sc[0], "end_override": "end.png"}, sc) != p.graded_path(d, sc[0], sc)
assert p.clip_color(d, sc[0]) and p._load(p.scene_dir(d, 0) / "color.json")["file"] == g0.name  # 색 맞추기는 후보정한 영상으로
mt = g0.stat().st_mtime
assert p.grade_clips(d, sc) == got and g0.stat().st_mtime == mt  # 그대로면 다시 만들지 않는다
(d / "scenes/000/clip.mp4").write_bytes((d / "scenes/000/clip.mp4").read_bytes())  # 영상이 바뀜 (시각)
(d / "scenes/003/clip.mp4").write_text("깨진 영상")  # 후보정 실패 → 원본
got2 = p.grade_clips(d, sc)
assert got2["scenes/000/clip.mp4"] != got["scenes/000/clip.mp4"] and "scenes/003/clip.mp4" not in got2
assert not g0.exists() and [f.name for f in (d / p.GRADED).iterdir()] == [Path(got2["scenes/000/clip.mp4"]).name]
p.GRADE_ON = False
assert p.grade_clips(d, sc) == {} and p.graded_path(d, sc[0]) is None
p.GRADE_ON = True

# ── 동화 내레이션 말투 (기획 LLM) ─────────────────────────────────
import contextlib  # noqa: E402

import soundfile as sf  # noqa: E402

d = Path(tempfile.mkdtemp())
p.set_setting(d, "mode", "tale")
(d / "scenario.txt").write_text("퐁퐁이가 공룡 마을에 놀러 간다")
asked, answers = [], iter([{"tones": ["밝게"], "music": ""}, {"tones": ["밝게", "놀라서"], "music": "soft piano, celesta"}])
real_llm, real_ask = p.llm, p._ask
p.llm, p._ask = (lambda model: contextlib.nullcontext()), (lambda prompt, schema, n: (asked.append(prompt), next(answers))[1])
plan = p.narration_plan(d, ["안녕.", "짠!"])  # 문장 수가 안 맞으면 다시 묻는다
assert plan["tones"] == ["밝게", "놀라서"] and plan["music"] == "soft piano, celesta" and len(asked) == 2
assert "1. 안녕.\n2. 짠!" in asked[0] and "킥킥" in asked[0] and "속삭" not in "".join(p.NARRATION_TONES)
# 화남·분노는 대본에 적을 때만 (기획 LLM에는 보이지 않는다). 태그는 시험한 한국어 그대로
assert "화남" not in asked[0] and "분노" not in asked[0] and p.tone_tag("분노") == "[분노]" and "화남" in p.NARRATION_TONES
assert p.narration_plan(d, ["안녕.", "짠!"])["tones"] == ["밝게", "놀라서"] and len(asked) == 2  # 같은 대본·줄거리면 다시 묻지 않는다
p._ask = lambda *a: (_ for _ in ()).throw(RuntimeError("ollama 꺼짐"))
assert p.narration_plan(d, ["새 문장."]) ["tones"] == [p.TONE_DEFAULT] and p.bgm_prompt(d) == p.BGM_DEFAULT  # 실패해도 멈추지 않는다
p.llm, p._ask = real_llm, real_ask
assert p.tone_tag("신나게") == "[excited]" and p.tone_tag("happily") == "[happily]" and p.tone_tag(None) == ""
# 문장 속 기분 낱말이 LLM보다 먼저 ('신나게 뛰어놀았어요'에 LLM이 차분하게를 골랐다)
p.llm, p._ask = (lambda model: contextlib.nullcontext()), (lambda *a: {"tones": ["차분하게", "차분하게", "다정하게"], "music": "m"})
assert p.narration_plan(d, ["신나게 뛰어놀았어요.", "짠! 반갑게 인사해요.", "공을 굴려요."])["tones"] == ["신나게", "놀라서", "다정하게"]
# 이미 읽은 문장은 그때 말투 그대로: 줄거리를 바꾸거나 다른 문장을 고쳐 다시 물어도 고치지 않은 문장은 같은 말투 (저장한 음성을 쓴다)
p.remember_tones(d, {"공을 굴려요.": "밝게"})
(d / "scenario.txt").write_text("퐁퐁이가 바닷가에 놀러 간다")
p._ask = lambda *a: {"tones": ["차분하게", "차분하게", "아쉽게"], "music": "m"}
assert p.narration_plan(d, ["새로 쓴 문장이에요.", "짠! 반갑게 인사해요.", "공을 굴려요."])["tones"] == ["차분하게", "놀라서", "밝게"]
assert p._load(d / "narration_plan.json")["read"] == {"공을 굴려요.": "밝게"}
# 대본을 고쳐 align.json을 지울 때(invalidate) 그 말투를 적어 둔다. 대본에 직접 적은 말투(planned False)는 빼고, 예전 표시 없는 줄은 넣는다
p._save(d / "align.json", {"lines": [{"text": "가요.", "tone": "신나게", "planned": True}, {"text": "나요.", "tone": "놀라서", "planned": False},
                                     {"text": "다요.", "tone": "다정하게"}]})
p.invalidate(d, {"lyrics"})
read = p._load(d / "narration_plan.json")["read"]
assert read["가요."] == "신나게" and "나요." not in read and read["다요."] == "다정하게" and not (d / "align.json").exists()
p.llm, p._ask = real_llm, real_ask

# ── 동화 배경음악 ─────────────────────────────────────────────────
# 내레이션: 1~3초·5~7초에 말소리(사인파), 음악: 계속 나는 소리. 문장 동안 음악이 BGM_DUCK_DB만큼 내려가고 처음은 서서히 커진다
p.set_setting(d, "bgm_prompt", "soft piano")
p._save(d / "align.json", {"duration": 9.0, "lines": [{"text": "가", "start": 1.0, "end": 3.0}, {"text": "나", "start": 5.0, "end": 7.0}]})
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=9", "-af",
                "volume='if(between(t,1,3)+between(t,5,7),0.5,0)':eval=frame", "-ar", "44100", str(d / "song.wav")], check=True)
music = d / "music.mp3"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=12:c=pink:a=0.3", "-ac", "2", str(music)], check=True)
made = []


def fake_eleven(method, path, **kw):
    made.append(kw["json"])
    return SimpleNamespace(content=music.read_bytes(), headers={})


real_eleven = p.eleven
p.eleven = fake_eleven
f1 = p.bgm_music(d, 9.0)
assert made[0]["force_instrumental"] and made[0]["music_length_ms"] == 12000 and made[0]["prompt"] == "soft piano"
assert p.bgm_music(d, 8.5) == f1 and len(made) == 1  # 충분히 긴 곡이 있으면 다시 쓴다 (크레딧)
p.set_setting(d, "bgm_take", 1)  # 다른 곡으로: 새로 만들고 예전 곡은 지운다
f2 = p.bgm_music(d, 9.0)
assert len(made) == 2 and f2 != f1 and not f1.exists()
fx = d / "fx" / "720p"
bed = p.bgm_track(d, fx)
y, sr = sf.read(bed)
rms = lambda a, b: 20 * np.log10(np.sqrt(np.mean(y[int(a * sr):int(b * sr)] ** 2)) + 1e-12)  # noqa: E731
gap, duck = rms(3.8, 4.3), rms(1.5, 2.5)
assert abs((duck - gap) - p.BGM_DUCK_DB) < 1.5 and rms(0, 0.2) < gap - 6 and rms(8.6, 9.0) < gap - 6, (gap, duck)
assert len(y) == round(9.0 * sr) and y.shape[1] == 2
assert p.bgm_track(d, fx) == bed  # 같으면 다시 만들지 않는다
assert p.bgm_level(d) == "small" and p.BGM_LEVELS["small"] == -16.0
p.set_setting(d, "bgm", "normal")
normal = p.bgm_track(d, fx)
yn, _ = sf.read(normal)
assert normal != bed and abs(20 * np.log10(np.sqrt(np.mean(yn[int(3.8 * sr):int(4.3 * sr)] ** 2)) / 10 ** (gap / 20))
                             - (p.BGM_LEVELS["normal"] - p.BGM_LEVELS["small"])) < 0.5
p.set_setting(d, "bgm", "off")
assert p.bgm_track(d, fx) is None
# 곡이 영상보다 짧으면 이음매를 겹쳐 반복한다 (끊기는 무음 없음)
p.set_setting(d, "bgm", "normal")
short = d / "bgm" / "short.mp3"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=4:c=pink:a=0.3", "-ac", "2", str(short)], check=True)
real_music = p.bgm_music
p.bgm_music = lambda proj, need: short
y, sr = sf.read(p.bgm_track(d, fx))
assert len(y) == round(9.0 * sr) and min(np.sqrt(np.mean(y[int(t * sr):int((t + 0.1) * sr)] ** 2)) for t in np.arange(3.5, 4.5, 0.1)) > 1e-4
# 곡이 이음매 겹침(BGM_XFADE)보다 짧아도 끝난다 (같으면 길이가 안 늘어 끝나지 않았고, 짧으면 오류. 계획서 2-6)
tiny = d / "bgm" / "tiny.mp3"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=1:c=pink:a=0.3", "-ac", "2", str(tiny)], check=True)
p.bgm_music = lambda proj, need: tiny
y, sr = sf.read(p.bgm_track(d, fx))
assert len(y) == round(9.0 * sr)
p.bgm_music = real_music
# 합성: 배경음악 트랙을 노래(내레이션) 밑에 더한다 (효과음을 끄면 내레이션 + 배경음악)
p._save(d / "manifest.json", {"scenes": [{"id": 0, "start": 0, "end": 9.0, "shot": True}], "mode": "tale"})
p.set_setting(d, "sfx", "off")
p.set_brand(d, "logo")  # 오디오 입력 번호 검사라 기본 로고는 끈다
p.scene_dir(d, 0).mkdir(parents=True, exist_ok=True)
(p.scene_dir(d, 0) / "clip.mp4").write_text("x")
args, real_ff, real_grade = [], p._ffmpeg, p.GRADE_ON
p._ffmpeg, p.GRADE_ON = lambda *a, **kw: (args.append(a), (d / a[-1]).write_text("x")), False  # 가짜 클립이라 후보정은 끈다
p.compose(d)
p.GRADE_ON = real_grade
a = args[0]
graph = a[a.index("-filter_complex") + 1]
assert any(str(x).startswith("fx/720p/bgm_") for x in a) and "[1:a]aformat=channel_layouts=stereo[song];[song][2:a]amix=inputs=2" in graph
assert p._audio(0, 1, None, 2) == "[0:a]aformat=channel_layouts=stereo[song];[song][1:a][2:a]amix=inputs=3:normalize=0:duration=first"
assert p._audio(0) == p._audio(0, None) == "[0:a]aformat=channel_layouts=stereo"
# 설정(배경음악·효과음 크기)을 바꾸면 미리보기가 지금 편집을 담지 않은 것으로 본다 (재생성 때 다시 합성)
assert p.fresh(d, p.PREVIEW)
import time as _t  # noqa: E402
_t.sleep(0.01)
p.set_setting(d, "bgm", "small")
assert not p.fresh(d, p.PREVIEW)
# 구간별 BGM (bgm_segments) & 씬별 효과음 (knock): 구간만 다른 음악으로 부드럽게 겹치고, 그래픽 없어도 씬 sfx가 있으면 트랙 생성
p._save(d / "manifest.json", {"scenes": [
    {"id": 0, "start": 0.0, "end": 3.0, "shot": True},
    {"id": 1, "start": 3.0, "end": 6.0, "shot": True, "sfx": [{"at": 0.2, "name": "knock"}, {"at": 0.6, "name": "knock"}]},
    {"id": 2, "start": 6.0, "end": 9.0, "shot": True},
], "mode": "tale"})
p.set_setting(d, "sfx", "normal")
kf_sfx = p.sfx_track(d, p._load(d / "manifest.json")["scenes"], [None, None, None], None, fx)
assert kf_sfx is not None and kf_sfx.exists() and peak(kf_sfx) > 0
dark = d / "dark_src.mp3"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=180:d=4,volume=-18dB", "-ac", "2", str(dark)], check=True)
p.eleven = lambda m, path, **kw: SimpleNamespace(content=(dark if "dark" in kw["json"]["prompt"] else music).read_bytes(), headers={})
p.set_setting(d, "bgm_segments", [{"from": 1, "to": 1, "prompt": "dark mysterious night", "xfade": 0.5}])
seg_bed = p.bgm_track(d, fx)
assert seg_bed != normal and seg_bed.exists()
ys, sr_s = sf.read(seg_bed)
assert len(ys) == round(9.0 * sr_s) and np.sqrt(np.mean(ys[int(4.0 * sr_s):int(5.0 * sr_s)] ** 2)) > 1e-4
p._ffmpeg, p.eleven = real_ff, real_eleven

# ── ③ TTS 안전 태그 & 파형 이상 자동 재시도 ───────────────────────
assert p.tone_tag("화남") == "[pouting]" and p.tone_tag("단호하게") == "[firmly]" and "삐져서" in p.SCRIPT_ONLY_TONES
sr_t = p.TALE_SR
sig = lambda sec, amp=0.3: (amp * np.sin(2 * np.pi * 300 * np.arange(int(sr_t * sec)) / sr_t)).astype(np.float32)  # noqa: E731
assert p.tts_bad(sig(1.4), "퐁퐁이가 왔어요.", sr_t) == ""
assert p.tts_bad(np.zeros(sr_t, np.float32), "퐁퐁이가 왔어요.", sr_t) == "무음"
assert "너무 짧음" in p.tts_bad(sig(0.1), "퐁퐁이가 왔어요.", sr_t)
assert "너무 김" in p.tts_bad(sig(8.0), "퐁퐁이가 왔어요.", sr_t)
repeat_pcm = np.concatenate([sig(3.5), np.zeros(int(sr_t * 0.9), np.float32), sig(1.5)])
assert "반복" in p.tts_bad(repeat_pcm, "퐁퐁이가 거실에서 장난감을 가지고 놀았어요.", sr_t)
td = Path(tempfile.mkdtemp())
sil_mp3, ok_mp3 = td / "sil.mp3", td / "ok.mp3"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "0.5", str(sil_mp3)], check=True)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=300:d=1.0", str(ok_mp3)], check=True)
p.set_setting(td, "mode", "tale")
p.set_setting(td, "voice", {"id": "v1", "name": "v", "owner": None})
tts_tries, real_etts = [], p.eleven_tts
p.eleven_tts = lambda *a: (tts_tries.append(a), (sil_mp3 if len(tts_tries) == 1 else ok_mp3).read_bytes())[1]
out_tts, is_new = p.tts_line(td, "퐁퐁이가 왔어요.")
p.eleven_tts = real_etts
assert is_new and len(tts_tries) == 2 and p.tts_bad(p._pcm(out_tts), "퐁퐁이가 왔어요.") == ""

# ── ④ 의성어 자동 효과음 + 파형 피크 싱크 ─────────────────────────
pulse_sr = sfx.SR
wav3 = np.zeros(int(pulse_sr * 3.0), np.float32)
for t_hit in (0.20, 0.65, 1.10):
    i0 = int(t_hit * pulse_sr)
    n_p = int(0.08 * pulse_sr)
    wav3[i0:i0 + n_p] = 0.6 * np.sin(2 * np.pi * 220 * np.arange(n_p) / pulse_sr) * np.exp(-np.arange(n_p) / (0.02 * pulse_sr))
onsets = sfx.find_onsets(wav3, pulse_sr, count=3)
assert len(onsets) == 3 and all(abs(a - b) < 0.05 for a, b in zip(onsets, (0.20, 0.65, 1.10))), onsets
sd = Path(tempfile.mkdtemp())
sf.write(sd / "song.wav", wav3, pulse_sr)
txt_k = "똑, 똑, 똑. 문 두드리는 소리가 났어요."
chars_k = [{"char": c, "start": round(i * 0.08, 3), "end": round((i + 1) * 0.08, 3)} if c.strip() else {"char": c}
           for i, c in enumerate(txt_k)]
p._save(sd / "align.json", {"duration": 3.0, "lines": [{"text": txt_k, "start": 0.0, "end": 3.0, "chars": chars_k}]})
m_sfx = {"mode": "tale", "scenes": [
    {"id": 0, "start": 0.0, "end": 3.0, "lyrics": txt_k},
    {"id": 1, "start": 3.0, "end": 5.0, "lyrics": "똑, 똑, 똑.", "sfx": []},  # 수동 빈 목록은 덮어쓰지 않는다
    {"id": 2, "start": 5.0, "end": 7.0, "lyrics": "엄마가 웃었어요."},
]}
assert p.attach_auto_sfx(sd, m_sfx)
assert len(m_sfx["scenes"][0]["sfx"]) == 3 and all(e["name"] == "knock" for e in m_sfx["scenes"][0]["sfx"])
assert all(abs(e["at"] - b) < 0.06 for e, b in zip(m_sfx["scenes"][0]["sfx"], (0.20, 0.65, 1.10))), m_sfx["scenes"][0]["sfx"]
assert m_sfx["scenes"][1]["sfx"] == [] and "sfx" not in m_sfx["scenes"][2]

# ── ⑤ 분위기 구간별 BGM 자동 기획 → settings.json 매핑 ────────────
bd = Path(tempfile.mkdtemp())
p.set_setting(bd, "mode", "tale")
(bd / "scenario.txt").write_text("퐁퐁이가 무서운 꿈을 꾼다")
p.llm = lambda model: contextlib.nullcontext()
p._ask = lambda *a: {"tones": ["밝게", "차분하게", "놀라서", "다정하게"], "music": "cheerful ukulele",
                     "bgm_segments": [{"from_line": 2, "to_line": 3, "prompt": "dark mysterious music box"},
                                      {"from_line": 1, "to_line": 4, "prompt": "whole story ignored"}]}
bp = p.narration_plan(bd, ["낮에 놀아요.", "밤이 되었어요.", "무서운 꿈이에요.", "아침이 밝았어요."])
p.llm, p._ask = real_llm, real_ask
assert bp["bgm_segments"] == [{"from_line": 2, "to_line": 3, "prompt": "dark mysterious music box"}]
p._save(bd / "align.json", {"duration": 14.0, "lines": [
    {"text": "낮에 놀아요.", "start": 0.5, "end": 3.0},
    {"text": "밤이 되었어요.", "start": 3.5, "end": 7.0},
    {"text": "무서운 꿈이에요.", "start": 7.5, "end": 10.5},
    {"text": "아침이 밝았어요.", "start": 11.0, "end": 13.5},
]})
p.split_tale(bd)
assert p.settings(bd)["bgm_segments"] == [{"from": 1, "to": 2, "prompt": "dark mysterious music box"}]
# 이미 settings에 수동 지정이 있으면 덮어쓰지 않는다
p.set_setting(bd, "bgm_segments", [{"from": 0, "to": 0, "prompt": "manual"}])
assert not p.sync_bgm_segments(bd) and p.settings(bd)["bgm_segments"][0]["prompt"] == "manual"

# ── ⑥ 표지 클립 좌표 완전 고정 (줌·이동·미세 떨림 0) ──────────────
cd = Path(tempfile.mkdtemp())
arr = np.zeros((180, 320, 3), np.uint8)
arr[::10, :] = (240, 200, 60)
arr[:, ::10] = (80, 160, 240)
Image.fromarray(arr).save(cd / "cover.png")
sf.write(cd / "cover.wav", np.zeros(48000, np.float32), 48000)
p.cover_clip(cd / "cover.png", cd / "cover.wav", cd / "cover.mp4", size=(320, 180), fps=24, fade=0.1)
frames_c = grade.read_frames(cd / "cover.mp4", 320, 180)
# 페이드 구간 제외 전 프레임 좌표·픽셀 고정 (1px만 이동해도 평균 차 > 15; 정지 프레임 H.264 압축 오차 평균 < 0.5)
assert len(frames_c) >= 20
assert np.abs(frames_c[5:18].astype(float) - frames_c[5].astype(float)).mean() < 0.5
assert np.abs(np.roll(frames_c[5], 1, axis=1).astype(float) - frames_c[5].astype(float)).mean() > 10.0

# ── ⑦ 저장소 캐릭터 기본 목소리 자동 로드 (library/<이름>/meta.json "voice") ──
vd = Path(tempfile.mkdtemp())
(vd / "characters").mkdir()
(vd / "characters" / "1.name").write_text("티라노")
assert (p.char_voice(vd, 1) or {}).get("id") == "3W5c5BG9zeaCYO9gC4v0"
p._save(vd / "characters" / "1.voice", {"id": "custom_id", "name": "Custom", "owner": None})
assert p.char_voice(vd, 1)["id"] == "custom_id"

print("ok")
