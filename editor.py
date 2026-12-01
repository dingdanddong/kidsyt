"""완성 영상 편집기: 씬(타임라인 조각)마다 메모를 남겨 그 구간을 다시 만들거나, 직접 영상을 바꿔 끼운다.

노래 길이는 고정이라 타임라인의 자리(씬 시간)는 그대로 두고 내용만 바꾼다. 씬 시간은 가사·박자에 맞춰 나뉘어 있다.
- 메모: 씬 하나 이상(이어진 구간)에 '지금 장면 고치기' 또는 '새 장면 그리기'와 프롬프트, 선택으로 시작·끝 이미지.
  재생성을 누르면 그 구간을 새 컷으로 다시 만든다 (pipeline: 기획 LLM이 메모를 영어 프롬프트로 → 키프레임 → 영상).
- 복사해 붙이기·순서 바꾸기·내 영상 넣기: 씬 자리에 다른 씬 영상이나 올린 영상을 그 자리 길이에 맞춰 넣는다 (scene["source"]).
- 컷 경계 옮기기: 두 씬 사이 경계를 옮겨 앞 씬을 늘리고 뒤 씬을 줄인다 (모자라면 마지막 화면을 늘린다).
모든 편집은 바로 manifest.json에 저장되고(되돌리기 가능), 재생성을 누르면 메모 구간을 다시 만들고 미리보기 영상을 합성한다.
최종 생성은 같은 내용을 고화질(1080p)로 합성해 내려받게 한다. 파일: projects/<이름>/edits/ (올린 그림·영상, 되돌리기 기록)
"""

import hashlib
import shutil
import subprocess
import time
import uuid
from io import BytesIO

from PIL import Image, ImageOps

import calibrate
import pipeline as p

MIN_SLOT = 1.0  # 경계를 옮길 때 씬이 이보다 짧아지지 않게 (초)
HISTORY_MAX = 30  # 되돌리기 기록 수
MODES = {"edit": "지금 장면 고치기", "new": "새 장면 그리기"}
THUMB_W, THUMB_H = 192, 108


def edits_dir(proj):
    d = proj / "edits"
    d.mkdir(exist_ok=True)
    return d


def _manifest(proj):
    return p._load(proj / "manifest.json")


def _save(proj, m):
    """편집을 저장한다. 미리보기·최종 영상은 지우지 않고(편집하는 동안에도 보이게) manifest보다 오래된 것으로 남는다
    (pipeline.fresh가 아니게 된다). 재생성·최종 생성이 다시 합성한다."""
    p._save(proj / "manifest.json", m)


# ── 되돌리기 ────────────────────────────────────────────────────


def _history(proj):
    d = edits_dir(proj) / "history"
    d.mkdir(exist_ok=True)
    return sorted(d.glob("*.json"))


def _snapshot(proj):
    """편집 직전 manifest를 남긴다 (되돌리기)."""
    hist = _history(proj)
    n = int(hist[-1].stem) + 1 if hist else 1
    shutil.copy(proj / "manifest.json", edits_dir(proj) / "history" / f"{n:05d}.json")
    for f in hist[:-HISTORY_MAX + 1]:
        f.unlink()


def can_undo(proj):
    return bool((proj / "edits" / "history").exists() and _history(proj))


def undo(proj):
    """마지막 편집 하나를 되돌린다."""
    if hist := _history(proj):
        shutil.copy(hist[-1], proj / "manifest.json")
        hist[-1].unlink()


def clear_history(proj):
    """재생성으로 씬 결과를 지우면 예전 manifest로 되돌릴 수 없다 (지운 영상이 돌아오지 않는다)."""
    shutil.rmtree(proj / "edits" / "history", ignore_errors=True)


def set_fx(proj, i, **kw):
    """씬 i의 화면 글자·효과·전환 (pipeline.set_fx). 되돌릴 수 있게 남긴다."""
    _snapshot(proj)
    p.set_fx(proj, i, **kw)


# ── 타임라인 ─────────────────────────────────────────────────────


def source_label(s):
    src = s.get("source")
    if not src:
        return ""
    if "scene" in src:
        return f"씬 {src['scene'] + 1} 영상"
    return "내 영상"


def memos(proj, m=None):
    m = m or _manifest(proj)
    return m.get("memos", {})


def pending(proj, m=None):
    """아직 재생성하지 않은 메모."""
    return {k: v for k, v in memos(proj, m).items() if v.get("state") == "pending"}


def memo_at(proj, i, m=None):
    """씬 i에 걸린 대기 중 메모 (id, 메모) 또는 None."""
    return next(((k, v) for k, v in pending(proj, m).items() if v["a"] <= i <= v["b"]), None)


def memos_in(proj, a, b, m=None):
    """씬 a~b와 겹치는 대기 중 메모 [(id, 메모)]. 이 구간에 메모를 저장하거나 되돌리면 지워진다."""
    return [(k, v) for k, v in pending(proj, m).items() if v["a"] <= b and a <= v["b"]]


def slots(proj):
    """타임라인에 보여 줄 씬 조각: [{"i", "start", "end", "lyrics", "shot", "src", "memo", "thumb", "still"}].
    still: 확정한 영상이 거의 안 움직임 (정지 화면 대체 포함), fast: 동작이 빠름 (MOTION_MAX 초과) → 메모로 다시 만들 곳."""
    m = _manifest(proj)
    # 적용한 보정값 (화면 프로세스의 p.MOTION_MIN·MAX는 시작할 때 읽은 것이라 보정값을 적용해도 다시 띄우기 전까지 그대로였다).
    # 동화는 영상 검수처럼 정지 기준 없음 (TALE_MOTION_MIN: 단순한 움직임이라 거의 모든 씬에 '정지'가 붙었다)
    lo = p.TALE_MOTION_MIN if m.get("mode") == "tale" else calibrate.current("MOTION_MIN")
    hi = calibrate.current("MOTION_MAX")
    out = []
    for s in m["scenes"]:
        memo = memo_at(proj, s["id"], m)
        mo = None if s.get("source") else p.scene_motion(proj, s)  # 바꿔 넣은 영상은 재지 않는다
        out.append({"i": s["id"], "start": s["start"], "end": s["end"], "lyrics": s.get("lyrics", ""), "shot": p.is_shot(s),
                    "src": source_label(s), "memo": memo[1]["text"][:40] if memo else "", "thumb": thumb(proj, s),
                    # 검수 미달로 정지 화면을 넣은 씬은 기준과 상관없이 표시 (동화는 정지 기준이 없어 표시가 사라졌다)
                    "still": mo is not None and (mo < lo or bool((p._load(p.scene_dir(proj, s["id"]) / "qa.json") or {}).get("fallback"))),
                    "fast": mo is not None and mo > hi})
    return out


def thumb(proj, s):
    """씬 자리의 작은 그림 (JPEG 경로). 넣은 영상이면 그 영상의 해당 시점, 아니면 그 씬(또는 복사한 씬)의 시작 그림."""
    path, offset = p.clip_source(proj, s)
    src = proj / path
    img = None
    if not s.get("source") or "scene" in s.get("source", {}):
        k = s.get("source", {}).get("scene", s["id"])
        img = next((f for f in (p.scene_dir(proj, k) / "keyframe.png", p.scene_dir(proj, k) / "start.png") if f.exists()), None)
    key_src = img or src
    if not key_src.exists():
        return None
    key = hashlib.sha1(f"{key_src}|{key_src.stat().st_mtime}|{offset}".encode()).hexdigest()[:12]
    out = proj / "thumbs" / f"{s['id']:03d}_{key}.jpg"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        for old in out.parent.glob(f"{s['id']:03d}_*.jpg"):
            old.unlink()
        if img:
            im = Image.open(img).convert("RGB")
            im.thumbnail((THUMB_W, THUMB_H))
            im.save(out, quality=80)
        else:
            if offset > 0 and (cdur := p._clip_dur(src)) is not None:
                offset = min(offset, max(cdur - 0.1, 0.0))
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{offset:.3f}", "-i", str(src), "-frames:v", "1", "-vf",
                            f"scale={THUMB_W}:{THUMB_H}:force_original_aspect_ratio=decrease", str(out)], check=False,
                           capture_output=True)  # 못 읽는 영상이면 썸네일 없이 (타임라인에 빈 칸)
    return out if out.exists() else None


# ── 직접 편집 ────────────────────────────────────────────────────


def _span(m, a, b):
    n = len(m["scenes"])
    a, b = sorted((a, b))
    if not (0 <= a and b < n):
        raise ValueError("씬 범위가 틀렸습니다")
    return a, b


def move_bound(proj, i, t):
    """씬 i-1과 i 사이 경계를 t초로 옮긴다 (앞뒤 씬이 MIN_SLOT보다 짧아지지 않게). → 실제로 옮긴 시각"""
    m = _manifest(proj)
    sc = m["scenes"]
    if not 0 < i < len(sc):
        raise ValueError("경계가 없는 자리입니다")
    t = round(min(max(t, sc[i - 1]["start"] + MIN_SLOT), sc[i]["end"] - MIN_SLOT), 3)
    if t == sc[i]["start"]:
        return t
    _snapshot(proj)
    sc[i - 1]["end"] = sc[i]["start"] = t
    _save(proj, m)
    return t


def _set_sources(proj, m, targets, sources):
    for i, src in zip(targets, sources):
        if src and src.get("scene") == i:
            src = None  # 제자리 영상
        if src:
            m["scenes"][i]["source"] = src
        else:
            m["scenes"][i].pop("source", None)


def _source(m, i):
    return m["scenes"][i].get("source") or {"scene": i}


def swap(proj, i, j):
    """두 씬 자리의 영상을 맞바꾼다 (자리·가사·박자는 그대로, 내용만)."""
    m = _manifest(proj)
    _span(m, i, j)
    if i == j:
        return
    _snapshot(proj)
    a, b = _source(m, i), _source(m, j)
    _set_sources(proj, m, [i, j], [b, a])
    _save(proj, m)


def paste(proj, copied, target):
    """복사한 씬 자리들(copied: [a, b])의 영상을 target 자리부터 차례로 덮어 넣는다 (끝을 넘으면 거기까지)."""
    m = _manifest(proj)
    a, b = _span(m, *copied)
    n = len(m["scenes"])
    srcs = [dict(_source(m, k)) for k in range(a, b + 1)]
    targets = list(range(target, min(target + len(srcs), n)))
    _snapshot(proj)
    _set_sources(proj, m, targets, srcs)
    _save(proj, m)
    return targets


HDR = ("smpte2084", "arib-std-b67", "bt2020")  # 아이폰 HDR(돌비 비전·HLG) 영상 표시


def normalize_video(src, out):
    """올린 영상을 합성에 바로 쓸 수 있게 바꾼다: 영상만, 24fps, H.264 yuv420p BT.709 (SDR). 아이폰 HDR 영상은 그대로 쓰면
    색이 바래 보이므로 SDR로 톤 매핑한다. 읽지 못하는 파일이면 ValueError (재생성 합성 전체가 실패하지 않게 올릴 때 막는다)."""
    info = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(src)], capture_output=True, text=True).stderr
    if "Video:" not in info:
        raise ValueError("영상을 읽을 수 없습니다. mp4·mov 영상인지 확인하세요.")
    hdr = any(x in info for x in HDR)
    vf = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
          "zscale=t=bt709:m=bt709:r=tv,format=yuv420p," if hdr else "")
    vf += f"fps={p.FPS},scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p"
    part = out.with_name(out.stem + ".part.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-an", "-vf", vf, "-c:v", "libx264", "-crf", "16",
                        "-preset", "medium", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                        "-color_trc", "bt709", "-color_range", "tv", str(part)], capture_output=True, text=True)
    if r.returncode or not part.exists() or part.stat().st_size == 0:
        part.unlink(missing_ok=True)
        raise ValueError("영상을 바꾸지 못했습니다 (깨진 파일일 수 있습니다): " + (r.stderr.strip().splitlines() or ["-"])[-1])
    part.rename(out)
    return hdr


def put_video(proj, a, b, data, suffix=".mp4"):
    """올린 영상을 씬 a~b 자리에 처음부터 이어서 넣는다 (자리마다 그 영상의 이어지는 시점부터). 짧으면 마지막 화면을 늘린다.
    올릴 때 확인·변환한다 (normalize_video). → 저장한 파일"""
    m = _manifest(proj)
    a, b = _span(m, a, b)
    name = f"up_{uuid.uuid4().hex[:8]}"
    raw = edits_dir(proj) / f"{name}_원본{suffix.lower()}"
    raw.write_bytes(data)
    f = edits_dir(proj) / f"{name}.mp4"
    try:
        normalize_video(raw, f)
    finally:
        raw.unlink(missing_ok=True)
    _snapshot(proj)
    t0 = m["scenes"][a]["start"]
    _set_sources(proj, m, list(range(a, b + 1)),
                 [{"file": f"edits/{f.name}", "offset": round(m["scenes"][k]["start"] - t0, 3)} for k in range(a, b + 1)])
    _save(proj, m)
    return f


def revert(proj, a, b):
    """씬 a~b 자리의 직접 편집(바꿔 넣은 영상)과 대기 중 메모를 지운다."""
    m = _manifest(proj)
    a, b = _span(m, a, b)
    _snapshot(proj)
    _set_sources(proj, m, list(range(a, b + 1)), [None] * (b - a + 1))
    for k, _ in memos_in(proj, a, b, m):
        del m["memos"][k]
    _save(proj, m)


# ── 메모 ─────────────────────────────────────────────────────────


# 메모 이유: 기준값 자동 보정(calibrate.py)이 어느 검수 기준을 고칠지 가려 쓴다
REASONS = {"broken": "캐릭터 깨짐", "still": "움직임 적음", "scene": "배경·연출", "other": "기타"}


def save_memo(proj, a, b, mode, text, start=None, end=None, reasons=(), keep_bg=False):
    """씬 a~b 구간 메모를 저장한다 (재생성할 때 반영). 겹치는 대기 중 메모는 바꾼다. start·end: 시작·끝 그림 (바이트, 선택).
    keep_bg: 배경·장소는 지금 그대로 (기획 LLM이 배경을 바꾸지 않고, 키프레임이 같은 장소 키프레임을 배경 참조로 쓴다).
    reasons: 고치는 이유 (REASONS, 선택). 재생성하면 그 구간 원래 영상의 검수 점수와 함께 남겨 기준값 보정에 쓴다."""
    if mode not in MODES:
        raise ValueError(mode)
    if not (text or "").strip():
        raise ValueError("프롬프트를 쓰세요")
    m = _manifest(proj)
    a, b = _span(m, a, b)
    _snapshot(proj)
    memo_id = uuid.uuid4().hex[:8]
    memo = {"a": a, "b": b, "mode": mode, "text": text.strip(), "start": None, "end": None, "state": "pending",
            "saved": time.strftime("%Y-%m-%d %H:%M"), "reasons": [x for x in reasons if x in REASONS], "keep_bg": bool(keep_bg)}
    for key, data in (("start", start), ("end", end)):
        if data:
            im = ImageOps.fit(ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB"), (p.W, p.H), Image.LANCZOS)
            f = edits_dir(proj) / f"memo_{memo_id}_{key}.png"
            im.save(f)
            memo[key] = f"edits/{f.name}"
    m.setdefault("memos", {})
    for k, _ in memos_in(proj, a, b, m):
        del m["memos"][k]
    m["memos"][memo_id] = memo
    _save(proj, m)
    return memo_id


def delete_memo(proj, memo_id):
    m = _manifest(proj)
    if m.get("memos", {}).get(memo_id, {}).get("state") == "pending":
        _snapshot(proj)
        del m["memos"][memo_id]
        _save(proj, m)


def apply_memos(proj):
    """재생성: 대기 중 메모 구간을 새 컷으로 다시 만들게 준비한다. → 반영한 메모 수.
    - 구간 첫 씬은 새 컷, 구간 다음 씬도 새 컷으로 바꾼다 (그 씬의 키프레임·영상은 그대로 쓴다).
    - 지금 장면 고치기면 지금 시작 그림을 edits/에 남겨 고쳐 그릴 바탕으로 쓴다.
    - 구간 씬의 키프레임·영상과 바꿔 넣은 영상 표시를 지운다. 프롬프트는 다음 실행의 기획 단계가 메모로 다시 쓴다.
    되돌리기 기록은 지운다 (지운 영상은 돌아오지 않는다)."""
    m = _manifest(proj)
    todo = pending(proj, m)
    if not todo:
        return 0
    sc = m["scenes"]
    for memo_id, memo in sorted(todo.items(), key=lambda kv: kv[1]["a"]):
        a, b = memo["a"], memo["b"]
        if memo.get("reasons"):  # 지우기 전에 이 구간 원래 영상의 검수 점수를 '나쁨'으로 남긴다 (기준값 자동 보정)
            p.log_samples([{"label": "bad", "kind": "scene", "project": proj.name, "scene": k, "reasons": memo["reasons"], **mt}
                           for k in range(a, b + 1) if not sc[k].get("source") and (mt := p.scene_metrics(proj, sc[k]))])
        if memo["mode"] == "edit" and not memo.get("start"):
            base = p.start_image(proj, sc[a], sc)
            if base.exists():
                shutil.copy(base, edits_dir(proj) / f"memo_{memo_id}_base.png")
                memo["base"] = f"edits/memo_{memo_id}_base.png"
        first = sc[a]
        # 기획 LLM이 지금 장면을 알고 고치도록 지우기 전 설명·프롬프트를 메모에 붙인다 (pipeline._plan_memo)
        first["memo"] = {"id": memo_id, "mode": memo["mode"], "text": memo["text"], "base": memo.get("base"), "keep_bg": memo.get("keep_bg"),
                         "description": first.get("description", ""), "keyframe": first.get("keyframe_prompt", "")}
        for k in range(a, b + 1):
            s = sc[k]
            s["memo_id"] = memo_id
            s["shot"] = k == a
            if k > a:
                s.pop("memo", None)
            for f in ("source", "start_override", "end_override", "keyframe_prompt", "motion_prompt", "keyframe_cast",
                      "keyframe_prompt_ko", "motion_prompt_ko"):
                s.pop(f, None)
            shutil.rmtree(p.scene_dir(proj, k), ignore_errors=True)
        if memo.get("start"):
            first["start_override"] = memo["start"]  # 시작 그림을 그대로 첫 장면으로
        if memo.get("end"):
            sc[b]["end_override"] = memo["end"]  # 구간 마지막 씬 영상이 이 그림에서 끝난다
        if b + 1 < len(sc) and not p.is_shot(sc[b + 1]) and (p.scene_dir(proj, b + 1) / "keyframe.png").exists():
            sc[b + 1]["shot"] = True  # 구간 뒤 씬은 자기 키프레임에서 시작하는 새 컷 (영상은 그대로)
        memo["state"] = "applied"
    p._save(proj / "manifest.json", m)
    clear_history(proj)
    return len(todo)


# ── 자막 시간 ───────────────────────────────────────────────────


def set_lyric_time(proj, k, start, end):
    """자막 줄 k의 시간을 고친다 (가사 정렬이 틀린 줄). 앞뒤 줄과 겹치지 않게, 최소 0.3초. → (시작, 끝)"""
    m = _manifest(proj)
    lines = p.subtitle_lines(proj, m)
    if not 0 <= k < len(lines):
        raise ValueError("없는 자막 줄입니다")
    lo = lines[k - 1]["end"] if k > 0 else 0.0
    hi = lines[k + 1]["start"] if k + 1 < len(lines) else m["scenes"][-1]["end"]
    start = round(max(min(float(start), hi - 0.3), lo), 3)  # 사이가 0.3초보다 짧으면 앞 줄 끝부터 (앞 줄과 겹치지 않게)
    end = round(min(max(float(end), start + 0.3), hi), 3)
    _snapshot(proj)
    m.setdefault("lyric_times", {})[str(k)] = [start, end]
    _save(proj, m)
    return start, end


def reset_lyric_time(proj, k):
    """자막 줄 k를 가사 정렬 시간으로 되돌린다."""
    m = _manifest(proj)
    if str(k) in m.get("lyric_times", {}):
        _snapshot(proj)
        del m["lyric_times"][str(k)]
        _save(proj, m)


def summary(proj):
    """재생성하면 반영될 것: (대기 중 메모 수, 바꿔 넣은 자리 수)."""
    m = _manifest(proj)
    return len(pending(proj, m)), sum(1 for s in m["scenes"] if s.get("source"))


def risk_summary(proj, m=None):
    """다운로드 전 학부모 집중 검수용 위험·주의 씬 요약 [(씬 번호(1~), 사유 목록)]."""
    m = m or _manifest(proj)
    out = []
    for s in m["scenes"]:
        d = p.scene_dir(proj, s["id"])
        kfqa, qa = p._load(d / "kf_qa.json") or {}, p._load(d / "qa.json") or {}
        reasons = []
        if kfqa.get("fallback"):
            reasons.append("키프레임 미달" + (f" ({kfqa['fix_guide_ko']})" if kfqa.get("fix_guide_ko") else ""))
        if qa.get("fallback"):
            reasons.append("영상 대체(기준 미달)")
        if qa.get("fast"):
            reasons.append("동작 빠름")
        if qa.get("no_action"):
            reasons.append("의도 동작 미달")
        sel = qa.get("selected")
        if sel and sel in (sc := p._load(d / "scores.json") or {}) and sc[sel].get("problems"):
            reasons.append(", ".join(sc[sel]["problems"]))
        if reasons:
            out.append((s["id"] + 1, reasons))
    return out

