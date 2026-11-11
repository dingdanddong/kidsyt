"""검수 기준값 자동 보정: 사람이 고친 씬(메모 이유)과 받아들인 씬(최종 생성)의 검수 점수로 기준값을 제안한다.

기록(pipeline.CALIB_LOG, 모든 프로젝트 공통 한 파일):
- 나쁨: 재생성할 때 메모 이유가 '캐릭터 깨짐'·'움직임 적음'인 구간의 원래 영상·키프레임 점수 (editor.apply_memos)
- 좋음: 최종 생성할 때 남아 있는 씬의 점수 (record_final), 사람이 직접 고른 키프레임 후보 (pipeline.pick_keyframe)
기준값마다 나쁨 값 대부분(80%)과 좋음 값 대부분(80%)을 가르는 가운데를 제안한다. 화면에서 적용하면 pipeline.THRESHOLDS에 쓰고
다음 실행부터 그 값을 쓴다. 기록이 모자라면 제안하지 않는다.
"""

import json

import numpy as np

import pipeline as p

# 기준값: (이름, 기록 항목, 나쁨으로 볼 메모 이유, 설명)
METRICS = [
    ("MOTION_MIN", "motion", "still", "움직임 (초당 캐릭터 둘레 폭 %)"),
    ("CHAR_SIM_MIN", "char_min", "broken", "영상 캐릭터별 원본 유사도 (가장 낮은 프레임)"),
    ("DINO_MIN", "dino", "broken", "영상 화면 전체 원본 유사도"),
    ("CUT_CHAR_SIM_MIN", "kf_sim", "broken", "키프레임 캐릭터별 원본 유사도"),
]
MIN_BAD, MIN_GOOD = 3, 5  # 이만큼 모여야 제안한다


def samples():
    """보정 기록 (같은 영상의 같은 판정은 마지막 하나만)."""
    rows = {}
    if p.CALIB_LOG.exists():
        for line in p.CALIB_LOG.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            rows[(r.get("label"), r.get("project"), r.get("scene"), r.get("clip"), r.get("mtime"), r.get("kind"))] = r
    return list(rows.values())


def suggest(bad, good):
    """(제안값, 설명). 나쁨 80번째 백분위와 좋음 20번째 백분위 사이 가운데. 겹치면 나쁨 대부분을 거르는 값 (좋은 것도 일부 떨어짐)."""
    if len(bad) < MIN_BAD or len(good) < MIN_GOOD:
        return None, f"기록이 모자랍니다 (고친 씬 {len(bad)}/{MIN_BAD}, 받아들인 씬 {len(good)}/{MIN_GOOD})"
    b80, g20 = float(np.percentile(bad, 80)), float(np.percentile(good, 20))
    if b80 < g20:
        return round((b80 + g20) / 2, 3), "잘 나뉩니다"
    lost = float(np.mean(np.asarray(good) < b80))
    return round(b80, 3), f"고친 씬과 받아들인 씬의 점수가 겹칩니다 (이 값이면 받아들인 씬의 {lost:.0%}도 떨어집니다)"


def suggestions():
    """[{"name", "label", "current", "value", "n_bad", "n_good", "note"}] 기준값마다."""
    rows = samples()
    out = []
    for name, key, reason, label in METRICS:
        bad = [r[key] for r in rows if r.get("label") == "bad" and reason in r.get("reasons", []) and r.get(key) is not None]
        good = [r[key] for r in rows if r.get("label") == "good" and r.get(key) is not None]
        value, note = suggest(bad, good)
        out.append({"name": name, "label": label, "current": current(name), "value": value, "n_bad": len(bad),
                    "n_good": len(good), "note": note})
    return out


def apply(values):
    """제안값을 적용한다 (pipeline.THRESHOLDS). 다음 실행부터 쓴다."""
    cur = p._load(p.THRESHOLDS) or {}
    cur.update({k: float(v) for k, v in values.items() if k in p.TUNABLE and v is not None})
    p._save(p.THRESHOLDS, cur)


def reset():
    """보정한 기준값을 지우고 기본값으로 (다음 실행부터)."""
    p.THRESHOLDS.unlink(missing_ok=True)


def overrides():
    return p._load(p.THRESHOLDS) or {}


def current(name):
    """다음 실행에 쓸 기준값 (적용한 보정값, 없으면 기본값). 화면 프로세스의 pipeline 값은 시작할 때 읽은 것이라 쓰지 않는다."""
    return overrides().get(name, p.DEFAULTS[name])


def record_final(proj):
    """최종 생성: 지금 남아 있는 씬(바꿔 넣은 영상·정지 화면 대체 빼고)을 좋음으로 기록한다."""
    rows = []
    for s in p._load(proj / "manifest.json")["scenes"]:
        if s.get("source") or not (mt := p.scene_metrics(proj, s)):
            continue
        rows.append({"label": "good", "kind": "scene", "project": proj.name, "scene": s["id"], **mt})
    p.log_samples(rows)
    return len(rows)
