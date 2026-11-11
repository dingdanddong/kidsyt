"""프로젝트 화면의 편집기: 미리보기 영상 + 타임라인 + 고른 구간에 메모·복사·내 영상·원래대로 + 재생성·최종 생성·다운로드.
휴대폰에서도 쓰게 한 줄로 쌓는다 (Streamlit 열은 좁은 화면에서 저절로 아래로 쌓인다)."""

import hashlib
from functools import partial
from pathlib import Path

import streamlit as st

import editor
import pipeline as p
import timeline

IMG = ["png", "jpg", "jpeg", "webp"]
VID = ["mp4", "mov", "webm", "m4v"]


def mmss(t):
    return f"{int(t) // 60}:{t % 60:04.1f}"


def missing(proj, scenes):
    """영상이 없는 씬 자리 (재생성 중이거나 아직 못 만든 씬)."""
    return [s["id"] for s in scenes if not (proj / p.clip_source(proj, s)[0]).exists()]


def ready(proj, scenes):
    """편집기를 띄울 수 있는지: 모든 씬 자리에 영상이 있거나, 미리보기·최종 영상이 있다 (재생성하는 동안에도 예전 영상을 보여 준다)."""
    return bool(scenes) and (not missing(proj, scenes) or any((proj / q["file"]).exists() for q in (p.PREVIEW, p.FINAL)))


def _flash(project, msg):
    st.session_state[f"flash_{project}"] = msg


def _act(proj, project, act):
    """타임라인에서 온 동작을 처리한다."""
    kind = act.get("type")
    if kind == "select":
        st.session_state[f"ed_sel_{project}"] = (int(act["a"]), int(act["b"]))
    elif kind == "bound":
        t = editor.move_bound(proj, int(act["i"]), float(act["t"]))
        _flash(project, f"씬 {act['i']}·{act['i'] + 1} 사이 경계를 {mmss(t)}로 옮겼습니다. 재생성하면 영상에 반영됩니다.")
    elif kind == "swap":
        editor.swap(proj, int(act["i"]), int(act["j"]))
        _flash(project, f"씬 {act['i'] + 1}과 씬 {act['j'] + 1} 자리의 영상을 맞바꿨습니다. 재생성하면 영상에 반영됩니다.")


def render(proj, project, running, editing):
    m = p._load(proj / "manifest.json")
    scenes = m["scenes"] if m else []
    if not ready(proj, scenes):
        return
    dis = running or editing
    st.subheader("편집")
    # 넓은 화면에서 영상이 너무 커서 타임라인이 화면 밖으로 밀리지 않게 높이를 화면의 절반 남짓으로 (휴대폰은 폭이 먼저 찬다)
    st.markdown(f"<style>.st-key-{timeline.VIDEO_KEY} video{{max-height:52vh;width:auto;max-width:100%;display:block;margin:0 auto}}"
                "</style>", unsafe_allow_html=True)
    preview, final = proj / p.PREVIEW["file"], proj / p.FINAL["file"]
    video = preview if preview.exists() else final if final.exists() else None
    with st.container(key=timeline.VIDEO_KEY):
        if video:
            st.video(str(video))
        else:
            st.info("미리보기 영상이 없습니다. 아래 **재생성**을 누르면 만듭니다.")
    n_memo, n_src = editor.summary(proj)
    if lack := missing(proj, scenes):
        st.caption(f":orange[영상을 만드는 중이거나 아직 없는 씬: {', '.join(str(i + 1) for i in lack)}]")
    elif video and not p.fresh(proj, p.PREVIEW):
        st.caption(":orange[편집한 내용이 아직 영상에 반영되지 않았습니다. **재생성**을 누르세요.]")

    key = f"ed_sel_{project}"
    a, b = st.session_state.get(key, (0, 0))
    a, b = min(a, len(scenes) - 1), min(b, len(scenes) - 1)
    act = timeline.timeline(editor.slots(proj), (a, b), editor.MIN_SLOT, disabled=dis, key=f"tl_{project}")
    if act and not dis:
        _act(proj, project, act)
        st.rerun()

    s_a, s_b = scenes[a], scenes[b]
    lyrics = " / ".join(s["lyrics"] for s in scenes[a:b + 1] if s.get("lyrics")) or "(간주)"
    st.markdown(f"**씬 {a + 1}" + (f"–{b + 1}" if b > a else "") + f"** · {mmss(s_a['start'])}–{mmss(s_b['end'])} · {lyrics}")
    memo = editor.memo_at(proj, a, m)
    notes = [f"씬 {s['id'] + 1}: {editor.source_label(s)}" for s in scenes[a:b + 1] if s.get("source")]
    if memo:
        notes.insert(0, f"메모 (씬 {memo[1]['a'] + 1}–{memo[1]['b'] + 1}, {editor.MODES[memo[1]['mode']]}): {memo[1]['text']}")
    for line in notes:
        st.caption(line)

    t_memo, t_copy, t_up, t_back = st.tabs(["메모", "복사·붙여넣기", "내 영상", "원래대로"])
    with t_memo:
        _memo_form(proj, project, a, b, memo, dis)
    with t_copy:
        clip = st.session_state.get(f"ed_clip_{project}")
        if st.button("이 구간 복사", key=f"copy_{project}", width="stretch", disabled=dis):
            st.session_state[f"ed_clip_{project}"] = (a, b)
            st.rerun()
        if clip:
            st.caption(f"복사한 구간: 씬 {clip[0] + 1}" + (f"–{clip[1] + 1}" if clip[1] > clip[0] else ""))
            if st.button(f"씬 {a + 1} 자리부터 붙여넣기", key=f"paste_{project}", type="primary", width="stretch", disabled=dis):
                got = editor.paste(proj, clip, a)
                _flash(project, f"씬 {got[0] + 1}–{got[-1] + 1} 자리에 붙여 넣었습니다. 재생성하면 영상에 반영됩니다.")
                st.rerun()
        st.caption("복사한 씬 영상이 자리 길이보다 길면 뒤를 자르고, 짧으면 마지막 화면을 늘립니다. 순서 바꾸기는 타임라인의 **순서**를 켜고 끌어 놓습니다.")
    with t_up:
        v = st.session_state.setdefault(f"upv_{project}", 0)
        up = st.file_uploader("영상 (이 구간 길이에 맞춰 넣는다)", type=VID, key=f"up_{project}_{v}", disabled=dis)
        if up and st.button("이 구간에 넣기", key=f"put_{project}", type="primary", width="stretch", disabled=dis):
            editor.put_video(proj, a, b, up.getvalue(), Path(up.name).suffix or ".mp4")
            st.session_state[f"upv_{project}"] = v + 1
            _flash(project, f"씬 {a + 1}" + (f"–{b + 1}" if b > a else "") + " 자리에 내 영상을 넣었습니다. 재생성하면 영상에 반영됩니다.")
            st.rerun()
        st.caption("영상 소리는 쓰지 않습니다 (노래만). 비율이 다르면 검은 여백을 붙이고, 짧으면 마지막 화면을 늘립니다.")
    with t_back:
        st.button("이 구간 편집 지우기 (바꿔 넣은 영상·대기 중 메모)", key=f"revert_{project}", width="stretch", disabled=dis,
                  on_click=lambda: (editor.revert(proj, a, b), _flash(project, "원래대로 돌렸습니다.")))
        st.caption("재생성으로 이미 다시 만든 구간은 예전 영상으로 돌아가지 않습니다.")

    if pend := editor.pending(proj, m):
        with st.expander(f"재생성하면 반영될 메모 {len(pend)}개"):
            for mid, mm in sorted(pend.items(), key=lambda kv: kv[1]["a"]):
                c1, c2 = st.columns([4, 1])
                c1.caption(f"씬 {mm['a'] + 1}–{mm['b'] + 1} · {editor.MODES[mm['mode']]} · {mm['text']}"
                           + (" · 시작 그림" if mm.get("start") else "") + (" · 끝 그림" if mm.get("end") else ""))
                c2.button("지우기", key=f"delmemo_{mid}", on_click=editor.delete_memo, args=(proj, mid), disabled=dis)

    st.divider()
    u, r, f = st.columns(3)
    u.button("되돌리기", width="stretch", disabled=dis or not editor.can_undo(proj), on_click=editor.undo, args=(proj,),
             help="마지막 편집 하나를 되돌립니다 (재생성 전까지)")
    if r.button("재생성", type="primary", width="stretch", disabled=dis,
                help="메모 구간을 다시 만들고(시간이 걸린다), 직접 편집과 함께 음원·가사를 넣어 미리보기(720p)를 다시 합성합니다"):
        n = editor.apply_memos(proj)
        p.start(proj)
        _flash(project, f"재생성을 시작했습니다. 메모 {n}개 구간을 다시 만듭니다." if n else "재생성을 시작했습니다 (합성만).")
        st.rerun()
    if f.button("최종 생성", width="stretch", disabled=dis or bool(n_memo) or bool(lack),
                help="지금 편집 그대로 1080p 고화질로 합성합니다. 끝나면 아래에서 내려받습니다"
                     + (" (대기 중 메모가 있거나 영상이 없는 씬이 있으면 재생성 먼저)" if n_memo or lack else "")):
        p.start(proj, "final")
        _flash(project, "최종 영상(1080p)을 만들기 시작했습니다. 끝나면 아래에 다운로드 버튼이 나옵니다.")
        st.rerun()
    st.caption(f"대기 중 메모 {n_memo}개 · 바꿔 넣은 자리 {n_src}곳. 메모 구간을 다시 만드는 데는 씬마다 몇 분 걸립니다.")
    if p.fresh(proj, p.FINAL):
        dkey = f"dl_{project}_{hashlib.md5(str(final.stat().st_mtime).encode()).hexdigest()[:6]}"
        if st.session_state.get(dkey):
            st.download_button("다운로드 (1080p)", final.read_bytes(), file_name=f"{project}.mp4", mime="video/mp4",
                               type="primary", width="stretch", on_click="ignore")
        else:
            st.button("다운로드 준비", width="stretch", on_click=partial(st.session_state.__setitem__, dkey, True))
        st.warning("아동 콘텐츠입니다. 업로드 전에 끝까지 직접 확인하세요.")
    elif final.exists():
        st.caption("최종 영상 이후에 편집이 바뀌었습니다. 내려받으려면 **최종 생성**을 다시 누르세요.")


def _memo_form(proj, project, a, b, memo, dis):
    cur = memo[1] if memo and memo[1]["a"] == a and memo[1]["b"] == b else None
    sig = hashlib.md5(f"{a}-{b}-{cur and cur['text']}".encode()).hexdigest()[:6]
    with st.form(f"memo_{project}_{sig}", border=False):
        mode = st.radio("방식", list(editor.MODES), format_func=editor.MODES.get, horizontal=True,
                        index=list(editor.MODES).index(cur["mode"]) if cur else 0,
                        help="지금 장면 고치기: 지금 화면에서 메모한 것만 바꿈 (캐릭터·구도 유지). 새 장면 그리기: 메모대로 처음부터 그림")
        text = st.text_area("프롬프트 (한국어로 써도 됩니다)", cur["text"] if cur else "", height=100,
                            placeholder="예: 배경을 별이 빛나는 밤하늘로 바꾸고, 강아지가 바위에 앉아 하늘을 올려다본다")
        start = st.file_uploader("시작 이미지 (선택)", type=IMG, help="넣으면 이 그림에서 시작합니다 (16:9로 가운데를 자름)")
        end = st.file_uploader("끝 이미지 (선택)", type=IMG, help="넣으면 구간 마지막 씬 영상이 이 그림에서 끝납니다")
        saved = st.form_submit_button("메모 저장", type="primary", disabled=dis, width="stretch")
    if saved:
        if not text.strip():
            st.error("프롬프트를 쓰세요.")
            return
        editor.save_memo(proj, a, b, mode, text, start.getvalue() if start else None, end.getvalue() if end else None)
        _flash(project, f"씬 {a + 1}" + (f"–{b + 1}" if b > a else "") + " 메모를 저장했습니다. 재생성하면 이 구간을 다시 만듭니다.")
        st.rerun()
    st.caption("노래·말하기·웃기처럼 입을 움직이는 동작은 쓰지 마세요 (얼굴이 무섭게 바뀐다). 메모 구간은 새 컷이 됩니다.")
