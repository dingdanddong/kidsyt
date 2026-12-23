"""프로젝트 화면의 편집기: 미리보기 영상 + 타임라인 + 고른 구간에 메모·복사·내 영상·원래대로 + 재생성·최종 생성·다운로드.
휴대폰에서도 쓰게 한 줄로 쌓는다 (Streamlit 열은 좁은 화면에서 저절로 아래로 쌓인다)."""

import hashlib
from functools import partial
from pathlib import Path

import streamlit as st

import calibrate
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
    elif kind == "lyric":
        st_, en = editor.set_lyric_time(proj, int(act["k"]), float(act["start"]), float(act["end"]))
        _flash(project, f"자막 {int(act['k']) + 1}번째 줄을 {mmss(st_)}–{mmss(en)}로 옮겼습니다. 재생성하면 영상에 반영됩니다.")


def _video_offset(proj, video, scenes):
    """패키징된 final.mp4(인트로·표지 포함)를 재생할 때 본편 0초가 시작되는 오프셋(초)."""
    if not video or video != proj / p.FINAL["file"] or not video.exists():
        return 0.0
    pkg = [proj / "fx/final_pkg" / f for f in ("intro_1080p.mp4", "cover_1080p.mp4")]
    if any(f.exists() for f in pkg):
        return round(sum(p._clip_dur(f) or 0.0 for f in pkg if f.exists()), 3)
    body = proj / "final_body.mp4"
    body_dur = p._clip_dur(body) if body.exists() else (scenes[-1]["end"] if scenes else 0.0)
    diff = (p._clip_dur(video) or 0.0) - (body_dur or 0.0)
    return round(diff, 3) if diff > 0.5 else 0.0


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
    act = timeline.timeline(editor.slots(proj), (a, b), editor.MIN_SLOT, beats=m.get("beats", []),
                            lyrics=p.subtitle_lines(proj, m), offset=_video_offset(proj, video, scenes),
                            disabled=dis, key=f"tl_{project}", project=project)
    if act and not dis:
        _act(proj, project, act)
        st.rerun()

    s_a, s_b = scenes[a], scenes[b]
    lyrics = " / ".join(s["lyrics"] for s in scenes[a:b + 1] if s.get("lyrics")) or "(간주)"
    st.markdown(f"**씬 {a + 1}" + (f"–{b + 1}" if b > a else "") + f"** · {mmss(s_a['start'])}–{mmss(s_b['end'])} · {lyrics}")
    memo = editor.memo_at(proj, a, m)
    notes = [f"씬 {s['id'] + 1}: {editor.source_label(s)}" for s in scenes[a:b + 1] if s.get("source")]
    for _, v in reversed(editor.memos_in(proj, a, b, m)):  # 구간 첫 씬 것만 보이면 중간 씬 메모가 말없이 지워졌다
        notes.insert(0, f"메모 (씬 {v['a'] + 1}–{v['b'] + 1}, {editor.MODES[v['mode']]}): {v['text']}"
                     + ("" if (v["a"], v["b"]) == (a, b) else " · 이 구간에 메모를 저장하면 지워집니다"))
    for line in notes:
        st.caption(line)

    t_memo, t_fx, t_copy, t_up, t_sub, t_back, t_bgm = st.tabs(["메모", "화면 그래픽", "복사·붙여넣기", "내 영상", "자막", "원래대로", "배경음악"])
    with t_bgm:
        _bgm_tab(proj, project, dis)
    with t_memo:
        _memo_form(proj, project, a, b, memo, dis)
    with t_fx:
        _fx_tab(proj, project, scenes[a:b + 1], dis)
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
            try:
                with st.spinner("영상을 확인하고 바꾸는 중 (24fps, HDR이면 SDR로)…"):
                    editor.put_video(proj, a, b, up.getvalue(), Path(up.name).suffix or ".mp4")
            except ValueError as e:
                st.error(str(e))
            else:
                st.session_state[f"upv_{project}"] = v + 1
                _flash(project, f"씬 {a + 1}" + (f"–{b + 1}" if b > a else "") + " 자리에 내 영상을 넣었습니다. 재생성하면 영상에 반영됩니다.")
                st.rerun()
        st.caption("영상 소리는 쓰지 않습니다 (노래만). 비율이 다르면 검은 여백을 붙이고, 짧으면 마지막 화면을 늘립니다. "
                   "아이폰 HDR 영상은 색이 바래지 않게 SDR로 바꿔 넣습니다.")
    with t_sub:
        _subtitle_tab(proj, project, m, s_a["start"], s_b["end"], dis)
    with t_back:
        st.button("이 구간 편집 지우기 (바꿔 넣은 영상·대기 중 메모)", key=f"revert_{project}", width="stretch", disabled=dis,
                  on_click=lambda: (editor.revert(proj, a, b), _flash(project, "원래대로 돌렸습니다.")))
        st.caption("재생성으로 이미 다시 만든 구간은 예전 영상으로 돌아가지 않습니다.")

    if pend := editor.pending(proj, m):
        with st.expander(f"재생성하면 반영될 메모 {len(pend)}개"):
            for mid, mm in sorted(pend.items(), key=lambda kv: kv[1]["a"]):
                c1, c2 = st.columns([4, 1])
                c1.caption(f"씬 {mm['a'] + 1}–{mm['b'] + 1} · {editor.MODES[mm['mode']]} · {mm['text']}"
                           + (" · 시작 그림" if mm.get("start") else "") + (" · 끝 그림" if mm.get("end") else "")
                           + (" · 배경 유지" if mm.get("keep_bg") else ""))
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
        calibrate.record_final(proj)  # 지금 남아 있는 씬은 받아들인 것: 기준값 보정 기록
        p.start(proj, "final")
        _flash(project, "최종 영상(1080p)을 만들기 시작했습니다. 끝나면 아래에 다운로드 버튼이 나옵니다.")
        st.rerun()
    st.caption(f"대기 중 메모 {n_memo}개 · 바꿔 넣은 자리 {n_src}곳. 메모 구간을 다시 만드는 데는 씬마다 몇 분 걸립니다.")
    if p.fresh(proj, p.FINAL):
        if risks := editor.risk_summary(proj, m):
            st.warning("직접 확인 권장 씬:\n" + "\n".join(f"- 씬 {i}: {' · '.join(rs)}" for i, rs in risks))
        c1 = st.checkbox("1회차 무음 시각 검수 완료 (캐릭터 붕괴·손가락·깜빡임·전환 확인)", key=f"chk_vis_{project}")
        c2 = st.checkbox("2회차 유음 오디오 검수 완료 (자막 싱크·대화 간 호흡·음량 자극 확인)", key=f"chk_aud_{project}")
        if c1 and c2:
            dv, ds = st.columns([3, 1])
            dv.download_button("다운로드 (1080p)", final.read_bytes, file_name=f"{project}.mp4", mime="video/mp4",
                               type="primary", width="stretch", on_click="ignore")
            if (proj / "align.json").exists():
                ds.download_button("자막 (.srt)", p.write_srt(proj).read_text(), file_name=f"{project}.srt",
                                   mime="text/plain", width="stretch", key=f"dl_srt_fin_{project}", on_click="ignore")
        else:
            st.caption("무음·유음 2회 학부모 검수를 모두 체크하면 1080p 다운로드가 열립니다.")
    elif final.exists():
        st.caption("최종 영상 이후에 편집이 바뀌었습니다. 내려받으려면 **최종 생성**을 다시 누르세요.")
    calibration_panel(dis)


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
        keep_bg = st.checkbox("배경 유지", value=bool((cur or {}).get("keep_bg")),
                              help="체크하면 배경·장소는 지금 그대로 두고 메모의 행동·장면만 바꿉니다 (같은 장소 다른 컷의 키프레임을 배경 참조로)")
        reasons = st.multiselect("고치는 이유 (선택)", list(editor.REASONS), default=(cur or {}).get("reasons", []),
                                 format_func=editor.REASONS.get,
                                 help="'캐릭터 깨짐'·'움직임 적음'을 고르면 이 구간 원래 영상의 점수가 검수 기준값 자동 보정에 쓰입니다")
        saved = st.form_submit_button("메모 저장", type="primary", disabled=dis, width="stretch")
    if saved:
        if not text.strip():
            st.error("프롬프트를 쓰세요.")
            return
        editor.save_memo(proj, a, b, mode, text, start.getvalue() if start else None, end.getvalue() if end else None,
                         reasons=reasons, keep_bg=keep_bg)
        _flash(project, f"씬 {a + 1}" + (f"–{b + 1}" if b > a else "") + " 메모를 저장했습니다. 재생성하면 이 구간을 다시 만듭니다.")
        st.rerun()
    st.caption("노래·말하기·웃기처럼 입을 움직이는 동작은 쓰지 마세요 (얼굴이 무섭게 바뀐다). 메모 구간은 새 컷이 됩니다.")


def _fx_tab(proj, project, scenes, dis):
    """고른 구간 씬마다 화면 글자·효과·들어올 때 전환 (기획 LLM이 제안한 값을 고친다). 씬 영상은 그대로, 재생성하면 합성만 다시 한다."""
    fx = p.overlays
    for s in scenes:
        i, eff, trans = s["id"], s.get("effect", "none"), s.get("transition", "cut")
        st.markdown(f"**씬 {i + 1}**" + (" · 새 컷" if p.is_shot(s) else ""))
        k_t = f"fxt_{project}_{i}_{s.get('overlay_text', '')}"  # 저장된 값이 바뀌면(되돌리기 포함) 칸을 새로 만든다
        st.text_input("화면 글자", s.get("overlay_text", ""), key=k_t, disabled=dis, placeholder="없음",
                      on_change=lambda i=i, k=k_t: editor.set_fx(proj, i, text=st.session_state[k]))
        c1, c2 = st.columns(2)
        k_e = f"fxe_{project}_{i}_{eff}"
        c1.selectbox("효과", list(fx.EFFECTS), index=list(fx.EFFECTS).index(eff), key=k_e, format_func=fx.EFFECTS.get,
                     disabled=dis, on_change=lambda i=i, k=k_e: editor.set_fx(proj, i, effect=st.session_state[k]), filter_mode=None)
        if p.is_shot(s) and i > 0:
            k_r = f"fxr_{project}_{i}_{trans}"
            c2.selectbox("들어올 때 전환", list(fx.TRANSITIONS), index=list(fx.TRANSITIONS).index(trans), key=k_r,
                         format_func=fx.TRANSITIONS.get, disabled=dis,
                         on_change=lambda i=i, k=k_r: editor.set_fx(proj, i, transition=st.session_state[k]), filter_mode=None)
        else:
            c2.caption("전환은 새 컷의 첫 씬에만 넣습니다.")
    st.caption("화면 위쪽 큰 글자는 /로 나누면 차례로 바뀝니다 (예: 3/2/1/출발!). 바꾸면 영상은 그대로 두고 재생성 때 합성만 다시 합니다.")


BGM_LABELS = {"off": "끄기", "tiny": "아주 작게", "small": "작게", "normal": "보통", "big": "크게", "huge": "아주 크게"}


def _bgm_tab(proj, project, dis):
    """동화 배경음악: 크기, 지금 곡 듣기, 음악 설명 고치기, 다른 곡으로. 바꾸면 영상은 그대로 두고 재생성 때 합성만 다시 한다
    (곡을 새로 만들 때만 ElevenLabs 크레딧을 쓴다)."""
    cur = p.bgm_level(proj)
    lv = {k: v for k, v in p.BGM_LEVELS.items() if v is not None}
    new = st.segmented_control("배경음악 크기", list(BGM_LABELS), format_func=BGM_LABELS.get, default=cur, key=f"bgm_lv_{project}",
                               disabled=dis, help="처음·끝과 내레이션이 쉬는 곳의 음악 크기 (내레이션 대비): "
                               + ", ".join(f"{BGM_LABELS[k]} {v:+.0f}dB" for k, v in lv.items())
                               + f". 내레이션이 이어지는 동안은 {abs(p.BGM_DUCK_DB):.0f}dB 더 낮게 깔리고, 크기를 바꾸면 함께 움직입니다")
    if new and new != cur:
        p.set_setting(proj, "bgm", new)
        _flash(project, f"배경음악 크기를 '{BGM_LABELS[new]}'(으)로 바꿨습니다. 재생성하면 영상에 반영됩니다.")
        st.rerun()
    songs = sorted((proj / p.BGM_DIR).glob("*.mp3"), key=lambda f: f.stat().st_mtime) if (proj / p.BGM_DIR).exists() else []
    if songs:
        st.caption("지금 곡")
        st.audio(str(songs[-1]))
    else:
        st.caption("아직 곡이 없습니다. 재생성하면 아래 설명대로 만듭니다.")
    prompt = st.text_area("음악 설명 (영어가 잘 맞습니다. 노래·가사는 넣지 않습니다)", p.bgm_prompt(proj), height=90,
                          key=f"bgm_prompt_{project}", disabled=dis)
    c1, c2 = st.columns(2)
    if c1.button("이 설명으로 다시 만들기", key=f"bgm_redo_{project}", width="stretch",
                 disabled=dis or not prompt.strip() or prompt.strip() == p.bgm_prompt(proj)):
        p.set_setting(proj, "bgm_prompt", prompt.strip())
        _flash(project, "음악 설명을 바꿨습니다. 재생성하면 새 곡을 만들어 넣습니다.")
        st.rerun()
    if c2.button("같은 설명으로 다른 곡", key=f"bgm_take_{project}", width="stretch", disabled=dis):
        p.set_setting(proj, "bgm_take", p.settings(proj).get("bgm_take", 0) + 1)
        _flash(project, "재생성하면 같은 설명으로 다른 곡을 만들어 넣습니다.")
        st.rerun()
    st.caption("곡을 새로 만들면 ElevenLabs 크레딧을 씁니다 (1분에 약 900자). 크기만 바꾸면 크레딧 없이 합성만 다시 합니다.")


def _subtitle_tab(proj, project, m, t0, t1, dis):
    """고른 구간에 걸친 자막 줄의 시간을 0.05초 단위로 고친다 (타임라인 아래 자막 막대를 끌어도 된다)."""
    ck, cs = st.columns([2, 1])
    cur_k = p.sub_karaoke(proj)
    new_k = ck.toggle("노래방 자막 효과 (부르는 글자 노란색 채우기)", value=cur_k, key=f"sub_k_{project}", disabled=dis)
    if new_k != cur_k:
        p.set_setting(proj, "karaoke", new_k)
        _flash(project, "자막 효과를 바꿨습니다. 재생성하면 반영됩니다.")
        st.rerun()
    if (proj / "align.json").exists():
        cs.download_button("자막 (.srt) 저장", p.write_srt(proj).read_text(), file_name=f"{project}.srt",
                           mime="text/plain", width="stretch", key=f"dl_srt_{project}", on_click="ignore")
    lines = [x for x in p.subtitle_lines(proj, m) if x["end"] > t0 and x["start"] < t1]
    if not lines:
        st.caption("이 구간에는 자막이 없습니다 (간주).")
        return
    for x in lines:
        st.markdown(f"**{x['k'] + 1}.** {x['text']}" + (" · :orange[고침]" if x["edited"] else ""))
        c1, c2, c3 = st.columns([2, 2, 1])
        sig = f"{project}_{x['k']}_{x['start']}_{x['end']}"  # 저장된 값이 바뀌면 칸을 새로 만든다
        st_ = c1.number_input("시작 (초)", value=float(x["start"]), step=0.05, format="%.2f", key=f"ls_{sig}", disabled=dis)
        en = c2.number_input("끝 (초)", value=float(x["end"]), step=0.05, format="%.2f", key=f"le_{sig}", disabled=dis)
        if (round(st_, 3), round(en, 3)) != (round(x["start"], 3), round(x["end"], 3)):
            editor.set_lyric_time(proj, x["k"], st_, en)
            st.rerun()
        if x["edited"]:
            c3.button("원래대로", key=f"lr_{sig}", on_click=editor.reset_lyric_time, args=(proj, x["k"]), disabled=dis)
    st.caption("자막은 부르기 0.3초 전에 뜨고 다 부른 뒤 1초 남습니다. 타임라인 아래 자막 막대를 끌어도 고칠 수 있습니다 (박자에 붙음).")


def calibration_panel(dis):
    """모든 프로젝트 공통: 사람이 고친 씬·받아들인 씬으로 검수 기준값을 제안하고 적용한다 (calibrate.py)."""
    sug = calibrate.suggestions()
    over = calibrate.overrides()
    with st.expander("검수 기준 자동 보정 (모든 프로젝트)" + (" · 보정값 적용 중" if over else "")):
        st.caption("메모에 '캐릭터 깨짐'·'움직임 적음' 이유를 고르고 재생성한 씬은 '고친 씬', 최종 생성 때 남아 있는 씬은 "
                   "'받아들인 씬'으로 기록됩니다. 둘을 가장 잘 가르는 값을 제안합니다. 적용하면 다음 실행부터 씁니다.")
        for r in sug:
            val = "-" if r["value"] is None else r["value"]
            st.markdown(f"**{r['label']}** (`{r['name']}`): 지금 {r['current']} → 제안 {val}  \n"
                        f"고친 씬 {r['n_bad']} · 받아들인 씬 {r['n_good']} · {r['note']}")
        ready_ = {r["name"]: r["value"] for r in sug if r["value"] is not None}
        c1, c2 = st.columns(2)
        if c1.button("제안값 적용", disabled=dis or not ready_, width="stretch"):
            calibrate.apply(ready_)
            st.rerun()
        if c2.button("기본값으로", disabled=dis or not over, width="stretch"):
            calibrate.reset()
            st.rerun()
