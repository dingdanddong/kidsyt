"""동작 라이브러리 화면: 사람(아이)이 동작 하나를 하는 영상을 올려 두고, 씬 카드의 '특수 동작'에서 골라 쓴다.
그 씬만 Wan Animate 2가 시작 이미지의 캐릭터에 영상의 움직임·표정을 입힌다 (학습 없이 모든 캐릭터에)."""
from pathlib import Path

import streamlit as st

import pipeline as p

GUIDE = ("**찍는 법** · 동작 하나에 3~5초. 휴대폰을 세워 고정하고 머리부터 발까지 몸 전체가 화면 안에 들어오게. 단색 벽 앞에서, "
         "벽·바닥과 대비되는 원색 옷. 정면 또는 반측면(45°). 캐릭터는 팔다리가 짧으니 팔은 몸 가까이 작게 움직일수록 잘 맞는다. "
         "한 번에 여러 동작을 찍었으면 시작·끝 초를 넣어 동작마다 잘라 넣는다. 문·의자 같은 소품이 필요한 동작은 그 씬 키프레임에 "
         "소품이 손 닿는 자리에 있어야 한다 (없으면 허공을 잡는다).")


def render():
    st.header("동작 라이브러리")
    st.caption(GUIDE)
    v = st.session_state.setdefault("motion_v", 0)  # 넣은 뒤 칸을 비우려고 키를 바꾼다
    with st.container(border=True):
        st.markdown("**동작 넣기**")
        name = st.text_input("동작 이름", key=f"m_name_{v}", placeholder="손 흔들기 (안녕)")
        up = st.file_uploader("동작 영상", type=["mp4", "mov", "webm", "m4v"], key=f"m_up_{v}")
        a, b = st.columns(2)
        start = a.number_input("시작 (초)", 0.0, step=0.1, key=f"m_s_{v}", help="한 영상에 여러 동작을 찍었으면 이 동작이 시작하는 초")
        end = b.number_input("끝 (초, 0이면 끝까지)", 0.0, step=0.1, key=f"m_e_{v}")
        if up:
            st.video(up, muted=True)
        if st.button("라이브러리에 넣기", type="primary", disabled=not (up and name.strip())):
            if end and end <= start:
                st.error("끝 초가 시작 초보다 커야 합니다.")
            else:
                with st.spinner("영상을 다듬어 넣는 중…"):
                    p.add_motion(name, up.getvalue(), Path(up.name).suffix, start or None, end or None)
                st.session_state.motion_v = v + 1
                st.rerun()
    ms = p.motions()
    st.subheader(f"동작 {len(ms)}개")
    for row in range(0, len(ms), 3):
        for col, f in zip(st.columns(3), ms[row:row + 3]):
            with col.container(border=True):
                st.markdown(f"**{f.stem}**")
                st.video(str(f), muted=True)
                st.button("지우기", key=f"m_del_{f.stem}", on_click=p.delete_motion, args=(f.stem,),
                          help="라이브러리에서만 지운다. 이미 씬에 넣은 영상은 그 프로젝트에 복사돼 있어 그대로 남는다")
