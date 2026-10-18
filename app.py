"""음원·가사·캐릭터 이미지로 어린이 노래 2D 애니메이션을 만드는 화면.

실행: streamlit run app.py
작업은 pipeline.start()로 별도 프로세스에서 돌아서, 브라우저를 닫아도 계속된다.
"""

import re
import shutil
from pathlib import Path

import httpx
import ollama
import streamlit as st
from PIL import Image

import pipeline as p

st.set_page_config(page_title="키즈 애니메이션", layout="wide")
st.title("키즈 애니메이션 만들기")


def mmss(t):
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


if not shutil.which("ffmpeg"):
    st.error("ffmpeg가 없습니다. `./setup.sh`를 실행하세요.")
    st.stop()
try:
    models = [m.model for m in ollama.list().models]
except Exception:
    st.error("Ollama에 연결할 수 없습니다. Ollama 앱을 실행하세요.")
    st.stop()
for m in (p.PLAN_MODEL, p.VLM_MODEL):
    if m not in models:
        st.error(f"Ollama 모델이 없습니다. `ollama pull {m}`로 받으세요.")
        st.stop()
try:
    httpx.get(f"{p.COMFY}/system_stats", timeout=2)
except httpx.HTTPError:
    st.warning(f"ComfyUI({p.COMFY})가 꺼져 있습니다. 키프레임·영상 단계 전에 켜 두세요.")
if missing := [f for f in ("keyframe.json", "i2v.json") if not (p.WORKFLOWS / f).exists()]:
    st.warning(f"ComfyUI 워크플로가 없습니다: `workflows/{'`, `workflows/'.join(missing)}` (README 참고)")

p.PROJECTS.mkdir(exist_ok=True)
names = sorted((d.name for d in p.PROJECTS.iterdir() if d.is_dir()), key=lambda n: -(p.PROJECTS / n).stat().st_mtime)

with st.sidebar:
    # form은 안에서 칸을 늘릴 수 없어서 일반 입력칸으로 둔다. 만들고 나면 fv를 올려 입력칸을 비운다.
    fv = st.session_state.setdefault("form_v", 0)
    n_chars = st.session_state.setdefault("n_chars", 1)
    st.subheader("새 프로젝트")
    name = st.text_input("이름", key=f"name_{fv}")
    scenario = st.text_area("시나리오", placeholder="어떤 내용의 영상인지: 줄거리, 분위기, 배경 등", key=f"scenario_{fv}")
    song = st.file_uploader("음원", type=["mp3", "wav", "m4a", "flac"], key=f"song_{fv}")
    lyrics = st.text_area("가사 (한 줄에 한 소절)", height=200, key=f"lyrics_{fv}")
    chars = []
    for i in range(n_chars):
        with st.container(border=True):
            st.markdown(f"**캐릭터 {i + 1}**")
            img = st.file_uploader("사진", type=["png", "jpg", "jpeg", "webp"], key=f"char_{fv}_{i}")
            desc = st.text_input("설명", placeholder="노란 병아리, 빨간 모자, 동그란 몸", key=f"desc_{fv}_{i}")
            chars.append((img, desc.strip()))
    if st.button("＋ 캐릭터 추가", width="stretch"):
        st.session_state.n_chars += 1
        st.rerun()
    if st.button("만들기", type="primary", width="stretch"):
        name = re.sub(r'[\\/:*?"<>|]', "", name).strip(". ")  # 폴더 이름으로 쓰므로 경로 문자 제거
        chars = [(img, desc) for img, desc in chars if img or desc]  # 추가만 하고 비워 둔 칸은 무시
        if not (name and scenario.strip() and song and lyrics.strip() and chars):
            st.error("이름·시나리오·음원·가사·캐릭터(1명 이상)를 모두 채우세요.")
        elif not all(img and desc for img, desc in chars):
            st.error("캐릭터마다 사진과 설명을 둘 다 넣으세요.")
        elif name in names:
            st.error("이미 있는 이름입니다.")
        else:
            proj = p.PROJECTS / name
            (proj / "characters").mkdir(parents=True)
            (proj / "scenario.txt").write_text(scenario)
            (proj / f"song{Path(song.name).suffix.lower()}").write_bytes(song.getvalue())
            (proj / "lyrics.txt").write_text(lyrics)
            for k, (img, desc) in enumerate(chars, 1):
                Image.open(img).save(proj / "characters" / f"{k}.png")
                (proj / "characters" / f"{k}.txt").write_text(desc)
            st.session_state.update(project=name, form_v=fv + 1, n_chars=1)
            st.rerun()
    project = st.selectbox("프로젝트", names, key="project")

if not project:
    st.info("왼쪽에서 새 프로젝트를 만드세요.")
    st.stop()
proj = p.PROJECTS / project
running = p.running(proj)


@st.fragment(run_every=3)
def status():
    """3초마다 실행 로그를 보여준다. 실행이 끝나면 화면 전체를 다시 그려 결과를 띄운다."""
    now = p.running(proj)
    log = (proj / "run.log").read_text() if (proj / "run.log").exists() else ""
    if now:
        st.info("실행 중입니다. 브라우저를 닫아도 계속됩니다.")
    if log:
        st.code("\n".join(log.splitlines()[-15:]), language=None)
    if running and not now:
        st.rerun()


left, mid, right, _ = st.columns([1, 1, 1, 3])
if left.button("키프레임까지 실행", disabled=running, width="stretch"):
    p.start(proj, "keyframes")
    st.rerun()
if mid.button("전체 실행", type="primary", disabled=running, width="stretch"):
    p.start(proj)
    st.rerun()
if right.button("중지", disabled=not running, width="stretch"):
    p.stop(proj)
    st.rerun()
st.caption("키프레임까지 먼저 돌려 캐릭터가 씬마다 똑같이 나오는지 확인한 뒤 전체 실행(밤새)을 권장합니다. "
           "중단돼도 다시 누르면 이어서 합니다.")
status()

with st.expander("입력"):
    st.markdown("**시나리오**")
    st.write((proj / "scenario.txt").read_text())
    st.audio(str(p.song(proj)))
    cols = st.columns(4)
    for k, (img, desc) in enumerate(p.characters(proj)):
        cols[k % 4].image(str(img), caption=f"{k + 1}. {desc}")
    st.text((proj / "lyrics.txt").read_text())

final = proj / "final.mp4"
m = p._load(proj / "manifest.json")
scenes = m["scenes"] if m else []
fallbacks = [s["id"] + 1 for s in scenes if (p._load(p.scene_dir(proj, s["id"]) / "qa.json") or {}).get("fallback")]
if final.exists():
    st.subheader("완성 영상")
    st.video(str(final))
    st.download_button("다운로드", final.read_bytes, file_name=f"{project}.mp4", mime="video/mp4", on_click="ignore")
    st.warning("아동 콘텐츠입니다. 업로드 전에 끝까지 직접 확인하세요."
               + (f" 특히 대체 처리된 씬: {', '.join(map(str, fallbacks))}" if fallbacks else ""))

if scenes:
    st.subheader(f"씬 {len(scenes)}개")
for s in scenes:
    d = p.scene_dir(proj, s["id"])
    qa = p._load(d / "qa.json") or {}
    scores = p._load(d / "scores.json") or {}
    with st.container(border=True):
        info, kf, clip = st.columns([2, 1, 1])
        link = "컷" if s["link"] == "cut" else "이어짐"
        who = f" · 캐릭터 {', '.join(map(str, s['characters']))}" if s.get("characters") else ""
        info.markdown(f"**{s['id'] + 1}. {mmss(s['start'])}–{mmss(s['end'])}** · {s['end'] - s['start']:.1f}초 · {link}{who}")
        info.caption(s["lyrics"] or "(간주)")
        if s.get("description"):
            info.write(s["description"])
            with info.expander("프롬프트"):
                st.text(f"키프레임: {s['keyframe_prompt']}\n움직임: {s['motion_prompt']}")
        if qa.get("fallback"):
            info.warning(qa["fallback"])
        if scores:
            with info.expander(f"후보 점수 (선정: {qa.get('selected', '-')})"):
                for c, sc in scores.items():
                    v = qa.get("vlm", {}).get(c)
                    vlm = f" · VLM {'통과' if v['ok'] else '미달'}: {v['reason']}" if v else ""
                    st.text(f"{c}: 유사도 {sc['dino']} · 깜빡임 {sc['flicker']}{vlm}")
        if (d / "keyframe.png").exists():
            kf.image(str(d / "keyframe.png"))
        if (d / "clip.mp4").exists():
            clip.video(str(d / "clip.mp4"))
        if any(f.name != "keyframe.png" for f in d.glob("*")):
            info.button("영상 다시", key=f"redo_{s['id']}", on_click=p.reset_scene, args=(proj, s["id"]),
                        disabled=running)
        if s["link"] == "cut" and (d / "keyframe.png").exists():
            info.button("키프레임부터 다시", key=f"redo_kf_{s['id']}", on_click=p.reset_scene,
                        args=(proj, s["id"]), kwargs={"keyframe": True}, disabled=running)
