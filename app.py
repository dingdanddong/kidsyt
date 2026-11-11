"""음원·가사·캐릭터 이미지로 어린이 노래 3D 애니메이션을 만드는 화면.

실행: streamlit run app.py
작업은 pipeline.start()로 별도 프로세스에서 돌아서, 브라우저를 닫아도 계속된다.
"""

import hashlib
import re
import shutil
from functools import partial
from pathlib import Path

import httpx
import ollama
import streamlit as st
from PIL import Image, ImageOps

import characters_page
import editor_page
import library as lib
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
if p.PLAN_MODEL not in models:
    st.error(f"Ollama 모델이 없습니다. `ollama pull {p.PLAN_MODEL}`로 받으세요.")
    st.stop()
if p.VLM_MODEL not in models and p.VLM_FALLBACK not in models:
    st.error(f"Ollama 검수 모델이 없습니다. `ollama pull {p.VLM_MODEL}`로 받으세요 (약 20GB).")
    st.stop()
if p.VLM_MODEL not in models:
    st.info(f"검수는 지금 작은 모델({p.VLM_FALLBACK})로 합니다. `ollama pull {p.VLM_MODEL}`(약 20GB)로 받으면 더 정확해집니다.")
try:
    httpx.get(f"{p.COMFY}/system_stats", timeout=2)
except httpx.HTTPError:
    st.warning(f"ComfyUI({p.COMFY})가 꺼져 있습니다. 키프레임·영상 단계 전에 켜 두세요.")
if missing := [f for f in ("keyframe.json", "i2v.json") if not (p.WORKFLOWS / f).exists()]:
    st.warning(f"ComfyUI 워크플로가 없습니다: `workflows/{'`, `workflows/'.join(missing)}` (README 참고)")

with st.sidebar:
    mode = st.radio("화면", ["프로젝트", "캐릭터"], horizontal=True, key="mode", label_visibility="collapsed")
if mode == "캐릭터":
    characters_page.render()
    st.stop()

p.PROJECTS.mkdir(exist_ok=True)
names = sorted((d.name for d in p.PROJECTS.iterdir() if d.is_dir()), key=lambda n: -(p.PROJECTS / n).stat().st_mtime)

NEW = "＋ 새 프로젝트"
# 저장소와 연결되지 않은 이 프로젝트의 캐릭터 사진(사진으로 추가했거나 저장소 전에 만든 프로젝트)을 수정할 때 그대로 두는 선택지
KEEP = "이 프로젝트 사진 그대로 (저장소에 없음)"
PHOTO = "＋ 사진으로 추가 (이 프로젝트만)"  # 학습 없이 이 프로젝트에서만 쓰는 캐릭터


def m_has_plan(proj):
    """콘티로 기획을 마친 프로젝트인지 (움직임 다시 기획을 할 수 있는지)."""
    m = p._load(proj / "manifest.json")
    return bool(m and "story" in m and any(s.get("motion_prompt") for s in m["scenes"]))


def trained():
    return [n for n in lib.names() if lib.lora(n).get("state") == "done"]


def char_slot(key, slot=None, old_desc=""):
    """캐릭터 칸 하나: 학습을 마친 저장소 캐릭터를 고르거나, 이 프로젝트에서만 쓸 캐릭터 사진을 올린다(PHOTO).
    사진으로 넣은 캐릭터는 저장소에 넣지 않고 학습(LoRA)도 없이 참조 사진만으로 그린다. 여러 영상에 쓸 캐릭터는 캐릭터 화면에서 학습한다.
    slot: 수정할 때 기존 칸 {"old": 프로젝트에 저장된 사진, "lib": 연결된 저장소 캐릭터}, old_desc: 그 칸의 설명.
    기존 캐릭터를 그대로 두면 사진·설명도 그대로 쓴다. 학습 전이거나 저장소에 없는 기존 캐릭터도 목록 맨 앞에 남겨 둔다.
    → {"old": 그대로 쓰는 기존 사진, "lib": 저장소 캐릭터, "img": 새로 올린 사진, "photo": 사진 칸을 골랐는지, "desc": 설명}"""
    slot = slot or {"old": None, "lib": None}
    cur = slot["lib"] or (KEEP if slot["old"] else None)
    options = trained()
    if cur and cur not in options:
        options.insert(0, cur)
    options.append(PHOTO)
    choice = st.selectbox("캐릭터", options, index=options.index(cur) if cur else None, key=f"{key}_lib",
                          placeholder="학습한 캐릭터 고르기 또는 사진으로 추가",
                          format_func=lambda n: n if n in (KEEP, PHOTO) else characters_page.label(n))
    empty = {"old": None, "lib": None, "img": None, "photo": False, "desc": ""}
    if choice is None:
        return empty
    if choice == PHOTO:
        img = st.file_uploader("사진", type=["png", "jpg", "jpeg", "webp"], key=f"{key}_photo",
                               help="캐릭터 한 명이 크게 나온 사진. 투명 배경 PNG도 된다 (흰 배경에 얹어 쓴다). "
                                    "저장소에 넣지 않고 학습도 하지 않는다. 나중에 프로젝트 화면에서 저장소에 등록할 수 있다")
        if img:
            st.image(img)
        desc = st.text_input("설명", key=f"{key}_desc_photo", placeholder="노란 병아리, 빨간 모자, 동그란 몸")
        return {**empty, "img": img, "photo": True, "desc": desc.strip()}
    keep = choice == cur
    st.image(slot["old"] if keep else str(lib.base(choice) or lib.char_dir(choice) / "image.png"))
    desc = st.text_input("설명", old_desc if keep else lib.meta(choice)["desc"], key=f"{key}_desc_{choice}")
    return {**empty, "old": slot["old"] if keep else None, "lib": None if choice == KEEP else choice, "desc": desc.strip()}


def filled(c):
    """고른 칸인지 (추가만 하고 아무것도 고르지 않은 칸은 무시한다)."""
    return bool(c["old"] or c["lib"] or c["photo"])


def slots_error(slots):
    """사진 칸에 사진이 없거나, 캐릭터 설명이 비었거나, 같은 캐릭터를 두 칸에 골랐으면 오류 문구."""
    if any(c["photo"] and not c["img"] for c in slots):
        return "사진으로 추가한 칸에 사진을 올리세요."
    if not all(c["desc"] for c in slots):
        return "캐릭터 설명을 채우세요."
    picked = [c["lib"] for c in slots if c["lib"]]
    if len(set(picked)) < len(picked):
        return "같은 캐릭터를 두 칸에 골랐습니다."
    return None


def save_slots(proj, slots):
    """프로젝트 캐릭터 폴더를 1번부터 다시 쓴다. 저장소 캐릭터는 이름으로 연결한다 (키프레임에 그 캐릭터의 LoRA가 걸린다).
    사진으로 추가한 캐릭터는 이름 파일 없이 사진·설명만 둔다 (학습 없이 참조 사진으로 그린다).
    3D 기준 그림이 있으면(저장소에서 골랐거나 이 프로젝트에서 골랐으면) 그 그림을 캐릭터 그림으로, 원본은 2d/에 둔다."""
    def load(path):  # 기존 사진은 폴더를 지우기 전에 메모리로 읽어 둔다. 휴대폰 사진은 회전 정보대로 세운다
        return ImageOps.exif_transpose(Image.open(path)).copy()

    imgs, origs = [], []
    for c in slots:
        if c["old"]:
            orig = Path(c["old"]).parent / "2d" / Path(c["old"]).name
            imgs.append(load(c["old"]))
            origs.append(load(orig) if orig.exists() else None)
        elif c["img"]:
            imgs.append(load(c["img"]))
            origs.append(None)
        else:
            b = lib.base(c["lib"])
            imgs.append(load(b or lib.char_dir(c["lib"]) / "image.png"))
            origs.append(load(lib.char_dir(c["lib"]) / "image.png") if b else None)
    shutil.rmtree(proj / "characters", ignore_errors=True)
    (proj / "characters").mkdir(parents=True)
    for k, (im, orig, c) in enumerate(zip(imgs, origs, slots), 1):
        im.save(proj / "characters" / f"{k}.png")
        if orig is not None:
            (proj / "characters" / "2d").mkdir(exist_ok=True)
            orig.save(p.char_2d(proj, k))
        (proj / "characters" / f"{k}.txt").write_text(c["desc"])
        if c["lib"]:
            (proj / "characters" / f"{k}.name").write_text(c["lib"])

with st.sidebar:
    # 처음 열면 가장 최근 프로젝트. 만든 직후에는 그 프로젝트 (선택 칸이 생긴 뒤에는 값을 못 바꿔서 다음 실행에서 고른다).
    # 기본값은 index 대신 저장된 값으로 준다. 둘 다 주면 Streamlit이 경고를 띄운다.
    if "select_next" in st.session_state:
        st.session_state.project = st.session_state.pop("select_next")
    if st.session_state.get("project") not in [NEW, *names]:
        st.session_state.project = names[0] if names else NEW
    project = st.selectbox("프로젝트", [NEW, *names], key="project")
    st.divider()
    if project == NEW:
        # form은 안에서 칸을 늘릴 수 없어서 일반 입력칸으로 둔다. 만들고 나면 fv를 올려 입력칸을 비운다.
        fv = st.session_state.setdefault("form_v", 0)
        n_chars = st.session_state.setdefault("n_chars", 1)
        name = st.text_input("이름", key=f"name_{fv}")
        scenario = st.text_area("시나리오", placeholder="어떤 내용의 영상인지: 줄거리, 분위기, 배경 등", key=f"scenario_{fv}")
        song = st.file_uploader("음원", type=["mp3", "wav", "m4a", "flac"], key=f"song_{fv}")
        lyrics = st.text_area("가사 (한 줄에 한 소절)", height=200, key=f"lyrics_{fv}")
        chars = []
        st.caption("캐릭터 칸: 학습한 캐릭터를 고르거나, 이 영상에서만 쓸 캐릭터는 **사진으로 추가**를 고른다 (학습 없이 사진만으로 그림). "
                   "여러 영상에 쓸 캐릭터는 위 **캐릭터** 화면에서 만들고 학습하면 더 잘 지켜진다.")
        for i in range(n_chars):
            with st.container(border=True):
                st.markdown(f"**캐릭터 {i + 1}**")
                chars.append(char_slot(f"char_{fv}_{i}"))
        if st.button("＋ 캐릭터 추가", width="stretch"):
            st.session_state.n_chars += 1
            st.rerun()
        if st.button("만들기", type="primary", width="stretch"):
            name = re.sub(r'[\\/:*?"<>|]', "", name).strip(". ")  # 폴더 이름으로 쓰므로 경로 문자 제거
            chars = [c for c in chars if filled(c)]  # 추가만 하고 고르지 않은 칸은 무시
            if not (name and scenario.strip() and song and lyrics.strip() and chars):
                st.error("이름·시나리오·음원·가사·캐릭터(1명 이상)를 모두 채우세요.")
            elif err := slots_error(chars):
                st.error(err)
            elif name in names or name == NEW:
                st.error("이미 있는 이름입니다.")
            else:
                proj = p.PROJECTS / name
                proj.mkdir(parents=True)
                (proj / "scenario.txt").write_text(scenario)
                (proj / f"song{Path(song.name).suffix.lower()}").write_bytes(song.getvalue())
                (proj / "lyrics.txt").write_text(lyrics)
                save_slots(proj, chars)
                st.session_state.update(select_next=name, form_v=fv + 1, n_chars=1)
                st.rerun()
    else:
        proj = p.PROJECTS / project
        chars = p.characters(proj)
        # ev: 수정할 때마다 올려서 칸 상태를 새로 만든다. 같은 키를 다시 쓰면 저장 뒤에도 예전 값이 보이거나
        # 취소한 수정 내용이 다시 나온다.
        ev = st.session_state.setdefault("edit_v", 0)
        if st.session_state.get("editing") != project:
            # 저장된 입력을 같은 칸에 채워 보기 전용으로 보여준다.
            # 파일 칸에는 저장된 파일을 다시 넣을 수 없어서 음원은 재생기, 사진은 그림으로 보여준다.
            st.text_input("이름", project, disabled=True, key=f"v_name_{project}_{ev}")
            st.text_area("시나리오", (proj / "scenario.txt").read_text(), disabled=True, key=f"v_scenario_{project}_{ev}")
            st.caption("음원")
            st.audio(str(p.song(proj)))
            st.text_area("가사 (한 줄에 한 소절)", (proj / "lyrics.txt").read_text(), height=200, disabled=True,
                         key=f"v_lyrics_{project}_{ev}")
            for k, (img, desc) in enumerate(chars, 1):
                with st.container(border=True):
                    cname = p.char_name(proj, k)
                    if cname and cname in lib.names():
                        st.markdown(f"**캐릭터 {k}: {characters_page.label(cname)}**")
                        if lib.low_count(cname):
                            st.markdown(f":red[● 기준 미달 학습 이미지 {lib.low_count(cname)}장] (캐릭터 화면에서 확인)")
                    else:
                        st.markdown(f"**캐릭터 {k}** (이 프로젝트 사진, 학습 없음)")
                    st.image(str(img))
                    st.text_input("설명", desc, disabled=True, key=f"v_desc_{project}_{k}_{ev}")
                    if not cname:  # 사진으로 추가했거나 저장소 전에 만든 캐릭터: 저장소에 넣으면 학습해 다른 영상에서도 쓴다
                        new = st.text_input("캐릭터 이름", key=f"reg_{project}_{k}_{ev}",
                                            placeholder="저장소에 넣으면 학습하고 다른 영상에서도 쓸 수 있다")
                        if st.button("캐릭터 저장소에 등록", key=f"regb_{project}_{k}_{ev}", width="stretch"):
                            new = lib.clean_name(new)
                            if not new or new in lib.names():
                                st.error("비었거나 이미 있는 이름입니다.")
                            else:
                                three = p.char_3d(proj, k)  # 3D 기준 그림을 골랐으면 원본과 기준 그림을 함께 넣는다
                                lib.create(new, p.char_2d(proj, k) if three else img, desc, base=img if three else None)
                                (proj / "characters" / f"{k}.name").write_text(new)
                                st.rerun()
            if st.button("수정", width="stretch", disabled=p.running(proj), help="실행 중에는 수정할 수 없습니다"):
                # 캐릭터 칸마다 번호와 상관없는 id를 붙여, 중간 칸을 지워도 다른 칸의 입력이 섞이지 않게 한다
                st.session_state.update(editing=project, edit_v=ev + 1, next_slot=len(chars),
                                        slots=[{"id": i, "old": str(img), "lib": p.char_name(proj, i + 1)}
                                               for i, (img, _) in enumerate(chars)])
                st.rerun()
            # 프로젝트 폴더만 지운다. 캐릭터는 저장소(library/)에 따로 있어서 그대로 남는다 (폴더에는 사진 복사본과 이름만 있다)
            with st.popover("삭제", width="stretch", disabled=p.running(proj), help="실행 중에는 삭제할 수 없습니다"):
                st.write(f"**{project}** 프로젝트의 음원·가사·기획·키프레임·영상·완성 영상을 모두 지웁니다. 되돌릴 수 없습니다. "
                         "캐릭터 화면의 캐릭터와 학습 결과는 그대로 남습니다.")
                if st.button("프로젝트 삭제", type="primary", width="stretch"):
                    if p.running(proj):
                        st.error("실행 중에는 삭제할 수 없습니다.")
                    else:
                        shutil.rmtree(proj)
                        st.rerun()
        else:
            old_desc = {str(img): desc for img, desc in chars}
            st.text_input("이름", project, disabled=True, key=f"e_name_{project}_{ev}", help="이름은 바꿀 수 없습니다")
            scenario = st.text_area("시나리오", (proj / "scenario.txt").read_text(), key=f"e_scenario_{project}_{ev}")
            st.caption("음원")
            st.audio(str(p.song(proj)))
            song = st.file_uploader("음원 교체", type=["mp3", "wav", "m4a", "flac"], key=f"e_song_{project}_{ev}")
            lyrics = st.text_area("가사 (한 줄에 한 소절)", (proj / "lyrics.txt").read_text(), height=200,
                                  key=f"e_lyrics_{project}_{ev}")
            edited = []  # 칸마다 char_slot 결과 {"old", "lib", "img", "photo", "desc"}
            for k, slot in enumerate(st.session_state.slots, 1):
                with st.container(border=True):
                    st.markdown(f"**캐릭터 {k}**")
                    c = char_slot(f"e_{project}_{ev}_{slot['id']}", slot, old_desc.get(slot["old"], ""))
                    if st.button("캐릭터 삭제", key=f"e_del_{project}_{ev}_{slot['id']}"):
                        st.session_state.slots.remove(slot)
                        st.rerun()
                    edited.append(c)
            if st.button("＋ 캐릭터 추가", width="stretch"):
                st.session_state.slots.append({"id": st.session_state.next_slot, "old": None, "lib": None})
                st.session_state.next_slot += 1
                st.rerun()

            # 무엇이 바뀌었는지 보고, 저장하기 전에 어디서부터 다시 만드는지 먼저 보여준다
            edited = [c for c in edited if filled(c)]  # 추가만 하고 고르지 않은 칸은 무시
            changed = set()
            if song:
                changed.add("song")
            if lyrics.strip() != (proj / "lyrics.txt").read_text().strip():
                changed.add("lyrics")
            if (scenario.strip() != (proj / "scenario.txt").read_text().strip()
                    or [(c["old"], c["desc"], c["lib"]) for c in edited]
                    != [(str(img), desc, p.char_name(proj, k)) for k, (img, desc) in enumerate(chars, 1)]):
                changed.add("plan")
            if changed:
                m = p._load(proj / "manifest.json")
                if "song" in changed:
                    redo = "음원이 바뀌어 **보컬 분리부터 전부** 다시 합니다."
                elif "lyrics" in changed:
                    redo = "가사가 바뀌어 **가사 정렬·씬 분할부터** 다시 합니다 (보컬 분리는 그대로)."
                else:
                    redo = "시나리오·캐릭터가 바뀌어 **기획부터** 다시 합니다 (분리·정렬·씬 분할은 그대로)."
                if m:
                    n = len(m["scenes"])
                    redo += f" 키프레임과 씬 {n}개 영상을 모두 새로 만들어 약 {n * p.SEEDS * p.CLIP_SEC / 3600:.1f}시간 걸립니다."
                if (proj / "final.mp4").exists():
                    redo += " 지금 완성 영상은 `final_이전_날짜.mp4`로 남겨 둡니다."
                st.warning(redo + " 저장한 뒤 실행 버튼을 누르면 그 단계부터 이어서 합니다.")
            save, cancel = st.columns(2)
            if save.button("저장", type="primary", width="stretch", disabled=not changed):
                if not (scenario.strip() and lyrics.strip() and edited):
                    st.error("시나리오·가사·캐릭터(1명 이상)를 모두 채우세요.")
                elif err := slots_error(edited):
                    st.error(err)
                elif p.running(proj):
                    st.error("실행 중에는 저장할 수 없습니다. 중지하거나 끝난 뒤에 저장하세요.")
                else:
                    p.invalidate(proj, changed)  # 결과를 먼저 지운다: 중간에 실패해도 예전 결과가 새 입력과 섞이지 않는다
                    (proj / "scenario.txt").write_text(scenario)
                    (proj / "lyrics.txt").write_text(lyrics)
                    if song:
                        p.song(proj).unlink()  # 확장자가 다를 수 있어서 예전 파일을 지운다
                        (proj / f"song{Path(song.name).suffix.lower()}").write_bytes(song.getvalue())
                    save_slots(proj, edited)
                    st.session_state.update(editing=None, edit_v=ev + 1)
                    st.rerun()
            if cancel.button("취소", width="stretch"):
                st.session_state.update(editing=None, edit_v=ev + 1)
                st.rerun()

if project == NEW:
    st.info("왼쪽에서 새 프로젝트를 만드세요.")
    st.stop()
proj = p.PROJECTS / project
running = p.running(proj)
editing = st.session_state.get("editing") == project  # 수정 중에는 실행하지 않는다 (저장하면 결과를 지우므로)
st.header(project)


shown_current = (proj / "current.json").read_text() if (proj / "current.json").exists() else ""


@st.fragment(run_every=3)
def status():
    """3초마다 실행 로그를 보여준다. 실행이 끝나면 화면 전체를 다시 그려 결과를 띄운다."""
    now = p.running(proj)
    lines = (proj / "run.log").read_text().splitlines() if (proj / "run.log").exists() else []
    starts = [i for i, l in enumerate(lines) if l.startswith(p.RUN_START)]
    log = "\n".join(lines[starts[-1]:] if starts else lines)  # 이번 실행 로그만 (파일 전체는 서버에 그대로 남는다)
    if now:
        st.info("실행 중입니다. 브라우저를 닫아도 계속됩니다.")
    if log:
        st.code("\n".join(log.splitlines()[-15:]), language=None)
    cur = (proj / "current.json").read_text() if (proj / "current.json").exists() else ""
    if now != running or (now and cur != shown_current):
        st.rerun()  # 실행이 시작·종료됐거나 만드는 씬이 바뀌면 화면 전체(버튼·씬 카드)를 다시 그린다


KF_CHOICES = {"klein": ["klein"], "Qwen": ["qwen"], "둘 다 (비교)": ["klein", "qwen"]}
cur_models = p.kf_models(proj)
kf_choice = st.radio(
    "키프레임 모델", list(KF_CHOICES), horizontal=True, disabled=running or editing, key=f"kf_model_{project}",
    index=next((i for i, v in enumerate(KF_CHOICES.values()) if v == cur_models), 0),
    help="klein: 빠름(장당 약 12초), 학습한 캐릭터 LoRA를 씀. Qwen(Qwen-Image-Edit-2511): 참조 사진으로 캐릭터를 더 잘 지키지만 "
         "LoRA를 못 쓰고 느림. 둘 다: 첫 컷에 두 모델 후보를 함께 만들어 검수가 고르고, 나머지 컷은 뽑힌 모델로 만든다. 키프레임 후보에서 어느 모델이 뽑혔는지 "
         "보고 직접 바꿀 수도 있다. 바꾸면 키프레임이 없는 컷부터 적용된다 (모두 새로 하려면 키프레임 재생성).")
if KF_CHOICES[kf_choice] != cur_models:
    p.set_kf_models(proj, KF_CHOICES[kf_choice])
left, regen, cut, mid, right, more = st.columns([1, 1, 1, 1, 1, 1])
if left.button("키프레임까지 실행", disabled=running or editing, width="stretch"):
    p.start(proj, "keyframes")
    st.rerun()
with regen.popover("키프레임 재생성", disabled=running or editing or not (proj / "scenes").exists(), width="stretch"):
    st.write("모든 컷의 키프레임을 지우고 새로 만듭니다. 키프레임에서 시작하는 영상도 함께 지워지고, "
             "완성 영상은 `final_이전_날짜.mp4`로 남습니다. 기획(프롬프트)은 그대로 씁니다.")
    if st.button("지우고 다시 만들기", type="primary"):
        p.reset_keyframes(proj)
        p.start(proj, "keyframes")
        st.rerun()
with more.popover("움직임 다시 기획", disabled=running or editing or not m_has_plan(proj), width="stretch"):
    st.write("캐릭터가 가만히 있는 씬이 많을 때. 노래 정보(빠르기·박자·신나는 정도·후렴), 캐릭터 대표 동작·후렴 안무, "
             "정지 동작 금지 규칙으로 **움직임 프롬프트를 모두 다시 쓰고** 영상을 다시 만듭니다 (컷별 영상 생성으로 바로 시작). "
             "새 컷의 첫 장면 키프레임은 그대로 쓰고, 컷 안 이어지는 씬의 시작 장면은 새 움직임에 맞춰 다시 그립니다. "
             "모든 씬 영상을 다시 만들어 오래 걸립니다.")
    if st.button("움직임 다시 기획하고 만들기", type="primary"):
        p.replan_motion(proj)
        p.start(proj, "clips")
        st.rerun()
if cut.button("컷별 영상 생성", disabled=running or editing, width="stretch",
              help="씬마다 영상을 만들고 합성 전에 멈춥니다. 씬 카드에서 영상을 보고 프롬프트를 고쳐 저장하면 그 씬만 다시 만듭니다. "
                   "다 되면 전체 실행(합성만)"):
    p.start(proj, "clips")
    st.rerun()
if mid.button("전체 실행", type="primary", disabled=running or editing, width="stretch"):
    p.start(proj)
    st.rerun()
if right.button("중지", disabled=not running, width="stretch"):
    p.stop(proj)
    st.rerun()
st.caption("키프레임까지 먼저 돌려 컷마다 첫 장면(캐릭터와 배경)을 확인하고, 컷별 영상 생성(밤새)으로 씬마다 영상을 확인·수정한 뒤 "
           "전체 실행(합성)을 권장합니다. "
           "새 컷은 캐릭터 원본으로 만든 키프레임에서 시작하고, 컷 안에서는 씬마다 앞 씬의 마지막 프레임에서 이어집니다. "
           "중단돼도 다시 누르면 이어서 합니다." + (" 왼쪽에서 수정 중이라 실행할 수 없습니다." if editing else ""))
status()
if flash := st.session_state.pop(f"flash_{project}", None):  # 프롬프트를 저장한 뒤 한 번 보여 준다
    st.success(flash)

final = proj / "final.mp4"
m = p._load(proj / "manifest.json")
scenes = m["scenes"] if m else []
fallbacks = [s["id"] + 1 for s in scenes if (p._load(p.scene_dir(proj, s["id"]) / "qa.json") or {}).get("fallback")]

# 캐릭터 3D 기준 그림: 영상은 모두 3D다. 캐릭터마다 하나를 골라야 기획·키프레임으로 넘어간다 (pipeline.run)
proj_chars = p.characters(proj)
need = [k for k in range(1, len(proj_chars) + 1) if not p.char_3d(proj, k)]
if proj_chars:
    with st.expander("캐릭터 3D 기준 그림" + (f" (고를 캐릭터 {len(need)}명)" if need else ""), expanded=bool(need)):
        st.caption("영상은 모두 3D 애니메이션 영화풍입니다. 캐릭터마다 3D 기준 그림 하나를 고르면 모든 컷이 그 그림을 참조합니다 "
                   "(컷마다 따로 3D로 옮기면 털·재질이 컷마다 달라진다). 저장소에서 기준 그림을 고른 캐릭터는 그 그림을 그대로 씁니다. "
                   "고르거나 바꾸면 키프레임부터 다시 만듭니다.")
        dis = running or editing
        for k, (img, desc) in enumerate(proj_chars, 1):
            with st.container(border=True):
                st.markdown(f"**캐릭터 {k}** · {desc}")
                if p.char_3d(proj, k):
                    a, b, _ = st.columns([1, 1, 2])
                    a.image(str(p.char_2d(proj, k)), caption="원본")
                    b.image(str(img), caption="3D 기준 그림")
                    st.button("다시 고르기", key=f"unbase_{project}_{k}", on_click=p.unpick_base, args=(proj, k), disabled=dis)
                    continue
                cands = p.base_candidates(proj, k)
                if cands:
                    characters_page.base_grid(f"base_{project}_{k}", cands, partial(p.pick_base, proj, k), dis, original=img)
                    st.button("후보 다시 만들기", key=f"rebase_{project}_{k}", on_click=p.redo_bases, args=(proj, k),
                              disabled=dis, help="후보를 지웁니다. 다음 실행에서 새로 만듭니다")
                else:
                    st.image(str(img), width=200, caption="원본")
                    st.caption(f"**키프레임까지 실행**을 누르면 3D 후보 {p.BASE_CANDS}장(klein·Qwen)을 만들고 멈춥니다. 여기서 고른 뒤 다시 실행하세요.")
                st.button("원본 그대로 쓰기 (이미 3D 그림일 때)", key=f"keepbase_{project}_{k}", on_click=p.pick_base,
                          args=(proj, k), disabled=dis)
                characters_page.base_upload(f"upbase_{project}_{k}", partial(p.pick_base, proj, k, None), dis)

has_brand = [n for k, n in (("title", "타이틀"), ("logo", "로고")) if p.brand(proj, k)]
SFX_LEVELS = {"off": "끄기", "small": "작게", "normal": "보통", "big": "크게"}
with st.expander("타이틀·채널 로고·효과음" + (f" ({', '.join(has_brand)})" if has_brand else "")):
    cur_sfx = p.settings(proj).get("sfx", "normal")
    new_sfx = st.segmented_control("효과음", list(SFX_LEVELS), format_func=SFX_LEVELS.get, default=cur_sfx,
                                   key=f"sfx_{project}", disabled=running or editing,
                                   help="화면 글자·효과·전환·타이틀이 나올 때 '뿅'·'반짝'·'슝' 소리를 노래 밑에 깝니다. "
                                        "assets/sfx/<이름>.wav를 넣으면 그 소리를 씁니다 (README). 바꾸면 재생성(합성만)")
    if new_sfx and new_sfx != cur_sfx:
        p.set_setting(proj, "sfx", new_sfx)
        st.rerun()
    st.caption("타이틀: 영상 처음, 첫 가사 자막 전까지(2.5~6초) 얹는 그림. 투명 배경 PNG(글자 로고)는 위쪽 가운데에 튀어나오고, "
               "꽉 찬 그림은 화면 전체를 덮는다. 로고: 영상 내내 왼쪽 위에 작게. 넣거나 바꾸면 완성 영상만 다시 합성한다 (전체 실행).")
    for col, kind, label in zip(st.columns(2), ("title", "logo"), ("타이틀", "채널 로고")):
        with col:
            st.markdown(f"**{label}**")
            cur = p.brand(proj, kind)
            if cur:
                st.image(str(cur), width=280)
                st.button(f"{label} 지우기", key=f"brand_del_{kind}_{project}", on_click=p.set_brand, args=(proj, kind),
                          disabled=running or editing)
            bkey = f"brand_v_{kind}_{project}"
            bv = st.session_state.setdefault(bkey, 0)  # 넣은 뒤 칸을 비우려고 키를 바꾼다
            up = st.file_uploader(label, type=["png", "jpg", "jpeg", "webp"], key=f"brand_{kind}_{project}_{bv}",
                                  disabled=running or editing, label_visibility="collapsed")
            if up and st.button(f"이 그림으로 {'바꾸기' if cur else '넣기'}", key=f"brand_set_{kind}_{project}",
                                disabled=running or editing):
                p.set_brand(proj, kind, up.getvalue())
                st.session_state[bkey] = bv + 1
                st.rerun()

# 편집기: 모든 씬 영상이 있으면 미리보기 + 타임라인 (메모·직접 편집 → 재생성, 최종 생성 → 다운로드)
editor_page.render(proj, project, running, editing)
if fallbacks and editor_page.ready(proj, scenes):
    st.warning(f"대체 처리된 씬(정지 화면 줌): {', '.join(map(str, fallbacks))}. 메모로 다시 만들 수 있습니다.")

# 콘티 없이 예전 방식(한 컷으로 끝까지 이어 붙이기)으로 기획된 프로젝트
if m and "story" not in m and all(s.get("motion_prompt") for s in scenes):
    st.info("예전 방식으로 기획된 프로젝트입니다 (컷 없이 끝까지 이어 붙임). 새 방식(곡 전체 콘티, 컷마다 새 키프레임, "
            "캐릭터별 참조)을 쓰려면 기획부터 다시 하세요. 지금 키프레임·영상은 지워지고, 완성 영상은 `final_이전_날짜.mp4`로 남습니다.")
    st.button("기획부터 다시", on_click=p.invalidate, args=(proj, {"plan"}), disabled=running or editing)

def prompt_editor(box, s, own_kf):
    """씬 카드의 프롬프트 수정: 영상을 보고 움직임(·키프레임) 프롬프트를 고쳐 저장하면 그 씬만 다시 만든다 (pipeline.edit_prompts).
    다른 씬 영상이 다 있으면 바로 컷별 영상 생성을 돌려 고친 씬만 만들고, 아직 없는 씬이 있으면 저장만 한다."""
    i = s["id"]
    mo_only = p.redo_targets(proj, i, False, scenes)
    with_kf = p.redo_targets(proj, i, True, scenes) if own_kf else []
    with box.expander("프롬프트 수정" + (f" (직접 고침 · {s['edited']})" if s.get("edited") else "")):
        st.caption("영상을 보고 고칠 프롬프트를 바꿔 **저장**하면 그 씬만 다시 만듭니다. 한국어로 써도 됩니다 (다시 만들 때 기획 LLM이 "
                   "영어로 옮긴다). 노래·말하기·웃기처럼 입을 움직이는 동작은 쓰지 마세요 (얼굴이 무섭게 바뀐다).")
        st.caption("움직임만 고치면 다시 만드는 씬: " + ", ".join(str(t + 1) for t in mo_only)
                   + (" · 키프레임을 고치면: " + ", ".join(str(t + 1) for t in with_kf)
                      + (" (장면이 이어지게 함께)" if len(with_kf) > 1 else "") if with_kf else ""))
        sig = hashlib.md5((s["motion_prompt"] + s.get("keyframe_prompt", "")).encode()).hexdigest()[:8]
        with st.form(f"edit_{project}_{i}_{sig}", border=False):  # 저장된 값이 바뀌면 칸을 새로 만든다
            mo = st.text_area("움직임 프롬프트 (영상)", s["motion_prompt"], height=110)
            if s.get("motion_prompt_ko"):
                st.caption(f"고친 원문: {s['motion_prompt_ko']}")
            kf_new = None
            if own_kf and s.get("keyframe_prompt"):
                kf_new = st.text_area("키프레임 프롬프트 (" + ("첫 장면 그림" if p.is_shot(s) else "앞 씬 키프레임을 고쳐 그린 시작 장면")
                                      + ")", s["keyframe_prompt"], height=110)
                if s.get("keyframe_prompt_ko"):
                    st.caption(f"고친 원문: {s['keyframe_prompt_ko']}")
            saved = st.form_submit_button("저장", type="primary", disabled=running or editing)
        if not saved:
            return
        new_kf, targets = p.edit_prompts(proj, i, mo, kf_new)
        if not targets:
            st.info("바뀐 것이 없습니다.")
            return
        names = ", ".join(str(t + 1) for t in targets)
        others = all((p.scene_dir(proj, t["id"]) / "clip.mp4").exists() for t in scenes if t["id"] not in targets)
        if others:  # 다른 씬 영상이 다 있으면 고친 씬만 만들어진다
            p.start(proj, "clips")
            msg = f"저장했습니다. {'키프레임부터 ' if new_kf else ''}씬 {names} 영상을 다시 만듭니다."
        else:
            msg = f"저장했습니다. 아직 영상이 없는 씬이 있어 바로 만들지 않습니다. **컷별 영상 생성**을 누르면 씬 {names}도 새 프롬프트로 만듭니다."
        st.session_state[f"flash_{project}"] = msg
        st.rerun()


# 씬별 진행 표시: 지금 만드는 씬 카드 위에 빙글빙글 도는 모달을 덮는다
st.markdown("""<style>
.scene-busy{position:absolute;inset:0;z-index:5;display:flex;flex-direction:column;align-items:center;
justify-content:center;gap:.6rem;background:rgba(255,255,255,.82);border-radius:.5rem;font-weight:600;color:#333}
.scene-busy i{width:42px;height:42px;border:5px solid #ddd;border-top-color:#ff4b4b;border-radius:50%;
animation:scene-spin 1s linear infinite}
@keyframes scene-spin{to{transform:rotate(360deg)}}
[data-testid="stVerticalBlockBorderWrapper"]:has(.scene-busy){position:relative}
</style>""", unsafe_allow_html=True)
current = (p._load(proj / "current.json") or {}) if running else {}

if scenes:
    st.subheader(f"씬 {len(scenes)}개")
for s in scenes:
    d = p.scene_dir(proj, s["id"])
    start = p.start_image(proj, s, scenes)
    shot = p.is_shot(s)
    anchor = p.anchored(proj, s, scenes)  # 컷 안 이어지는 씬인데 자기 키프레임(앞 씬 키프레임을 고쳐 그림)에서 시작
    end = p.end_image(proj, s, scenes)  # 이 씬 영상이 끝나는 그림 (다음 씬 키프레임)
    qa = p._load(d / "qa.json") or {}
    scores = p._load(d / "scores.json") or {}
    kfqa = p._load(d / "kf_qa.json") or {}  # 키프레임 후보 검수 기록
    kf_scores = p._load(d / "kf_scores.json") or {}
    kf_chars = p._load(d / "kf_chars.json") or {}  # 키프레임 후보 캐릭터별 검수 (SAM2)
    drive = p.drive_video(proj, s["id"])  # 특수 동작 뼈대 영상
    with st.container(border=True):
        if current.get("scene") == s["id"]:
            st.markdown(f'<div class="scene-busy"><i></i>{s["id"] + 1}번 씬 {current["stage"]}</div>', unsafe_allow_html=True)
        info, kf, clip = st.columns([2, 1, 1])
        info.markdown(f"**{s['id'] + 1}. {mmss(s['start'])}–{mmss(s['end'])}** · {s['end'] - s['start']:.1f}초"
                      + (" · **새 컷**" if shot and "story" in m else "") + (" · **부분 클로즈업**" if p.detail(s) else "")
                      + (" · **뼈대 영상**" if drive else ""))
        info.caption(s["lyrics"] or "(간주)")
        if s.get("description"):
            info.write(s["description"])
            with info.expander("프롬프트"):
                who = ", ".join(m["story"]["characters"][k - 1] for k in s["cast"]) if "cast" in s else "전원"
                kf_line = (f"키프레임: {p.keyframe_text(s)}\n" if shot and "keyframe_prompt" in s
                           else f"키프레임 (앞 씬 키프레임을 고쳐 그림): {p.anchor_text(s)}\n" if anchor else "")
                if shot and p.regional(s):  # 영역 분할: 띠마다 들어가는 캐릭터별 문장 (왼쪽부터)
                    kf_line += "".join(f"  영역 {i + 1}: {x}\n" for i, x in enumerate(s["keyframe_cast"]))
                spots = " · 자리: " + ", ".join(s["positions"]) if s.get("positions") else ""
                st.text(f"장소: {s.get('location', '-')} · 등장: {who}{spots} · 카메라: {s.get('camera', '-')}\n"
                        f"배경: {s.get('background', '-')}\n"
                        f"{kf_line}움직임: {s.get('motion_prompt', '-')}")
        if s.get("motion_prompt"):
            prompt_editor(info, s, shot or anchor)
        if kfqa.get("fallback"):
            info.warning(kfqa["fallback"])
        if kf_scores:
            sel = kfqa.get("selected", "-")
            with info.expander(f"키프레임 후보 (선택: {kfqa.get('variants', {}).get(sel, sel)}"
                               + (", 직접 고름" if kfqa.get("manual") else "") + ")"):
                for c, sc in kf_scores.items():
                    v = kfqa.get("vlm", {}).get(c)
                    vlm = f" · VLM {'통과' if v['ok'] else '미달'}: {v['reason']}" if v else ""
                    ch = kf_chars.get(c, {})
                    sims = ", ".join(f"{n} {x}" for n, x in ch.get("sims", {}).items())
                    st.text(f"{'▶ ' if c == sel else ''}{c} ({kfqa.get('variants', {}).get(c, '-')}): 유사도 {sc}"
                            + (f" · 캐릭터별 {sims}" if sims else "") + vlm
                            + "".join(f"\n   ✗ {x}" for x in ch.get("problems", [])))
                # 후보 그림을 나란히 보고 직접 고른다 (모델 비교용). 고르면 이 컷 영상은 새 키프레임에서 다시 만든다
                cands = [c for c in kf_scores if (d / c).exists()]
                for row in range(0, len(cands), 3):
                    for col, c in zip(st.columns(3), cands[row:row + 3]):
                        col.image(str(d / c), caption=f"{'▶ ' if c == sel else ''}{kfqa.get('variants', {}).get(c, c)}")
                        col.button("이 후보로", key=f"pick_{project}_{s['id']}_{c}", on_click=p.pick_keyframe,
                                   args=(proj, s["id"], c), disabled=running or editing or c == sel, width="stretch")
        if qa.get("fallback"):
            info.warning(qa["fallback"])
        if scores:
            with info.expander(f"후보 점수 (선정: {qa.get('selected', '-')})"):
                for c, sc in scores.items():
                    v = qa.get("vlm", {}).get(c)
                    vlm = f" · VLM {'통과' if v['ok'] else '미달'}: {v['reason']}" if v else ""
                    sims = ", ".join(f"{n} {x}" for n, x in sc.get("chars", {}).items())
                    st.text(f"{c}: 유사도 {sc['dino']} · 깜빡임 {sc['flicker']}" + (f" · 움직임 {sc['motion']}" if "motion" in sc else "")
                            + (f" · 캐릭터별 {sims}" if sims else "")
                            + vlm + "".join(f"\n   ✗ {x}" for x in sc.get("problems", [])))
        if "effect" in s:  # 화면 그래픽 (기획 LLM이 제안, 여기서 고친다). 바꾸면 완성 영상만 다시 합성한다
            fx_on = [x for x in (s.get("overlay_text"), p.overlays.EFFECTS[s["effect"]] if s["effect"] != "none" else "",
                                 p.overlays.TRANSITIONS[s["transition"]] if s.get("transition", "cut") != "cut" else "") if x]
            with info.expander("화면 그래픽" + (f" ({' · '.join(fx_on)})" if fx_on else "")):
                st.caption("화면 위쪽 큰 글자는 /로 나누면 차례로 바뀐다 (예: 3/2/1/출발!). 전환은 새 컷으로 들어올 때만. "
                           "고치면 영상은 그대로, 완성 영상만 다시 합성한다.")
                fx_dis = running or editing
                k_t = f"fxt_{project}_{s['id']}_{s.get('overlay_text', '')}"  # 저장된 값이 바뀌면 칸을 새로 만든다
                st.text_input("화면 글자", s.get("overlay_text", ""), key=k_t, disabled=fx_dis, placeholder="없음",
                              on_change=lambda i=s["id"], k=k_t: p.set_fx(proj, i, text=st.session_state[k]))
                c1, c2 = st.columns(2)
                k_e = f"fxe_{project}_{s['id']}_{s['effect']}"
                c1.selectbox("효과", list(p.overlays.EFFECTS), index=list(p.overlays.EFFECTS).index(s["effect"]), key=k_e,
                             format_func=p.overlays.EFFECTS.get, disabled=fx_dis,
                             on_change=lambda i=s["id"], k=k_e: p.set_fx(proj, i, effect=st.session_state[k]))
                if shot and s["id"] > 0:
                    trans = s.get("transition", "cut")
                    k_r = f"fxr_{project}_{s['id']}_{trans}"
                    c2.selectbox("들어올 때 전환", list(p.overlays.TRANSITIONS), index=list(p.overlays.TRANSITIONS).index(trans),
                                 key=k_r, format_func=p.overlays.TRANSITIONS.get, disabled=fx_dis,
                                 on_change=lambda i=s["id"], k=k_r: p.set_fx(proj, i, transition=st.session_state[k]))
        with info.expander("특수 동작: 뼈대 영상" + (" (있음)" if drive else "")):
            st.caption("캐릭터가 해 본 적 없는 복잡한 동작이 필요하면 막대기 인간·3D 더미가 그 동작을 하는 영상을 올린다. "
                       "이 씬만 Wan Animate 2가 시작 이미지의 캐릭터에 뼈대의 움직임을 입힌다. 올리거나 지우면 이 씬부터 컷 끝까지 "
                       "영상을 다시 만든다. 팔 없는 캐릭터에 팔 있는 뼈대를 쓰면 팔이 생길 수 있다 (검수가 거른다).")
            if drive:
                st.video(str(drive), muted=True)
                st.button("뼈대 영상 지우기", key=f"drive_del_{s['id']}", on_click=p.set_drive_video, args=(proj, s["id"]),
                          disabled=running or editing)
            dkey = f"{project}_{s['id']}"  # 다른 프로젝트로 옮겨도 올려 둔 파일이 따라가지 않게 프로젝트 이름을 넣는다
            dv = st.session_state.setdefault(f"drive_v_{dkey}", 0)  # 올린 뒤 칸을 비우려고 키를 바꾼다
            up = st.file_uploader("뼈대 영상", type=["mp4", "mov", "webm", "m4v"], key=f"drive_{dkey}_{dv}",
                                  disabled=running or editing, label_visibility="collapsed")
            if up and st.button("이 영상으로 " + ("바꾸기" if drive else "넣기"), key=f"drive_set_{dkey}",
                                disabled=running or editing):
                p.set_drive_video(proj, s["id"], up.getvalue(), Path(up.name).suffix)
                st.session_state[f"drive_v_{dkey}"] = dv + 1
                st.rerun()
        if start.exists():
            kf.image(str(start), caption="컷 첫 장면 키프레임" if shot else "씬 키프레임 (앞 씬 키프레임을 고쳐 그림)" if anchor
                     else "시작 프레임 (앞 씬의 마지막)")
        if end:
            kf.caption("영상은 다음 씬 키프레임에서 끝나게 고정 (FLF)")
        if (d / "clip.mp4").exists():
            clip.video(str(d / "clip.mp4"), muted=True)  # 클립에는 소리가 없다. 소리는 완성 영상의 원곡만
        if any(f.name not in ("keyframe.png", "start.png") and not f.name.startswith("kf") for f in d.glob("*")):
            info.button("영상 다시", key=f"redo_{s['id']}", on_click=p.reset_scene,
                        args=(proj, s["id"]), disabled=running or editing,
                        help="이 씬 영상을 다시 만듭니다. 같은 컷의 뒤 씬이 이 씬 마지막 프레임에서 이어지면(예전 방식) 그 씬도 "
                             "함께 다시 만듭니다. 자기 키프레임에서 시작하는 씬은 그대로 둡니다")
        if (shot or anchor) and start.exists():
            info.button("키프레임부터 다시", key=f"redo_kf_{s['id']}", on_click=p.reset_scene, args=(proj, s["id"]),
                        kwargs={"keyframe": True}, disabled=running or editing,
                        help="이 씬 키프레임부터 다시 만듭니다. 이 키프레임을 고쳐 그린 같은 컷의 뒤 씬과, 이 키프레임에서 끝나는 "
                             "앞 씬 영상도 함께 다시 만듭니다")
