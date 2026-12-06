"""음원·가사·캐릭터 이미지로 어린이 노래·동화 2D 애니메이션을 만드는 화면.

실행: streamlit run app.py
작업은 pipeline.start()로 별도 프로세스에서 돌아서, 브라우저를 닫아도 계속된다.
"""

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
import motions_page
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
    mode = st.radio("화면", ["프로젝트", "캐릭터", "동작"], horizontal=True, key="mode", label_visibility="collapsed")
if mode == "캐릭터":
    characters_page.render()
    st.stop()
if mode == "동작":
    motions_page.render()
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
    return [n for n in lib.names() if p.lib_lora(n).get("state") == "done"]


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
                          format_func=lambda n: n if n in (KEEP, PHOTO) else characters_page.label(n), filter_mode=None)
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
    if choice == KEEP:
        desc = st.text_input("설명", old_desc, key=f"{key}_desc_{choice}")
    else:  # 저장소 캐릭터: 캐릭터 화면의 설명을 그대로 쓴다 (고치면 이 캐릭터를 쓰는 프로젝트 모두에 바로 적용)
        desc = lib.meta(choice)["desc"]
        st.caption(f"설명: {desc} (캐릭터 화면에서 고칩니다)")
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
    캐릭터 그림은 원본 (2D 기준 그림은 실행하면 저장소에서 가져오거나 후보를 만들어 고른다). 예전에 3D 기준 그림을 고른 칸은
    2d/의 원본도 함께 옮긴다."""
    def load(path):  # 기존 사진은 폴더를 지우기 전에 메모리로 읽어 둔다. 휴대폰 사진은 회전 정보대로 세운다
        return ImageOps.exif_transpose(Image.open(path)).copy()

    imgs, origs, walks, flats = [], [], [], []
    for c in slots:
        # 걷는 방식·부르는 이름·키·대사 목소리는 그대로 둔 캐릭터면 칸을 옮겨도 따라간다 (폴더를 다시 쓰기 전에 읽어 둔다). 바꾼 칸은 저장소 값
        walks.append({ext: f.read_text() for ext in (".gait", ".nick", ".height", ".voice")
                      if c["old"] and (f := Path(c["old"]).with_suffix(ext)).exists()})
        # 2D 기준 그림·후보도 따라간다 (가사만 고쳐 저장해도 지워져, 사진 캐릭터는 후보를 다시 만들고 다시 골라야 했다)
        old = Path(c["old"]) if c["old"] else None
        flats.append({f.relative_to(old.parent): f.read_bytes() for f in [old.parent / "flat" / old.name,
                      *(old.parent / "flat_cands").glob(f"{old.stem}_*.png")] if f.exists()} if old else {})
        if c["old"]:
            orig = Path(c["old"]).parent / "2d" / Path(c["old"]).name
            imgs.append(load(c["old"]))
            origs.append(load(orig) if orig.exists() else None)
        elif c["img"]:
            imgs.append(load(c["img"]))
            origs.append(None)
        else:
            imgs.append(load(lib.char_dir(c["lib"]) / "image.png"))
            origs.append(None)
    shutil.rmtree(proj / "characters", ignore_errors=True)
    (proj / "characters").mkdir(parents=True)
    for k, (im, orig, c, walk, flat) in enumerate(zip(imgs, origs, slots, walks, flats), 1):
        im.save(proj / "characters" / f"{k}.png")
        for ext, text in walk.items():
            (proj / "characters" / f"{k}{ext}").write_text(text)
        for rel, data in flat.items():  # flat/<옛 번호>.png → flat/<k>.png, flat_cands/<옛 번호>_<n>.png → flat_cands/<k>_<n>.png
            f = proj / "characters" / rel.parent / (f"{k}.png" if rel.parent.name == "flat" else f"{k}_{rel.name.split('_', 1)[1]}")
            f.parent.mkdir(exist_ok=True)
            f.write_bytes(data)
        if orig is not None:
            (proj / "characters" / "2d").mkdir(exist_ok=True)
            orig.save(p.char_2d(proj, k))
        (proj / "characters" / f"{k}.txt").write_text(c["desc"])
        if c["lib"]:
            (proj / "characters" / f"{k}.name").write_text(c["lib"])


@st.cache_data(ttl=3600, show_spinner=False)
def eleven_voices(search=""):
    return p.eleven_voices(search=search)


def voice_picker(key, current=None, label="내레이션 목소리 (ElevenLabs)", narrator=False):
    """동화 내레이션 목소리 (ElevenLabs): 내 계정 목소리 + 공유 라이브러리 한국어 목소리(많이 쓰인 순). 고르면 미리 듣기.
    키가 없거나 API 오류면 이유를 보여 주고 지금 값을 그대로 돌려준다. → {"id", "name", "owner"} 또는 None
    narrator: 캐릭터 대사 목소리 칸. 맨 앞에 '내레이터 목소리 그대로'(None)를 둔다.
    이름 검색 칸: 공유 라이브러리에서 많이 쓰인 40개 밖의 목소리를 이름으로 찾는다."""
    q = st.text_input("목소리 이름 검색", key=f"{key}_q", placeholder="예: Danbi",
                      help="비우면 많이 쓰인 한국어 목소리 40개를 보여 준다. 이름을 적으면 공유 라이브러리에서 그 이름을 찾는다").strip()
    try:
        voices = eleven_voices(q)
    except (RuntimeError, httpx.HTTPError) as e:
        st.warning(f"ElevenLabs 목소리 목록을 못 가져왔습니다: {e}")
        return current
    if current and current.get("id") not in [v["id"] for v in voices]:
        voices = [{**current, "label": f"{current.get('name') or current['id']} (지금 목소리)", "preview": None}] + voices
    if narrator:
        voices = [{"id": None, "label": "내레이터 목소리 그대로", "preview": None}] + voices
    ids = [v["id"] for v in voices]
    i = st.selectbox(label, range(len(voices)), format_func=lambda i: voices[i]["label"], key=key,
                     index=ids.index(current["id"]) if current and current.get("id") in ids else 0 if narrator else None,
                     placeholder="목소리 고르기",
                     help="공유 라이브러리 목소리는 처음 쓸 때 내 계정 목소리에 추가된다 (요금제마다 목소리 수 한도가 있다)", filter_mode=None)
    if i is None or voices[i]["id"] is None:
        return None
    if voices[i].get("preview"):
        st.audio(voices[i]["preview"])
    return {"id": voices[i]["id"], "name": voices[i]["name"], "owner": voices[i].get("owner")}


TONE_HELP = ("문장 앞에 [신나게]처럼 말투를 적으면 그대로 읽습니다. 말투: " + ", ".join(p.NARRATION_TONES)
             + " (화남·분노는 대본에 적은 대사에만 씁니다). 적지 않은 문장은 실행할 때 기획 LLM이 줄거리를 보고 고릅니다 (유아 동화 구연). "
             "캐릭터 대사는 [엄마 | 다정하게]처럼 화자(캐릭터 이름 또는 그 일부)를 적으면 그 캐릭터 목소리로 읽고 그 캐릭터 한 명이 화면에 나옵니다. "
             "대사 목소리는 수정 화면의 캐릭터 칸에서 고릅니다")
INSERT_LABEL = "인서트 컷 허용 (캐릭터 없이 물건·장소만 보여 주는 컷)"
INSERT_HELP = "동화는 한 컷에 캐릭터 한 명만 나온다. 켜면 내레이션이 물건·장소를 말할 때 캐릭터 없는 컷도 쓴다. 바꾸면 기획부터 다시 한다"


def tone_caption(proj):
    """문장마다 정해진 말투 한 줄 (내레이션을 만든 뒤)."""
    lines = (p._load(proj / "align.json") or {}).get("lines", [])
    tones = [f"{i}. {ln['tone']}" for i, ln in enumerate(lines, 1) if ln.get("tone")]
    return "말투: " + " · ".join(tones) if tones else ""


def narration_caption(proj):
    """동화 프로젝트의 내레이션이 무엇인지 한 줄."""
    meta, voice = p._load(proj / p.NARRATION_META), p.tale_voice(proj)["name"]
    if meta:
        return f"내레이션: {'ElevenLabs' if meta['engine'] == 'elevenlabs' else 'macOS 음성'} · {meta.get('voice')}"
    if any(proj.glob("song.*")):
        return "내레이션: 녹음한 파일"
    return f"내레이션: 실행하면 ElevenLabs로 읽습니다 ({voice})"


with st.sidebar:
    # 처음 열면 가장 최근 프로젝트. 만든 직후에는 그 프로젝트 (선택 칸이 생긴 뒤에는 값을 못 바꿔서 다음 실행에서 고른다).
    # 기본값은 index 대신 저장된 값으로 준다. 둘 다 주면 Streamlit이 경고를 띄운다.
    if "select_next" in st.session_state:
        st.session_state.project = st.session_state.pop("select_next")
    if st.session_state.get("project") not in [NEW, *names]:
        st.session_state.project = names[0] if names else NEW
    project = st.selectbox("프로젝트", [NEW, *names], key="project", filter_mode=None)
    st.divider()
    if project == NEW:
        # form은 안에서 칸을 늘릴 수 없어서 일반 입력칸으로 둔다. 만들고 나면 fv를 올려 입력칸을 비운다.
        fv = st.session_state.setdefault("form_v", 0)
        n_chars = st.session_state.setdefault("n_chars", 1)
        kind = st.radio("종류", ["동요", "동화"], horizontal=True, key=f"kind_{fv}",
                        help="동화: 줄거리와 내레이션 대본으로 만든다. 음원 없이 ElevenLabs 목소리가 대본을 읽는다")
        tale = kind == "동화"
        name = st.text_input("이름", key=f"name_{fv}")
        scenario = st.text_area("줄거리" if tale else "시나리오", placeholder="어떤 내용의 영상인지: 줄거리, 분위기, 배경 등",
                                key=f"scenario_{fv}")
        voice, inserts = None, False
        if tale:
            lyrics = st.text_area("내레이션 대본 (한 줄에 한 문장)", height=200, key=f"lyrics_{fv}", help=TONE_HELP)
            voice = voice_picker(f"voice_{fv}", p.ELEVEN_VOICE)
            inserts = st.checkbox(INSERT_LABEL, key=f"insert_{fv}", help=INSERT_HELP)
            song = st.file_uploader("녹음한 내레이션 (선택: 넣으면 목소리 대신 이 녹음을 쓴다)", type=["mp3", "wav", "m4a", "flac"],
                                    key=f"song_{fv}")
        else:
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
            if not (name and scenario.strip() and (song or (tale and voice)) and lyrics.strip() and chars):
                st.error("이름·줄거리·내레이션 대본·목소리(또는 녹음)·캐릭터(1명 이상)를 모두 채우세요." if tale
                         else "이름·시나리오·음원·가사·캐릭터(1명 이상)를 모두 채우세요.")
            elif err := slots_error(chars):
                st.error(err)
            elif name in names or name == NEW:
                st.error("이미 있는 이름입니다.")
            else:
                proj = p.PROJECTS / name
                proj.mkdir(parents=True)
                (proj / "scenario.txt").write_text(scenario)
                if song:
                    (proj / f"song{Path(song.name).suffix.lower()}").write_bytes(song.getvalue())
                (proj / "lyrics.txt").write_text(lyrics)
                if tale:
                    p.set_setting(proj, "mode", "tale")
                    if voice:
                        p.set_setting(proj, "voice", voice)
                    if inserts:
                        p.set_setting(proj, "insert_cuts", True)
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
            tale = p.tale(proj)
            st.text_input("이름", project, disabled=True, key=f"v_name_{project}_{ev}")
            st.text_area("줄거리" if tale else "시나리오", (proj / "scenario.txt").read_text(), disabled=True,
                         key=f"v_scenario_{project}_{ev}")
            st.caption(narration_caption(proj) if tale else "음원")
            if any(proj.glob("song.*")):
                st.audio(str(p.song(proj)))
            st.text_area("내레이션 대본 (한 줄에 한 문장)" if tale else "가사 (한 줄에 한 소절)", (proj / "lyrics.txt").read_text(),
                         height=200, disabled=True, key=f"v_lyrics_{project}_{ev}")
            if tale and (tc := tone_caption(proj)):
                st.caption(tc)
            for k, (img, desc) in enumerate(chars, 1):
                with st.container(border=True):
                    cname = p.char_name(proj, k)
                    if cname and cname in lib.names():
                        st.markdown(f"**캐릭터 {k}: {characters_page.label(cname)}**")
                        if low := lib.low_count(cname):
                            st.markdown(f":red[● 기준 미달 학습 이미지 {low}장] (캐릭터 화면에서 확인)")
                    else:
                        st.markdown(f"**캐릭터 {k}** (이 프로젝트 사진, 학습 없음)")
                    st.image(str(img))
                    st.text_input("설명", desc, disabled=True, key=f"v_desc_{project}_{k}_{ev}")
                    g, opts = p.char_gait(proj, k), [None, *p.GAITS]
                    pick = st.radio("걷는 방식", opts, index=opts.index(g), horizontal=True, key=f"gait_{project}_{k}_{ev}",
                                    format_func=lambda x: p.GAITS.get(x, "정하지 않음"), help=characters_page.GAIT_HELP
                                    + (". 저장소 캐릭터는 캐릭터 화면에서 정한 값을 쓰고, 여기서 바꾸면 이 프로젝트만 바뀐다" if cname else ""))
                    if pick != g:
                        p.set_gait(proj, k, pick)
                        st.rerun()
                    hk = p.char_height(proj, k)
                    if cname:  # 저장소 캐릭터의 키는 캐릭터 화면에서 (설명처럼 늘 따라간다)
                        st.caption(f"키: {hk:.1f} (캐릭터 화면에서 고칩니다)")
                    else:
                        new_h = st.number_input("키", 0.2, 3.0, hk, 0.1, format="%.1f", key=f"height_{project}_{k}_{ev}",
                                                help=characters_page.HEIGHT_HELP)
                        if round(new_h, 2) != round(hk, 2):
                            p.set_height(proj, k, new_h)
                            st.rerun()
                    if not cname:  # 상황 프롬프트에서 이 이름을 쓰면 영어 별명으로 바꾼다 (저장소 캐릭터는 저장소 이름)
                        nick = p.char_nick(proj, k) or ""
                        new = st.text_input("이름", nick, key=f"nick_{project}_{k}_{ev}", placeholder="충치 괴물",
                                            help="배경·상황 프롬프트에 이 이름을 쓰면 캐릭터로 알아봅니다").strip()
                        if new != nick:
                            (proj / "characters" / f"{k}.nick").write_text(new)
                            st.rerun()
                    if not cname:  # 사진으로 추가했거나 저장소 전에 만든 캐릭터: 저장소에 넣으면 학습해 다른 영상에서도 쓴다
                        new = st.text_input("캐릭터 이름", key=f"reg_{project}_{k}_{ev}",
                                            placeholder="저장소에 넣으면 학습하고 다른 영상에서도 쓸 수 있다")
                        if st.button("캐릭터 저장소에 등록", key=f"regb_{project}_{k}_{ev}", width="stretch"):
                            new = lib.clean_name(new)
                            if not new or new in lib.names():
                                st.error("비었거나 이미 있는 이름입니다.")
                            else:
                                flat = p.char_flat(proj, k)  # 2D 기준 그림을 골랐으면 저장소의 2D 기준 그림으로
                                lib.create(new, p.char_original(proj, k), desc, base=flat if flat.exists() else None)
                                (proj / "characters" / f"{k}.name").write_text(new)
                                st.rerun()
            if st.button("수정", width="stretch", disabled=p.running(proj), help="실행 중에는 수정할 수 없습니다"):
                # 캐릭터 칸마다 번호와 상관없는 id를 붙여, 중간 칸을 지워도 다른 칸의 입력이 섞이지 않게 한다
                st.session_state.update(editing=project, edit_v=ev + 1, next_slot=len(chars),
                                        slots=[{"id": i, "old": str(p.char_main(proj, i + 1)), "lib": p.char_name(proj, i + 1)}
                                               for i in range(len(chars))])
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
            old_desc = {str(p.char_main(proj, k)): desc for k, (_, desc) in enumerate(chars, 1)}
            st.text_input("이름", project, disabled=True, key=f"e_name_{project}_{ev}", help="이름은 바꿀 수 없습니다")
            tale = p.tale(proj)
            scenario = st.text_area("줄거리" if tale else "시나리오", (proj / "scenario.txt").read_text(),
                                    key=f"e_scenario_{project}_{ev}")
            cur_voice, voice = p.tale_voice(proj), None
            cur_inserts = inserts = p.settings(proj).get("insert_cuts", False)
            if tale:
                voice = voice_picker(f"e_voice_{project}_{ev}", cur_voice)
                inserts = st.checkbox(INSERT_LABEL, cur_inserts, key=f"e_insert_{project}_{ev}", help=INSERT_HELP)
            st.caption(narration_caption(proj) if tale else "음원")
            if any(proj.glob("song.*")):
                st.audio(str(p.song(proj)))
            song = st.file_uploader("녹음한 내레이션으로 바꾸기 (선택)" if tale else "음원 교체", type=["mp3", "wav", "m4a", "flac"],
                                    key=f"e_song_{project}_{ev}")
            lyrics = st.text_area("내레이션 대본 (한 줄에 한 문장)" if tale else "가사 (한 줄에 한 소절)",
                                  (proj / "lyrics.txt").read_text(), height=200, key=f"e_lyrics_{project}_{ev}",
                                  help=TONE_HELP if tale else None)
            edited = []  # 칸마다 char_slot 결과 {"old", "lib", "img", "photo", "desc"}
            for k, slot in enumerate(st.session_state.slots, 1):
                with st.container(border=True):
                    st.markdown(f"**캐릭터 {k}**")
                    c = char_slot(f"e_{project}_{ev}_{slot['id']}", slot, old_desc.get(slot["old"], ""))
                    if tale:  # 대본에 [이 캐릭터 이름 | 말투]로 적은 대사를 읽는 목소리
                        old_v = p._load(Path(slot["old"]).with_suffix(".voice")) if slot["old"] else None
                        c.update(old_voice=old_v, voice=voice_picker(f"e_cvoice_{project}_{ev}_{slot['id']}", old_v,
                                                                     "대사 목소리 (ElevenLabs)", narrator=True))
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
            if tale and voice and voice.get("id") != (cur_voice or {}).get("id"):
                changed.add("voice")
            if tale and any((c.get("voice") or {}).get("id") != (c.get("old_voice") or {}).get("id") for c in edited):
                changed.add("voice")  # 캐릭터 대사 목소리: 그 캐릭터 대사만 다시 읽는다 (tts/에 저장한 문장은 그대로)
            if (scenario.strip() != (proj / "scenario.txt").read_text().strip() or inserts != cur_inserts
                    or [(c["old"], c["desc"], c["lib"]) for c in edited]
                    != [(str(p.char_main(proj, k)), desc, p.char_name(proj, k)) for k, (_, desc) in enumerate(chars, 1)]):
                changed.add("plan")
            if changed:
                m = p._load(proj / "manifest.json")
                if "song" in changed:
                    redo = ("녹음한 내레이션으로 바뀌어 **내레이션 정렬·씬 분할부터** 다시 합니다." if tale
                            else "음원이 바뀌어 **보컬 분리부터 전부** 다시 합니다.")
                elif "lyrics" in changed:
                    redo = ("대본이 바뀌어 **내레이션·씬 분할부터** 다시 합니다 (같은 문장은 다시 읽지 않습니다)." if tale
                            else "가사가 바뀌어 **가사 정렬·씬 분할부터** 다시 합니다 (보컬 분리는 그대로).")
                elif "voice" in changed and "plan" not in changed:
                    redo = ("목소리가 바뀌어 **내레이션만** 다시 읽고 씬 시간을 맞춥니다. 기획·키프레임·영상은 그대로 두고, "
                            f"길어져 영상이 모자란 씬({p.RETIME_SLACK}초 넘게)만 다시 만듭니다.")
                else:
                    redo = ("줄거리·캐릭터·인서트 컷 설정이 바뀌어 **기획부터** 다시 합니다 (내레이션·씬 분할은 그대로: 대본을 고치지 않으면 다시 읽지 않습니다)."
                            if tale else "시나리오·캐릭터가 바뀌어 **기획부터** 다시 합니다 (분리·정렬·씬 분할은 그대로).")
                if m and changed != {"voice"}:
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
                        for f in proj.glob("song.*"):  # 확장자가 다를 수 있어서 예전 파일을 지운다 (동화는 아직 없을 수 있다)
                            f.unlink()
                        (proj / f"song{Path(song.name).suffix.lower()}").write_bytes(song.getvalue())
                    if "voice" in changed:
                        p.set_setting(proj, "voice", voice)
                    if inserts != cur_inserts:
                        p.set_setting(proj, "insert_cuts", inserts)
                    save_slots(proj, edited)
                    for k, c in enumerate(edited, 1) if tale else []:  # 대사 목소리 (save_slots가 옮긴 예전 값 위에)
                        if c.get("voice"):
                            p._save(proj / "characters" / f"{k}.voice", c["voice"])
                        else:
                            (proj / "characters" / f"{k}.voice").unlink(missing_ok=True)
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


kfb, cut, mid, right, more = st.columns(5)
if kfb.button("키프레임 생성", disabled=running or editing, width="stretch",
              help="내레이션·씬 분할·기획·키프레임까지 하고 멈춥니다. 씬마다 배경·상황 프롬프트를 고쳐 재생성한 뒤 전체 실행으로 영상을 만듭니다"):
    p.start(proj, "keyframes")
    st.rerun()
with more.popover("다시 기획", disabled=running or editing or not m_has_plan(proj), width="stretch"):
    st.write("**표정·행동 다시 기획 (콘티부터)**: 씬마다 가사가 말하는 행동 하나와 표정(기쁨·놀람·힘주기·뿌듯함 등)을 콘티에서 다시 "
             "정하고, 동작은 유아가 따라 할 만큼 천천히, 카메라는 고정으로 키프레임·영상을 모두 새로 만듭니다 (기획부터 전체 실행). "
             "메모로 고친 구간도 새 콘티대로 다시 만들고, 지금 완성 영상은 `final_이전_날짜.mp4`로 남깁니다. 가장 오래 걸립니다.")
    if st.button("표정·행동 다시 기획하고 만들기", type="primary"):
        p.invalidate(proj, {"plan"})
        p.start(proj)
        st.rerun()
    st.divider()
    st.write("**움직임만 다시 기획**: 콘티(장면·표정)와 새 컷의 첫 장면 키프레임은 그대로 두고, 움직임 프롬프트만 가사의 주 동작 "
             "하나를 천천히 하도록 다시 쓰고 영상을 다시 만듭니다 (컷별 영상 생성으로 바로 시작). 컷 안 이어지는 씬의 시작 장면은 "
             "새 움직임에 맞춰 다시 그립니다. 표정을 정하기 전에 기획한 프로젝트는 표정이 바뀌지 않습니다.")
    if st.button("움직임만 다시 기획하고 만들기"):
        p.replan_motion(proj)
        p.start(proj, "clips")
        st.rerun()
if cut.button("컷별 영상 생성", disabled=running or editing, width="stretch",
              help="씬마다 영상을 만들고 합성 전에 멈춥니다. 씬 카드에서 영상을 보고 마음에 안 들면 **영상 다시**로 그 씬만 "
                   "다시 만듭니다. 다 되면 전체 실행(합성만)"):
    p.start(proj, "clips")
    st.rerun()
if mid.button("전체 실행", type="primary", disabled=running or editing, width="stretch"):
    p.start(proj)
    st.rerun()
if right.button("중지", disabled=not running, width="stretch"):
    p.stop(proj)
    st.rerun()
st.caption("전체 실행은 기획·키프레임·영상(밤새)·합성까지 이어서 합니다. 다 되면 아래 편집기에서 메모(프롬프트)·화면 그래픽으로 "
           "고치고 재생성합니다. "
           "새 컷은 캐릭터 원본으로 만든 키프레임에서 시작하고, 컷 안에서는 씬마다 앞 씬의 마지막 프레임에서 이어집니다. "
           "중단돼도 다시 누르면 이어서 합니다." + (" 왼쪽에서 수정 중이라 실행할 수 없습니다." if editing else ""))
status()
if flash := st.session_state.pop(f"flash_{project}", None):  # 편집기에서 무언가 한 뒤 한 번 보여 준다
    st.success(flash)

final = proj / "final.mp4"
m = p._load(proj / "manifest.json")
scenes = m["scenes"] if m else []
fallbacks = [s["id"] + 1 for s in scenes if (p._load(p.scene_dir(proj, s["id"]) / "qa.json") or {}).get("fallback")]

# 캐릭터 2D 기준 그림: 캐릭터마다 하나를 골라야 기획·키프레임으로 넘어간다 (pipeline.run)
proj_chars = p.characters(proj)
need = [k for k in range(1, len(proj_chars) + 1) if not p.char_flat(proj, k).exists()]
if proj_chars:
    with st.expander("캐릭터 2D 기준 그림" + (f" (고를 캐릭터 {len(need)}명)" if need else ""), expanded=bool(need)):
        dis = running or editing
        st.caption("2D 만화 화풍(윤곽선·단색 면)입니다. 캐릭터마다 2D 기준 그림 하나를 고르면 모든 컷이 그 그림을 참조합니다. "
                   "원본이 2D 그림이면 원본 그대로, 사진·3D 그림이면 2D로 옮긴 후보 중에서 고릅니다. 저장소에서 2D 기준 그림을 고른 "
                   "캐릭터는 그 그림을 그대로 씁니다. 고르거나 바꾸면 키프레임부터 다시 만듭니다.")
        for k, (img, desc) in enumerate(proj_chars, 1):
            with st.container(border=True):
                st.markdown(f"**캐릭터 {k}** · {desc}")
                orig = p.char_original(proj, k)
                if p.char_flat(proj, k).exists():
                    a, b, _ = st.columns([1, 1, 2])
                    a.image(str(orig), caption="원본")
                    b.image(str(img), caption="2D 기준 그림")
                    st.button("다시 고르기", key=f"unflat_{project}_{k}", on_click=p.unpick_flat, args=(proj, k), disabled=dis)
                    continue
                cands = p.flat_candidates(proj, k)
                if cands:
                    characters_page.base_grid(f"flat_{project}_{k}", cands, partial(p.pick_flat, proj, k), dis, original=orig)
                    st.button("후보 다시 만들기", key=f"reflat_{project}_{k}", on_click=p.redo_flats, args=(proj, k),
                              disabled=dis, help="후보를 지웁니다. 다음 실행에서 새로 만듭니다")
                else:
                    st.image(str(orig), width=200, caption="원본")
                    st.caption(f"**전체 실행**을 누르면 2D 후보 {p.BASE_CANDS}장을 만들고 멈춥니다. 여기서 고른 뒤 다시 실행하세요.")
                st.button("원본 그대로 쓰기 (이미 2D 그림일 때)", key=f"keepflat_{project}_{k}", on_click=p.pick_flat,
                          args=(proj, k), disabled=dis)
                characters_page.base_upload(f"upflat_{project}_{k}", partial(p.pick_flat, proj, k, None), dis, "2D")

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

# 배경 목록: 배경마다 캐릭터 없는 배경 그림 하나를 골라 두면, 그 배경을 쓰는 새 컷 키프레임이 그 그림을 배경으로 쓴다 (pipeline 배경 목록)
if m and not running and p.sync_backgrounds(proj, m):  # 배경 목록 전에 만든 프로젝트: 배경 글이 같은 씬끼리 묶어 목록을 만든다
    p._save(proj / "manifest.json", m)
bgs = p.bg_list(proj)
bg_names = {b["id"]: b["prompt"] for b in bgs}
need_bg = [i for i in p.bgs_used(proj, m) if not p.bg_image(proj, i).exists()] if m else []
if bgs:
    with st.expander(f"배경 목록 ({len(bgs)}개" + (f", 고를 배경 {len(need_bg)}개)" if need_bg else ")"), expanded=bool(need_bg)):
        dis = running or editing
        st.caption("배경마다 캐릭터 없는 배경 그림 하나를 고르면, 그 배경을 쓰는 새 컷의 키프레임이 그 그림을 배경으로 씁니다 (캐릭터는 "
                   "상황 프롬프트대로 섭니다). 글을 고치면 후보를 새로 만들고, 그림을 올리면 그 그림을 쓰고 글은 그림을 보고 채웁니다. "
                   "그림을 바꾼 뒤 그 배경의 '재생성'으로 그 배경 씬의 키프레임을 다시 그립니다.")
        if any(not p.bg_image(proj, b["id"]).exists() and not p.bg_candidates(proj, b["id"]) for b in bgs) and st.button(
                "배경 그림 후보 만들기", type="primary", disabled=dis, help=f"그림이 없는 배경마다 후보 {p.BG_CANDS}장 (한 장에 40초쯤)"):
            p.start(proj, "backgrounds")
            st.rerun()
        for b in bgs:
            i = b["id"]
            used = p.bg_scenes(proj, i, m)
            with st.container(border=True):
                st.markdown(f"**배경 {i}** · " + (f"씬 {', '.join(str(x + 1) for x in used)}" if used else "쓰는 씬 없음")
                            + (" · 직접 올린 그림" if b.get("upload") else ""))
                img = p.bg_image(proj, i)
                if img.exists():
                    st.image(str(img), width=420)
                    a, c = st.columns(2)
                    if not b.get("upload"):
                        a.button("다시 고르기", key=f"bgun_{project}_{i}", on_click=p.unpick_bg, args=(proj, i), disabled=dis)
                    if (stale := p.bg_stale(proj, i, m)) and c.button(
                            f"재생성 (씬 {len(stale)}개)", key=f"bgre_{project}_{i}", type="primary", disabled=dis,
                            help="이 배경 그림보다 먼저 그린 키프레임을 새 배경으로 다시 그립니다 (그 컷의 뒤 씬도). 영상은 전체 실행에서"):
                        p.redo_bg_scenes(proj, i)
                        p.start(proj, "keyframes")
                        st.rerun()
                elif cands := p.bg_candidates(proj, i):
                    characters_page.base_grid(f"bgc_{project}_{i}", cands, partial(p.pick_bg, proj, i), dis)
                    st.button("후보 다시 만들기", key=f"bgrc_{project}_{i}", on_click=p.redo_bg_cands, args=(proj, i), disabled=dis,
                              help="후보를 지웁니다. 배경 그림 후보 만들기로 새로 만듭니다")
                else:
                    st.caption(f"아직 그림이 없습니다. 위의 '배경 그림 후보 만들기'로 후보 {p.BG_CANDS}장을 만듭니다.")
                new = st.text_area("배경 프롬프트", b["prompt"], height=80, key=f"bgp_{project}_{i}_{hash(b['prompt'])}", disabled=dis,
                                   help="한국어로 써도 됩니다 (영어로 옮깁니다). 바꾸면 그림·후보를 지우고 새 글로 후보를 다시 만듭니다")
                if new.strip() and new.strip() != b["prompt"] and st.button("이 글로 바꾸기", key=f"bgset_{project}_{i}", disabled=dis):
                    p.set_bg_prompt(proj, i, new)
                    st.rerun()
                ukey = f"bgup_v_{project}_{i}"
                uv = st.session_state.setdefault(ukey, 0)  # 올린 뒤 칸을 비우려고 키를 바꾼다
                up = st.file_uploader("그림 올려 바꾸기", type=["png", "jpg", "jpeg", "webp"], key=f"bgup_{project}_{i}_{uv}", disabled=dis)
                if up and st.button("이 그림으로 바꾸기", key=f"bgupset_{project}_{i}", disabled=dis):
                    with st.spinner("그림을 보고 배경 글을 쓰는 중…"):
                        p.upload_bg(proj, up.getvalue(), i)
                    st.session_state[ukey] = uv + 1
                    st.rerun()
                if not used:
                    st.button("이 배경 지우기", key=f"bgdel_{project}_{i}", on_click=p.delete_bg, args=(proj, i), disabled=dis)
        st.markdown("**새 배경**")
        nkey = f"bgnew_v_{project}"
        nv = st.session_state.setdefault(nkey, 0)
        new = st.text_area("새 배경 프롬프트", key=f"bgnew_{project}_{nv}", height=68, disabled=dis,
                           placeholder="예: 햇살 가득한 공원, 왼쪽에 큰 나무가 있다")
        if new.strip() and st.button("글로 추가", key=f"bgadd_{project}", disabled=dis):
            p.add_bg(proj, new)
            st.session_state[nkey] = nv + 1
            st.rerun()
        up = st.file_uploader("그림 올려 추가", type=["png", "jpg", "jpeg", "webp"], key=f"bgnewup_{project}_{nv}", disabled=dis)
        if up and st.button("이 그림으로 추가", key=f"bgaddup_{project}", disabled=dis):
            with st.spinner("그림을 보고 배경 글을 쓰는 중…"):
                p.upload_bg(proj, up.getvalue())
            st.session_state[nkey] = nv + 1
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
regen_all, pending = st.empty(), []  # 배경·상황을 고친 씬들을 한 번에 재생성 (씬 카드를 다 그린 뒤 맨 끝에서 버튼을 채운다)
for s in scenes:
    d = p.scene_dir(proj, s["id"])
    start = p.start_image(proj, s, scenes)
    shot = p.is_shot(s)
    anchor = p.anchored(proj, s, scenes)  # 컷 안 이어지는 씬인데 자기 키프레임(앞 씬 키프레임을 고쳐 그림)에서 시작
    end = p.end_image(proj, s, scenes)  # 이 씬 영상이 끝나는 그림 (다음 씬 키프레임)
    qa = p._load(d / "qa.json") or {}
    scores = p._load(d / "scores.json") or {}
    kfqa = p._load(d / "kf_qa.json") or {}  # 키프레임 검수 기록 (대체 경고)
    drive = p.drive_video(proj, s["id"])  # 특수 동작 뼈대 영상
    with st.container(border=True):
        if current.get("scene") == s["id"]:
            st.markdown(f'<div class="scene-busy"><i></i>{s["id"] + 1}번 씬 {current["stage"]}</div>', unsafe_allow_html=True)
        info, kf, clip = st.columns([2, 1, 1])
        info.markdown(f"**{s['id'] + 1}. {mmss(s['start'])}–{mmss(s['end'])}** · {s['end'] - s['start']:.1f}초"
                      + (" · **새 컷**" if shot and "story" in m else "") + (" · **부분 클로즈업**" if p.detail(s) else "")
                      + (" · **정지 컷(STATIC)**" if s.get("static") else "")
                      + (" · **뼈대 영상**" if drive else ""))
        info.caption(s["lyrics"] or "(간주)")
        if s.get("description"):
            names = m.get("story", {}).get("characters")
            info.write(s["description"] + (f" · 표정: {em}" if (em := p.emotion_names(s, names)) else ""))
            with info.expander("프롬프트"):
                walk = p.gaits(proj)
                who = (", ".join(names[k - 1] for k in s["cast"]) or "없음") if "cast" in s and names else "전원"
                kf_line = (f"키프레임: {p.keyframe_text(s, names, walk)}\n" if shot and "keyframe_prompt" in s
                           else f"키프레임 (앞 씬 키프레임을 고쳐 그림): {p.anchor_text(s, names, walk, p.closer(s, scenes))}\n" if anchor else "")
                spots = " · 자리: " + ", ".join(s["positions"]) if s.get("positions") else ""
                st.text(f"등장: {who}{spots} · 카메라: {s.get('camera', '-')}\n"
                        f"배경 {s.get('bg', '-')}: {s.get('background', '-')}\n"
                        f"{kf_line}움직임: {p.motion_text(s, names, walk) if s.get('motion_prompt') else '-'}")
        is_st = bool(s.get("static"))
        if info.checkbox("정지 컷 (STATIC: I2V 대신 미세 줌)", value=is_st, key=f"static_{project}_{s['id']}",
                         disabled=running or editing) != is_st:
            p.set_scene_static(proj, s["id"], not is_st)
            st.rerun()
        if s.get("keyframe_prompt") and start.exists():  # 배경·상황을 고치면 재생성 (그 씬 키프레임부터)
            bg0, sit0 = s.get("bg"), s.get("keyframe_prompt_ko") or s["keyframe_prompt"]
            bg = info.selectbox("배경", [b["id"] for b in bgs], index=next((n for n, b in enumerate(bgs) if b["id"] == bg0), None),
                                format_func=lambda i: f"배경 {i}: {bg_names[i][:50]}", key=f"bg_{project}_{s['id']}_{bg0}",
                                disabled=running or editing, filter_mode=None, placeholder="배경 목록에서 고르세요",
                                help="배경 목록에서 고릅니다 (배경 글·그림은 배경 목록에서 고칩니다). 배경은 컷 단위라 같은 컷의 뒤 씬도 "
                                     "바뀌고, 컷 중간 씬에서 바꾸면 거기서 새 컷이 됩니다")
            sit = info.text_area("상황 프롬프트", sit0, height=90, key=f"sit_{project}_{s['id']}_{hash(sit0)}", disabled=running or editing,
                                 help="키프레임(시작 장면)과 영상 움직임에 같이 씁니다. 한국어로 써도 됩니다 (영어로 옮깁니다). 캐릭터는 "
                                      "이름(퐁퐁이, 퐁퐁이 엄마, 화면에서 넣은 이름)으로 쓰면 영어 이름으로 바꿉니다. "
                                      "이름을 쓴 캐릭터만 나오고, 아무 이름도 없으면 캐릭터 없이 그립니다")
            edit = (s["id"], bg if bg != bg0 else None, sit if sit != sit0 else None)
            if edit[1:] != (None, None):
                pending.append(edit)
                if info.button("재생성", type="primary", key=f"regen_{project}_{s['id']}", disabled=running or editing,
                               help="이 씬과 같은 컷 뒤 씬의 키프레임을 다시 그립니다 (컷 안이면 앞 씬 영상도). 영상은 전체 실행에서"):
                    p.set_scene_prompts(proj, *edit)
                    p.start(proj, "keyframes")
                    st.rerun()
        if kfqa.get("fallback"):
            info.warning(kfqa["fallback"] + (f"\n보정 가이드: {kfqa['fix_guide_ko']}" if kfqa.get("fix_guide_ko") else ""))
        if qa.get("fallback"):
            info.warning(qa["fallback"])
        if qa.get("fast"):
            info.warning(qa["fast"])
        if qa.get("no_action"):
            info.warning(qa["no_action"])
        if kfqa.get("vlm"):
            with info.expander(f"키프레임 검수 (선정: {kfqa.get('selected', '-')})"):
                for cname, kv in kfqa["vlm"].items():
                    sc_txt = (f"총점 {kv['weighted_score']} [C{kv['character_consistency']}·A{kv['anatomy_fingers']}·T{kv['toddler_friendliness']}]"
                              if "weighted_score" in kv else "")
                    guide = f" · 보정: {kv['fix_guide_ko']}" if kv.get("fix_guide_ko") else ""
                    st.text(f"{cname}: {'통과' if kv.get('ok') else '미달'} {sc_txt} · {kv.get('reason_ko') or kv.get('reason', '')}{guide}")
        if scores:
            with info.expander(f"후보 점수 (선정: {qa.get('selected', '-')})"):
                for c, sc in scores.items():
                    v = qa.get("vlm", {}).get(c)
                    vlm = f" · VLM {'통과' if v['ok'] else '미달'}: {v['reason']}" if v else ""
                    sims = ", ".join(f"{n} {x}" for n, x in sc.get("chars", {}).items())
                    st.text(f"{c}: 유사도 {sc['dino']} · 깜빡임 {sc['flicker']}" + (f" · 움직임 {sc['motion']}" if "motion" in sc else "")
                            + (f" · 캐릭터별 {sims}" if sims else "")
                            + vlm + "".join(f"\n   ✗ {x}" for x in sc.get("problems", [])))
        with info.expander("특수 동작: 동작 영상" + (" (있음)" if drive else "")):
            st.caption("캐릭터가 해 본 적 없는 복잡한 동작이 필요하면 동작 라이브러리에서 고르거나, 사람(아이)·막대기 인간이 그 동작을 "
                       "하는 영상을 올린다. 이 씬만 Wan Animate 2가 시작 이미지의 캐릭터에 그 움직임을 입힌다. 넣거나 지우면 이 씬부터 "
                       "컷 끝까지 영상을 다시 만든다. 팔 없는 캐릭터에 팔 있는 동작을 쓰면 팔이 생길 수 있다 (검수가 거른다).")
            if drive:
                st.video(str(drive), muted=True)
                st.button("동작 영상 지우기", key=f"drive_del_{s['id']}", on_click=p.set_drive_video, args=(proj, s["id"]),
                          disabled=running or editing)
            if lib_m := p.motions():  # 동작 라이브러리 (사이드바 '동작' 화면에서 넣는다)
                pick = st.selectbox("동작 라이브러리에서", [None, *lib_m], format_func=lambda f: "고르지 않음" if f is None else f.stem,
                                    key=f"motion_{project}_{s['id']}", disabled=running or editing, filter_mode=None)
                if pick and st.button("이 동작으로 " + ("바꾸기" if drive else "넣기"), key=f"motion_set_{project}_{s['id']}",
                                      disabled=running or editing):
                    p.set_drive_video(proj, s["id"], pick.read_bytes(), ".mp4")
                    st.rerun()
            dkey = f"{project}_{s['id']}"  # 다른 프로젝트로 옮겨도 올려 둔 파일이 따라가지 않게 프로젝트 이름을 넣는다
            dv = st.session_state.setdefault(f"drive_v_{dkey}", 0)  # 올린 뒤 칸을 비우려고 키를 바꾼다
            up = st.file_uploader("동작 영상 올리기", type=["mp4", "mov", "webm", "m4v"], key=f"drive_{dkey}_{dv}",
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

if pending and regen_all.button(f"고친 씬 {len(pending)}개 모두 재생성", type="primary", disabled=running or editing,
                                help="배경·상황을 고친 씬들의 키프레임을 한 번에 다시 그립니다. 영상은 전체 실행에서"):
    for edit in pending:
        p.set_scene_prompts(proj, *edit)
    p.start(proj, "keyframes")
    st.rerun()
