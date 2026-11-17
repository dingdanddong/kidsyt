"""캐릭터 화면: 캐릭터 저장소의 캐릭터마다 학습 이미지를 만들고, 고치고, Kaggle에서 학습시킨다 (app.py의 '캐릭터' 화면)."""

from functools import partial

import streamlit as st

import library as lib
import pipeline as p

NEW_CHAR = "＋ 새 캐릭터"
KAGGLE_HELP = """**Kaggle API 키가 필요합니다** (처음 한 번)
1. Kaggle 계정에서 휴대폰 인증 (GPU·인터넷을 쓰려면 필요)
2. kaggle.com → 프로필 → Settings → API → **Generate New Token**으로 토큰을 만든다
3. Mac 터미널에서: `mkdir -p ~/.kaggle && echo '토큰' > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token`"""
RUNPOD_HELP = ("RunPod에서 GPU(RTX 4090 등)를 시간 단위로 빌려 학습합니다 (3000스텝 몇 시간, 시간당 1달러 안팎). "
               "끊긴 학습이 있으면 마지막 중간본부터 이어 하고, 끝나거나 실패하거나 중지하면 빌린 Pod를 지웁니다. "
               "처음 한 번: console.runpod.io에서 잔액을 충전하고 Settings → API Keys에서 키를 만든 뒤, Mac 터미널에서 "
               "`mkdir -p ~/.runpod && echo '키' > ~/.runpod/api_key && chmod 600 ~/.runpod/api_key`")
HEIGHT_HELP = ("다른 캐릭터와 같이 나올 때의 크기. 기준 1 (예: 퐁퐁이 1, 퐁퐁이 엄마 1.3, 작은 충치 괴물 0.8). 둘 이상 나오는 컷은 "
               "캐릭터마다 따로 그려 이 비율대로 붙입니다")
GAIT_HELP = ("두 발: 사람처럼 서서 걷고 뛴다 (퐁퐁이). 네 발: 강아지·공룡처럼. 영상 모델은 캐릭터 설명을 보지 않아서, 걷거나 뛰는 "
             "장면의 키프레임·영상 프롬프트에 이 문장을 넣고, 두 발 캐릭터만 나오면 네 발 걷기를 하지 말라고 한다. "
             "앞으로 만드는 키프레임·영상부터 적용된다")
LORA_STATE = {"uploading": "Kaggle에 올리는 중", "queued": "Kaggle에서 GPU 기다리는 중", "running": "Kaggle에서 학습 중",
              "done": "학습 완료", "error": "학습 실패"}


def label(name):
    """캐릭터 이름 옆 표시: 화풍마다 ✅ 학습 완료, ⏳ 학습 중, 🔴 학습 전인데 기준 미달 이미지 있음 (예: 퐁퐁이 ✅3D ⏳2D).
    3D로 바꾸기 전에 2D로 학습한 예전 LoRA는 2D 학습으로 본다."""
    if name == NEW_CHAR:
        return name
    marks = []
    for style in p.STYLES:
        state = p.lib_lora(name, style).get("state")
        mark = ("✅" if state == "done" else "⏳" if state in ("uploading", "queued", "running")
                else "🔴" if lib.low_count(name, style) else "")  # 학습을 마쳤으면 고칠 일이 아니다
        if mark:
            marks.append(mark + p.STYLE_NAMES[style])
    return " ".join([name, *marks])


def show(where, path, **kw):
    """그림 한 장. 못 읽으면(생성 중 잘린 파일 등) 페이지 전체를 멈추지 않고 그 칸에만 안내를 띄운다."""
    try:
        where.image(str(path), **kw)
    except (OSError, SyntaxError, ValueError):
        label = kw.get("caption")
        where.caption((f"{label}: " if label else "") + "읽는 중입니다. 만드는 중이면 잠시 뒤 새로고침하세요.")


def base_grid(key, cands, on_pick, disabled, original=None):
    """3D 기준 그림 후보를 한 줄에 4장씩 (original이 있으면 맨 앞에 원본). '이 그림으로'를 누르면 on_pick(후보 파일 이름)."""
    tiles = ([None] if original else []) + list(cands)
    for row in range(0, len(tiles), 4):
        for col, f in zip(st.columns(4), tiles[row:row + 4]):
            if f is None:
                show(col, original, caption="원본")
                continue
            show(col, f, caption="후보")
            col.button("이 그림으로", key=f"{key}_{f.name}", on_click=on_pick, args=(f.name,), disabled=disabled,
                       width="stretch")


def base_upload(key, on_upload, disabled, kind="3D"):
    """직접 만든 그림(kind: 3D·2D)을 기준 그림으로 올린다 (on_upload(바이트))."""
    v = st.session_state.setdefault(f"{key}_v", 0)  # 올린 뒤 칸을 비우려고 키를 바꾼다
    up = st.file_uploader(f"직접 만든 {kind} 그림 올리기", type=["png", "jpg", "jpeg", "webp"], key=f"{key}_{v}", disabled=disabled)
    if up and st.button("이 그림을 기준으로", key=f"{key}_set", disabled=disabled):
        on_upload(up.getvalue())
        st.session_state[f"{key}_v"] = v + 1
        st.rerun()


def new_character_form():
    v = st.session_state.setdefault("newchar_v", 0)
    name = st.text_input("캐릭터 이름", placeholder="뽀삐 (영상을 만들 때 이 이름으로 고른다)", key=f"nc_name_{v}")
    img = st.file_uploader("사진", type=["png", "jpg", "jpeg", "webp"], key=f"nc_img_{v}")
    desc = st.text_input("설명", placeholder="노란 병아리, 빨간 모자, 동그란 몸", key=f"nc_desc_{v}")
    if st.button("만들기", type="primary", width="stretch"):
        name = lib.clean_name(name)
        if not (name and img and desc.strip()):
            st.error("이름·사진·설명을 모두 채우세요.")
        elif name in lib.names() or name == NEW_CHAR:
            st.error("이미 있는 이름입니다.")
        else:
            lib.create(name, img, desc.strip())
            st.session_state.update(char_next=name, newchar_v=v + 1)
            st.rerun()


def render():
    with st.sidebar:
        names = lib.names()
        if "char_next" in st.session_state:  # 만든 직후에는 그 캐릭터 (선택 칸이 생긴 뒤에는 값을 못 바꾼다)
            st.session_state.char = st.session_state.pop("char_next")
        if st.session_state.get("char") not in [NEW_CHAR, *names]:
            st.session_state.char = names[0] if names else NEW_CHAR
        name = st.selectbox("캐릭터", [NEW_CHAR, *names], key="char", format_func=label, filter_mode=None)
        st.caption("🔴 학습 전, 기준 미달 학습 이미지 있음 · ⏳ 학습 중 · ✅ 학습 완료")
        st.divider()
        if name == NEW_CHAR:
            new_character_form()
    if name == NEW_CHAR:
        st.info("왼쪽에서 새 캐릭터를 만드세요. 만든 캐릭터는 프로젝트를 만들 때 고를 수 있습니다.")
        return

    d = lib.char_dir(name)
    running = p.running(d)
    st.header(name)
    style = st.radio("학습 화풍", list(p.STYLES), format_func=p.STYLE_NAMES.get, horizontal=True, key=f"lib_style_{name}",
                     help="3D 프로젝트는 3D 학습(LoRA)을, 2D 프로젝트는 2D 학습을 씁니다. 화풍마다 기준 그림·학습 이미지·LoRA가 따로 있고, "
                          "3D 학습 파일은 2D를 학습해도 그대로 남습니다. 메인 캐릭터·자주 쓰는 캐릭터만 학습하고, 나머지는 기준 그림만으로 그립니다")
    kind = p.STYLE_NAMES[style]
    sd = lib.sdir(name, style)
    imgs = lib.images(name, style)
    info = p.lib_lora(name, style)  # 2D는 예전(3D 전) 2D 학습도 보여 준다
    left, right = st.columns([1, 3])
    show(left, d / "image.png")
    desc = lib.meta(name)["desc"]
    right.write(desc)
    with right.popover("설명 수정"):
        dv = st.session_state.setdefault("desc_v", 0)  # 저장하면 올려서 입력칸을 새 설명으로 다시 채운다
        new = st.text_area("설명", desc, height=180, key=f"desc_{name}_{dv}").strip()
        st.caption("이 캐릭터를 쓰는 프로젝트 모두에 바로 적용됩니다 (이미 기획한 프롬프트는 그대로라, 새 설명대로 다시 그리려면 그 "
                   "프로젝트에서 기획부터 다시). 학습 이미지·LoRA는 설명을 쓰지 않아 다시 만들 필요가 없습니다.")
        if st.button("저장", type="primary", key=f"desc_save_{name}", disabled=not new or new == desc):
            lib.set_desc(name, new)
            st.session_state.desc_v = dv + 1
            st.rerun()
    gait = lib.meta(name).get("gait")
    opts = [None, *p.GAITS]
    pick = right.radio("걷는 방식", opts, index=opts.index(gait) if gait in opts else 0, horizontal=True, key=f"gait_{name}",
                       format_func=lambda g: p.GAITS.get(g, "정하지 않음"), help=GAIT_HELP)
    if pick != gait:
        lib.set_gait(name, pick)
        st.rerun()
    h = float(lib.meta(name).get("height") or 1.0)
    new_h = right.number_input("키", 0.2, 3.0, h, 0.1, format="%.1f", key=f"height_{name}", help=HEIGHT_HELP)
    if round(new_h, 2) != round(h, 2):
        lib.set_height(name, new_h)
        st.rerun()
    with right.popover("캐릭터 삭제", disabled=running, help="학습·생성 중에는 지울 수 없습니다"):
        st.write(f"**{name}**의 원본 그림·3D 기준 그림·학습 이미지·학습 결과(LoRA)를 모두 지웁니다. 되돌릴 수 없습니다.")
        if used := lib.users(name):
            st.write("이 캐릭터를 쓰는 프로젝트: " + ", ".join(f"**{proj.name}**(캐릭터 {k})" for proj, k in used)
                     + ". 그 프로젝트에는 그림·설명이 복사돼 있어 그대로 남고, 학습 없는 '이 프로젝트 사진' 캐릭터가 됩니다 "
                       "(LoRA 없이 참조 그림으로 그립니다).")
        st.caption("Kaggle에 올린 학습 데이터·노트북은 Kaggle에서 따로 지웁니다.")
        if st.button("캐릭터 삭제", type="primary", key=f"char_del_{name}", width="stretch"):
            if err := lib.delete(name):
                st.error(err)
            else:
                st.rerun()
    state = info.get("state")
    if state:
        run = info.get("run", 1)  # Kaggle 12시간 제한으로 이어서 학습한 횟수
        where = "RunPod" if "runpod" in info.get("url", "") else "Kaggle"
        text = (f"**학습:** {LORA_STATE.get(state, state).replace('Kaggle', where)}" + (f" · {run}번째 실행" if run > 1 else "")
                + (f" ({info['resumed_from']}스텝부터)" if info.get("resumed_from") else "")
                + (f" · {info['updated']}" if info.get("updated") else ""))
        right.markdown(f"**{kind}** " + text + (f" · [{where}에서 보기]({info['url']})" if info.get("url") else ""))
        legacy = style == "2d" and not lib.lora(name, "2d")  # 3D 전에 2D로 학습한 예전 LoRA (lora.json)
        if state == "done":
            right.success(f"{kind} 프로젝트에서 이 캐릭터가 나오는 컷의 키프레임에 자동으로 적용됩니다 "
                          f"(`{info['file']}`, 트리거 단어 `{info['trigger']}`)"
                          + (". 3D로 바꾸기 전에 학습한 예전 2D 학습입니다. 아래에서 2D 기준 그림을 고르고 다시 학습하면 바뀝니다"
                             if legacy else "")
                          + (f". 끝까지 학습하지 못해 {info['partial']}까지 학습한 중간본입니다" if info.get("partial") else ""))
        elif state == "error" and not legacy:
            right.error(info.get("message", ""))
            if info.get("kernel"):  # Kaggle 12시간 제한 등으로 끊긴 학습: 마지막 중간본에서 이어 한다
                right.button("이어서 학습", type="primary", on_click=lib.start, args=(name, "resume", style), disabled=running,
                             help="Kaggle에 남은 마지막 중간본(LoRA + optimizer.pt)을 받아 따로 올리고, 거기서부터 남은 스텝만 학습합니다. "
                                  "중간본이 없으면 처음부터 다시 학습해야 합니다")
            if info.get("kernel") and (tail := lib.log_tail(name, style=style)):
                with right.expander("Kaggle 실행 기록 (실패한 곳)", expanded=True):
                    st.code(tail, language=None)
        elif not running and not legacy:  # 상태를 확인하던 프로세스가 끝났다 (서버 재시작 등). Kaggle 학습은 계속되고 있을 수 있다
            right.button("상태 다시 확인", on_click=lib.start, args=(name, "runpod" if where == "RunPod" else "train", style))
    elif style == "3d" and lib.lora_2d(name):
        right.info("3D로 바꾸기 전에 2D로 학습한 LoRA가 있습니다. 2D 프로젝트에 쓰입니다 (학습 화풍 2D에서 보기). "
                   "3D 프로젝트용은 아래에서 3D 기준 그림을 고르고 학습하세요.")

    base_section(name, running, style)

    low = sum(i["state"] == "low" for i in imgs)
    missing = sum(i["state"] == "missing" for i in imgs)
    a, b, r, c, _ = st.columns([1, 1, 1, 1, 1])
    a.button("학습 이미지 생성", width="stretch", disabled=running or not missing or not lib.base(name, style), on_click=lib.start,
             args=(name, "images", style),
             help=f"{kind} 기준 그림 한 장으로 {len(imgs)}장(각도·표정·동작)을 만듭니다. 유사도 {lib.SIM_MIN} 미만이면 최대 "
                  f"{lib.RETRIES}번 다시 만듭니다 (약 10~30분). {kind} 기준 그림을 먼저 고르세요")
    trained = lib.lora(name, style).get("state") == "done"
    b.button("Kaggle로 다시 학습" if trained else "Kaggle로 학습", type="primary", width="stretch",
             disabled=running or bool(missing) or not lib.kaggle_ready(), on_click=lib.start, args=(name, "train", style),
             help="학습 이미지를 Kaggle에 올려 무료 GPU(T4)에서 처음부터 학습합니다 (3000스텝 약 37시간, 12시간씩 이어서). "
                  "브라우저를 닫아도 계속됩니다")
    r.button("RunPod로 학습", width="stretch", disabled=running or bool(missing) or not lib.runpod_ready(),
             on_click=lib.start, args=(name, "runpod", style), help=RUNPOD_HELP)
    if c.button("중지", width="stretch", disabled=not running):
        p.stop(d)
        st.rerun()
    if not lib.kaggle_ready():
        st.info(KAGGLE_HELP)
    if low and not trained:
        st.error(f"🔴 유사도 {lib.SIM_MIN} 미만 이미지 {low}장. 직접 그린 이미지로 **다시 올리거나**, 그대로 학습할 수 있습니다.")
    status(name, running, style)

    st.subheader(f"{kind} 학습 이미지 {len(imgs) - missing}/{len(imgs)}")
    current = (p._load(d / "current.json") or {}) if running else {}
    # 번호 순서대로 한 줄에 4장씩. 줄마다 칸을 새로 나눠야 높이가 다른 칸이 섞여도 순서가 흐트러지지 않는다
    orig = lib.train_dir(name, style) / "00.png"
    tiles = [None, *imgs]  # None: 원본
    v = st.session_state.setdefault("upload_v", 0)
    for row in range(0, len(tiles), 4):
        for col, it in zip(st.columns(4), tiles[row:row + 4]):
            if it is None:
                show(col, orig if orig.exists() else lib.base(name, style) or d / "image.png", caption=f"00 {kind} 기준 그림")
                continue
            if it["state"] == "missing":
                col.caption(f"{it['no']} {it['name']}: "
                            + (":orange[만드는 중…]" if current.get("scene") == it["no"] else "아직 없음"))
            else:
                show(col, it["path"], caption=f"{it['no']} {it['name']}")
                col.markdown({"ok": f"유사도 {it['sim']}", "low": f":red[● 기준 미달 · 유사도 {it['sim']}]",
                              "uploaded": ":blue[직접 올림 (유사도 검사 안 함)]"}[it["state"]])
            with col.popover("다시 올리기", disabled=running):
                f = st.file_uploader(f"{it['no']} {it['name']} 이미지", type=["png", "jpg", "jpeg", "webp"],
                                     key=f"up_{name}_{style}_{it['no']}_{v}")
                if f:
                    lib.reupload(name, it["no"], f, style)
                    st.session_state.upload_v = v + 1  # 올린 파일 칸을 비운다 (다시 그려도 같은 파일을 또 저장하지 않게)
                    st.rerun()

    if (sd / "samples").exists():
        st.subheader("학습 중 확인용 그림 (마지막)")
        samples = sorted((sd / "samples").glob("*"))[-3:]
        for col, f in zip(st.columns(3), samples):
            show(col, f)


def base_section(name, running, style="3d"):
    """화풍별 기준 그림: 원본으로 후보를 만들어 하나를 고른다. 그 화풍의 학습 이미지와 프로젝트의 캐릭터 그림이 모두 이 그림을 쓴다.
    2D는 원본이 이미 2D 그림이면 원본 그대로 고를 수 있다."""
    d, b, cands = lib.char_dir(name), lib.base(name, style), lib.base_candidates(name, style)
    kind = p.STYLE_NAMES[style]
    pick = partial(lib.set_base, name, style=style)
    st.subheader(f"{kind} 기준 그림" + ("" if b else " (먼저 고르세요)"))
    st.caption(("원본을 3D로 옮긴 정면 그림 하나를 고르면, 그 그림으로 학습 이미지를 만들고 3D 프로젝트의 모든 컷이 그 그림을 참조합니다. "
                "원본 그대로 14장을 3D로 그리면 장마다 털·재질이 달라져 LoRA가 흔들립니다.") if style == "3d" else
               ("2D 만화 그림(윤곽선·단색 면) 하나를 고르면, 그 그림으로 2D 학습 이미지를 만들고 2D 프로젝트의 모든 컷이 그 그림을 참조합니다. "
                "원본이 2D 그림이면 원본 그대로 고르세요."))
    keep = (lambda: st.button("원본 그대로 쓰기 (이미 2D 그림일 때)", key=f"libbase_keep_{name}", disabled=running,
                              on_click=partial(lib.set_base, name, style=style, original=True))) if style == "2d" else (lambda: None)
    if b:
        x, y, _ = st.columns([1, 1, 2])
        show(x, d / "image.png", caption="원본")
        show(y, b, caption=f"{kind} 기준 그림")
        with st.expander("기준 그림 바꾸기"):
            st.warning("바꾸면 학습 이미지를 지우고 다시 만들어야 하고, LoRA도 다시 학습해야 합니다. "
                       "이 캐릭터를 쓰는 기존 프로젝트는 그 프로젝트 화면에서 다시 고릅니다.")
            base_grid(f"libbase_{style}_{name}", cands, pick, running)
            st.button("후보 다시 만들기", key=f"libbase_redo_{name}", on_click=lib.start, args=(name, "base", style),
                      disabled=running)
            keep()
            base_upload(f"libbase_up_{style}_{name}", partial(lib.set_base, name, None, style=style), running, kind)
        return
    if cands:
        base_grid(f"libbase_{style}_{name}", cands, pick, running, original=d / "image.png")
    else:
        show(st, d / "image.png", width=200, caption="원본")
    st.button("후보 다시 만들기" if cands else f"{kind} 후보 {p.BASE_CANDS}장 만들기", key=f"libbase_make_{name}", type="primary",
              on_click=lib.start, args=(name, "base", style), disabled=running, help="몇 분 걸립니다")
    keep()
    base_upload(f"libbase_up_{style}_{name}", partial(lib.set_base, name, None, style=style), running, kind)


def status(name, running, style="3d"):
    """3초마다 작업 기록을 보여준다. 작업이 시작·종료되거나 새 이미지가 생기면 화면 전체를 다시 그린다."""
    d = lib.char_dir(name)

    def sig():
        f = lib.train_dir(name, style) / "picked.json"
        return p.running(d), f.stat().st_mtime if f.exists() else 0, lib.lora(name, style).get("state")

    shown = sig()

    @st.fragment(run_every=3)
    def body():
        if lines := lib.job_log(name):
            if p.running(d):
                st.info("작업 중입니다. 브라우저를 닫아도 계속됩니다.")
            st.code("\n".join(lines[-12:]), language=None)
        if sig() != shown:
            st.rerun()

    body()
