"""편집 화면의 타임라인 (Streamlit components v2, 빌드 없이 HTML·CSS·JS).

씬 조각을 가로로 길이만큼 늘어놓고 썸네일·번호·가사·메모/바꿔 넣은 영상 표시를 보여 준다. 휴대폰에서 손가락으로 쓰게 만들었다.
- '정지' 표시: 캐릭터가 거의 안 움직이는 씬 (메모로 다시 만들 곳).
- 조각 누르기: 고르기 + 영상을 그 시점으로 옮기기. '범위' 켜고 두 번째 조각을 누르면 그 사이를 모두 고른다.
- 경계 손잡이 끌기: 컷 경계 옮기기 (놓으면 저장).
- '순서' 켜고 조각을 다른 조각 위로 끌어 놓기: 두 자리 영상 맞바꾸기.
- 재생 중에는 빨간 재생선이 영상 시점을 따라가고 화면도 따라 넘어간다 (같은 페이지의 st.video를 찾아 쓴다: VIDEO_KEY 컨테이너).
Python으로는 trigger 값 action = {"type": "select"|"bound"|"swap", ...}을 보낸다.
"""

import base64

import streamlit as st

VIDEO_KEY = "kidsyt-player"  # 영상 플레이어를 감싼 st.container(key=...)

CSS = """
:host { display: block; }
.tl { font-family: inherit; color: var(--st-text-color, #222); user-select: none; -webkit-user-select: none; }
.bar { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; }
.bar button { min-height: 40px; min-width: 44px; padding: 0 12px; border-radius: 10px; font-size: 15px;
  border: 1px solid rgba(128,128,128,.4); background: var(--st-secondary-background-color, #f0f2f6); color: inherit; }
.bar button.on { background: #ff4b4b; color: #fff; border-color: #ff4b4b; }
.bar .time { margin-left: auto; font-variant-numeric: tabular-nums; font-size: 14px; opacity: .8; }
.scroll { overflow-x: auto; overflow-y: hidden; -webkit-overflow-scrolling: touch; border-radius: 10px;
  background: rgba(128,128,128,.12); padding: 8px 0 4px; position: relative; scroll-behavior: auto; }
.track { position: relative; height: 112px; }
.ruler { position: absolute; top: 0; left: 0; height: 14px; font-size: 10px; opacity: .6; }
.ruler span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.blk { position: absolute; top: 16px; height: 72px; box-sizing: border-box; border-radius: 8px; overflow: hidden;
  background: #333 center/cover no-repeat; border: 2px solid rgba(255,255,255,.65); touch-action: pan-x; }
.blk.cut { border-left: 4px solid #ffd84d; }
.blk.sel { border-color: #ff4b4b; box-shadow: 0 0 0 2px #ff4b4b inset; }
.blk.drop { outline: 3px dashed #ff4b4b; }
.blk .no { position: absolute; left: 4px; top: 3px; background: rgba(0,0,0,.6); color: #fff; font-size: 12px; font-weight: 700;
  border-radius: 6px; padding: 1px 6px; }
.blk .badge { position: absolute; right: 4px; top: 3px; display: flex; gap: 3px; }
.blk .badge i { font-style: normal; font-size: 11px; color: #fff; border-radius: 6px; padding: 1px 5px; }
.blk .badge .memo { background: #ff8a00; }
.blk .badge .src { background: #3b82f6; }
.blk .badge .still { background: #7c3aed; }
.lyr { position: absolute; top: 92px; height: 18px; font-size: 11px; line-height: 18px; overflow: hidden; white-space: nowrap;
  text-overflow: ellipsis; opacity: .75; box-sizing: border-box; padding: 0 3px; }
.hdl { position: absolute; top: 16px; width: 28px; height: 72px; margin-left: -14px; z-index: 3; touch-action: none;
  display: flex; justify-content: center; align-items: center; cursor: ew-resize; }
.hdl::after { content: ""; width: 6px; height: 34px; border-radius: 3px; background: #fff; box-shadow: 0 0 0 1px rgba(0,0,0,.45); }
.hdl.drag::after { background: #ff4b4b; }
.tip { position: absolute; top: -2px; z-index: 5; transform: translateX(-50%); background: #ff4b4b; color: #fff; font-size: 12px;
  padding: 1px 6px; border-radius: 6px; pointer-events: none; }
.ph { position: absolute; top: 12px; width: 2px; height: 80px; background: #ff2d2d; z-index: 4; pointer-events: none; }
.moving .blk { touch-action: none; }
.ghost { position: fixed; z-index: 9999; width: 80px; height: 45px; border-radius: 6px; opacity: .85; pointer-events: none;
  background: #333 center/cover no-repeat; border: 2px solid #ff4b4b; }
.hint { font-size: 12px; opacity: .7; margin-top: 4px; }
.disabled { opacity: .55; pointer-events: none; }
"""

JS = r"""
export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  const slots = data.slots || [];
  const store = (k, v) => { try { if (v === undefined) return sessionStorage.getItem(k); sessionStorage.setItem(k, v); } catch (e) { return null; } };
  let zoom = parseFloat(store("kidsyt-zoom")) || 40;          // 1초당 px
  const mode = { range: false, move: false };
  const sel = data.sel || [-1, -1];
  const total = slots.length ? slots[slots.length - 1].end : 0;
  const fmt = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;

  parentElement.querySelectorAll(".tl").forEach((n) => n.remove());
  const root = document.createElement("div");
  root.className = "tl" + (data.disabled ? " disabled" : "");
  parentElement.appendChild(root);
  root.innerHTML = `
    <div class="bar">
      <button data-a="out" title="작게">－</button><button data-a="in" title="크게">＋</button>
      <button data-a="range">범위</button><button data-a="move">순서</button>
      <span class="time"></span>
    </div>
    <div class="scroll"><div class="track"><div class="ruler"></div><div class="ph"></div></div></div>
    <div class="hint"></div>`;
  const scroll = root.querySelector(".scroll"), track = root.querySelector(".track"), ruler = root.querySelector(".ruler");
  const ph = root.querySelector(".ph"), timeEl = root.querySelector(".time"), hint = root.querySelector(".hint");
  const video = () => document.querySelector(data.video);
  const hints = {
    none: "조각을 누르면 고르고 그 시점으로 갑니다. 흰 손잡이를 끌면 컷 경계를 옮깁니다.",
    range: "범위: 처음 조각을 누른 뒤 마지막 조각을 누르세요.",
    move: "순서: 조각을 끌어 다른 조각 위에 놓으면 두 자리 영상이 바뀝니다.",
  };

  function draw() {
    track.style.width = `${Math.max(total * zoom + 24, scroll.clientWidth)}px`;
    track.querySelectorAll(".blk,.lyr,.hdl").forEach((n) => n.remove());
    ruler.innerHTML = "";
    const step = zoom >= 60 ? 1 : zoom >= 25 ? 5 : 10;
    for (let t = 0; t <= total; t += step) {
      const s = document.createElement("span");
      s.style.left = `${t * zoom + 12}px`; s.textContent = fmt(t).replace(/\.\d$/, "");
      ruler.appendChild(s);
    }
    const [a, b] = [Math.min(sel[0], sel[1]), Math.max(sel[0], sel[1])];
    slots.forEach((s, k) => {
      const x = s.start * zoom + 12, w = Math.max((s.end - s.start) * zoom - 2, 6);
      const el = document.createElement("div");
      el.className = "blk" + (s.shot ? " cut" : "") + (k >= a && k <= b ? " sel" : "");
      el.style.left = `${x}px`; el.style.width = `${w}px`;
      if (s.thumb) el.style.backgroundImage = `url(${s.thumb})`;
      el.dataset.k = k;
      el.innerHTML = `<span class="no">${s.i + 1}</span><span class="badge">${s.still ? '<i class="still">정지</i>' : ""}${s.memo ? '<i class="memo">메모</i>' : ""}${s.src ? '<i class="src">바꿈</i>' : ""}</span>`;
      el.title = `${s.i + 1}. ${fmt(s.start)}–${fmt(s.end)} ${s.lyrics || ""}`;
      track.appendChild(el);
      const ly = document.createElement("div");
      ly.className = "lyr"; ly.style.left = `${x}px`; ly.style.width = `${w}px`; ly.textContent = s.lyrics || "";
      track.appendChild(ly);
      if (k > 0) {
        const h = document.createElement("div");
        h.className = "hdl"; h.style.left = `${x}px`; h.dataset.k = k;
        track.appendChild(h);
      }
    });
    tick();
  }

  function tick() {
    const v = video();
    const t = v ? v.currentTime : 0;
    ph.style.left = `${t * zoom + 12}px`;
    timeEl.textContent = `${fmt(t)} / ${fmt(total)}`;
    if (v && !v.paused) {  // 재생 중이면 재생선이 보이게 따라 넘긴다
      const px = t * zoom + 12;
      if (px < scroll.scrollLeft + 20 || px > scroll.scrollLeft + scroll.clientWidth - 40) scroll.scrollLeft = px - 40;
    }
  }
  let raf = 0;
  const loop = () => { tick(); raf = requestAnimationFrame(loop); };
  raf = requestAnimationFrame(loop);

  // 조각 누르기 (스크롤하려고 움직인 손가락은 누르기로 보지 않는다)
  let down = null;
  track.addEventListener("pointerdown", (e) => {
    const blk = e.target.closest(".blk");
    if (blk && !e.target.closest(".hdl")) down = { k: +blk.dataset.k, x: e.clientX, y: e.clientY };
  });
  track.addEventListener("pointerup", (e) => {
    if (!down || mode.move || Math.abs(e.clientX - down.x) > 8 || Math.abs(e.clientY - down.y) > 8) { down = null; return; }
    const k = down.k; down = null;
    const v = video();
    if (v) v.currentTime = slots[k].start + 0.05;
    let pick = [k, k];
    if (mode.range && sel[0] >= 0 && store("kidsyt-anchor") !== null) {
      const anc = +store("kidsyt-anchor");
      pick = [Math.min(anc, k), Math.max(anc, k)];
      store("kidsyt-anchor", "");
    } else store("kidsyt-anchor", String(k));
    setTriggerValue("action", { type: "select", a: slots[pick[0]].i, b: slots[pick[1]].i });
  });

  // 경계 끌기
  track.addEventListener("pointerdown", (e) => {
    const h = e.target.closest(".hdl");
    if (!h || mode.move) return;
    e.preventDefault();
    const k = +h.dataset.k, lo = slots[k - 1].start + data.min, hi = slots[k].end - data.min;
    const tip = document.createElement("div");
    tip.className = "tip"; track.appendChild(tip);
    h.classList.add("drag"); h.setPointerCapture(e.pointerId);
    let t = slots[k].start;
    const move = (ev) => {
      const r = track.getBoundingClientRect();
      t = Math.min(Math.max((ev.clientX - r.left - 12) / zoom, lo), hi);
      h.style.left = `${t * zoom + 12}px`; tip.style.left = h.style.left; tip.textContent = fmt(t);
    };
    move(e);
    const up = () => {
      h.removeEventListener("pointermove", move); h.removeEventListener("pointerup", up); h.removeEventListener("pointercancel", up);
      tip.remove(); h.classList.remove("drag");
      if (Math.abs(t - slots[k].start) > 0.02) setTriggerValue("action", { type: "bound", i: slots[k].i, t: Math.round(t * 1000) / 1000 });
      else draw();
    };
    h.addEventListener("pointermove", move); h.addEventListener("pointerup", up); h.addEventListener("pointercancel", up);
  });

  // 순서 바꾸기 (끌어 놓기)
  track.addEventListener("pointerdown", (e) => {
    const blk = e.target.closest(".blk");
    if (!blk || !mode.move) return;
    e.preventDefault();
    const from = +blk.dataset.k;
    const ghost = document.createElement("div");
    ghost.className = "ghost"; ghost.style.backgroundImage = blk.style.backgroundImage;
    root.appendChild(ghost);
    let over = null;
    const move = (ev) => {
      ghost.style.left = `${ev.clientX - 40}px`; ghost.style.top = `${ev.clientY - 50}px`;
      const r = scroll.getBoundingClientRect();  // 가장자리로 끌면 옆으로 넘긴다
      if (ev.clientX < r.left + 30) scroll.scrollLeft -= 12; else if (ev.clientX > r.right - 30) scroll.scrollLeft += 12;
      const t = parentElement.elementFromPoint ? parentElement.elementFromPoint(ev.clientX, ev.clientY) : document.elementFromPoint(ev.clientX, ev.clientY);
      const target = t && t.closest ? t.closest(".blk") : null;
      track.querySelectorAll(".drop").forEach((n) => n.classList.remove("drop"));
      over = target && +target.dataset.k !== from ? +target.dataset.k : null;
      if (over !== null) target.classList.add("drop");
    };
    move(e);
    const up = () => {
      window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); window.removeEventListener("pointercancel", up);
      ghost.remove();
      track.querySelectorAll(".drop").forEach((n) => n.classList.remove("drop"));
      if (over !== null) setTriggerValue("action", { type: "swap", i: slots[from].i, j: slots[over].i });
    };
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up); window.addEventListener("pointercancel", up);
  });

  root.querySelector(".bar").addEventListener("click", (e) => {
    const a = e.target.dataset && e.target.dataset.a;
    if (!a) return;
    if (a === "in" || a === "out") {
      const mid = (scroll.scrollLeft + scroll.clientWidth / 2 - 12) / zoom;
      zoom = Math.min(Math.max(zoom * (a === "in" ? 1.5 : 1 / 1.5), 8), 240);
      store("kidsyt-zoom", String(zoom));
      draw();
      scroll.scrollLeft = mid * zoom + 12 - scroll.clientWidth / 2;
      return;
    }
    mode[a] = !mode[a];
    if (a === "range" && mode.range) mode.move = false;
    if (a === "move" && mode.move) mode.range = false;
    store("kidsyt-anchor", mode.range && sel[0] >= 0 ? String(slots.findIndex((s) => s.i === Math.min(sel[0], sel[1]))) : "");
    root.querySelectorAll(".bar [data-a=range],.bar [data-a=move]").forEach((b) => b.classList.toggle("on", mode[b.dataset.a]));
    root.classList.toggle("moving", mode.move);
    hint.textContent = hints[mode.range ? "range" : mode.move ? "move" : "none"];
  });

  scroll.addEventListener("scroll", () => store("kidsyt-scroll", String(scroll.scrollLeft)));
  hint.textContent = hints.none;
  draw();
  const saved = parseFloat(store("kidsyt-scroll"));
  if (!isNaN(saved)) scroll.scrollLeft = saved;
  else if (sel[0] >= 0) scroll.scrollLeft = slots[sel[0]] ? slots[sel[0]].start * zoom : 0;
  const onResize = () => draw();
  window.addEventListener("resize", onResize);
  return () => { cancelAnimationFrame(raf); window.removeEventListener("resize", onResize); };
}
"""

_component = None


def _get():
    global _component
    if _component is None:
        _component = st.components.v2.component("kidsyt_timeline", css=CSS, js=JS, isolate_styles=True)
    return _component


def data_uri(path):
    """작은 썸네일 JPEG → data URI (컴포넌트에 그대로 넘긴다)."""
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode() if path else ""


def timeline(slots, sel, min_slot, disabled=False, key="timeline", on_action=None):
    """타임라인을 그린다. slots: editor.slots(), sel: (a, b) 고른 씬 범위. → 이번에 들어온 action (없으면 None)."""
    data = {"slots": [{**s, "thumb": data_uri(s["thumb"])} for s in slots], "sel": list(sel), "min": min_slot,
            "disabled": disabled, "video": f".st-key-{VIDEO_KEY} video"}
    result = _get()(data=data, key=key, on_action_change=on_action or (lambda: None))
    return result.get("action") if hasattr(result, "get") else getattr(result, "action", None)
