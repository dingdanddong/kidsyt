"""편집 화면의 타임라인 (Streamlit components v2, 빌드 없이 HTML·CSS·JS).

씬 조각을 가로로 길이만큼 늘어놓고 썸네일·번호·메모/바꿔 넣은 영상/정지 표시를 보여 준다. 그 아래 줄은 자막(가사 줄) 막대.
휴대폰에서 손가락으로 쓰게 만들었다.
- '정지' 표시: 캐릭터가 거의 안 움직이는 씬, '빠름': 유아가 보기에 동작이 빠른 씬 (둘 다 메모로 다시 만들 곳).
- 조각 누르기: 고르기 + 영상을 그 시점으로 옮기기. '범위' 켜고 두 번째 조각을 누르면 그 사이를 모두 고른다.
- 경계 손잡이 끌기: 컷 경계 옮기기 (놓으면 저장). 휴대폰은 '길이'를 켰을 때만 손잡이가 나온다 (밀어 넘기다 건드려 길이가 바뀌었다). '박자'가 켜져 있으면 가까운 박자에 붙는다 (눈금자의 작은 눈금이 박자).
- 자막 막대: 가운데를 끌면 그 줄이 통째로, 양 끝을 끌면 시작·끝이 옮겨진다 (가사 정렬이 틀린 줄 고치기). 박자에 붙는다.
- '순서' 켜고 조각을 다른 조각 위로 끌어 놓기: 두 자리 영상 맞바꾸기.
- 재생 중에는 빨간 재생선이 영상 시점을 따라가고 화면도 따라 넘어간다 (같은 페이지의 st.video를 찾아 쓴다: VIDEO_KEY 컨테이너).
Python으로는 trigger 값 action = {"type": "select"|"bound"|"swap"|"lyric", ...}을 보낸다.

다시 그릴 때마다(Streamlit이 화면을 새로 그릴 때마다) 이 함수가 다시 불린다. 앞 그리기의 재생선 갱신·창 크기 감시를 먼저 멈춘다
(멈추지 않으면 그리기마다 쌓여 휴대폰이 느려지고 뜨거워졌다: 조각 4번 누른 뒤 초당 60번 → 238번).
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
.track { position: relative; height: 128px; }
.ruler { position: absolute; top: 0; left: 0; height: 14px; font-size: 10px; opacity: .6; }
.ruler span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.beat { position: absolute; top: 9px; width: 1px; height: 5px; background: currentColor; opacity: .45; }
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
.blk .badge .fast { background: #dc2626; }
.lyr { position: absolute; top: 94px; height: 28px; box-sizing: border-box; border-radius: 6px; font-size: 11px; line-height: 26px;
  overflow: hidden; white-space: nowrap; text-overflow: ellipsis; padding: 0 12px; background: rgba(255,255,255,.85); color: #222;
  border: 1px solid rgba(0,0,0,.25); touch-action: pan-x; }
.lyr.edited { border-color: #ff8a00; background: #fff4e5; }
.lyr .eg { position: absolute; top: 0; width: 12px; height: 100%; touch-action: none; }
@media (pointer: coarse) { .lyr .eg { width: 18px; } }
.lyr .eg.l { left: 0; border-left: 3px solid rgba(0,0,0,.35); }
.lyr .eg.r { right: 0; border-right: 3px solid rgba(0,0,0,.35); }
.hdl { position: absolute; top: 16px; width: 28px; height: 72px; margin-left: -14px; z-index: 3; touch-action: none;
  display: flex; justify-content: center; align-items: center; cursor: ew-resize; }
.hdl::after { content: ""; width: 6px; height: 34px; border-radius: 3px; background: #fff; box-shadow: 0 0 0 1px rgba(0,0,0,.45); }
.hdl.drag::after { background: #ff4b4b; }
.bar [data-a=resize] { display: none; }
@media (pointer: coarse) { .tl:not(.resize) .hdl, .tl:not(.resize) .lyr .eg { display: none; } .bar [data-a=resize] { display: inline-block; } }
.tip { position: absolute; top: -2px; z-index: 5; transform: translateX(-50%); background: #ff4b4b; color: #fff; font-size: 12px;
  padding: 1px 6px; border-radius: 6px; pointer-events: none; }
.snapline { position: absolute; top: 12px; width: 2px; height: 112px; background: #ffd84d; z-index: 4; pointer-events: none; }
.ph { position: absolute; top: 12px; width: 2px; height: 112px; background: #ff2d2d; z-index: 4; pointer-events: none; }
.moving .blk { touch-action: none; }
.ghost { position: fixed; z-index: 9999; width: 80px; height: 45px; border-radius: 6px; opacity: .85; pointer-events: none;
  background: #333 center/cover no-repeat; border: 2px solid #ff4b4b; }
.hint { font-size: 12px; opacity: .7; margin-top: 4px; }
.disabled { opacity: .55; pointer-events: none; }
"""

JS = r"""
export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  // 앞 그리기의 재생선 갱신·창 크기 감시를 멈춘다 (Streamlit은 다시 그릴 때 정리 함수를 부르지 않는다)
  if (parentElement.__kidsytStop) parentElement.__kidsytStop();
  const slots = data.slots || [], beats = data.beats || [], lyrics = data.lyrics || [];
  const offset = data.offset || 0;
  const K = `kidsyt-${data.key || ""}-`;  // 프로젝트마다 따로 기억
  const store = (k, v) => { try { if (v === undefined) return sessionStorage.getItem(K + k); sessionStorage.setItem(K + k, v); } catch (e) { return null; } };
  let zoom = parseFloat(store("zoom")) || 40;          // 1초당 px
  const mode = { range: false, move: false, snap: store("snap") !== "0", resize: false };
  const sel = data.sel || [-1, -1];
  const total = slots.length ? slots[slots.length - 1].end : 0;
  const fmt = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
  const X = (t) => t * zoom + 12;

  parentElement.querySelectorAll(".tl").forEach((n) => n.remove());
  const root = document.createElement("div");
  root.className = "tl" + (data.disabled ? " disabled" : "");
  parentElement.appendChild(root);
  root.innerHTML = `
    <div class="bar">
      <button data-a="out" title="작게">－</button><button data-a="in" title="크게">＋</button>
      <button data-a="range">범위</button><button data-a="move">순서</button><button data-a="snap">박자</button><button data-a="resize">길이</button>
      <span class="time"></span>
    </div>
    <div class="scroll"><div class="track"><div class="ruler"></div><div class="ph"></div></div></div>
    <div class="hint"></div>`;
  const scroll = root.querySelector(".scroll"), track = root.querySelector(".track"), ruler = root.querySelector(".ruler");
  const ph = root.querySelector(".ph"), timeEl = root.querySelector(".time"), hint = root.querySelector(".hint");
  const video = () => document.querySelector(data.video);
  const hints = {
    none: "조각을 누르면 고르고 그 시점으로 갑니다. 흰 손잡이를 끌면 컷 경계, 아래 자막 막대를 끌면 자막 시간을 옮깁니다 (휴대폰은 '길이'를 켜고 막대 양 끝).",
    resize: "길이: 흰 손잡이를 끌면 컷 경계, 자막 막대 양 끝을 끌면 자막 시간이 옮겨집니다. 다 하면 '길이'를 끄세요.",
    range: "범위: 처음 조각을 누른 뒤 마지막 조각을 누르세요.",
    move: "순서: 조각을 끌어 다른 조각 위에 놓으면 두 자리 영상이 바뀝니다.",
  };
  // 박자에 붙이기: 가까운 박자(0.2초 또는 화면 14px 안)로
  const snap = (t) => {
    if (!mode.snap || !beats.length) return t;
    let best = t, d = Math.max(0.2, 14 / zoom);
    for (const b of beats) if (Math.abs(b - t) < d) { d = Math.abs(b - t); best = b; }
    return best;
  };
  const snapline = document.createElement("div");
  snapline.className = "snapline"; snapline.style.display = "none";
  const showSnap = (t) => { const on = mode.snap && beats.some((b) => Math.abs(b - t) < 1e-6);
    snapline.style.display = on ? "" : "none"; if (on) snapline.style.left = `${X(t)}px`; };

  function draw() {
    track.style.width = `${Math.max(total * zoom + 24, scroll.clientWidth)}px`;
    track.querySelectorAll(".blk,.lyr,.hdl,.beat").forEach((n) => n.remove());
    track.appendChild(snapline);
    ruler.innerHTML = "";
    const step = zoom >= 60 ? 1 : zoom >= 25 ? 5 : 10;
    for (let t = 0; t <= total; t += step) {
      const s = document.createElement("span");
      s.style.left = `${X(t)}px`; s.textContent = fmt(t).replace(/\.\d$/, "");
      ruler.appendChild(s);
    }
    if (zoom >= 20) for (const b of beats) {  // 박자 눈금 (너무 작게 줄이면 빽빽해서 뺀다)
      const tk = document.createElement("div");
      tk.className = "beat"; tk.style.left = `${X(b)}px`; track.appendChild(tk);
    }
    const [a, b] = [Math.min(sel[0], sel[1]), Math.max(sel[0], sel[1])];
    slots.forEach((s, k) => {
      const x = X(s.start), w = Math.max((s.end - s.start) * zoom - 2, 6);
      const el = document.createElement("div");
      el.className = "blk" + (s.shot ? " cut" : "") + (k >= a && k <= b ? " sel" : "");
      el.style.left = `${x}px`; el.style.width = `${w}px`;
      if (s.thumb) el.style.backgroundImage = `url(${s.thumb})`;
      el.dataset.k = k;
      el.innerHTML = `<span class="no">${s.i + 1}</span><span class="badge">${s.still ? '<i class="still">정지</i>' : ""}${s.fast ? '<i class="fast">빠름</i>' : ""}${s.memo ? '<i class="memo">메모</i>' : ""}${s.src ? '<i class="src">바꿈</i>' : ""}</span>`;
      el.title = `${s.i + 1}. ${fmt(s.start)}–${fmt(s.end)} ${s.lyrics || ""}`;
      track.appendChild(el);
      if (k > 0) {
        const h = document.createElement("div");
        h.className = "hdl"; h.style.left = `${x}px`; h.dataset.k = k;
        track.appendChild(h);
      }
    });
    lyrics.forEach((l, k) => {
      const el = document.createElement("div");
      el.className = "lyr" + (l.edited ? " edited" : "");
      el.style.left = `${X(l.start)}px`; el.style.width = `${Math.max((l.end - l.start) * zoom, 24)}px`;
      el.dataset.k = k; el.textContent = l.text; el.title = `${fmt(l.start)}–${fmt(l.end)} ${l.text}`;
      el.insertAdjacentHTML("beforeend", '<span class="eg l"></span><span class="eg r"></span>');
      track.appendChild(el);
    });
    tick();
  }

  function tick() {
    const v = video();
    const raw = v ? v.currentTime : 0;
    const t = Math.max(0, raw - offset);
    ph.style.left = `${X(t)}px`;
    timeEl.textContent = offset > 0 && raw < offset
      ? `인트로·표지 ${fmt(raw)} / ${fmt(offset)}`
      : `${fmt(t)} / ${fmt(total)}`;
    if (v && !v.paused && raw >= offset) {  // 재생 중이면 재생선이 보이게 따라 넘긴다
      const px = X(t);
      if (px < scroll.scrollLeft + 20 || px > scroll.scrollLeft + scroll.clientWidth - 40) scroll.scrollLeft = px - 40;
    }
  }
  // 재생 중에만 매 프레임 그린다. 멈춰 있으면 재생·멈춤·위치 옮김 때 한 번 (멈춘 화면에서도 초당 60번 돌았다, 계획서 3-2).
  // 영상 요소는 Streamlit이 다시 그리며 바뀔 수 있어 document에서 받는다 (미디어 이벤트는 위로 올라가지 않아 캡처 단계로)
  let raf = 0, alive = true;
  const loop = () => {
    raf = 0;
    if (!alive || !root.isConnected) return;
    tick();
    const v = video();
    if (v && !v.paused) raf = requestAnimationFrame(loop);
  };
  const wake = (e) => { if (e.target === video() && !raf) raf = requestAnimationFrame(loop); };
  // seeking도: Safari는 재생했다 멈춘 뒤 옮기면 seeked를 늦게(또는 안) 보내 재생선이 안 따라왔다 (seeking 때 이미 새 시각이다)
  const media = ["play", "pause", "seeking", "seeked", "timeupdate", "loadedmetadata", "ended"];
  media.forEach((n) => document.addEventListener(n, wake, true));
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
    if (v) v.currentTime = offset + slots[k].start + 0.05;
    let pick = [k, k];
    if (mode.range && sel[0] >= 0 && store("anchor")) {
      const anc = +store("anchor");
      pick = [Math.min(anc, k), Math.max(anc, k)];
      store("anchor", "");
    } else store("anchor", String(k));
    setTriggerValue("action", { type: "select", a: slots[pick[0]].i, b: slots[pick[1]].i });
  });

  // 끌기 공통: 손잡이·자막 막대 (놓을 때 한 번만 보낸다)
  function drag(el, e, onMove, onUp) {
    e.preventDefault();
    const tip = document.createElement("div");
    tip.className = "tip"; track.appendChild(tip);
    el.setPointerCapture(e.pointerId);
    const x0 = e.clientX;
    const move = (ev) => { const at = onMove((ev.clientX - x0) / zoom, ev); tip.style.left = `${X(at)}px`; tip.textContent = fmt(at); };
    move(e);
    const up = (ev) => {
      el.removeEventListener("pointermove", move); el.removeEventListener("pointerup", up); el.removeEventListener("pointercancel", up);
      tip.remove(); snapline.style.display = "none";
      if (ev && ev.type === "pointercancel") { el.classList.remove("drag"); draw(); return; }  // 끌기가 끊기면 저장하지 않는다
      onUp();
    };
    el.addEventListener("pointermove", move); el.addEventListener("pointerup", up); el.addEventListener("pointercancel", up);
  }

  // 컷 경계 끌기
  track.addEventListener("pointerdown", (e) => {
    const h = e.target.closest(".hdl");
    if (!h || mode.move) return;
    const k = +h.dataset.k, lo = slots[k - 1].start + data.min, hi = slots[k].end - data.min, t0 = slots[k].start;
    let t = t0;
    h.classList.add("drag");
    drag(h, e, (dt) => {
      t = Math.min(Math.max(snap(t0 + dt), lo), hi);
      h.style.left = `${X(t)}px`; showSnap(t);
      return t;
    }, () => {
      h.classList.remove("drag");
      if (Math.abs(t - t0) > 0.02) setTriggerValue("action", { type: "bound", i: slots[k].i, t: Math.round(t * 1000) / 1000 });
      else draw();
    });
  });

  // 자막 막대 끌기: 가운데는 통째로, 양 끝은 시작·끝 (앞뒤 줄과 겹치지 않게, 최소 0.3초)
  track.addEventListener("pointerdown", (e) => {
    const el = e.target.closest(".lyr");
    if (!el || mode.move) return;
    const k = +el.dataset.k, l = lyrics[k];
    const lo = k > 0 ? lyrics[k - 1].end : 0, hi = k + 1 < lyrics.length ? lyrics[k + 1].start : total;
    const part = e.target.classList.contains("l") ? "start" : e.target.classList.contains("r") ? "end" : "both";
    if (part === "both" && e.pointerType === "touch") return;  // 휴대폰: 막대 가운데는 밀어서 넘기기 (통째로 옮기기는 마우스로)
    let s = l.start, en = l.end;
    drag(el, e, (dt) => {
      if (part === "start") { s = Math.min(Math.max(snap(l.start + dt), lo), en - 0.3); showSnap(s); }
      else if (part === "end") { en = Math.max(Math.min(snap(l.end + dt), hi), s + 0.3); showSnap(en); }
      else { const len = l.end - l.start; s = Math.min(Math.max(snap(l.start + dt), lo), hi - len); en = s + len; showSnap(s); }
      el.style.left = `${X(s)}px`; el.style.width = `${Math.max((en - s) * zoom, 24)}px`;
      return part === "end" ? en : s;
    }, () => {
      if (Math.abs(s - l.start) > 0.02 || Math.abs(en - l.end) > 0.02)
        setTriggerValue("action", { type: "lyric", k: l.k, start: Math.round(s * 1000) / 1000, end: Math.round(en * 1000) / 1000 });
      else draw();
    });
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

  const paint = () => {
    root.querySelectorAll(".bar [data-a=range],.bar [data-a=move],.bar [data-a=snap],.bar [data-a=resize]").forEach((b) => b.classList.toggle("on", mode[b.dataset.a]));
    root.classList.toggle("moving", mode.move);
    root.classList.toggle("resize", mode.resize);
    hint.textContent = hints[mode.range ? "range" : mode.move ? "move" : mode.resize ? "resize" : "none"];
  };
  root.querySelector(".bar").addEventListener("click", (e) => {
    const a = e.target.dataset && e.target.dataset.a;
    if (!a) return;
    if (a === "in" || a === "out") {
      const mid = (scroll.scrollLeft + scroll.clientWidth / 2 - 12) / zoom;
      zoom = Math.min(Math.max(zoom * (a === "in" ? 1.5 : 1 / 1.5), 8), 240);
      store("zoom", String(zoom));
      draw();
      scroll.scrollLeft = mid * zoom + 12 - scroll.clientWidth / 2;
      return;
    }
    mode[a] = !mode[a];
    if (a === "snap") store("snap", mode.snap ? "1" : "0");
    if (a === "range" && mode.range) mode.move = false;
    if (a === "move" && mode.move) mode.range = false;
    if (a !== "snap") store("anchor", mode.range && sel[0] >= 0 ? String(slots.findIndex((s) => s.i === Math.min(sel[0], sel[1]))) : "");
    paint();
  });

  scroll.addEventListener("scroll", () => store("scroll", String(scroll.scrollLeft)));
  paint();
  draw();
  const saved = parseFloat(store("scroll"));
  if (!isNaN(saved)) scroll.scrollLeft = saved;
  else if (sel[0] >= 0) scroll.scrollLeft = slots[sel[0]] ? slots[sel[0]].start * zoom : 0;
  const onResize = () => draw();
  window.addEventListener("resize", onResize);
  const stop = () => {
    alive = false; cancelAnimationFrame(raf); window.removeEventListener("resize", onResize);
    media.forEach((n) => document.removeEventListener(n, wake, true));
  };
  parentElement.__kidsytStop = stop;
  return stop;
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


def timeline(slots, sel, min_slot, beats=(), lyrics=(), offset=0.0, disabled=False, key="timeline", project="", on_action=None):
    """타임라인을 그린다. slots: editor.slots(), sel: (a, b) 고른 씬 범위, beats: 박자 시각(초), lyrics: editor.lyric_lines(),
    offset: 재생 영상 앞쪽 인트로·표지 길이(초). → 이번에 들어온 action (없으면 None)."""
    data = {"slots": [{**s, "thumb": data_uri(s["thumb"])} for s in slots], "sel": list(sel), "min": min_slot,
            "beats": [round(b, 3) for b in beats], "lyrics": list(lyrics), "offset": round(float(offset), 3),
            "disabled": disabled, "key": project, "video": f".st-key-{VIDEO_KEY} video"}
    result = _get()(data=data, key=key, on_action_change=on_action or (lambda: None))
    return result.get("action") if hasattr(result, "get") else getattr(result, "action", None)
