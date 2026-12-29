"""Blender 3D Method B pipeline helpers (Blender 3D draft -> Pixar 3D CGI 1-Hop FLUX -> Wan 2.2 native 12fps).

Reusable primitives extracted from `퐁퐁이의 직업 탐방!(소방관 편)`:
- `retouch_1hop()`: upgrade a Blender 3D draft keyframe using a Pixar Hero anchor via local ComfyUI FLUX.2-klein-9B.
- `gen_native12_clip()`: render a full-duration native 12fps Wan 2.2 TI2V-5B clip in RAM-safe chunks
  (Part A 49f + Part B <=53f from Part A's last frame) with proactive ComfyUI memory-guard restarts.
- `extract_5point_audit()`: extract 10%/30%/50%/70%/90% 1:1 zoomed face/eye/direction audit sheets.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

import pipeline

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
PART_A_FRAMES = 49       # fits cleanly inside 36GB unified RAM at 1280x704 (~2.2 min/clip)
PART_B_MAX_FRAMES = 53   # prevents 45GB OOM stall caused by single 101f pass
COMFY_RESTART_EVERY = 4  # restart ComfyUI every N Wan 2.2 chunks to prevent swap creep


def comfy_mem_gb() -> float:
    """Current ComfyUI resident memory in GB (0.0 if not running)."""
    try:
        pid = subprocess.check_output(["pgrep", "-f", "ComfyUI/.venv/bin/python main.py"], text=True).splitlines()[0].strip()
        out = subprocess.check_output(["top", "-pid", pid, "-l", "1", "-stats", "mem"], text=True).splitlines()[-1].strip()
        m = re.search(r"([0-9.]+)([GM])", out)
        if m:
            val = float(m.group(1))
            return val if m.group(2) == "G" else val / 1024.0
    except Exception:
        pass
    return 0.0


def swap_used_gb() -> float:
    """Current macOS swap usage in GB."""
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
        m = re.search(r"used\s*=\s*([0-9.]+)M", out)
        if m:
            return float(m.group(1)) / 1024.0
    except Exception:
        pass
    return 0.0


def restart_comfy(reason: str = "", timeout_sec: int = 60) -> bool:
    """Gracefully restart ComfyUI (launchd respawns it) and wait until HTTP 8188 responds."""
    print(f"[MEM-GUARD] Restarting ComfyUI ({reason})...", flush=True)
    subprocess.run(["pkill", "-TERM", "-f", "ComfyUI/.venv/bin/python main.py"], check=False)
    for i in range(max(1, timeout_sec // 2)):
        time.sleep(2)
        try:
            with urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2) as r:
                if r.status == 200:
                    print(f"[MEM-GUARD] Back up in {(i + 1) * 2}s (mem={comfy_mem_gb():.1f}G, swap={swap_used_gb():.1f}G)", flush=True)
                    return True
        except Exception:
            pass
    return False


def ensure_comfy_healthy(clips_since_restart: int, mem_limit: float = 32.0, swap_limit: float = 26.0) -> int:
    """Restart ComfyUI proactively if chunk count, RAM, or swap exceeds safe thresholds. Returns updated counter."""
    mem, swp = comfy_mem_gb(), swap_used_gb()
    if clips_since_restart >= COMFY_RESTART_EVERY or mem >= mem_limit or swp >= swap_limit:
        restart_comfy(f"clips={clips_since_restart}, mem={mem:.1f}G, swap={swp:.1f}G")
        return 0
    return clips_since_restart


def retouch_1hop(draft_path: Path, anchor_path: Path, out_path: Path, prompt: str, seed: int) -> Path:
    """Upgrade a Blender 3D draft (`draft_path`) using a Pixar Hero anchor (`anchor_path`) via local FLUX 1-Hop."""
    refs = [Image.open(draft_path).convert("RGB"), Image.open(anchor_path).convert("RGB")]
    pipeline.comfy("keyframe.json", refs, out_path, prompt=prompt, seed=seed, width=pipeline.W, height=pipeline.H)
    return out_path


def chunk_plan(duration_sec: float, fps: int = pipeline.GEN_FPS) -> tuple[int, int]:
    """Compute RAM-safe (part_a_frames, part_b_frames) covering `duration_sec` at native `fps`."""
    need = round(duration_sec * fps) + 4  # +0.33s xfade margin
    if need <= PART_A_FRAMES:
        return pipeline.gen_frames(need), 0
    rem = need - PART_A_FRAMES + 1
    return PART_A_FRAMES, min(pipeline.gen_frames(rem), PART_B_MAX_FRAMES)


def gen_native12_clip(
    keyframe: Path,
    out_clip: Path,
    duration_sec: float,
    prompt: str,
    negative: str,
    seed: int,
    clips_since_restart: int = 0,
) -> int:
    """Generate a full-length native 12fps Wan 2.2 clip (Part A + optional Part B) and return updated restart counter."""
    f_a, f_b = chunk_plan(duration_sec, pipeline.GEN_FPS)
    d = out_clip.parent
    pa, pb = d / "_mb_parta.mp4", d / "_mb_partb.mp4"
    la, lb = d / "_mb_parta_last.png", d / "_mb_partb_last.png"

    clips_since_restart = ensure_comfy_healthy(clips_since_restart)
    pipeline.comfy(
        "i2v.json", Image.open(keyframe).convert("RGB"), pa,
        prompt=prompt, negative=negative,
        width=pipeline.W, height=pipeline.H, frames=f_a, fps=pipeline.GEN_FPS,
        seed=seed, cfg=pipeline.CLIP_CFG, last=f_a - 1, also=[la],
    )
    clips_since_restart += 1

    if f_b > 0:
        clips_since_restart = ensure_comfy_healthy(clips_since_restart)
        pipeline.comfy(
            "i2v.json", Image.open(la).convert("RGB"), pb,
            prompt=prompt, negative=negative,
            width=pipeline.W, height=pipeline.H, frames=f_b, fps=pipeline.GEN_FPS,
            seed=seed + 1000, cfg=pipeline.CLIP_CFG, last=f_b - 1, also=[lb],
        )
        clips_since_restart += 1
        joined = d / "_mb_join.mp4"
        subprocess.run([
            FFMPEG, "-y", "-i", str(pa), "-i", str(pb),
            "-filter_complex", "[1:v]trim=start_frame=1,setpts=PTS-STARTPTS[b];[0:v][b]concat=n=2:v=1:a=0,format=yuv420p[v]",
            "-map", "[v]", "-r", str(pipeline.GEN_FPS), "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-an",
            str(joined),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        joined.replace(out_clip)
        pa.unlink(missing_ok=True)
        pb.unlink(missing_ok=True)
    else:
        pa.replace(out_clip)
    return clips_since_restart


def extract_5point_audit(
    clips: list[tuple[str, Path, tuple[float, float, float, float] | None]],
    out_png: Path,
    title: str = "5-Point 1:1 Visual Audit (10% / 30% / 50% / 70% / 90%)",
    tile_sz: int = 320,
) -> Path:
    """Build a 5-timestamp (10/30/50/70/90%) 1:1 crop (or full-frame if box is None) audit contact sheet."""
    pcts = (0.10, 0.30, 0.50, 0.70, 0.90)
    pad, hdr, lw = 6, 40, 66
    w_t = tile_sz
    h_t = tile_sz if any(b is not None for _, _, b in clips) else round(tile_sz * 9 / 16)
    canvas = Image.new("RGB", (lw + w_t * 5 + pad * 6, hdr + (h_t + pad) * len(clips) + pad), (22, 24, 30))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 16)
    except Exception:
        font = ImageFont.load_default()
    draw.text((pad, 10), title, fill=(255, 255, 255), font=font)

    for ri, (label, mp4, box) in enumerate(clips):
        err = subprocess.run([FFMPEG, "-hide_banner", "-i", str(mp4)], capture_output=True, text=True).stderr
        m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
        dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 5.0
        y0 = hdr + pad + ri * (h_t + pad)
        draw.text((6, y0 + h_t // 2 - 8), label, fill=(255, 235, 140), font=font)
        with tempfile.TemporaryDirectory() as td:
            for ci, pc in enumerate(pcts):
                p = Path(td) / f"f_{ci}.png"
                subprocess.run([FFMPEG, "-y", "-ss", f"{dur * pc:.3f}", "-i", str(mp4), "-frames:v", "1", str(p)],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                im = Image.open(p).convert("RGB")
                if box is not None:
                    W, H = im.size
                    im = im.crop((int(W * box[0]), int(H * box[1]), int(W * box[2]), int(H * box[3])))
                x0 = lw + pad + ci * (w_t + pad)
                canvas.paste(im.resize((w_t, h_t), Image.LANCZOS), (x0, y0))
                draw.rectangle([x0 + 3, y0 + 3, x0 + 46, y0 + 21], fill=(0, 0, 0))
                draw.text((x0 + 6, y0 + 4), f"{int(pc * 100)}%", fill=(255, 240, 160), font=font)
    canvas.save(out_png)
    return out_png


if __name__ == "__main__":
    assert chunk_plan(3.0) == (41, 0)
    assert chunk_plan(7.0) == (49, 41)
    assert chunk_plan(9.0) == (49, 53)
    print("method_b self-check OK:", chunk_plan(3.0), chunk_plan(7.0), chunk_plan(9.0))
