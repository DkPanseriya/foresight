"""Record the 3D page as an MP4, frame by frame (exact timing, no screen recorder needed).

    python tools/record_clip.py --intro                       # results/clip_intro.mp4 (how the prediction works)
    python tools/record_clip.py --outro                       # results/clip_outro.mp4 (the evidence)
    python tools/record_clip.py --scene --view auto           # results/clip_scene.mp4 (the street with predictions)
    python tools/record_clip.py --stitch                      # results/demo_full.mp4 = intro + scene + outro
    python tools/record_clip.py --video --stills 20 60 70 120 # video mode: still frames first, to check
    python tools/record_clip.py --video --fps 30              # results/demo_video.mp4, the final video (one timeline)

    python tools/record_clip.py --page results/street3d_wip/x.html --video --start 60 --seconds 6 --size 1280 720 --out results/street3d_wip/test.mp4
        # a short piece of the video timeline; the 5 s before --start are drawn first (not saved) so the
        # camera smoothing and panel fades are in the same state as in a full recording

Uses Playwright driving the installed Google Chrome. Every frame is set explicitly through the page's
__introFrame / __sceneFrame / __videoFrame hooks, then screenshotted, so the clip is smooth however slow
the render and the same frames come out on every run.

GPU (--gl): auto picks Metal on macOS (the original recording) and ANGLE on Direct3D 11 on Windows
(tested on a Snapdragon X2 laptop, Adreno GPU: about 0.1 s per 1280x720 frame); --gl swiftshader is the
software fallback (about 0.5 s per frame). The page's WebGL renderer string is printed at the start.

Author: Nooshin Pourkamali (MIT licence, origin/nooshin/dev); Windows GPU flags, --start, --out and --gl
added on darshak/core.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright


GL = "auto"   # set from --gl in main()


def gpu_args(gl=None):
    """Chrome flags for WebGL in headless mode: the GPU where there is one, SwiftShader on request."""
    gl = gl or GL
    if gl == "auto":
        gl = "metal" if sys.platform == "darwin" else "d3d11" if sys.platform == "win32" else "default"
    if gl == "swiftshader":
        return ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    if gl == "default":
        return ["--enable-gpu", "--ignore-gpu-blocklist"]
    return [f"--use-angle={gl}", "--enable-gpu", "--ignore-gpu-blocklist"]   # metal (Mac), d3d11 (Windows), gl, vulkan


RENDERER_JS = """(() => { const c = document.createElement('canvas'), g = c.getContext('webgl2') || c.getContext('webgl');
  if (!g) return 'no WebGL'; const e = g.getExtension('WEBGL_debug_renderer_info');
  return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : g.getParameter(g.RENDERER); })()"""


def open_page(p, page_url, size, hook):
    w, h = size
    browser = p.chromium.launch(channel="chrome", headless=True, args=["--hide-scrollbars", *gpu_args()])
    page = browser.new_page(viewport={"width": w, "height": h})
    page.goto(page_url)
    page.wait_for_function(f"typeof {hook} === 'function'", timeout=60000)
    page.wait_for_function("window.__assetsReady !== false", timeout=60000)   # the proofs' figures and clip frames
    page.wait_for_timeout(1500)                                  # textures and fonts
    print(f"WebGL: {page.evaluate(RENDERER_JS)}", flush=True)
    return browser, page


def record(page_url, out, frame_js, seconds, fps, size, start=0.0, log_js=None):
    """log_js: optional page expression evaluated after each frame; its values are returned per frame."""
    w, h = size
    logs = []
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        browser, page = open_page(p, page_url, size, frame_js)
        if seconds is None:
            seconds = page.evaluate("window.__videoLength") - start
        if start > 0:                                            # warm up: the 5 s before, drawn and not saved
            for i in range(int(round(max(0.0, start - 5.0) * fps)), int(round(start * fps))):
                page.evaluate(f"{frame_js}({i / fps})")
        n = int(round(seconds * fps))
        t0 = time.time()
        for i in range(n):
            page.evaluate(f"{frame_js}({start + i / fps})")
            if log_js:
                logs.append(page.evaluate(log_js))
            page.screenshot(path=f"{tmp}/f{i:05d}.png")
            if i % (fps * 5) == 0:
                print(f"  {i / fps:5.1f} s / {seconds:.0f} s  ({time.time() - t0:.0f} s elapsed)", flush=True)
        el = time.time() - t0
        print(f"render: {el:.0f} s for {seconds:g} s of video ({el / max(seconds, 1e-9):.1f} s per video second, "
              f"{el / max(n, 1):.3f} s per frame)", flush=True)
        browser.close()
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/f%05d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)], check=True)
    print(f"wrote {out} ({n} frames, {seconds:.0f} s, {w}x{h})")
    if log_js:
        log = out.with_suffix(".frames.json")
        log.write_text(json.dumps(dict(start=start, fps=fps, frames=logs), separators=(",", ":")), encoding="utf-8")
        print(f"wrote {log} (per-frame log from the page)")
    return logs


def stills(page_url, times, fps, size, prefix="results/video_still_"):
    """One frame per time, with the 5 s before it simulated so camera easing matches the video."""
    with sync_playwright() as p:
        browser, page = open_page(p, page_url, size, "window.__videoWarm")
        print(f"video length {page.evaluate('window.__videoLength'):.1f} s")
        for T in times:
            page.evaluate(f"window.__videoWarm({T}, {fps})")
            out = Path(f"{prefix}{T:g}.png"); out.parent.mkdir(parents=True, exist_ok=True); page.screenshot(path=str(out)); print(f"wrote {out}")
        browser.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default="results/street3d_pred_ep0.html")
    ap.add_argument("--intro", action="store_true")
    ap.add_argument("--outro", action="store_true")
    ap.add_argument("--scene", action="store_true")
    ap.add_argument("--view", default="auto", help="scene camera: auto (scripted), overview, follow, street")
    ap.add_argument("--stitch", action="store_true", help="join clip_intro + clip_scene + clip_outro")
    ap.add_argument("--video", action="store_true", help="video mode: intro + scenario + outro in one timeline")
    ap.add_argument("--stills", type=float, nargs="*", help="with --video: only these still frames (seconds)")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080])
    ap.add_argument("--start", type=float, default=0.0, help="with --video or --scene: start this many seconds in (the 5 s before are drawn, not saved)")
    ap.add_argument("--out", default=None, help="output file (one clip), or the prefix of still frames")
    ap.add_argument("--gl", default="auto", choices=["auto", "d3d11", "metal", "swiftshader", "gl", "vulkan", "default"])
    ap.add_argument("--scene-only", action="store_true", help="with --video: the street scenario alone (no title, intro or proofs)")
    ap.add_argument("--log", action="store_true", help="save the page's per-frame log (window.__frameLog) next to the clip")
    a = ap.parse_args()
    global GL
    GL = a.gl
    url = Path(a.page).resolve().as_uri()
    log_js = "window.__frameLog ? window.__frameLog() : null" if a.log else None
    vq = "?video&pause" + ("&sceneonly" if a.scene_only else "")
    if a.video and a.stills:
        stills(url + vq, a.stills, a.fps, a.size, *([a.out] if a.out else []))
    elif a.video:
        record(url + vq, Path(a.out or "results/demo_video.mp4"), "window.__videoFrame", a.seconds, a.fps, a.size,
               start=a.start, log_js=log_js)
    if a.intro:
        record(url + "?intro&pause", Path("results/clip_intro.mp4"), "window.__introFrame", a.seconds or 50.0, a.fps, a.size)
    if a.outro:
        record(url + "?outro&pause", Path("results/clip_outro.mp4"), "window.__outroFrame", a.seconds or 48.0, a.fps, a.size)
    if a.scene:
        record(url + f"?view={a.view}&pause", Path(a.out or "results/clip_scene.mp4"), "window.__sceneFrame", a.seconds or 60.0, a.fps,
               a.size, start=a.start, log_js=log_js)
    if a.stitch:
        parts = [Path(f"results/clip_{p}.mp4").resolve() for p in ("intro", "scene", "outro")]
        missing = [p.name for p in parts if not p.exists()]
        if missing:
            raise SystemExit(f"missing {missing}: record them first")
        lst = Path("results/clip_list.txt"); lst.write_text("".join(f"file '{p}'\n" for p in parts))
        out = Path("results/demo_full.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-c", "copy", str(out)], check=True)
        lst.unlink()
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
