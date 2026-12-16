"""
Turn a rendered demo MP4 into the README media: a web-friendly H.264 MP4 and
an animated WebP and a fallback GIF rendered at exactly the width the README displays it (820 px), so the
browser never upscales it.

    python scripts/make_readme_media.py output/demo/sut-mla_1-04-48_demo.mp4

Needs ffmpeg on PATH. gifsicle is optional: if present it shrinks the GIF
about 2x with no visible change.
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd):
    print(" ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="rendered demo MP4 from src.run_demo")
    ap.add_argument("--out_dir", default=str(ROOT / "docs" / "media"))
    ap.add_argument("--gif_width", type=int, default=820,
                    help="must match the width= in the README <img> tag")
    ap.add_argument("--gif_seconds", type=float, default=18.0,
                    help="GIF length; the default covers the whole demo clip")
    ap.add_argument("--gif_start", type=float, default=0.0)
    ap.add_argument("--gif_fps", type=float, default=6.0,
                    help="6 fps keeps the full-length GIF near 10 MB")
    ap.add_argument("--webp_fps", type=float, default=25.0)
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Full clip, H.264, 1280 px wide, plays in every browser.
    run(["ffmpeg", "-y", "-v", "error", "-i", args.video,
         "-vf", "scale=1280:-2:flags=lanczos", "-c:v", "libx264", "-preset", "slow",
         "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
         str(out / "demo.mp4")])

    # 2. GIF at display width, two-pass palette for clean colours.
    chain = (f"trim=start={args.gif_start}:duration={args.gif_seconds},"
             f"setpts=PTS-STARTPTS,fps={args.gif_fps},"
             # light denoise keeps static pixels identical between frames,
             # so the GIF encoder can skip them
             f"hqdn3d=6:4:14:14,"
             f"scale={args.gif_width}:-1:flags=lanczos")
    with tempfile.TemporaryDirectory() as tmp:
        pal = Path(tmp) / "palette.png"
        raw = Path(tmp) / "raw.gif"
        run(["ffmpeg", "-y", "-v", "error", "-i", args.video,
             "-vf", f"{chain},palettegen=max_colors=128:stats_mode=diff", str(pal)])
        run(["ffmpeg", "-y", "-v", "error", "-i", args.video, "-i", str(pal),
             "-lavfi", f"{chain}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
             str(raw)])
        gif = out / "demo.gif"
        if shutil.which("gifsicle"):
            run(["gifsicle", "-O3", "--lossy=80", str(raw), "-o", str(gif)])
        else:
            shutil.copy(raw, gif)
    # 3. Animated WebP: full colour at full frame rate, smaller than the GIF.
    #    The README shows it through <picture>, with the GIF as fallback.
    run(["ffmpeg", "-y", "-v", "error", "-i", args.video,
         "-t", str(args.gif_start + args.gif_seconds), "-ss", str(args.gif_start),
         "-vf", f"fps={args.webp_fps},scale={args.gif_width}:-1:flags=lanczos",
         "-c:v", "libwebp", "-lossless", "0", "-q:v", "75",
         "-compression_level", "6", "-loop", "0", "-an", str(out / "demo.webp")])
    for f in ("demo.mp4", "demo.gif", "demo.webp"):
        print(f"{out / f}: {(out / f).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
