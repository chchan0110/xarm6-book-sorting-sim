"""Make the images and GIFs of the README from recorded frames, rendered videos and the generated dataset.

Inputs, made beforehand:
  record_demo_app.py                    -> frames of the demo app (--app-frames)
  render_demo_episodes.py               -> videos/demo/*.mp4
  preview_demo_scene.py --layout P3 --book science --output-dir <views>   -> camera views (--views)
  datasets/demo/source_*.hdf5, demo_54.hdf5
No simulator is needed for this script.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import h5py
import imageio.v3 as iio
import imageio_ffmpeg
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
BOOK_NOMINAL = np.array([0.3624, -0.5479])
SLOT_COLORS = {"left": "#d9667a", "center": "#7a7a7a", "right": "#4c78c8"}


def font(size):
    return ImageFont.truetype(FONT, size) if Path(FONT).exists() else ImageFont.load_default(size)


def gif(frames_pattern, fps, output, vf="", colors=96):
    """PNG frames to a GIF with one palette for the whole clip."""
    chain = (vf + "," if vf else "") + (f"split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
                                         "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(fps),
                    "-i", str(frames_pattern), "-vf", chain, str(output)], check=True)
    print(f"{output}: {output.stat().st_size / 1e6:.1f} MB")


def demo_app_gif(frames_dir, work, output):
    """Every second recorded frame at 15 fps (3x speed), without the menu and status bars."""
    work.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(sorted(frames_dir.glob("frame_*.png"))[::2]):
        target = work / f"f_{i:04d}.png"
        target.unlink(missing_ok=True)
        target.symlink_to(frame)
    width, height = Image.open(next(frames_dir.glob("frame_*.png"))).size
    gif(work / "f_%04d.png", 15, output, vf=f"crop={width}:{height - 60}:0:30,scale=800:-1:flags=lanczos")


def mimic_gif(videos, work, output, step=12, size=(420, 236)):
    """The rendered episodes side by side, every `step`-th video frame at 10 fps."""
    work.mkdir(parents=True, exist_ok=True)
    streams = [[f for i, f in enumerate(iio.imiter(path)) if i % step == 0] for path, _ in videos]
    w, h = size
    for k in range(min(len(s) for s in streams)):
        canvas = Image.new("RGB", (len(videos) * (w + 4) - 4, h + 32), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        for j, (frames, (_, label)) in enumerate(zip(streams, videos)):
            canvas.paste(Image.fromarray(frames[k]).resize(size, Image.LANCZOS), (j * (w + 4), 32))
            draw.text((j * (w + 4) + 8, 6), label, font=font(20), fill=(235, 235, 235))
        canvas.save(work / f"m_{k:04d}.png")
    gif(work / "m_%04d.png", 10, output)


def placement_figure(output):
    """Where the book lay at the start of each source demo and each generated scenario."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    for slot, color in SLOT_COLORS.items():
        with h5py.File(ROOT / "datasets" / "demo" / f"source_{slot}.hdf5") as f:
            src = np.array([f["data"][k]["obs"]["book_pos"][0, :2] for k in f["data"]]) - BOOK_NOMINAL
        ax.scatter(src[:, 1] * 100, src[:, 0] * 100, s=60, facecolors="none", edgecolors=color, linewidths=1.5,
                   label=f"source, {slot} holder ({len(src)})")
    with h5py.File(ROOT / "datasets" / "demo" / "demo_54.hdf5") as f:
        for slot, color in SLOT_COLORS.items():
            gen = np.array([f["data"][k]["obs"]["book_pos"][0, :2] for k in f["data"] if f["data"][k].attrs["slot"] == slot])
            gen -= BOOK_NOMINAL
            ax.scatter(gen[:, 1] * 100, gen[:, 0] * 100, s=18, color=color, alpha=0.85,
                       label=f"Mimic generated, {slot} holder ({len(gen)})")
    ax.add_patch(plt.Rectangle((-3, -3), 6, 3.5, fill=False, ls="--", ec="k", lw=1))
    ax.set_xlabel("book placement, left-right offset [cm]")
    ax.set_ylabel("book placement, in-out offset [cm]")
    ax.set_title("Book placements: 30 scripted sources -> 54 Mimic scenarios", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(alpha=0.3)
    fig.savefig(output, bbox_inches="tight")
    print(output)


def camera_views(views_dir, output, size=(560, 315)):
    names = [("camera_scene_zed", "Scene (ZED)"), ("camera_task_hik", "Task (HIK)"), ("camera_label_hik", "Label (HIK)")]
    w, h = size
    canvas = Image.new("RGB", (3 * (w + 4) - 4, h + 36), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for j, (name, label) in enumerate(names):
        image = Image.open(next(views_dir.glob(f"{name}_*.png"))).convert("RGB").resize(size, Image.LANCZOS)
        canvas.paste(image, (j * (w + 4), 36))
        draw.text((j * (w + 4) + 8, 7), label, font=font(22), fill=(235, 235, 235))
    canvas.save(output, quality=88)
    Image.open(next(views_dir.glob("overview_*.png"))).convert("RGB").resize((1200, 675), Image.LANCZOS).save(
        output.with_name("scene_overview.jpg"), quality=88)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--app-frames", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="Folder for intermediate frames")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "media")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    videos = [(ROOT / "videos/demo/demo_0_P1_humanities_to_left.mp4", "P1 | Humanities -> left"),
              (ROOT / "videos/demo/demo_20_P3_science_to_center.mp4", "P3 | Science -> center"),
              (ROOT / "videos/demo/demo_39_P4_liberal_arts_to_right.mp4", "P4 | Liberal Arts -> right")]
    demo_app_gif(args.app_frames, args.work / "app", args.output / "demo_app.gif")
    mimic_gif(videos, args.work / "mimic", args.output / "mimic_3_episodes.gif")
    placement_figure(args.output / "book_placements.png")
    camera_views(args.views, args.output / "camera_views.jpg")


if __name__ == "__main__":
    sys.exit(main())
