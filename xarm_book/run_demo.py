"""Run the presentation demo motion: the robot picks the book and inserts it into the holder whose name tag matches
the book's category in the chosen layout.

With --headless it runs the three books of the layout once each and prints a check of every run. Without it, the
window opens and the runs repeat in real time until the window is closed.
"""

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--layout", default="P1", help="Name tag layout, P1 to P6")
parser.add_argument("--books", nargs="+", default=["humanities", "liberal_arts", "science"],
                    choices=["humanities", "liberal_arts", "science"])
parser.add_argument("--speed", type=float, default=1.0, help="Playback speed in the window, 1 = real time")
parser.add_argument("--frames-dir", default=None, help="Save a picture at every stage of each run into this folder")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu", enable_cameras=True)
args = parser.parse_args()
app = AppLauncher(args).app

sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import torch

from isaaclab.utils.math import matrix_from_quat

from demo_content import BOOKS
from demo_env import HOLDER_ASSETS, make_demo_env, set_book, set_camera_view, set_layout, target_slot
from demo_motion import book_in_slot, motion

VIEW = ((-0.15, -1.35, 1.10), (0.42, -0.30, 0.08), 15.5)


def run_once(env, category, frames_dir):
    """One pick and insert. Returns the check values of the run."""
    slot = target_slot(args.layout, category)
    obs, _ = env.reset()
    set_book(category)
    book_start = obs["policy"]["book_pos"][0].clone()
    holders_start = {s: env.scene[name].data.root_pos_w[0].clone() for s, name in HOLDER_ASSETS.items()}
    moved_before_grasp = holders_moved = 0.0
    last_stage = None
    for stage, pos, quat, grip in motion(slot, env.step_dt, env.device, lambda: obs["policy"]["joint_pos"][0, :6].tolist()):
        started = time.time()
        obs = env.step(torch.cat((pos, quat.view(-1), torch.tensor([grip], device=env.device))).unsqueeze(0))[0]
        if stage == "approach":
            moved_before_grasp = max(moved_before_grasp, torch.linalg.vector_norm(obs["policy"]["book_pos"][0] - book_start).item())
        for s, name in HOLDER_ASSETS.items():
            holders_moved = max(holders_moved, torch.linalg.vector_norm(env.scene[name].data.root_pos_w[0] - holders_start[s]).item())
        if frames_dir and stage != last_stage:
            imageio.imwrite(frames_dir / f"{args.layout}_{category}_{stage.replace(' ', '_')}.png",
                            env.scene["camera"].data.output["rgb"][0, ..., :3].cpu().numpy())
        last_stage = stage
        if not args.headless:
            time.sleep(max(0.0, env.step_dt / args.speed - (time.time() - started)))
            if not app.is_running():
                break
    if frames_dir:
        imageio.imwrite(frames_dir / f"{args.layout}_{category}_end.png", env.scene["camera"].data.output["rgb"][0, ..., :3].cpu().numpy())
    policy = obs["policy"]
    book_rot = matrix_from_quat(policy["book_quat"])[0]
    return {
        "book": BOOKS[category]["title"], "category": category, "slot": slot,
        "inserted": book_in_slot(policy["book_pos"][0], book_rot, policy["eef_pos"][0], slot),
        "moved_before_grasp_mm": moved_before_grasp * 1000, "holders_moved_mm": holders_moved * 1000,
        "book_end": [round(v, 4) for v in policy["book_pos"][0].tolist()],
        "tcp_end": [round(v, 3) for v in policy["eef_pos"][0].tolist()],
    }


def main():
    frames_dir = Path(args.frames_dir) if args.frames_dir else None
    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)
    env = make_demo_env(args.device, args.layout, args.books[0], camera_size=(1280, 720) if frames_dir else None)
    if frames_dir:
        set_camera_view(env, *VIEW)
    set_layout(args.layout)
    with torch.inference_mode():
        while True:
            for category in args.books:
                result = run_once(env, category, frames_dir)
                print(f"RUN layout={args.layout} book={result['book']!r} ({result['category']}) -> {result['slot']} holder | "
                      f"inserted={result['inserted']} | book moved before grasp {result['moved_before_grasp_mm']:.1f} mm | "
                      f"holders moved {result['holders_moved_mm']:.1f} mm | book end {result['book_end']} | tcp end {result['tcp_end']}",
                      flush=True)
                if not app.is_running():
                    break
            if args.headless or not app.is_running():
                break
    print("DEMO_DONE", flush=True)
    # Kit can hang during shutdown after the run has finished.
    os._exit(0)


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
finally:
    app.close()
