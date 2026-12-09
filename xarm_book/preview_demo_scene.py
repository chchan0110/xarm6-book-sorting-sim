"""Render still views of the presentation demo scene: the room, the robot in its waiting pose, the book and three holders.

Run with --headless to only write the images, or without it to also keep the window open for looking around.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", default=str(ROOT / "demo_preview"))
parser.add_argument("--layout", default="P1", help="Name tag layout, P1 to P6")
parser.add_argument("--book", default="humanities", choices=["humanities", "liberal_arts", "science"])
parser.add_argument("--width", type=int, default=1600)
parser.add_argument("--height", type=int, default=900)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu", enable_cameras=True)
args = parser.parse_args()
app = AppLauncher(args).app

sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import torch

from demo_env import make_demo_env, set_camera_view
from demo_scene import CAMERAS

# name: (camera position, look-at point, focal length), robot frame
VIEWS = {
    "overview": ((-2.2, -2.9, 1.1), (0.6, -0.2, -0.15), 11.0),
    "presentation": ((-0.15, -1.35, 1.10), (0.42, -0.30, 0.08), 15.5),
    "behind_robot": ((-0.9, 0.25, 0.6), (0.75, -0.35, 0.0), 14.0),
    "from_right": ((-0.5, -2.3, 0.80), (0.35, 0.0, 0.05), 14.0),
    "top": ((0.30, -0.30, 1.85), (0.50, -0.30, 0.0), 14.0),
    "tags": ((-0.35, -0.25, 0.75), (0.75, -0.22, 0.28), 30.0),
}
VIEWS.update({f"camera_{name}": view for name, view in CAMERAS.items()})


def main():
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = make_demo_env(args.device, args.layout, args.book, camera_size=(args.width, args.height))
    camera = env.scene["camera"]
    with torch.inference_mode():
        obs, _ = env.reset()
        hold = torch.cat((obs["policy"]["eef_pos"][0], obs["policy"]["eef_quat"][0], torch.zeros(1))).unsqueeze(0)
        for name, (eye, target, focal) in VIEWS.items():
            set_camera_view(env, eye, target, focal)
            # Several frames, so the renderer settles after the camera jumps.
            for _ in range(40):
                env.step(hold)
            path = output_dir / f"{name}_{args.layout}_{args.book}.png"
            imageio.imwrite(path, camera.data.output["rgb"][0, ..., :3].cpu().numpy())
            print(f"SAVED {path}", flush=True)
        if not args.headless:
            print("Window stays open. Close it to exit.", flush=True)
            while app.is_running():
                env.step(hold)
    os._exit(0)


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
finally:
    app.close()
