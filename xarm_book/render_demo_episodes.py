"""Render scenarios of demo_54.hdf5 to mp4 in the presentation scene, with each scenario's name tag layout and book.

The recorded actions are replayed through the same physics as generation. Each video is checked afterwards: the book
must end in the scenario's target holder.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", default=str(ROOT / "datasets" / "demo" / "demo_54.hdf5"))
parser.add_argument("--episodes", nargs="+", default=None, help="Episode names, e.g. demo_0; by default one per holder")
parser.add_argument("--output-dir", default=str(ROOT / "videos" / "demo"))
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu", enable_cameras=True)
args = parser.parse_args()
app = AppLauncher(args).app

sys.path.insert(0, str(ROOT))

import h5py
import imageio.v2 as imageio
import torch

from isaaclab.utils.datasets import HDF5DatasetFileHandler
from isaaclab.utils.math import matrix_from_quat

from demo_env import make_demo_env, set_book, set_camera_view, set_layout
from demo_motion import book_in_slot

VIEW = ((-0.15, -1.35, 1.10), (0.42, -0.30, 0.08), 15.5)
HOLD_LAST_FRAME_S = 1.5


def pick_default(f):
    """One scenario per holder, each with a different layout and book."""
    chosen, layouts, books = [], set(), set()
    for name in sorted(f["data"], key=lambda n: int(n.split("_")[-1])):
        a = f["data"][name].attrs
        if a["slot"] not in {f["data"][c].attrs["slot"] for c in chosen} and a["layout"] not in layouts and a["category"] not in books:
            chosen.append(name)
            layouts.add(a["layout"])
            books.add(a["category"])
    return chosen


def main():
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.dataset, "r") as f:
        names = args.episodes or pick_default(f)
        labels = {n: dict(f["data"][n].attrs) for n in names}
    env = make_demo_env(args.device, camera_size=(args.width, args.height))
    set_camera_view(env, *VIEW)
    handler = HDF5DatasetFileHandler()
    handler.open(args.dataset)
    camera = env.scene["camera"]
    # Everything that touches simulation tensors stays in inference mode, including the resets between episodes.
    with torch.inference_mode():
        for name in names:
            label = labels[name]
            episode = handler.load_episode(name, env.device)
            env.reset()
            env.reset_to(episode.data["initial_state"], torch.tensor([0], device=env.device), is_relative=True)
            set_layout(label["layout"])
            set_book(label["category"])
            path = output_dir / f"{name}_{label['layout']}_{label['category']}_to_{label['slot']}.mp4"
            print(f"EPISODE {name}: {label['layout']}, {label['book']} -> {label['slot']} holder, "
                  f"{len(episode.data['actions'])} steps", flush=True)
            writer = imageio.get_writer(path, fps=30, codec="libx264", quality=8, macro_block_size=1)
            obs = None
            for action in episode.data["actions"]:
                obs = env.step(action.unsqueeze(0))[0]
                frame = camera.data.output["rgb"][0, ..., :3].cpu().numpy()
                writer.append_data(frame)
            for _ in range(int(HOLD_LAST_FRAME_S * 30)):
                writer.append_data(frame)
            writer.close()
            policy = obs["policy"]
            inserted = book_in_slot(policy["book_pos"][0], matrix_from_quat(policy["book_quat"])[0], policy["eef_pos"][0], label["slot"])
            print(f"SAVED {path} replay_inserted={inserted}", flush=True)
    print("RENDER_DONE", flush=True)
    os._exit(0)


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
finally:
    app.close()
