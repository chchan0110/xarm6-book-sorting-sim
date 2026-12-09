"""Record the demo app's window, button panel included, while a script presses the buttons: pick a layout and a
book, press START and let one run finish. Writes numbered PNG frames for making a GIF or video.

This needs a display: run it without --headless.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--layout", default="P3")
parser.add_argument("--book", default="science", choices=["humanities", "liberal_arts", "science"])
parser.add_argument("--frames-dir", default=str(ROOT / "media_frames"))
parser.add_argument("--every", type=int, default=3, help="Save every n-th control step")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu", kit_args="--/app/window/width=1600 --/app/window/height=900")
args = parser.parse_args()
app = AppLauncher(args).app

sys.path.insert(0, str(ROOT))

import omni.renderer_capture
import omni.ui as ui
import torch

from demo_controller import FINISHED, DemoController
from demo_env import make_demo_env
from demo_panel import DemoPanel


def main():
    frames = Path(args.frames_dir)
    frames.mkdir(parents=True, exist_ok=True)
    capture = omni.renderer_capture.acquire_renderer_capture_interface()
    env = make_demo_env(args.device, "P1", "humanities")
    with torch.inference_mode():
        controller = DemoController(env, "P1", "humanities")
        panel = DemoPanel(controller)
        # What the script presses, at which control step.
        script = {30: lambda: controller.select_layout(args.layout), 50: lambda: controller.select_book(args.book),
                  75: controller.start}
        # Let the renderer and the panel settle before the first saved frame.
        for _ in range(30):
            controller.tick()
            panel.update()
        # Only the 3D view and the demo panel are recorded; the editor's other windows are hidden.
        keep = {"Viewport", panel.title}
        print("WINDOWS", sorted(w.title for w in ui.Workspace.get_windows() if w.visible), flush=True)
        for window in ui.Workspace.get_windows():
            if window.title not in keep and window.visible:
                window.visible = False
        panel.move_to(x=40, y=60)
        for _ in range(30):
            controller.tick()
            panel.update()
        step = saved = 0
        finished_at = None
        while app.is_running():
            if step in script:
                script[step]()
            controller.tick()
            panel.update()
            if step % args.every == 0:
                capture.capture_next_frame_swapchain(str(frames / f"frame_{saved:05d}.png"))
                saved += 1
            if controller.state == FINISHED and finished_at is None:
                finished_at = step
            if finished_at is not None and step - finished_at > 45:
                break
            step += 1
        capture.wait_async_capture()
    print(f"RECORDED {saved} frames into {frames} | result: {controller.result}", flush=True)
    os._exit(0)


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
finally:
    app.close()
