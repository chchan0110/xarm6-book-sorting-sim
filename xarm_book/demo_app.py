"""The presentation demo: Isaac Sim window with a button panel. Choose a name tag layout and a book, press START, and
the robot inserts the book into the holder whose name tag matches the book's category.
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
parser.add_argument("--layout", default="P1", help="Name tag layout at startup, P1 to P6")
parser.add_argument("--book", default="humanities", choices=["humanities", "liberal_arts", "science"])
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu", enable_cameras=True)
args = parser.parse_args()
app = AppLauncher(args).app

sys.path.insert(0, str(ROOT))

import torch

from demo_controller import DemoController
from demo_env import make_demo_env
from demo_panel import DemoPanel


def main():
    env = make_demo_env(args.device, args.layout, args.book)
    with torch.inference_mode():
        controller = DemoController(env, args.layout, args.book)
        panel = DemoPanel(controller)
        while app.is_running():
            started = time.time()
            controller.tick()
            panel.update()
            time.sleep(max(0.0, env.step_dt / panel.speed - (time.time() - started)))
    # Kit can hang during shutdown.
    os._exit(0)


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
finally:
    app.close()
