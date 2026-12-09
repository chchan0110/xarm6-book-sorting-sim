"""Run an Isaac Lab Mimic tool with the xArm6 book task registered, without modifying Isaac Lab.

Usage: mimic_tool.py {annotate,generate,replay} [--task TASK_ID] [tool arguments]
"""

import importlib.util
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import xarm_book_env  # noqa: F401, E402

TOOLS = {
    "annotate": "imitation_learning/isaaclab_mimic/annotate_demos.py",
    "generate": "imitation_learning/isaaclab_mimic/generate_dataset.py",
    "replay": "tools/replay_demos.py",
}
def isaaclab_scripts():
    """Isaac Lab's scripts folder: ISAACLAB_PATH if set, else found from where the isaaclab package is installed."""
    if "ISAACLAB_PATH" in os.environ:
        return Path(os.environ["ISAACLAB_PATH"]) / "scripts"
    # A source checkout keeps the package at IsaacLab/source/isaaclab/isaaclab.
    return Path(importlib.util.find_spec("isaaclab").origin).parents[3] / "scripts"


ISAACLAB = isaaclab_scripts()

if len(sys.argv) < 2 or sys.argv[1] not in TOOLS:
    sys.exit(__doc__)
script = ISAACLAB / TOOLS[sys.argv[1]]
# The book insertion task unless --task names another one, such as xarm_book_env.DEMO_TASK_ID.
task = [] if "--task" in sys.argv else ["--task", xarm_book_env.TASK_ID]
sys.argv = [str(script), *task, *sys.argv[2:]]
runpy.run_path(str(script), run_name="__main__")
