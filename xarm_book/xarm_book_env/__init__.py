"""Gym registration for the xArm6 book insertion task.

Only gymnasium is imported here, so this package can be imported before the simulator starts.
Importing it before running Isaac Lab Mimic's tools makes the task id available to them.
"""

import gymnasium as gym

TASK_ID = "Xarm6-Book-Insert-IK-Abs-Mimic-v0"

gym.register(
    id=TASK_ID,
    entry_point=f"{__name__}.mimic_env:XarmBookMimicEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:XarmBookMimicEnvCfg"},
    disable_env_checker=True,
)

# The presentation demo layout: demo book, three fixed holders. Its config lives in demo_task.py next to this package,
# so the xarm_book folder must be on the import path (mimic_tool.py puts it there).
DEMO_TASK_ID = "Xarm6-BookDemo-Insert-IK-Abs-Mimic-v0"

gym.register(
    id=DEMO_TASK_ID,
    entry_point=f"{__name__}.mimic_env:XarmBookMimicEnv",
    kwargs={"env_cfg_entry_point": "demo_task:XarmBookDemoMimicEnvCfg"},
    disable_env_checker=True,
)
