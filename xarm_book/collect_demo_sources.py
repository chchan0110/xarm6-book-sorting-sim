"""Record scripted source demonstrations for Isaac Lab Mimic in the presentation demo layout.

The book is placed again within a small range before every episode, and the robot runs the demo motion into one
holder. Each holder slot gets its own file, so Mimic can later generate new episodes for one slot at a time. Only
episodes where the book ends in the target holder, untouched before the grasp, are kept. These are scripted
demonstrations, not human teleoperation.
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
parser.add_argument("--slots", nargs="+", default=["left", "center", "right"], choices=["left", "center", "right"])
parser.add_argument("--per-slot", type=int, default=5)
parser.add_argument("--max-attempts", type=int, default=12, help="Per slot")
parser.add_argument("--output-dir", default=str(ROOT / "datasets" / "demo"))
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
app = AppLauncher(args).app

sys.path.insert(0, str(ROOT))

import gymnasium as gym
import torch

from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode
from isaaclab.utils.math import euler_xyz_from_quat, matrix_from_quat

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import xarm_book_env
from demo_motion import book_in_slot, motion


def collect(slot, output):
    env_cfg = parse_env_cfg(xarm_book_env.DEMO_TASK_ID, device=args.device, num_envs=1)
    env_cfg.env_name = xarm_book_env.DEMO_TASK_ID
    env_cfg.seed = args.seed + ["left", "center", "right"].index(slot)
    env_cfg.terminations.time_out = None
    env_cfg.terminations.book_dropped = None
    env_cfg.terminations.success = None
    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = str(output.parent)
    env_cfg.recorders.dataset_filename = output.stem
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    env = gym.make(xarm_book_env.DEMO_TASK_ID, cfg=env_cfg).unwrapped
    device = env.device
    kept = attempts = 0
    while kept < args.per_slot and attempts < args.max_attempts and app.is_running():
        attempts += 1
        obs, _ = env.reset()
        book_start = obs["policy"]["book_pos"][0].clone()
        book_yaw = euler_xyz_from_quat(obs["policy"]["book_quat"])[2][0].item()
        moved_before_grasp = 0.0
        started = time.time()
        with torch.inference_mode():
            for stage, pos, quat, grip in motion(slot, env.step_dt, device, lambda: obs["policy"]["joint_pos"][0, :6].tolist(),
                                                 book_pos=book_start, book_yaw=book_yaw):
                obs = env.step(torch.cat((pos, quat.view(-1), torch.tensor([grip], device=device))).unsqueeze(0))[0]
                if stage == "approach":
                    moved_before_grasp = max(moved_before_grasp, torch.linalg.vector_norm(obs["policy"]["book_pos"][0] - book_start).item())
            policy = obs["policy"]
            inserted = book_in_slot(policy["book_pos"][0], matrix_from_quat(policy["book_quat"])[0], policy["eef_pos"][0], slot)
        # A book touched while approaching makes the demo unusable, even if it settles back.
        success = inserted and moved_before_grasp < 0.002
        offset = (book_start - torch.tensor(env_cfg.scene.book.init_state.pos, device=device)) * 1000
        print(f"[{slot} attempt {attempts}] book offset x {offset[0]:+.1f} y {offset[1]:+.1f} mm yaw {book_yaw * 57.2958:+.1f} deg | "
              f"inserted={inserted} moved_before_grasp={moved_before_grasp * 1000:.1f}mm | kept={success} | "
              f"wall {time.time() - started:.0f}s", flush=True)
        if success:
            env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
            env.recorder_manager.set_success_to_episodes([0], torch.tensor([[True]], dtype=torch.bool, device=device))
            env.recorder_manager.export_episodes([0])
            kept += 1
        else:
            env.recorder_manager.reset()
        env.sim.reset()
    print(f"SUMMARY {slot}: kept={kept} attempts={attempts} file={output}", flush=True)
    env.close()


def main():
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for slot in args.slots:
        collect(slot, output_dir / f"source_{slot}.hdf5")
    # Kit can hang during shutdown after the run has finished; results are already on disk.
    os._exit(0)


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
finally:
    app.close()
