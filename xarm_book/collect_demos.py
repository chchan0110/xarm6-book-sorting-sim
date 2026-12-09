"""Generate scripted success demonstrations of the xArm6 book insertion and save them for Isaac Lab Mimic.

Each episode starts from a randomized book pose, with the holder at evenly spaced positions along the real row. The
pick waypoints follow the book, the insertion waypoints are fixed to the holder, and minimum-jerk segments connect
them. Isaac Lab Mimic later generates new book and holder positions from these. Only episodes that end in success are
exported. These are scripted demonstrations, not human teleoperation.
"""

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-demos", type=int, default=20)
parser.add_argument("--max-attempts", type=int, default=60)
parser.add_argument("--output", default=str(Path(__file__).parent / "datasets" / "source_demos.hdf5"))
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
app = AppLauncher(args).app

sys.path.insert(0, str(Path(__file__).parent))

import gymnasium as gym
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode
from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz, quat_from_matrix, quat_mul

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import xarm_book_env
from xarm_book_env.env_cfg import (
    APPROACH_Q, BOOK_SIZE, BOOK_XY, BOOK_Z, GRIPPER_CLOSED, HOLDER_CENTER_Y, HOLDER_WALL, HOLDER_Y_RANGE, HOLDER_Z,
    HOME_Q, LABEL_CHECK_POS, LABEL_CHECK_STEPS, TCP_OFFSET, book_inserted,
)

APPROACH_TIME = 9.0
# Fraction of the approach by which the path has fully shifted onto the actual book, well before the fingers reach it.
APPROACH_SHIFT_END = 0.55
GRIP_DEPTH = 0.0536
ENTER_X, SEAT_X, RETREAT_X = 0.50, 0.575, 0.45
CARRY_Z = LABEL_CHECK_POS[2]
OPEN, RELEASE = 0.0, 0.60
# After backing out, the gripper moves sideways to about where the book was picked, as on the real robot.
AFTER_INSERT_XY = (0.35, -0.39)
SIDEWAYS_SPEED = 0.12  # m/s, sets the duration of the sideways moves
# Parent-to-joint origins of xarm6_gripper_local.urdf: xyz, rotation about x. Every joint then turns about its z.
URDF_JOINTS = [((0.0, 0.0, 0.267), 0.0), ((0.0, 0.0, 0.0), -1.5708), ((0.0535, -0.2845, 0.0), 0.0),
               ((0.0775, 0.3425, 0.0), -1.5708), ((0.0, 0.0, 0.0), 1.5708), ((0.076, 0.097, 0.0), -1.5708)]


def fk(q, device):
    """TCP position and quaternion for arm joint angles, in the robot base frame."""
    T = torch.eye(4, device=device, dtype=torch.float64)
    for (xyz, roll), angle in zip(URDF_JOINTS, q):
        c, s = math.cos(roll), math.sin(roll)
        A = torch.tensor([[1, 0, 0, xyz[0]], [0, c, -s, xyz[1]], [0, s, c, xyz[2]], [0, 0, 0, 1]], device=device, dtype=torch.float64)
        c, s = math.cos(angle), math.sin(angle)
        B = torch.tensor([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], device=device, dtype=torch.float64)
        T = T @ A @ B
    pos = T[:3, 3] + T[:3, :3] @ torch.tensor(TCP_OFFSET, device=device, dtype=torch.float64)
    return pos.float(), quat_from_matrix(T[:3, :3].float().unsqueeze(0))


def min_jerk(t):
    return t**3 * (10.0 + t * (-15.0 + 6.0 * t))


def slerp(q0, q1, s):
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1 = torch.where(dot < 0.0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    if dot.item() > 0.9995:
        out = q0 + (q1 - q0) * s
    else:
        theta = torch.acos(dot)
        out = (torch.sin((1.0 - s) * theta) * q0 + torch.sin(s * theta) * q1) / torch.sin(theta)
    return out / out.norm(dim=-1, keepdim=True)


def sideways_time(y0, y1):
    return max(1.5, abs(y1 - y0) / SIDEWAYS_SPEED)


def build_phases(book_pos, book_yaw, holder_y, device):
    # Tool z along the book's long axis, fingers closing along Z for the flat pinch.
    flat_base = quat_from_matrix(torch.tensor([[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], device=device))
    yaw_quat = quat_from_euler_xyz(torch.zeros(1, device=device), torch.zeros(1, device=device), book_yaw.view(1))
    flat = quat_mul(yaw_quat, flat_base)
    upright = quat_from_matrix(torch.tensor([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]], device=device))
    axis = torch.stack((torch.cos(book_yaw), torch.sin(book_yaw), torch.zeros_like(book_yaw)))
    pinch = book_pos + axis * (GRIP_DEPTH - BOOK_SIZE[0] / 2)
    label_x, label_y = LABEL_CHECK_POS[:2]
    seat_z = HOLDER_Z[0] + 0.001 + HOLDER_WALL + BOOK_SIZE[1] / 2 + 0.003
    y = (HOLDER_CENTER_Y + holder_y).item()
    after_y = min(y, AFTER_INSERT_XY[1])
    label_point = torch.tensor(LABEL_CHECK_POS, device=device)
    curve_control = pinch + torch.tensor([0.0, 0.0, CARRY_Z - pinch[2].item()], device=device)

    def point(x, yy, z):
        return torch.tensor([x, yy, z], device=device)

    # end position, end orientation, gripper command, duration [s]
    return pinch, flat, [
        (pinch, flat, GRIPPER_CLOSED, 2.0),
        # Lift, stand the book up and reach the label check point in one continuous curve, then stop there.
        (label_point, upright, GRIPPER_CLOSED, 8.0, curve_control),
        (label_point, upright, GRIPPER_CLOSED, LABEL_CHECK_STEPS / 30.0),
        (point(label_x, y, CARRY_Z), upright, GRIPPER_CLOSED, sideways_time(label_y, y)),
        (point(ENTER_X, y, CARRY_Z), upright, GRIPPER_CLOSED, 2.0),
        (point(ENTER_X, y, seat_z), upright, GRIPPER_CLOSED, 3.0),
        (point(SEAT_X, y, seat_z), upright, GRIPPER_CLOSED, 3.0),
        (point(SEAT_X, y, seat_z), upright, RELEASE, 2.0),
        (point(RETREAT_X, y, seat_z), upright, RELEASE, 3.0),
        (point(RETREAT_X, y, CARRY_Z), upright, OPEN, 2.5),
        (point(RETREAT_X, y, CARRY_Z), upright, OPEN, 0.3),
        (point(AFTER_INSERT_XY[0], after_y, CARRY_Z), upright, OPEN, sideways_time(y, after_y)),
    ]


def step_action(env, pos, quat, grip):
    action = torch.cat((pos, quat.view(-1), torch.tensor([grip], device=env.device))).unsqueeze(0)
    return env.step(action)[0]


def joint_move(env, q_start, q_end, duration, grip):
    """Follow a joint-space path through TCP pose targets, so the wrist can change posture without crossing a singularity."""
    obs = None
    steps = max(1, int(duration / env.step_dt))
    for k in range(steps):
        s = min_jerk((k + 1) / steps)
        pos, quat = fk([a + (b - a) * s for a, b in zip(q_start, q_end)], env.device)
        obs = step_action(env, pos, quat, grip)
    return obs


def approach(env, book_pos, book_yaw):
    """Move from the waiting pose to the pinch in one unbroken curve. Returns the largest book movement on the way, in meters.

    The curve is planned for the nominal book. A rigid shift that grows along the path carries it onto the actual book.
    """
    waypoints = np.array([HOME_Q, *APPROACH_Q])
    knots = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))]
    spline = CubicSpline(knots / knots[-1], waypoints, bc_type="clamped")
    # One timing law over the joint-space arc length, so the arm never pauses at a waypoint.
    u = np.linspace(0.0, 1.0, 2001)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(spline(u), axis=0), axis=1))]
    arc /= arc[-1]
    nominal = torch.tensor((*BOOK_XY, BOOK_Z), device=env.device)
    zero = torch.zeros(1, device=env.device)
    moved = 0.0
    steps = int(APPROACH_TIME / env.step_dt)
    for k in range(steps):
        s = min_jerk((k + 1) / steps)
        pos, quat = fk(spline(np.interp(s, arc, u)).tolist(), env.device)
        shift = min_jerk(min(1.0, s / APPROACH_SHIFT_END))
        yaw = shift * book_yaw
        c, sn = torch.cos(yaw), torch.sin(yaw)
        d = pos - nominal
        pos = nominal + torch.stack((c * d[0] - sn * d[1], sn * d[0] + c * d[1], d[2])) + shift * (book_pos - nominal)
        quat = quat_mul(quat_from_euler_xyz(zero, zero, yaw.view(1)), quat)
        obs = step_action(env, pos, quat, OPEN)
        moved = max(moved, torch.linalg.vector_norm(obs["policy"]["book_pos"][0] - book_pos).item())
    return moved


def main():
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    env_cfg = parse_env_cfg(xarm_book_env.TASK_ID, device=args.device, num_envs=1)
    env_cfg.env_name = xarm_book_env.TASK_ID
    env_cfg.terminations.time_out = None
    env_cfg.terminations.book_dropped = None
    env_cfg.terminations.success = None
    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = str(output.parent)
    env_cfg.recorders.dataset_filename = output.stem
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    env = gym.make(xarm_book_env.TASK_ID, cfg=env_cfg).unwrapped
    device = env.device
    dt = env.step_dt

    holder_term = env.event_manager.get_term_cfg("randomize_holder")
    holder_grid = torch.linspace(*HOLDER_Y_RANGE, args.num_demos).tolist()
    succeeded = attempts = 0
    while succeeded < args.num_demos and attempts < args.max_attempts and app.is_running():
        attempts += 1
        holder_term.params["pose_range"]["y"] = (holder_grid[succeeded], holder_grid[succeeded])
        obs, _ = env.reset()
        book_pos = obs["policy"]["book_pos"][0].clone()
        book_yaw = euler_xyz_from_quat(obs["policy"]["book_quat"])[2][0]
        holder_y = obs["policy"]["holder_pos"][0, 1].clone()
        grip0 = 0.0
        start = time.time()
        with torch.inference_mode():
            book_disturbed = approach(env, book_pos, book_yaw)
            pos0, quat0, phases = build_phases(book_pos, book_yaw, holder_y, device)
            for p1, q1, grip1, duration, *control in phases:
                steps = max(1, int(duration / dt))
                for k in range(steps):
                    s = min_jerk((k + 1) / steps)
                    if control:
                        # Quadratic curve: leaves the desk straight up. The book only turns once it has cleared the desk.
                        pos = (1 - s) ** 2 * pos0 + 2 * s * (1 - s) * control[0] + s**2 * p1
                        quat = slerp(quat0, q1, min_jerk(max(0.0, (s - 0.25) / 0.75)))
                    else:
                        pos = pos0 + (p1 - pos0) * s
                        quat = slerp(quat0, q1, s)
                    grip = grip0 + (grip1 - grip0) * s
                    obs = step_action(env, pos, quat, grip)
                pos0, quat0, grip0 = p1, q1, grip1
            q_rise = obs["policy"]["joint_pos"][0, :6].tolist()
            obs = joint_move(env, q_rise, HOME_Q, 6.0, OPEN)
            for _ in range(int(1.0 / dt)):
                obs = step_action(env, *fk(HOME_Q, device), OPEN)
            # A book touched at any point of the approach makes the demo unusable, even if it settles back, so it is not kept.
            success = bool(book_inserted(env)[0]) and book_disturbed < 0.002
        final_book = [round(v, 4) for v in obs["policy"]["book_pos"][0].tolist()]
        tcp_end = [round(v, 3) for v in obs["policy"]["eef_pos"][0].tolist()]
        print(f"[attempt {attempts}] start_book={[round(v, 4) for v in book_pos.tolist()]} yaw={book_yaw.item():.3f} "
              f"holder_y={holder_y.item():+.3f} book_moved_before_pinch={book_disturbed * 1000:.1f}mm "
              f"final_book={final_book} end_tcp={tcp_end} success={success} wall={time.time() - start:.1f}s", flush=True)
        if success:
            env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
            env.recorder_manager.set_success_to_episodes([0], torch.tensor([[True]], dtype=torch.bool, device=device))
            env.recorder_manager.export_episodes([0])
            succeeded += 1
        else:
            env.recorder_manager.reset()
        env.sim.reset()
    print(f"SUMMARY: exported={succeeded} attempts={attempts} file={output}", flush=True)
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
