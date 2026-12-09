"""Scripted motion of the presentation demo: pick the book, show it at the label check point, insert it into one of the
three holders and return to the waiting pose. Same sequence as the scripted demonstrations of collect_demos.py, laid out
for the demo book and the fixed holder row. Import after the simulator has started.
"""

import math

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from isaaclab.utils.math import quat_from_euler_xyz, quat_from_matrix, quat_mul

from demo_scene import DEMO_BOOK_SIZE, DEMO_BOOK_XY, HOLDER_SLOTS
from xarm_book_env.env_cfg import (
    FULL_DESK_TOP, GRIPPER_CLOSED, HOLDER_CENTER_Y, HOLDER_WALL, HOLDER_X, HOLDER_Z, HOME_Q, TCP_OFFSET,
)

# Joint waypoints from the waiting pose to the pinch. The first swings the fingers in behind the book's overhanging
# edge so they do not cross it. The last four keep the TCP on a straight line into the pinch.
APPROACH_Q = [
    [-1.62655, 0.58499, -1.35801, 1.03088, 1.50823, 1.97773],
    [-1.72464, 1.05735, -1.59296, 1.43823, 1.64909, 2.10121],
    [-1.65622, 1.04689, -1.57172, 1.49683, 1.61357, 2.09405],
    [-1.58713, 1.04250, -1.56278, 1.55663, 1.57892, 2.09102],
    [-1.51791, 1.04407, -1.56598, 1.61666, 1.54445, 2.09211],
]
APPROACH_TIME = 9.0
GRIP_DEPTH = 0.0536
BOOK_Z = FULL_DESK_TOP + DEMO_BOOK_SIZE[2] / 2 + 0.0003
PINCH = (DEMO_BOOK_XY[0] + GRIP_DEPTH - DEMO_BOOK_SIZE[0] / 2, DEMO_BOOK_XY[1], BOOK_Z)
# TCP pose where the upright book stops so its cover could be read. Straight in front of the robot, high enough for
# the book's lower edge to pass 5 cm above the holders' side walls.
LABEL_CHECK_POS = (0.42, 0.0, 0.32)
LABEL_CHECK_TIME = 1.5
CARRY_Z = LABEL_CHECK_POS[2]
SEAT_X = 0.575
# The move from the label check point into the holder is one curve. Each axis runs over its own share of it: sideways
# first, then lowering, then advancing. The shares overlap, and keep the book 4 cm or more clear of the holders' side
# walls and front lip until it is lined up between the walls.
INSERT_SIDEWAYS, INSERT_LOWER, INSERT_ADVANCE = (0.0, 0.55), (0.38, 0.82), (0.40, 1.0)
# For the holder straight in front of the label check point there is no sideways move, so lowering and advancing start
# at once. Lowering then finishes a little earlier, which keeps the book's top 3.6 cm under the holder's roof.
INSERT_LOWER_STRAIGHT, INSERT_ADVANCE_STRAIGHT = (0.0, 0.75), (0.05, 1.0)
# Sideways distance from which the full sideways timing applies, the spacing of the holders.
HOLDER_SPACING = 0.2031
# Backing out and moving right to the pick area is one curve as well, at the same height. The gripper has left the
# holder (x below 0.50) before the sideways share starts.
LEAVE_BACK, LEAVE_SIDEWAYS = (0.0, 0.6), (0.3, 1.0)
SEAT_Z = HOLDER_Z[0] + 0.001 + HOLDER_WALL + DEMO_BOOK_SIZE[1] / 2 + 0.003
OPEN, RELEASE = 0.0, 0.60
# After backing out, the gripper moves sideways to about where the book was picked, as on the real robot.
AFTER_INSERT_XY = (0.35, -0.50)
SIDEWAYS_SPEED = 0.12  # m/s, sets the duration of the sideways moves
# Parent-to-joint origins of xarm6_gripper_local.urdf: xyz, rotation about x. Every joint then turns about its z.
URDF_JOINTS = [((0.0, 0.0, 0.267), 0.0), ((0.0, 0.0, 0.0), -1.5708), ((0.0535, -0.2845, 0.0), 0.0),
               ((0.0775, 0.3425, 0.0), -1.5708), ((0.0, 0.0, 0.0), 1.5708), ((0.076, 0.097, 0.0), -1.5708)]


def slot_center_y(slot):
    return HOLDER_CENTER_Y + HOLDER_SLOTS[slot][0]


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
    return abs(y1 - y0) / SIDEWAYS_SPEED


def share(s, window):
    """Progress of one axis, which moves only during its own window of the curve."""
    return min_jerk(min(1.0, max(0.0, (s - window[0]) / (window[1] - window[0]))))


# Fraction of the approach by which the path has fully shifted onto the actual book, well before the fingers reach it.
APPROACH_SHIFT_END = 0.55


def motion(slot, dt, device, joint_angles, book_pos=None, book_yaw=0.0):
    """Yield (stage name, TCP position, TCP quaternion, gripper command) for every control step of one run.

    `joint_angles` returns the arm's current six joint angles. It is read once, before the return to the waiting pose.
    `book_pos` and `book_yaw` give the book's actual pose when it is not at its nominal spot. The approach and the
    pinch follow it; everything from the label check point on is the same for every book pose.
    """
    nominal = torch.tensor((*DEMO_BOOK_XY, BOOK_Z), device=device)
    book_pos = nominal if book_pos is None else book_pos.to(device)
    zero = torch.zeros(1, device=device)
    yaw = torch.tensor([float(book_yaw)], device=device)

    def on_book(pos, quat, amount):
        """Carry a pose planned for the nominal book onto the actual one, by the given amount from 0 to 1."""
        c, s = math.cos(amount * float(book_yaw)), math.sin(amount * float(book_yaw))
        d = pos - nominal
        pos = nominal + torch.stack((c * d[0] - s * d[1], s * d[0] + c * d[1], d[2])) + amount * (book_pos - nominal)
        return pos, quat_mul(quat_from_euler_xyz(zero, zero, amount * yaw), quat)

    # Approach: one unbroken curve in joint space, timed over its arc length so the arm never pauses at a waypoint.
    waypoints = np.array([HOME_Q, *APPROACH_Q])
    knots = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))]
    spline = CubicSpline(knots / knots[-1], waypoints, bc_type="clamped")
    u = np.linspace(0.0, 1.0, 2001)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(spline(u), axis=0), axis=1))]
    arc /= arc[-1]
    steps = int(APPROACH_TIME / dt)
    for k in range(steps):
        s = min_jerk((k + 1) / steps)
        pos, quat = fk(spline(np.interp(s, arc, u)).tolist(), device)
        yield "approach", *on_book(pos, quat, min_jerk(min(1.0, s / APPROACH_SHIFT_END))), OPEN

    def point(x, y, z):
        return torch.tensor([x, y, z], device=device)

    # Tool z along the book's long axis, fingers closing along Z for the flat pinch.
    flat_nominal = quat_from_matrix(torch.tensor([[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], device=device))
    upright = quat_from_matrix(torch.tensor([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]], device=device))
    pinch, flat = on_book(point(*PINCH), flat_nominal, 1.0)
    label_point = point(*LABEL_CHECK_POS)
    label_x, label_y = LABEL_CHECK_POS[:2]
    y = slot_center_y(slot)
    after_y = min(y, AFTER_INSERT_XY[1])
    curve_control = point(pinch[0].item(), pinch[1].item(), CARRY_Z)
    # stage name, end position, end orientation, gripper command, duration [s]
    phases = [
        ("grasp", pinch, flat, GRIPPER_CLOSED, 2.0),
        # Lift, stand the book up and reach the label check point in one continuous curve, then stop there.
        ("carry", label_point, upright, GRIPPER_CLOSED, 8.0, curve_control),
        ("label check", label_point, upright, GRIPPER_CLOSED, LABEL_CHECK_TIME),
    ]
    pos0, quat0, grip0 = pinch, flat, OPEN
    for name, p1, q1, grip1, duration, *control in phases:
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
            yield name, pos, quat, grip0 + (grip1 - grip0) * s
        pos0, quat0, grip0 = p1, q1, grip1

    def blended(name, start, end, windows, duration, grip_start, grip_end, grip_window):
        """One curve from start to end, where x, y and z each move during their own window."""
        steps = int(duration / dt)
        for k in range(steps):
            s = (k + 1) / steps
            pos = point(*(a + (b - a) * share(s, w) for a, b, w in zip(start, end, windows)))
            yield name, pos, upright, grip_start + (grip_end - grip_start) * share(s, grip_window)

    seat = (SEAT_X, y, SEAT_Z)
    # Blend between the timing for a holder straight ahead and the one for a holder off to the side.
    f = min(1.0, abs(y - label_y) / HOLDER_SPACING)
    lower = tuple(f * a + (1 - f) * b for a, b in zip(INSERT_LOWER, INSERT_LOWER_STRAIGHT))
    advance = tuple(f * a + (1 - f) * b for a, b in zip(INSERT_ADVANCE, INSERT_ADVANCE_STRAIGHT))
    yield from blended("insert", LABEL_CHECK_POS, seat, (advance, INSERT_SIDEWAYS, lower),
                       6.0 + 0.6 * sideways_time(label_y, y), GRIPPER_CLOSED, GRIPPER_CLOSED, (0.0, 1.0))
    steps = int(2.0 / dt)
    for k in range(steps):
        yield "release", point(*seat), upright, GRIPPER_CLOSED + (RELEASE - GRIPPER_CLOSED) * min_jerk((k + 1) / steps)
    # The gripper only opens fully once it is out of the holder, which is narrower than the open fingers.
    leave = (AFTER_INSERT_XY[0], after_y, SEAT_Z)
    yield from blended("retract", seat, leave, (LEAVE_BACK, LEAVE_SIDEWAYS, (0.0, 1.0)),
                       3.5 + 0.7 * sideways_time(y, after_y), RELEASE, OPEN, LEAVE_SIDEWAYS)

    # Back to the waiting pose along a joint-space path, so the wrist can change posture without crossing a singularity.
    q_start = joint_angles()
    steps = int(6.0 / dt)
    for k in range(steps):
        s = min_jerk((k + 1) / steps)
        pos, quat = fk([a + (b - a) * s for a, b in zip(q_start, HOME_Q)], device)
        yield "return", pos, quat, OPEN
    pos, quat = fk(HOME_Q, device)
    for _ in range(int(1.0 / dt)):
        yield "done", pos, quat, OPEN


def book_in_slot(book_pos, book_rot, tcp_pos, slot):
    """True when the book stands upright inside the given holder and the gripper has moved away.

    book_pos and tcp_pos are positions in the robot base frame, book_rot is the book's 3x3 rotation matrix.
    """
    half = torch.tensor(DEMO_BOOK_SIZE, device=book_pos.device) / 2
    extent = (book_rot.abs() * half).sum(dim=-1)
    lo, hi = book_pos - extent, book_pos + extent
    center = slot_center_y(slot)
    inside_y = (lo[1] >= center - 0.0445) and (hi[1] <= center + 0.0445)
    resting = lo[2] < HOLDER_Z[0] + 0.012
    inside_fraction = (hi[0] - max(lo[0].item(), HOLDER_X[0])) / (hi[0] - lo[0])
    upright = book_rot[1, 2].abs() > 0.95
    gripper_away = torch.linalg.vector_norm(tcp_pos - book_pos) > 0.1
    return bool(inside_y and resting and inside_fraction > 0.85 and upright and gripper_away)
