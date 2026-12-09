"""Isaac Lab Mimic task for the presentation demo layout: the demo book, three fixed holders, and the demo motion.

The book is placed again at every reset within a small range, like a person putting it back by hand. The holders stay
put, as in the lab. Only collision shapes are spawned; render_demo_episodes.py draws the room and the models.
"""

import os

import torch

import isaaclab.envs.mdp as base_mdp
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs.mimic_env_cfg import SubTaskConfig
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat

from demo_motion import BOOK_Z, LABEL_CHECK_POS, LABEL_CHECK_TIME
from demo_scene import DEMO_BOOK_SIZE, DEMO_BOOK_XY, HOLDER_SLOTS
from xarm_book_env.env_cfg import (
    HOLDER_CENTER_Y, HOLDER_X, HOLDER_Z, HolderCfg, XarmBookMimicEnvCfg, book_pos, book_quat, gripper_pos, tcp_pos,
)

# Range of the book's placement around its nominal spot. Along x the book can sit up to 3 cm further out over the
# desk edge, but only 0.5 cm further in: further in, the lower finger would reach the desk edge at the pinch.
BOOK_RANGE = {"x": (-0.03, 0.005), "y": (-0.03, 0.03), "yaw": (-0.0524, 0.0524)}
SLOT_HALF_WIDTH = 0.0445


def _seated(env):
    """Per environment: the book stands upright inside one of the three holders. Returns (seated, slot index)."""
    pos = book_pos(env)
    rot = matrix_from_quat(book_quat(env))
    half = torch.tensor(DEMO_BOOK_SIZE, device=env.device) / 2
    extent = (rot.abs() * half.view(1, 1, 3)).sum(dim=-1)
    lo, hi = pos - extent, pos + extent
    centers = torch.tensor([HOLDER_CENTER_Y + offset for offset, _ in HOLDER_SLOTS.values()], device=env.device)
    inside_y = (lo[:, 1:2] >= centers - SLOT_HALF_WIDTH) & (hi[:, 1:2] <= centers + SLOT_HALF_WIDTH)
    resting = lo[:, 2] < HOLDER_Z[0] + 0.012
    inside_fraction = (hi[:, 0] - lo[:, 0].clamp(min=HOLDER_X[0])) / (hi[:, 0] - lo[:, 0])
    upright = rot[:, 1, 2].abs() > 0.95
    seated = inside_y.any(dim=1) & resting & (inside_fraction > 0.85) & upright
    return seated, inside_y.float().argmax(dim=1)


def _near_label_check(env, tolerance):
    target = torch.tensor(LABEL_CHECK_POS, device=env.device)
    near = torch.linalg.vector_norm(tcp_pos(env) - target, dim=-1) < tolerance
    upright = matrix_from_quat(book_quat(env))[:, 1, 2].abs() > 0.95
    return near & upright & (gripper_pos(env)[:, 0] > 0.5)


def book_near_label_check(env):
    """Subtask signal: the upright book is finishing its approach to the label check point and has almost stopped."""
    return _near_label_check(env, 0.02)


def book_at_label_check(env):
    """Subtask signal: the upright book has arrived at the label check point."""
    return _near_label_check(env, 0.002)


def book_released(env):
    """Subtask signal: the book sits in a holder and the gripper, still at rest beside it, is told to open.

    This reads the gripper command, not the joint: closed on the 2 cm book the joint already sits at about 0.70.
    """
    return _seated(env)[0] & (env.action_manager.action[:, -1] < 0.70)


def book_inserted_any(env):
    """Success: the book stands upright inside one of the holders and the gripper has moved away."""
    gripper_away = torch.linalg.vector_norm(tcp_pos(env) - book_pos(env), dim=-1) > 0.1
    return _seated(env)[0] & gripper_away


def book_slot(env):
    """Index of the holder the book is in (0 left, 1 center, 2 right); only meaningful once it is seated."""
    return _seated(env)[1]


@configclass
class DemoSubtaskCfg(ObservationGroupCfg):
    near_label_check = ObservationTermCfg(func=book_near_label_check)
    at_label_check = ObservationTermCfg(func=book_at_label_check)
    released = ObservationTermCfg(func=book_released)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


def _subtask(object_ref, signal, offset, strategy, interpolation, description):
    return SubTaskConfig(
        object_ref=object_ref,
        subtask_term_signal=signal,
        subtask_term_offset_range=(offset, offset),
        selection_strategy=strategy,
        selection_strategy_kwargs={"nn_k": 1},
        action_noise=0.0,
        num_interpolation_steps=interpolation,
        num_fixed_steps=0,
        apply_noise_during_interpolation=False,
        description=description,
    )


@configclass
class XarmBookDemoMimicEnvCfg(XarmBookMimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        scene = self.scene
        scene.book.spawn.size = DEMO_BOOK_SIZE
        scene.book.init_state.pos = (*DEMO_BOOK_XY, BOOK_Z)
        scene.holder.init_state.pos = (0.0, HOLDER_SLOTS["left"][0], 0.001)
        for slot in ("center", "right"):
            setattr(scene, f"holder_{slot}", RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Holder_{slot}", spawn=HolderCfg(),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, HOLDER_SLOTS[slot][0], 0.001)),
            ))
        self.events.randomize_book.params["pose_range"] = dict(BOOK_RANGE)
        # The holders are fixed in the lab, so they go back to their spots at every reset and are never moved.
        self.events.randomize_holder = None
        self.observations.subtask_terms = DemoSubtaskCfg()
        self.terminations.success = TerminationTermCfg(func=book_inserted_any)
        self.terminations.book_dropped = TerminationTermCfg(
            func=base_mdp.root_height_below_minimum, params={"minimum_height": -0.2, "asset_cfg": SceneEntityCfg("book")},
        )

        self.datagen_config.name = "xarm_book_demo"
        # The seed decides the book placements Mimic draws. Generating each holder with the same seed gives every holder
        # the same placements, so a run sets its own through MIMIC_SEED.
        self.datagen_config.seed = int(os.environ.get("MIMIC_SEED", "1"))
        label_steps = int(round(LABEL_CHECK_TIME * 30))
        self.subtask_configs["xarm6"] = [
            _subtask("book", "near_label_check", 0, "nearest_neighbor_object", 30,
                     "Pinch the book, then lift and stand it up on the way to the label check point"),
            # Fixed coordinates from here on: the label check point and the holders are the same in every episode.
            _subtask("home_anchor", "at_label_check", label_steps - 3, "nearest_neighbor_robot_distance", 30,
                     "Stop at the label check point"),
            # The segments meet where the arm is at rest, at the end of the label stop and while letting go, so a
            # short blend is enough.
            _subtask("home_anchor", "released", 0, "nearest_neighbor_robot_distance", 5,
                     "Move to the target holder, lowering and advancing in one curve, insert and let go"),
            _subtask("home_anchor", None, 0, "nearest_neighbor_robot_distance", 5,
                     "Back out sideways toward the pick area, then rise back to the waiting pose"),
        ]
