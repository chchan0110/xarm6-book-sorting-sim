"""Isaac Lab Mimic environment configuration for inserting a book into a holder with xArm6.

All coordinates are in the robot base frame, which is also the environment frame. Sizes and positions are
measured from xarm_assets/book_scene.usd. The collision geometry is simplified to boxes and convex panels.
"""

from pathlib import Path

import torch
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.managers import ActionTerm, ActionTermCfg, EventTermCfg, ObservationGroupCfg, ObservationTermCfg
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.utils import clone, create_prim
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply

# The xarm_assets folder sits next to the xarm_book folder.
ROBOT_USD = str(Path(__file__).resolve().parents[2] / "xarm_assets/usd/xarm6_gripper.usd")
BOOK_SIZE = (0.1954, 0.1417, 0.0146)
BOOK_XY = (0.3401, -0.3922)
FULL_DESK_TOP = 0.0293
BOOK_Z = FULL_DESK_TOP + BOOK_SIZE[2] / 2 + 0.0003
# Waiting pose at the start and end of the task: gripper pointing straight down above the holder.
HOME_Q = [-0.11, -0.208, -1.467, -0.001, 1.674, 3.031]
# TCP behind the book, gripper open, ready to pinch its short edge.
PRE_PINCH_Q = [-1.77783, 0.78456, -0.99056, 1.36880, 1.61343, 1.77331]
# Joint waypoints from the waiting pose to the pinch, for a book at BOOK_XY with no yaw. The first swings the fingers in
# behind the book's overhanging edge so they do not cross it. The last four keep the TCP on a straight line into the pinch.
APPROACH_Q = [
    [-1.63087, 0.17706, -0.73675, 1.04906, 1.40223, 1.79124],
    [-1.77741, 0.78434, -0.99140, 1.36848, 1.61299, 1.77357],
    [-1.68594, 0.77667, -0.97197, 1.45782, 1.59310, 1.76484],
    [-1.59285, 0.77345, -0.96375, 1.54915, 1.57497, 1.76105],
    [-1.49944, 0.77460, -0.96670, 1.64085, 1.55719, 1.76242],
]
TCP_OFFSET = (0.0, 0.0, 0.172)
GRIPPER_JOINTS = ["drive_joint", "left_finger_joint", "left_inner_knuckle_joint", "right_outer_knuckle_joint",
                  "right_finger_joint", "right_inner_knuckle_joint"]
GRIPPER_CLOSED = 0.85
# Holder lying on its back.
HOLDER_X = (0.5315, 0.8009)
HOLDER_Y = (-0.089, -0.0003)
HOLDER_Z = (0.0286, 0.2682)
HOLDER_WALL = 0.0024
HOLDER_MOUTH_TOP = 0.1101
HOLDER_ROOF_X = 0.7097
HOLDER_CENTER_Y = -0.0446
# One holder placed somewhere along the real row, measured from xarm_assets/book_scene2.usd: centers at about
# y=-0.045, -0.248 and -0.446, i.e. 0 to 40 cm to the right of the label check point.
HOLDER_Y_RANGE = (-0.4014, 0.0)
# TCP pose where the upright book stops so its label could be read. Lined up with the first holder.
LABEL_CHECK_POS = (0.42, HOLDER_CENTER_Y, 0.30)
# Length of the stop at the label check point, in environment steps (30 Hz).
LABEL_CHECK_STEPS = 45


def _box(path, lo, hi, color):
    size = tuple(h - l for l, h in zip(lo, hi))
    center = tuple((l + h) / 2 for l, h in zip(lo, hi))
    cfg = sim_utils.CuboidCfg(
        size=size,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.5),
    )
    cfg.func(path, cfg, translation=center)


def _side_panel(stage, path, y0, y1):
    outline = [(HOLDER_X[0], HOLDER_Z[0]), (HOLDER_X[1], HOLDER_Z[0]), (HOLDER_X[1], HOLDER_Z[1]),
               (HOLDER_ROOF_X, HOLDER_Z[1]), (HOLDER_X[0], HOLDER_MOUTH_TOP)]
    points = [Gf.Vec3f(x, y, z) for y in (y0, y1) for x, z in outline]
    n = len(outline)
    faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))]
    faces += [[i, n + i, n + (i + 1) % n, (i + 1) % n] for i in range(n)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.4, 0.8)])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")


@clone
def spawn_holder(prim_path, cfg, translation=None, orientation=None, **kwargs):
    stage = get_current_stage()
    root = create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    # One body so the whole holder can be repositioned at reset. A kinematic body would snap back to its old target
    # after a pose write, so this is a very heavy, heavily damped dynamic body that stays put under contact.
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(100.0)
    physx_body = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
    physx_body.CreateDisableGravityAttr(True)
    physx_body.CreateLinearDampingAttr(1000.0)
    physx_body.CreateAngularDampingAttr(1000.0)
    color = (0.2, 0.4, 0.8)
    x0, x1 = HOLDER_X
    y0, y1 = HOLDER_Y
    z0, z1 = HOLDER_Z
    _box(f"{prim_path}/Back", (x0, y0, z0), (x1, y1, z0 + HOLDER_WALL), color)
    _box(f"{prim_path}/End", (x1 - 0.0036, y0, z0), (x1, y1, z1), color)
    _box(f"{prim_path}/Roof", (HOLDER_ROOF_X, y0, z1 - 0.0029), (x1, y1, z1), color)
    _side_panel(stage, f"{prim_path}/SideA", y0, y0 + HOLDER_WALL)
    _side_panel(stage, f"{prim_path}/SideB", y1 - HOLDER_WALL, y1)
    return root


@configclass
class HolderCfg(sim_utils.SpawnerCfg):
    func = spawn_holder


class KinematicRigidObject(RigidObject):
    """Fixed reference body. It is never moved, so resets only need to skip the velocity writes."""

    def write_root_com_velocity_to_sim(self, root_velocity, env_ids=None):
        # PhysX rejects velocity writes on kinematic bodies, and these never need them.
        pass

    def write_root_link_velocity_to_sim(self, root_velocity, env_ids=None):
        pass


class SyncGripperAction(ActionTerm):
    """One value drives all six gripper joints, since the USD has no mimic coupling between them."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._joint_ids, _ = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        self._raw = torch.zeros(self.num_envs, 1, device=self.device)

    @property
    def action_dim(self):
        return 1

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self._raw

    def process_actions(self, actions):
        self._raw[:] = actions.clamp(0.0, GRIPPER_CLOSED)

    def apply_actions(self):
        self._asset.set_joint_position_target(self._raw.expand(-1, len(self._joint_ids)), joint_ids=self._joint_ids)

    def reset(self, env_ids=None):
        env_ids = slice(None) if env_ids is None else env_ids
        self._raw[env_ids] = 0.0


@configclass
class SyncGripperActionCfg(ActionTermCfg):
    class_type: type = SyncGripperAction
    joint_names: list = GRIPPER_JOINTS


def _tcp_pose(env):
    robot = env.scene["robot"]
    body_id = robot.find_bodies("xarm_gripper_base_link")[0][0]
    pose = robot.data.body_pose_w[:, body_id]
    offset = torch.tensor([TCP_OFFSET], device=env.device).expand(env.num_envs, -1)
    return pose[:, :3] + quat_apply(pose[:, 3:7], offset) - env.scene.env_origins, pose[:, 3:7]


def tcp_pos(env):
    return _tcp_pose(env)[0]


def tcp_quat(env):
    return _tcp_pose(env)[1]


def book_pos(env):
    return env.scene["book"].data.root_pos_w - env.scene.env_origins


def book_quat(env):
    return env.scene["book"].data.root_quat_w


def gripper_pos(env):
    robot = env.scene["robot"]
    return robot.data.joint_pos[:, robot.find_joints("drive_joint")[0]]


def holder_pos(env):
    return env.scene["holder"].data.root_pos_w - env.scene.env_origins


def holder_quat(env):
    return env.scene["holder"].data.root_quat_w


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


def book_placed(env):
    """Subtask signal: the book is in the holder and the gripper has finished backing out and rising."""
    tcp = tcp_pos(env)
    return book_inserted(env) & (tcp[:, 2] > 0.295) & (tcp[:, 0] < 0.46)


def book_inserted(env):
    """Success: the book stands upright inside the holder and the gripper has moved away."""
    pos = book_pos(env)
    rot = matrix_from_quat(book_quat(env))
    half = torch.tensor(BOOK_SIZE, device=env.device) / 2
    extent = (rot.abs() * half.view(1, 1, 3)).sum(dim=-1)
    lo, hi = pos - extent, pos + extent
    shift = holder_pos(env)[:, 1]
    inside_y = (lo[:, 1] >= HOLDER_Y[0] + shift) & (hi[:, 1] <= HOLDER_Y[1] + shift)
    resting = lo[:, 2] < HOLDER_Z[0] + 0.012
    inside_fraction = (hi[:, 0] - lo[:, 0].clamp(min=HOLDER_X[0])) / (hi[:, 0] - lo[:, 0])
    upright = rot[:, 1, 2].abs() > 0.95
    gripper_away = torch.linalg.vector_norm(tcp_pos(env) - pos, dim=-1) > 0.1
    return inside_y & resting & (inside_fraction > 0.85) & upright & gripper_away


@configclass
class BookSceneCfg(InteractiveSceneCfg):
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=ROBOT_USD,
            # Feeding gravity compensation through the effort target stalled the position drives,
            # so the arm links ignore gravity instead (same idea as Isaac Lab's high-PD Franka IK config).
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={
            **{f"joint{i + 1}": q for i, q in enumerate(HOME_Q)},
            **{name: 0.0 for name in GRIPPER_JOINTS},
        }),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["joint[1-6]"], stiffness=2000.0, damping=100.0),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=GRIPPER_JOINTS, stiffness=200.0, damping=8.0, effort_limit_sim=8.0,
            ),
        },
    )
    book = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Book",
        spawn=sim_utils.CuboidCfg(
            size=BOOK_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=32, solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.2),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*BOOK_XY, BOOK_Z)),
    )
    # Mimic expresses subtasks relative to rigid objects. This invisible fixed body is the reference for going home.
    home_anchor = RigidObjectCfg(
        class_type=KinematicRigidObject,
        prim_path="{ENV_REGEX_NS}/HomeAnchor",
        spawn=sim_utils.CuboidCfg(
            size=(0.01, 0.01, 0.01),
            visible=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
    )
    # Raised 1 mm so its underside clears the desk surface instead of being pushed out of it.
    holder = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Holder",
        spawn=HolderCfg(),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.001)),
    )
    half_desk = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/HalfDesk",
        spawn=sim_utils.CuboidCfg(
            size=(0.9006, 0.5969, 0.698),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.4, 0.2)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.1403, 0.09285, -0.351)),
    )
    full_desk = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FullDesk",
        spawn=sim_utils.CuboidCfg(
            size=(0.5969, 1.8034, 0.6993),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.4, 0.2)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.61235, 0.1845, FULL_DESK_TOP - 0.34965)),
    )
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=1500.0))


@configclass
class ActionsCfg:
    arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["joint[1-6]"],
        body_name="xarm_gripper_base_link",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=TCP_OFFSET),
    )
    gripper_action = SyncGripperActionCfg(asset_name="robot")


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        actions = ObservationTermCfg(func=base_mdp.last_action)
        joint_pos = ObservationTermCfg(func=base_mdp.joint_pos)
        joint_vel = ObservationTermCfg(func=base_mdp.joint_vel)
        eef_pos = ObservationTermCfg(func=tcp_pos)
        eef_quat = ObservationTermCfg(func=tcp_quat)
        gripper = ObservationTermCfg(func=gripper_pos)
        book_pos = ObservationTermCfg(func=book_pos)
        book_quat = ObservationTermCfg(func=book_quat)
        holder_pos = ObservationTermCfg(func=holder_pos)
        holder_quat = ObservationTermCfg(func=holder_quat)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class SubtaskCfg(ObservationGroupCfg):
        near_label_check = ObservationTermCfg(func=book_near_label_check)
        at_label_check = ObservationTermCfg(func=book_at_label_check)
        placed = ObservationTermCfg(func=book_placed)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    subtask_terms: SubtaskCfg = SubtaskCfg()


@configclass
class EventsCfg:
    reset_all = EventTermCfg(func=base_mdp.reset_scene_to_default, mode="reset")
    # Yaw and x stay small: the grip depth and the desk edge leave little room along the book's long axis.
    randomize_book = EventTermCfg(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.01, 0.005), "y": (-0.05, 0.05), "yaw": (-0.1, 0.1)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("book"),
        },
    )
    randomize_holder = EventTermCfg(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"y": HOLDER_Y_RANGE}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("holder")},
    )


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=base_mdp.time_out, time_out=True)
    book_dropped = TerminationTermCfg(
        func=base_mdp.root_height_below_minimum, params={"minimum_height": -0.2, "asset_cfg": SceneEntityCfg("book")},
    )
    success = TerminationTermCfg(func=book_inserted)


@configclass
class XarmBookMimicEnvCfg(ManagerBasedRLEnvCfg, MimicEnvCfg):
    scene: BookSceneCfg = BookSceneCfg(num_envs=1, env_spacing=4.0, replicate_physics=False)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    commands = None
    rewards = None
    curriculum = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 60.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation

        self.datagen_config.name = "xarm_book_insert"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = True
        self.datagen_config.generation_num_trials = 10
        self.datagen_config.generation_select_src_per_subtask = True
        # Without this, the source picked for the first subtask is silently reused for all later ones.
        self.datagen_config.generation_select_src_per_arm = True
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True
        self.datagen_config.max_num_failures = 25
        self.datagen_config.seed = 1
        # No action noise. Every segment joins at a rest point and each picks its closest source demo, so blends are short.
        self.subtask_configs["xarm6"] = [
            SubTaskConfig(
                object_ref="book",
                subtask_term_signal="near_label_check",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 1},
                action_noise=0.0,
                num_interpolation_steps=30,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Pinch the book, then lift and stand it up on the way to the label check point",
            ),
            # Fixed coordinates, so the book always stops at exactly the same point.
            SubTaskConfig(
                object_ref="home_anchor",
                subtask_term_signal="at_label_check",
                subtask_term_offset_range=(LABEL_CHECK_STEPS - 3, LABEL_CHECK_STEPS - 3),
                selection_strategy="nearest_neighbor_robot_distance",
                selection_strategy_kwargs={"nn_k": 1},
                action_noise=0.0,
                num_interpolation_steps=30,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Stop at the label check point",
            ),
            # The closest source has almost the same holder position, so moving sideways needs no detour.
            SubTaskConfig(
                object_ref="holder",
                subtask_term_signal="placed",
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_robot_distance",
                selection_strategy_kwargs={"nn_k": 1},
                action_noise=0.0,
                num_interpolation_steps=30,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Move sideways to the holder, advance, lower and insert the book, then back out and rise",
            ),
            SubTaskConfig(
                object_ref="home_anchor",
                subtask_term_signal=None,
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_robot_distance",
                selection_strategy_kwargs={"nn_k": 1},
                action_noise=0.0,
                num_interpolation_steps=30,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Move toward the pick area, then rise back to the waiting pose",
            ),
        ]
