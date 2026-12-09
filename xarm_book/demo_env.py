"""The simulation environment of the presentation demo: the Mimic task's robot and physics, with the demo book, three
holders that all have collision, the lab room, and name tags. Import after the simulator has started.
"""

import gymnasium as gym
from pxr import Gf, Sdf

import omni.usd
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import CameraCfg

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import xarm_book_env
from demo_content import BOOKS, LAYOUTS, cover_path, tag_path, write_images
from demo_scene import DEMO_BOOK_SIZE, DEMO_BOOK_XY, HOLDER_SLOTS, RoomCfg, TagsCfg
from scene_assets import DressedHolderCfg, cover_book_cfg, hide_book_box
from xarm_book_env.env_cfg import FULL_DESK_TOP

SLOTS = tuple(HOLDER_SLOTS)
# Scene name of the holder in each slot. The left one is the holder of the Mimic task.
HOLDER_ASSETS = {"left": "holder", "center": "holder_center", "right": "holder_right"}
BOOK_PRIM = "/World/envs/env_0/Book"


def target_slot(layout, category):
    """The holder that carries the name tag of the book's category in this layout."""
    return SLOTS[LAYOUTS[layout].index(category)]


def make_demo_env(device, layout="P1", book="humanities", camera_size=None):
    """Create the demo environment. With camera_size=(width, height) it also carries a camera sensor named "camera"."""
    env_cfg = parse_env_cfg(xarm_book_env.TASK_ID, device=device, num_envs=1)
    env_cfg.env_name = xarm_book_env.TASK_ID
    env_cfg.terminations = None
    env_cfg.recorders = None
    scene = env_cfg.scene
    scene.light = None
    scene.half_desk.spawn.visible = False
    scene.full_desk.spawn.visible = False
    scene.room = AssetBaseCfg(prim_path="/World/DemoRoom", spawn=RoomCfg())
    write_images()
    scene.holder.spawn = DressedHolderCfg(color=HOLDER_SLOTS["left"][1], lattice=True)
    for slot in ("center", "right"):
        offset, color = HOLDER_SLOTS[slot]
        setattr(scene, HOLDER_ASSETS[slot], RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Holder_{slot}", spawn=DressedHolderCfg(color=color, lattice=True),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, offset, 0.001)),
        ))
    scene.tags = AssetBaseCfg(prim_path="/World/Tags", spawn=TagsCfg(layout=layout))
    scene.book.init_state.pos = (*DEMO_BOOK_XY, FULL_DESK_TOP + DEMO_BOOK_SIZE[2] / 2 + 0.0003)
    scene.book.spawn = cover_book_cfg(scene.book.spawn, DEMO_BOOK_SIZE, cover_path(book),
                                      tuple(c / 255 for c in BOOKS[book]["spine"]))
    if camera_size is not None:
        scene.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera", width=camera_size[0], height=camera_size[1], data_types=["rgb"],
            update_period=0.0,
            spawn=sim_utils.PinholeCameraCfg(focal_length=15.0, focus_distance=1.5, clipping_range=(0.05, 30.0)),
        )
    # Nothing is randomized: the book and the holders return to the same spots at every reset.
    env_cfg.events.randomize_book.params["pose_range"] = {}
    env_cfg.events.randomize_holder.params["pose_range"] = {"y": (HOLDER_SLOTS["left"][0],) * 2}
    env = gym.make(xarm_book_env.TASK_ID, cfg=env_cfg).unwrapped
    hide_book_box(omni.usd.get_context().get_stage(), BOOK_PRIM)
    return env


def set_book(category):
    """Change the cover and spine of the book on the desk."""
    stage = omni.usd.get_context().get_stage()
    stage.GetPrimAtPath(f"{BOOK_PRIM}/Visual/Cover/Texture").GetAttribute("inputs:file").Set(Sdf.AssetPath(str(cover_path(category))))
    stage.GetPrimAtPath(f"{BOOK_PRIM}/Visual/SpineColor/Shader").GetAttribute("inputs:diffuseColor").Set(
        Gf.Vec3f(*(c / 255 for c in BOOKS[category]["spine"])))


def set_layout(layout):
    """Put the three name tags in the order of the given layout."""
    stage = omni.usd.get_context().get_stage()
    for slot, category in zip(SLOTS, LAYOUTS[layout]):
        stage.GetPrimAtPath(f"/World/Tags/Looks/{slot}/Texture").GetAttribute("inputs:file").Set(Sdf.AssetPath(str(tag_path(category))))


def set_camera_view(env, eye, target, focal_length):
    import torch

    env.scene["camera"].set_world_poses_from_view(torch.tensor([eye]), torch.tensor([target]))
    omni.usd.get_context().get_stage().GetPrimAtPath("/World/envs/env_0/Camera").GetAttribute("focalLength").Set(focal_length)
