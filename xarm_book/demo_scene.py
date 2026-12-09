"""Lab-like room for the presentation demo: walls, a paper-covered window, ceiling lights, the robot stand, the desk and
a tall bookcase behind the holders. Built from simple shapes in the robot base frame. Import after the simulator has started.

Everything here is visual only. The collision shapes the arm and the book touch stay in xarm_book_env.env_cfg.
"""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux

import isaaclab.sim as sim_utils
from isaaclab.sim.utils import create_prim
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.utils import configclass

from demo_content import LAYOUTS, tag_path, write_images
from scene_assets import paint, preview_material, quad
from xarm_book_env.env_cfg import HOLDER_CENTER_Y, HOLDER_ROOF_X, HOLDER_Z

TEXTURES = Path(__file__).parent / "demo_textures"
FLOOR_Z = -0.700
CEILING_Z = FLOOR_Z + 2.6
# Room walls, inner faces. The desk stands along the back wall, the robot faces it.
ROOM_X = (-2.6, 1.58)
ROOM_Y = (-3.2, 0.42)
WALL = 0.10
# Robot stand, a metal box centered under the robot. It reaches under the desk top, which rests on it.
STAND_X = (-0.52, 0.52)
STAND_Y = (-0.30, 0.30)
STAND_TOP = -0.002
# Desk top. Its left end is cut at the window wall.
DESK_X = (0.314, 0.911)
DESK_Y = (-0.717, ROOM_Y[1])
DESK_TOP = 0.0293
LEG = 0.04
# Paper-covered window in the wall to the robot's left, at a right angle to the bookcase wall.
WINDOW_X = (-1.35, 0.15)
WINDOW_Z = (FLOOR_Z + 0.95, FLOOR_Z + 2.05)
# Tall bookcase against the back wall, behind the holders.
CASE_Y = (-1.90, 0.48)
CASE_DEPTH = 0.35
CASE_HEIGHT = 2.2
CASE_COLUMNS = 4
CASE_SHELVES = 7

# Holder slots as y offsets from the holder in env_cfg, with their colors from the lab photos. Left to right as seen
# from the robot. The spacing is measured from xarm_assets/book_scene2.usd, and the row is shifted so the left holder
# is straight in front of the robot.
HOLDER_SLOTS = {"left": (0.0446, (0.93, 0.62, 0.68)), "center": (-0.1585, (0.92, 0.92, 0.90)),
                "right": (-0.3568, (0.42, 0.56, 0.78))}

# Demo book: about 0.9 x 0.8 of the holder's storage space (0.265 x 0.24 m). Its near short edge overhangs the desk as
# before, and its left edge is 1 cm to the right of the right holder's outer wall.
DEMO_BOOK_SIZE = (0.240, 0.185, 0.020)
DEMO_BOOK_XY = (0.3624, -0.5479)
# Folded paper name tag standing on each holder: width, height of the fold, depth of its base.
TAG_SIZE = (0.125, 0.075, 0.05)
# The tags are turned toward the label camera, to the robot's right, by this angle in degrees.
TAG_YAW = 25.0
# The three cameras of the real setup: position, look-at point, focal length in mm (20.955 mm aperture). Robot frame.
# Positions follow a rough floor plan sketch, heights and lenses are guesses.
CAMERAS = {
    "scene_zed": ((0.30, -1.65, 0.55), (0.35, -0.10, 0.12), 10.0),
    "task_hik": ((-1.40, -0.50, 0.55), (0.60, -0.25, 0.10), 16.0),
    "label_hik": ((-0.71, -1.03, 0.42), (0.74, -0.16, 0.31), 55.0),
}

WALL_COLOR = (0.50, 0.50, 0.49)
TRIM_COLOR = (0.93, 0.93, 0.92)


def _write_textures():
    """Concrete and pine textures, generated once so the scene needs no downloaded images."""
    import imageio.v2 as imageio
    from scipy import ndimage

    TEXTURES.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    concrete = TEXTURES / "concrete.png"
    if not concrete.exists():
        size = 1024
        image = np.zeros((size, size))
        for cells, weight in ((4, 0.45), (16, 0.3), (64, 0.15)):
            # Smoothly upsampled noise. The tile edges wrap, so the texture repeats without seams.
            image += weight * ndimage.zoom(rng.random((cells, cells)), size // cells, order=3, mode="grid-wrap")
        image = 0.80 + 0.10 * (image - image.mean()) + 0.025 * rng.standard_normal((size, size))
        rgb = np.stack((image, image * 0.985, image * 0.96), axis=-1)
        imageio.imwrite(concrete, (np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    pine = TEXTURES / "pine.png"
    if not pine.exists():
        # Grain lines run along v, the long side of the desk top.
        u = np.linspace(0, 1, 512, endpoint=False)[None, :]
        v = np.linspace(0, 1, 1024, endpoint=False)[:, None]
        warp = 0.004 * np.sin(2 * np.pi * (v * 2 + u * 3)) + 0.002 * np.sin(2 * np.pi * v * 7)
        grain = sum(a * np.sin(2 * np.pi * (f * (u + warp)) + phase)
                    for a, f, phase in zip((0.035, 0.02, 0.012), (11, 37, 90), rng.uniform(0, 6.28, 3)))
        grain = 0.86 + grain + 0.012 * rng.standard_normal((1024, 512))
        rgb = np.stack((grain, grain * 0.84, grain * 0.62), axis=-1)
        imageio.imwrite(pine, (np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    return concrete, pine


def _box(stage, path, lo, hi, material, tile=1.0):
    """Axis-aligned box mesh with texture coordinates in meters / tile, so textures keep their scale on any box size."""
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    points, uvs, indices = [], [], []
    for axis in range(3):
        u_axis, v_axis = [a for a in range(3) if a != axis]
        # u x v points along +axis for x and z, along -axis for y. Flip the winding where the face must point the other way.
        natural = -1 if axis == 1 else 1
        for side, sign in ((lo, -1), (hi, 1)):
            order = corners if natural == sign else corners[::-1]
            for cu, cv in order:
                p = [0.0, 0.0, 0.0]
                p[axis] = side[axis]
                p[u_axis] = (lo, hi)[cu][u_axis]
                p[v_axis] = (lo, hi)[cv][v_axis]
                indices.append(len(points))
                points.append(Gf.Vec3f(*p))
                uvs.append(Gf.Vec2f(p[u_axis] / tile, p[v_axis] / tile))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(uvs)
    paint(mesh.GetPrim(), material)
    return mesh


def _walls(stage, root, mats):
    (x0, x1), (y0, y1) = ROOM_X, ROOM_Y
    z0, z1 = FLOOR_Z, CEILING_Z
    _box(stage, f"{root}/Floor", (x0 - WALL, y0 - WALL, z0 - WALL), (x1 + WALL, y1 + WALL, z0), mats["floor"], tile=2.0)
    _box(stage, f"{root}/Ceiling", (x0 - WALL, y0 - WALL, z1), (x1 + WALL, y1 + WALL, z1 + WALL), mats["ceiling"])
    _box(stage, f"{root}/WallFront", (x0 - WALL, y0, z0), (x0, y1, z1), mats["wall"])
    _box(stage, f"{root}/WallRight", (x0, y0 - WALL, z0), (x1, y0, z1), mats["wall"])
    _box(stage, f"{root}/WallBack", (x1, y0, z0), (x1 + WALL, y1, z1), mats["wall"])
    # Left wall in four pieces around the window opening.
    (wx0, wx1), (wz0, wz1) = WINDOW_X, WINDOW_Z
    left = (y1, y1 + WALL)
    _box(stage, f"{root}/WallLeft/Front", (x0, left[0], z0), (wx0, left[1], z1), mats["wall"])
    _box(stage, f"{root}/WallLeft/Back", (wx1, left[0], z0), (x1, left[1], z1), mats["wall"])
    _box(stage, f"{root}/WallLeft/Below", (wx0, left[0], z0), (wx1, left[1], wz0), mats["wall"])
    _box(stage, f"{root}/WallLeft/Above", (wx0, left[0], wz1), (wx1, left[1], z1), mats["wall"])
    # Baseboards.
    h, t = 0.08, 0.012
    _box(stage, f"{root}/Baseboard/Back", (x1 - t, y0, z0), (x1, y1, z0 + h), mats["trim"])
    _box(stage, f"{root}/Baseboard/Front", (x0, y0, z0), (x0 + t, y1, z0 + h), mats["trim"])
    _box(stage, f"{root}/Baseboard/Left", (x0, y1 - t, z0), (x1, y1, z0 + h), mats["trim"])
    _box(stage, f"{root}/Baseboard/Right", (x0, y0, z0), (x1, y0 + t, z0 + h), mats["trim"])


def _window(stage, root, mats):
    """White frame with two sliding panes, the glass covered with paper from the inside."""
    y = ROOM_Y[1]
    (x0, x1), (z0, z1) = WINDOW_X, WINDOW_Z
    f, depth = 0.06, 0.05
    path = f"{root}/Window"
    _box(stage, f"{path}/FrameBottom", (x0 - f, y - depth, z0 - f), (x1 + f, y + WALL, z0), mats["trim"])
    _box(stage, f"{path}/FrameTop", (x0 - f, y - depth, z1), (x1 + f, y + WALL, z1 + f), mats["trim"])
    _box(stage, f"{path}/FrameFront", (x0 - f, y - depth, z0), (x0, y + WALL, z1), mats["trim"])
    _box(stage, f"{path}/FrameBack", (x1, y - depth, z0), (x1 + f, y + WALL, z1), mats["trim"])
    middle = (x0 + x1) / 2
    _box(stage, f"{path}/Mullion", (middle - 0.025, y - depth + 0.01, z0), (middle + 0.025, y + 0.02, z1), mats["trim"])
    _box(stage, f"{path}/Paper", (x0, y + 0.02, z0), (x1, y + 0.03, z1), mats["paper"])
    # Daylight through the paper, kept soft.
    light = UsdLux.RectLight.Define(stage, f"{path}/Daylight")
    light.CreateWidthAttr(x1 - x0)
    light.CreateHeightAttr(z1 - z0)
    light.CreateIntensityAttr(1500.0)
    light.CreateColorAttr(Gf.Vec3f(0.95, 0.97, 1.0))
    xform = UsdGeom.Xformable(light)
    xform.AddTranslateOp().Set(Gf.Vec3d(middle, y + 0.015, (z0 + z1) / 2))
    # A rect light shines along its local -Z. Turning it -90 degrees about X makes it shine into the room, along -Y.
    xform.AddRotateXYZOp().Set(Gf.Vec3f(-90.0, 0.0, 0.0))


def _ceiling_lights(stage, root, mats):
    (x0, x1), (y0, y1) = ROOM_X, ROOM_Y
    for i, x in enumerate((x0 + (x1 - x0) * 0.3, x0 + (x1 - x0) * 0.75)):
        for j, y in enumerate((y0 + (y1 - y0) * 0.3, y0 + (y1 - y0) * 0.75)):
            path = f"{root}/CeilingLight_{i}{j}"
            disc = UsdGeom.Cylinder.Define(stage, f"{path}/Lamp")
            disc.CreateRadiusAttr(0.09)
            disc.CreateHeightAttr(0.01)
            disc.CreateAxisAttr("Z")
            UsdGeom.Xformable(disc).AddTranslateOp().Set(Gf.Vec3d(x, y, CEILING_Z - 0.005))
            paint(disc.GetPrim(), mats["lamp"])
            light = UsdLux.DiskLight.Define(stage, f"{path}/Light")
            light.CreateRadiusAttr(0.09)
            light.CreateIntensityAttr(60000.0)
            light.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
            UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(x, y, CEILING_Z - 0.012))
    fill = UsdLux.DomeLight.Define(stage, f"{root}/Fill")
    fill.CreateIntensityAttr(250.0)


def _stand_and_desk(stage, root, mats):
    _box(stage, f"{root}/RobotStand", (STAND_X[0], STAND_Y[0], FLOOR_Z), (STAND_X[1], STAND_Y[1], STAND_TOP), mats["stand"])
    # A darker band near the top, like the panel seam of the real stand.
    _box(stage, f"{root}/RobotStandSeam", (STAND_X[0] - 0.002, STAND_Y[0] - 0.002, STAND_TOP - 0.10),
         (STAND_X[1] + 0.002, STAND_Y[1] + 0.002, STAND_TOP - 0.09), mats["seam"])
    path = f"{root}/Desk"
    (x0, x1), (y0, y1) = DESK_X, DESK_Y
    _box(stage, f"{path}/Top", (x0, y0, STAND_TOP), (x1, y1, DESK_TOP), mats["pine"], tile=0.6)
    leg_top = STAND_TOP
    # The near left corner rests on the robot stand, so it has no leg. No apron on the near edge, where the gripper reaches under the book.
    for name, (lx, ly) in {"FarRight": (x1 - LEG, y0), "FarLeft": (x1 - LEG, y1 - LEG), "NearRight": (x0, y0)}.items():
        _box(stage, f"{path}/Leg{name}", (lx, ly, FLOOR_Z), (lx + LEG, ly + LEG, leg_top), mats["metal"])
    _box(stage, f"{path}/ApronFar", (x1 - LEG, y0, leg_top - 0.06), (x1, y1, leg_top), mats["metal"])
    _box(stage, f"{path}/ApronRight", (x0, y0, leg_top - 0.06), (x1, y0 + LEG, leg_top), mats["metal"])
    _box(stage, f"{path}/RailRight", (x0, y0, FLOOR_Z + 0.12), (x1, y0 + LEG, FLOOR_Z + 0.15), mats["metal"])


def _bookcase(stage, root, mats):
    """Open bookcase with dividers, shelves and some binders and books."""
    back = ROOM_X[1]
    x0, x1 = back - CASE_DEPTH, back - 0.005
    y0, y1 = CASE_Y
    z0, z1 = FLOOR_Z, FLOOR_Z + CASE_HEIGHT
    b = 0.02
    path = f"{root}/Bookcase"
    _box(stage, f"{path}/Back", (x1 - 0.008, y0, z0), (x1, y1, z1), mats["case"])
    _box(stage, f"{path}/Top", (x0, y0, z1 - b), (x1, y1, z1), mats["case"])
    _box(stage, f"{path}/Plinth", (x0, y0, z0), (x1, y1, z0 + 0.06), mats["case"])
    column = (y1 - y0) / CASE_COLUMNS
    for c in range(CASE_COLUMNS + 1):
        y = y0 + c * column
        _box(stage, f"{path}/Side_{c}", (x0, min(y, y1 - b), z0), (x1, min(y + b, y1), z1), mats["case"])
    rise = (z1 - b - (z0 + 0.06)) / CASE_SHELVES
    rng = np.random.default_rng(3)
    colors = [(0.06, 0.06, 0.07), (0.90, 0.90, 0.88), (0.35, 0.36, 0.38), (0.12, 0.20, 0.42), (0.55, 0.12, 0.12),
              (0.75, 0.70, 0.58)]
    spine = [preview_material(stage, f"{path}/Spine_{k}", color, roughness=0.7) for k, color in enumerate(colors)]
    for s in range(1, CASE_SHELVES):
        z = z0 + 0.06 + s * rise
        _box(stage, f"{path}/Shelf_{s}", (x0, y0, z - b), (x1, y1, z), mats["case"])
    for s in range(CASE_SHELVES):
        z = z0 + 0.06 + s * rise
        for c in range(CASE_COLUMNS):
            if rng.random() < 0.25:
                continue
            y = y0 + c * column + b + 0.01
            end = y0 + (c + 1) * column - 0.01
            limit = y + (end - y) * rng.uniform(0.45, 0.95)
            k = 0
            while y < limit:
                width = rng.uniform(0.03, 0.075)
                height = min(rise - 0.04, rng.uniform(0.22, 0.31))
                depth = rng.uniform(0.20, 0.26)
                _box(stage, f"{path}/Item_{s}{c}_{k}", (x1 - 0.01 - depth, y, z), (x1 - 0.01, y + width, z + height),
                     spine[rng.choice(len(colors), p=[0.3, 0.25, 0.2, 0.1, 0.05, 0.1])])
                y += width + 0.002
                k += 1


def spawn_tags(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """A folded paper card on each holder. The side facing the robot carries the category name."""
    stage = get_current_stage()
    root = create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    write_images()
    width, height, depth = TAG_SIZE
    paper = preview_material(stage, f"{prim_path}/Looks/Paper", (0.97, 0.97, 0.95), roughness=0.9)
    x0 = HOLDER_ROOF_X + 0.02
    z0 = HOLDER_Z[1] + 0.002
    front, back = -depth / 2, depth / 2
    for (slot, (offset, _)), category in zip(HOLDER_SLOTS.items(), LAYOUTS[cfg.layout]):
        tag = UsdGeom.Xform.Define(stage, f"{prim_path}/{slot}")
        tag.AddTranslateOp().Set(Gf.Vec3d(x0 + depth / 2, HOLDER_CENTER_Y + offset, z0))
        tag.AddRotateZOp().Set(TAG_YAW)
        left, right = width / 2, -width / 2
        face = preview_material(stage, f"{prim_path}/Looks/{slot}", (1.0, 1.0, 1.0), roughness=0.9, texture=tag_path(category))
        quad(stage, f"{prim_path}/{slot}/Front", ((front, left, 0), (front, right, 0), (0, right, height), (0, left, height)), face)
        quad(stage, f"{prim_path}/{slot}/Back", ((back, left, 0), (back, right, 0), (0, right, height), (0, left, height)), paper)
    return root


@configclass
class TagsCfg(sim_utils.SpawnerCfg):
    func = spawn_tags
    layout: str = "P1"


def _camera_stands(stage, root, mats):
    """A dark box on a pole for each camera, set just behind the camera's eye point so it stays out of its own view."""
    for name, (eye, target, _) in CAMERAS.items():
        eye, target = np.array(eye), np.array(target)
        x, y, z = eye - 0.09 * (target - eye) / np.linalg.norm(target - eye)
        _box(stage, f"{root}/CameraStand_{name}/Body", (x - 0.035, y - 0.035, z - 0.03), (x + 0.035, y + 0.035, z + 0.03), mats["metal"])
        _box(stage, f"{root}/CameraStand_{name}/Pole", (x - 0.012, y - 0.012, FLOOR_Z), (x + 0.012, y + 0.012, z - 0.03), mats["metal"])


def spawn_room(prim_path, cfg, translation=None, orientation=None, **kwargs):
    stage = get_current_stage()
    root = create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    concrete, pine = _write_textures()
    looks = f"{prim_path}/Looks"
    mats = {
        "floor": preview_material(stage, f"{looks}/Concrete", (1.0, 1.0, 1.0), roughness=0.85, texture=concrete),
        "wall": preview_material(stage, f"{looks}/Wall", WALL_COLOR, roughness=0.9),
        "ceiling": preview_material(stage, f"{looks}/Ceiling", (0.88, 0.87, 0.84), roughness=0.9),
        "trim": preview_material(stage, f"{looks}/Trim", TRIM_COLOR, roughness=0.5),
        "paper": preview_material(stage, f"{looks}/Paper", (0.86, 0.89, 0.94), roughness=0.9, emissive=(0.55, 0.58, 0.62)),
        "lamp": preview_material(stage, f"{looks}/Lamp", (1.0, 1.0, 1.0), emissive=(4.0, 3.9, 3.6)),
        "stand": preview_material(stage, f"{looks}/Stand", (0.72, 0.73, 0.75), roughness=0.45, metallic=0.4),
        "seam": preview_material(stage, f"{looks}/Seam", (0.30, 0.31, 0.33), roughness=0.5),
        "pine": preview_material(stage, f"{looks}/Pine", (1.0, 1.0, 1.0), roughness=0.55, texture=pine),
        "metal": preview_material(stage, f"{looks}/BlackMetal", (0.05, 0.05, 0.05), roughness=0.4, metallic=0.6),
        "case": preview_material(stage, f"{looks}/BlackBoard", (0.04, 0.04, 0.045), roughness=0.45),
    }
    _walls(stage, prim_path, mats)
    _window(stage, prim_path, mats)
    _ceiling_lights(stage, prim_path, mats)
    _stand_and_desk(stage, prim_path, mats)
    _bookcase(stage, prim_path, mats)
    _camera_stands(stage, prim_path, mats)
    return root


@configclass
class RoomCfg(sim_utils.SpawnerCfg):
    func = spawn_room
