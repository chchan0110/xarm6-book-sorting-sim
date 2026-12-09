"""Visible models placed over the simplified collision shapes of the book task. Import after the simulator has started."""

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.sim.utils import clone, create_prim
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.utils import configclass

from xarm_book_env.env_cfg import HOLDER_MOUTH_TOP, HOLDER_ROOF_X, HOLDER_X, HOLDER_Y, HOLDER_Z, spawn_holder

BOOK_ASSET = ("https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/NVIDIA/Assets/ArchVis/"
              "Residential/Decor/Books/Book_01.usd")


def scene_transforms(scene_path, paths):
    """Local-to-robot-base matrices of prims in a saved scene, keyed like `paths`."""
    stage = Usd.Stage.Open(scene_path, load=Usd.Stage.LoadNone)
    # Payloads must be loaded: an unloaded prim has no type, and its transform then reads as identity.
    for path in paths.values():
        stage.Load(path)
    cache = UsdGeom.XformCache()
    to_robot = cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/xarm6_gripper")).GetInverse()
    return {name: cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)) * to_robot for name, path in paths.items()}


def flat(matrix):
    return tuple(matrix[r][c] for r in range(4) for c in range(4))


def disable_physics(stage, root_path):
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)


def attach_asset(stage, prim_path, asset, as_payload, matrix):
    prim = create_prim(prim_path, "Xform")
    if as_payload:
        prim.GetPayloads().AddPayload(asset)
    else:
        prim.GetReferences().AddReference(asset)
    stage.Load(prim.GetPath())
    disable_physics(stage, prim_path)
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    op = xform.AddTransformOp()
    op.Set(matrix)
    return prim, op


def preview_material(stage, path, color, roughness=0.6, metallic=0.0, texture=None, emissive=None):
    """A UsdPreviewSurface material. With a texture, `color` tints it."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    if emissive is not None:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    if texture is None:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    else:
        reader = UsdShade.Shader.Define(stage, f"{path}/St")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        image = UsdShade.Shader.Define(stage, f"{path}/Texture")
        image.CreateIdAttr("UsdUVTexture")
        image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
        image.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        image.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        image.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*color, 1.0))
        image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return material


def paint(prim, material):
    """Bind a material over everything below the prim, including referenced models with their own materials."""
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)


def _clip(polygon, normal, limit):
    """The part of a convex 2D polygon where normal . point <= limit."""
    out = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        da = normal[0] * a[0] + normal[1] * a[1] - limit
        db = normal[0] * b[0] + normal[1] * b[1] - limit
        if da <= 0:
            out.append(a)
        if (da < 0) != (db < 0) and da != db:
            t = da / (da - db)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def _strip(polygon, normal, lo, hi):
    """The part of a convex 2D polygon between two parallel lines, lo <= normal . point <= hi."""
    return _clip(_clip(polygon, normal, hi), (-normal[0], -normal[1]), -lo)


class _Solid:
    """Collects flat-sided pieces into one mesh."""

    def __init__(self):
        self.points, self.counts, self.indices = [], [], []

    def prism(self, bottom, top):
        """A piece between two matching polygons, given as lists of 3D corners."""
        n, base = len(bottom), len(self.points)
        if n < 3:
            return
        self.points += [Gf.Vec3f(*p) for p in bottom + top]
        faces = [list(range(n)), list(range(n, 2 * n))] + [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
        for face in faces:
            self.counts.append(len(face))
            self.indices += [base + i for i in face]

    def box(self, lo, hi):
        (x0, y0, z0), (x1, y1, z1) = lo, hi
        self.prism([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)])

    def define(self, stage, path, material):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(self.points)
        mesh.CreateFaceVertexCountsAttr(self.counts)
        mesh.CreateFaceVertexIndicesAttr(self.indices)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        paint(mesh.GetPrim(), material)


SLAT_WIDTH = 0.004
SLAT_PITCH = 0.013
SLAT_DIRECTION = (0.894, 0.447)  # in the side wall's (x, z) plane
FRAME_WIDTH = 0.010


def build_lattice_holder(stage, prim_path, color):
    """A plastic file holder with slatted walls inside solid frames, on the same outline as the collision panels of env_cfg."""
    create_prim(prim_path, "Xform")
    solid = _Solid()
    (x0, x1), (y0, y1), (z0, z1) = HOLDER_X, HOLDER_Y, HOLDER_Z
    wall, lip = 0.0024, 0.001
    outline = [(x0, z0), (x1, z0), (x1, z1), (HOLDER_ROOF_X, z1), (x0, HOLDER_MOUTH_TOP)]
    cx, cz = (sum(v) / len(outline) for v in zip(*outline))
    normal = (-SLAT_DIRECTION[1], SLAT_DIRECTION[0])
    reach = [normal[0] * x + normal[1] * z for x, z in outline]
    for ya, yb, out in ((y0, y0 + wall, -1), (y1 - wall, y1, 1)):
        # Diagonal slats, each cut to the wall's outline.
        offset = min(reach)
        while offset < max(reach):
            slat = _strip(outline, normal, offset, offset + SLAT_WIDTH)
            solid.prism([(x, ya, z) for x, z in slat], [(x, yb, z) for x, z in slat])
            offset += SLAT_PITCH
        # Frame along every edge, standing a little proud of the slats on the outside.
        fa, fb = (ya - lip, yb) if out < 0 else (ya, yb + lip)
        for (ax, az), (bx, bz) in zip(outline, outline[1:] + outline[:1]):
            length = ((bx - ax) ** 2 + (bz - az) ** 2) ** 0.5
            inward = (-(bz - az) / length, (bx - ax) / length)
            if inward[0] * (cx - ax) + inward[1] * (cz - az) < 0:
                inward = (-inward[0], -inward[1])
            edge = inward[0] * ax + inward[1] * az
            bar = _strip(outline, inward, edge, edge + FRAME_WIDTH)
            solid.prism([(x, fa, z) for x, z in bar], [(x, fb, z) for x, z in bar])
    # The wall the holder lies on: a frame with cross slats.
    x = x0 + FRAME_WIDTH
    while x < x1 - FRAME_WIDTH:
        solid.box((x, y0, z0), (x + SLAT_WIDTH, y1, z0 + wall))
        x += SLAT_PITCH
    solid.box((x0, y0, z0), (x0 + FRAME_WIDTH, y1, z0 + wall))
    # Solid base of the holder at its far end, and the solid front lip that carries the label.
    solid.box((x1 - 0.0036, y0, z0), (x1, y1, z1))
    solid.box((HOLDER_ROOF_X, y0, z1 - 0.0029), (x1, y1, z1))
    solid.define(stage, f"{prim_path}/Body", preview_material(stage, f"{prim_path}/Plastic", color, roughness=0.4))


def attach_holder_model(stage, prim_path, cfg):
    if cfg.lattice:
        build_lattice_holder(stage, prim_path, cfg.color)
        return
    prim, _ = attach_asset(stage, prim_path, cfg.asset, True, Gf.Matrix4d(*cfg.matrix))
    if cfg.color is not None:
        paint(prim, preview_material(stage, f"{prim_path}/Paint", cfg.color, roughness=0.5))


@clone
def spawn_dressed_holder(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """The collision holder with its panels hidden and the visible holder model attached."""
    stage = get_current_stage()
    root = spawn_holder(prim_path, cfg, translation=translation, orientation=orientation)
    for panel in ("Back", "End", "Roof", "SideA", "SideB"):
        UsdGeom.Imageable(stage.GetPrimAtPath(f"{prim_path}/{panel}")).MakeInvisible()
    attach_holder_model(stage, f"{prim_path}/Visual", cfg)
    return root


@configclass
class DressedHolderCfg(sim_utils.SpawnerCfg):
    func = spawn_dressed_holder
    asset: str = ""
    matrix: tuple = ()
    color: tuple | None = None
    # Build the holder as a slatted plastic holder instead of loading `asset`.
    lattice: bool = False


def spawn_holder_model(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """A holder model with no physics, for the holders the arm never touches."""
    root = create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    attach_holder_model(get_current_stage(), f"{prim_path}/Visual", cfg)
    return root


@configclass
class HolderModelCfg(DressedHolderCfg):
    func = spawn_holder_model


@clone
def spawn_dressed_book(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """The collision box hidden, with the visible book model centered on it."""
    stage = get_current_stage()
    root = sim_utils.spawn_cuboid(prim_path, cfg, translation=translation, orientation=orientation)
    UsdGeom.Imageable(stage.GetPrimAtPath(f"{prim_path}/geometry")).MakeInvisible()
    rotation_scale = Gf.Matrix4d(*cfg.matrix)
    rotation_scale.SetTranslateOnly(Gf.Vec3d(0.0))
    book, op = attach_asset(stage, f"{prim_path}/Visual", cfg.asset, False, rotation_scale)
    # The same override as Book_01/Book in the saved scene, which shrinks the book to its collision size.
    inner = stage.GetPrimAtPath(f"{prim_path}/Visual/Book")
    inner.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.0, 0.0, -0.3194476244351563))
    inner.GetAttribute("xformOp:scale").Set(Gf.Vec3f(0.4, 0.4, 0.4))
    parent = stage.GetPrimAtPath(prim_path)
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    # Stretch the model to the collision box, then center it.
    extent = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes).ComputeRelativeBound(book, parent).ComputeAlignedRange().GetSize()
    rotation_scale = rotation_scale * Gf.Matrix4d().SetScale(Gf.Vec3d(*(s / e for s, e in zip(cfg.size, extent))))
    op.Set(rotation_scale)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes)
    rotation_scale.SetTranslateOnly(-bounds.ComputeRelativeBound(book, parent).ComputeAlignedRange().GetMidpoint())
    op.Set(rotation_scale)
    return root


@configclass
class DressedBookCfg(sim_utils.CuboidCfg):
    func = spawn_dressed_book
    asset: str = BOOK_ASSET
    matrix: tuple = ()


def dressed_book_cfg(box, matrix):
    """Same physics as the plain collision box `box`, drawn as the book model."""
    return DressedBookCfg(
        size=box.size, rigid_props=box.rigid_props, mass_props=box.mass_props, collision_props=box.collision_props,
        physics_material=box.physics_material, matrix=flat(matrix),
    )


def quad(stage, path, corners, material, uvs=((0, 0), (1, 0), (1, 1), (0, 1))):
    """One flat four-cornered face, visible from both sides, with the texture corners given in the same order."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        [Gf.Vec2f(*uv) for uv in uvs])
    paint(mesh.GetPrim(), material)
    return mesh


@clone
def spawn_cover_book(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """The collision box hidden, drawn as a book with a cover image, a spine and page edges.

    The book lies with its long side along x. The top of the cover points to +x and the spine is on the +y side.
    Both large faces show the cover, so it stays visible whichever way the book is turned upright.
    """
    stage = get_current_stage()
    root = sim_utils.spawn_cuboid(prim_path, cfg, translation=translation, orientation=orientation)
    UsdGeom.Imageable(stage.GetPrimAtPath(f"{prim_path}/geometry")).MakeInvisible()
    x, y, z = (s / 2 for s in cfg.size)
    path = f"{prim_path}/Visual"
    create_prim(path, "Xform")
    cover = preview_material(stage, f"{path}/Cover", (1.0, 1.0, 1.0), roughness=0.45, texture=cfg.cover)
    spine = preview_material(stage, f"{path}/SpineColor", cfg.spine_color, roughness=0.45)
    pages = preview_material(stage, f"{path}/Pages", (0.93, 0.91, 0.84), roughness=0.9)
    quad(stage, f"{path}/Front", ((-x, y, z), (-x, -y, z), (x, -y, z), (x, y, z)), cover)
    quad(stage, f"{path}/Back", ((-x, -y, -z), (-x, y, -z), (x, y, -z), (x, -y, -z)), cover)
    quad(stage, f"{path}/Spine", ((-x, y, -z), (x, y, -z), (x, y, z), (-x, y, z)), spine)
    quad(stage, f"{path}/PagesSide", ((-x, -y, -z), (x, -y, -z), (x, -y, z), (-x, -y, z)), pages)
    quad(stage, f"{path}/PagesTop", ((x, -y, -z), (x, y, -z), (x, y, z), (x, -y, z)), pages)
    quad(stage, f"{path}/PagesBottom", ((-x, -y, -z), (-x, y, -z), (-x, y, z), (-x, -y, z)), pages)
    return root


@configclass
class CoverBookCfg(sim_utils.CuboidCfg):
    func = spawn_cover_book
    cover: str = ""
    spine_color: tuple = (0.2, 0.2, 0.2)


def cover_book_cfg(box, size, cover, spine_color):
    """Same physics settings as the plain collision box `box`, at a new size, drawn with a cover image."""
    return CoverBookCfg(
        size=size, rigid_props=box.rigid_props, mass_props=box.mass_props, collision_props=box.collision_props,
        physics_material=box.physics_material, cover=str(cover), spine_color=spine_color,
    )


def hide_book_box(stage, book_path):
    # Hiding the parent of this mesh had no effect, so the collision box is hidden directly.
    UsdGeom.Imageable(stage.GetPrimAtPath(f"{book_path}/geometry/mesh")).MakeInvisible()
