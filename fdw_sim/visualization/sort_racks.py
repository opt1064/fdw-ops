"""Three physically separate, single-tube racks on the inspection workbench."""
import math

from .navigation_geometry import stage_meters_per_unit
from .pipe_fixture import WELD_JIG_HEIGHT_M, build_weld_jig


# Centred on the inspection FANUC mounting face. The arm faces local +X.
RACKS = {
    "SHIPPING": (.405, -.365, .1025),
    "REWELD": (.690, -.365, .1025),
    "REJECT": (.942, -.365, .1025),
}
PAINT = {"SHIPPING": (.006, .68, .36), "REWELD": (1., .46, .014), "REJECT": (.93, .025, .035)}
_ROOT = "/World/SortRacks"


def _symbol(name):
    """Planar polygons for the check, clockwise return arrow and cross."""
    if name == "SHIPPING":
        yield [(-.054, -.002), (-.015, -.041), (-.015, -.015), (-.041, .011)]
        yield [(-.015, -.041), (.055, .029), (.042, .042), (-.015, -.015)]
    elif name == "REJECT":
        yield [(-.044, -.031), (-.031, -.044), (.044, .031), (.031, .044)]
        for sign in (-1, 1):
            yield [(x*sign, y*sign) for x, y in
                   [(-.044, .031), (-.013, 0.), (0., .013), (-.031, .044)]]
    else:
        def point(deg, r):
            return math.cos(math.radians(deg))*r, math.sin(math.radians(deg))*r

        for a in range(0, 310, 5):
            yield [point(a, .031), point(a, .046), point(a+5, .046), point(a+5, .031)]
        yield [(.015, 0.), (.0385, -.029), (.062, 0.)]


def _placard(stage, rack, name, scale, material):
    """Tilt the badge towards a viewer at -Y, beyond the front end stop."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    path = rack["root_path"] + "/Placard"
    frame = UsdGeom.Xform.Define(stage, path)
    tilt = 24.
    rad = math.radians(tilt)
    z = -WELD_JIG_HEIGHT_M + .08*math.sin(rad) + .006*math.cos(rad)
    frame.AddTranslateOp().Set(Gf.Vec3d(0., -.790-RACKS[name][1], z)/scale)
    frame.AddRotateXOp().Set(tilt)

    def plate(part, dims, center, color):
        cube = UsdGeom.Cube.Define(stage, path+"/"+part)
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center)/scale)
        cube.AddScaleOp().Set(Gf.Vec3f(*dims)/scale)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        return cube.GetPrim()

    board = plate("Board", (.230, .160, .012), (0., 0., 0.), PAINT[name])
    UsdPhysics.CollisionAPI.Apply(board)
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(board).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, "physics")
    rack["collider_paths"].append(str(board.GetPath()))
    # Thin graphical layers lie on the board, outside the handling volume.
    plate("Inset", (.206, .126, .0005), (0., 0., .00625), (.012, .022, .037))
    polygons = list(_symbol(name))
    points = [Gf.Vec3f(x, y, .0069)/scale for poly in polygons for x, y in poly]
    icon = UsdGeom.Mesh.Define(stage, path+"/Symbol")
    icon.CreatePointsAttr(points)
    icon.CreateFaceVertexCountsAttr([len(poly) for poly in polygons])
    icon.CreateFaceVertexIndicesAttr(list(range(len(points))))
    icon.CreateDoubleSidedAttr(True)
    icon.CreateSubdivisionSchemeAttr("none")
    icon.CreateDisplayColorAttr([Gf.Vec3f(*PAINT[name])])


def build_sort_racks(stage, material):
    """Return the four load-bearing V rail paths separately for each destination."""
    from pxr import Gf, UsdGeom
    if not stage.GetRootLayer().anonymous or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("expected a temporary Z-up experiment")
    if stage.GetPrimAtPath(_ROOT):
        raise ValueError("sort racks already exist")
    if material is not None and (not material or material.GetPrim().GetStage() != stage):
        raise ValueError("expected a physics material in this stage")
    scale = stage_meters_per_unit(stage)
    UsdGeom.Xform.Define(stage, _ROOT).SetResetXformStack(True)
    racks = {}
    for name, center in RACKS.items():
        path = _ROOT + "/" + name
        rack = build_weld_jig(stage, path, center, physical=True, material=material)
        for part in ("Base", "FrontStop", "RearStop"):
            UsdGeom.Gprim.Get(stage, path+"/"+part).CreateDisplayColorAttr().Set([Gf.Vec3f(*PAINT[name])])
        _placard(stage, rack, name, scale, material)
        racks[name] = rack
    return racks
