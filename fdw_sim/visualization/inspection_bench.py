"""Stationary inspection receiver in a translated workshop experiment."""
import math

import numpy as np

from .navigation_geometry import stage_meters_per_unit
from .pipe_fixture import WELD_JIG_HEIGHT_M, build_weld_jig


BENCH_WORLD_M = (34.60, 6.45, 0.)
BASE_WORLD_M = (34.60, 5.48, .85)
SEAT_WORLD_M = (34.05, 6.16, .8 + WELD_JIG_HEIGHT_M)
# Leave room for the loaded carrier to turn at the south dock. The base
# plate matches the welding station's 210 mm depth along the approach.
PLATE_DEPTH_M = .210
FOOT_WIDTH_M = .40
FOOT_SOUTH_M = BASE_WORLD_M[1] - PLATE_DEPTH_M/2 - .001
SUPPORT_XY_BOUNDS_M = (BASE_WORLD_M[0]-FOOT_WIDTH_M/2, BASE_WORLD_M[0]+FOOT_WIDTH_M/2,
                       FOOT_SOUTH_M, BASE_WORLD_M[1]+PLATE_DEPTH_M/2)
_ROOT = "/World/InspectionBench"


def build_inspection_bench(stage, origin, material):
    """Build a static bench, open V seats and an optical head on a temporary stage.

    Subtract the first arm's workshop origin once at the cell root. Local +X
    faces north and the jig's +Y pipe axis points west. The returned seat and
    robot mounting face centre are in stage-frame metres. The caller supplies
    the arm and controls the viewer. No inspection result is inferred here.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("expected the first arm origin in metres")
    if not stage.GetRootLayer().anonymous or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("expected a temporary Z-up experiment")
    if stage.GetPrimAtPath(_ROOT):
        raise ValueError("inspection bench already exists")
    if material is not None and (not material or material.GetPrim().GetStage() != stage):
        raise ValueError("expected a physics material in this stage")
    scale = stage_meters_per_unit(stage)
    cell = UsdGeom.Xform.Define(stage, _ROOT)
    cell.SetResetXformStack(True)
    cell.AddTranslateOp().Set(Gf.Vec3d(*(BENCH_WORLD_M - origin)) / scale)
    cell.AddRotateZOp().Set(90.)

    def local(point):
        dx, dy, dz = np.subtract(point, BENCH_WORLD_M)
        return dy, -dx, dz

    dark, alloy = (.045, .074, .105), (.37, .45, .53)
    blue, white = (.008, .28, .62), (.84, .93, .99)
    colliders = []

    def finish(shape, center, color, physical):
        shape.AddTranslateOp().Set(Gf.Vec3d(*center) / scale)
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if physical:
            prim = shape.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.001 / scale)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
            if material is not None:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material, UsdShade.Tokens.weakerThanDescendants, "physics")
            colliders.append(str(prim.GetPath()))

    def block(name, center, size, color, *, physical=True):
        cube = UsdGeom.Cube.Define(stage, _ROOT + "/" + name)
        cube.CreateSizeAttr(1.)
        finish(cube, center, color, physical)
        cube.AddScaleOp().Set(Gf.Vec3f(*size) / scale)

    # Extend the support to the floor under the overhanging south mounting face.
    bx, by, bz = local(BASE_WORLD_M)
    block("Workbench", (0., 0., .4), (1.8, 1.8, .8), (.32, .39, .44))
    foot_depth = BENCH_WORLD_M[1] - .9 - FOOT_SOUTH_M
    block("Footing", (-.9-foot_depth/2, by, .4), (foot_depth, FOOT_WIDTH_M, .8), dark)
    block("FanucBasePlate", (bx, by, bz-.025), (PLATE_DEPTH_M, .34, .05), alloy)
    for side, sign in (("East", -1), ("West", 1)):
        block(side+"Trim", (0., sign*.901, .736), (1.8, .002, .048), blue, physical=False)
        block(side+"Door", (-.12, sign*.902, .395), (1.38, .004, .54), dark, physical=False)
        block(side+"Panel", (-.12, sign*.905, .395), (1.36, .002, .52), alloy, physical=False)
        block(side+"Pull", (-.12, sign*.908, .58), (.33, .004, .034), dark, physical=False)
        block(side+"FrontTrim", (-.901, sign*.55, .736), (.002, .70, .048), blue, physical=False)

    seat = local(SEAT_WORLD_M)
    jig = build_weld_jig(stage, _ROOT + "/Jig", seat, physical=True, material=material)
    # Painted 25 mm graduations, with the weld centre distinguished in blue.
    sx, sy, sz = seat
    block("Scale", (sx+.16, sy, .80025), (.064, .63, .0005), dark, physical=False)
    for i in range(25):
        length = .052 if i % 4 == 0 else .025
        block(f"Mark{i:02d}", (sx+.133+length/2, sy+(i-12)*.025, .8006),
              (length, .008 if i == 12 else .003, .0002), blue if i == 12 else white,
              physical=False)

    # Keep the whole sensor and its lights on the north side. Aim the local
    # -Z axis at the centre of the seated pipe with its length across the image.
    block("MastFoot", (.74, sy, .818), (.23, .24, .036), blue)
    block("Mast", (.76, sy, 1.168), (.09, .09, .664), dark)
    block("Crossbar", (.6875, sy, 1.47), (.055, .53, .06), alloy)
    head = UsdGeom.Xform.Define(stage, _ROOT + "/Head")
    head.AddTranslateOp().Set(Gf.Vec3d(.64, sy, 1.45) / scale)
    head.AddRotateYOp().Set(math.degrees(math.atan2(.64-sx, 1.45-sz)))
    head.AddRotateZOp().Set(90.)
    block("Head/CameraBody", (0., 0., 0.), (.13, .104, .116), blue)
    for name, radius, height, z, color in (
            ("Barrel", .046, .046, -.081, dark), ("Rim", .048, .012, -.110, alloy),
            ("Lens", .036, .004, -.118, (.01, .06, .12))):
        lens = UsdGeom.Cylinder.Define(stage, _ROOT + "/Head/" + name)
        lens.CreateAxisAttr(UsdGeom.Tokens.z)
        lens.CreateRadiusAttr(radius / scale)
        lens.CreateHeightAttr(height / scale)
        finish(lens, (0., 0., z), color, True)
    camera_path = _ROOT + "/Head/Camera"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    camera.AddTranslateOp().Set(Gf.Vec3d(0., 0., -.122) / scale)
    camera.CreateFocalLengthAttr(26.)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 5.) / scale)
    for side, x in (("Left", -.19), ("Right", .19)):
        block("Head/"+side+"Housing", (x, 0., 0.), (.11, .126, .076), dark)
        block("Head/"+side+"Panel", (x, 0., -.041), (.098, .114, .006), white)
        light = UsdLux.RectLight.Define(stage, _ROOT + "/Head/" + side + "Light")
        light.AddTranslateOp().Set(Gf.Vec3d(x, 0., -.045) / scale)
        light.CreateWidthAttr(.098 / scale)
        light.CreateHeightAttr(.114 / scale)
        light.CreateColorAttr(Gf.Vec3f(.81, .92, 1.))
        light.CreateIntensityAttr(120.)

    return dict(jig, bench_path=_ROOT, bench_colliders=colliders, camera_path=camera_path,
                base_m=(BASE_WORLD_M-origin).tolist(), seat_m=(SEAT_WORLD_M-origin).tolist(),
                axis_world=[-1., 0., 0.], bench_top_m=float(.8-origin[2]))
