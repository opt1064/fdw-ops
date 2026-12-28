"""Two open V saddles shared by the workshop display and isolated pipe test."""
import math

from fdw_sim.visualization.navigation_geometry import stage_meters_per_unit


PIPE_RADIUS_M = .0525
PIPE_LENGTH_M = .525
PIPE_DOCK_XY_M = (23.23, 10.10)
PIPE_BASE_XYZ_M = (24.31, 10.10, .85)
CRADLE_HEIGHT_M = .400
# Keep the entire base inside the 444 mm MiR deck width at every heading.
BASE_SIZE_M = (.180, .398, .018)
SADDLE_OFFSET_M = .18


def build_pipe_cradle(stage, root_path, center_m, *, physical=False, material=None):
    """Place a Y-axis pipe's nominal centre in its rigid parent's frame, in metres.

    The root translation is the seated pipe centre. The four sloping faces
    touch a circle of the nominal radius, leaving the middle free for jaws.
    Only the static test fixture gets collision APIs. No body is attached here.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    scale = stage_meters_per_unit(stage)
    center = tuple(float(v) for v in center_m)
    if len(center) != 3 or not all(math.isfinite(v) for v in center):
        raise ValueError("expected a finite pipe centre in metres")
    root = Sdf.Path(str(root_path))
    if not root.IsAbsolutePath() or not root.IsPrimPath() or stage.GetPrimAtPath(root):
        raise ValueError("expected a new absolute cradle prim path")
    if material is not None and (not physical or not material or material.GetPrim().GetStage() != stage):
        raise ValueError("expected a physics material in this stage")
    cradle = UsdGeom.Xform.Define(stage, root)
    cradle.AddTranslateOp().Set(Gf.Vec3d(*center) / scale)
    support_paths, collider_paths = [], []

    def box(name, dims, pos, color, tilt=0.):
        path = root.AppendChild(name)
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        cube.AddTranslateOp().Set(Gf.Vec3d(*pos) / scale)
        if tilt:
            cube.AddRotateYOp().Set(tilt)
        cube.AddScaleOp().Set(Gf.Vec3f(*dims) / scale)
        if physical:
            prim = cube.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            if material is not None:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material, UsdShade.Tokens.weakerThanDescendants, "physics")
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.001 / scale)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
            collider_paths.append(str(path))
        return str(path)

    height = CRADLE_HEIGHT_M
    box("Base", BASE_SIZE_M, (0., 0., -height + BASE_SIZE_M[2]/2), (.045, .090, .16))
    bottom, top = -height + BASE_SIZE_M[2], -.070
    post_width = .035
    rail = (.085, .050, .020)
    # Offset from the tangent along each face normal by half a rail thickness.
    offset = (PIPE_RADIUS_M + rail[2]/2) / math.sqrt(2.)
    for station, y in (("Front", -SADDLE_OFFSET_M), ("Rear", SADDLE_OFFSET_M)):
        box(station+"Post", (.18, post_width, top-bottom),
            (0., y, (bottom+top)/2), (.055, .24, .53))
        for side, sign in (("Left", -1), ("Right", 1)):
            support_paths.append(box(station+side, rail, (sign*offset, y, -offset),
                                     (.98, .47, .045), -sign * 45.))
    return dict(root_path=str(root), center_parent_m=list(center), meters_per_unit=scale,
                axis="Y", pipe_radius_m=PIPE_RADIUS_M, pipe_length_m=PIPE_LENGTH_M,
                height_m=height, base_size_m=list(BASE_SIZE_M),
                saddle_offsets_y_m=[-SADDLE_OFFSET_M, SADDLE_OFFSET_M],
                center_opening_m=2*SADDLE_OFFSET_M-max(post_width, rail[1]),
                saddle_tilt_deg=45., rail_size_m=list(rail), physical=physical,
                support_paths=support_paths, collider_paths=collider_paths)
