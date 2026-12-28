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
WELD_JIG_HEIGHT_M = .1525
WELD_JIG_BASE_SIZE_M = (.230, .600, .022)
WELD_JIG_END_GAP_M = .0145
JIG_WORLD_M = (24.47, 10.75, .9525)


def build_pipe_cradle(stage, root_path, center_m, *, physical=False, material=None):
    """Place a Y-axis pipe's nominal centre in its rigid parent's frame, in metres.

    The root translation is the seated pipe centre. The four sloping faces
    touch a circle of the nominal radius, leaving the middle free for jaws.
    Only the static test fixture gets collision APIs. No body is attached here.
    """
    return _build_fixture(stage, root_path, center_m, physical, material, weld=False)


def build_weld_jig(stage, root_path, center_m, *, physical=False, material=None):
    """Fixed V jig for a Y-axis tube. The origin is the nominal seated pipe centre.

    Its base sits 152.5 mm below this origin. End stops constrain axial travel
    without clamping the workpiece. Only the four V rails count as supports.
    """
    return _build_fixture(stage, root_path, center_m, physical, material, weld=True)


def _build_fixture(stage, root_path, center_m, physical, material, *, weld):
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

    def finish(shape, color):
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        prim = shape.GetPrim()
        path = str(prim.GetPath())
        if physical:
            UsdPhysics.CollisionAPI.Apply(prim)
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            if material is not None:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material, UsdShade.Tokens.weakerThanDescendants, "physics")
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.001 / scale)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
            collider_paths.append(path)
        return path

    def box(name, dims, pos, color, tilt=0.):
        cube = UsdGeom.Cube.Define(stage, root.AppendChild(name))
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*pos) / scale)
        if tilt:
            cube.AddRotateYOp().Set(tilt)
        cube.AddScaleOp().Set(Gf.Vec3f(*dims) / scale)
        return finish(cube, color)

    height = WELD_JIG_HEIGHT_M if weld else CRADLE_HEIGHT_M
    base = WELD_JIG_BASE_SIZE_M if weld else BASE_SIZE_M
    box("Base", base, (0., 0., -height + base[2]/2),
        (.015, .31, .23) if weld else (.045, .090, .16))
    bottom = -height + base[2]
    rail = (.085, .050, .020)
    # Offset from the tangent along each face normal by half a rail thickness.
    offset = (PIPE_RADIUS_M + rail[2]/2) / math.sqrt(2.)
    post_width = rail[1] if weld else .035
    top = -offset - (rail[0]+rail[2])/math.sqrt(8.) if weld else -.070
    post_color = (.025, .16, .13) if weld else (.055, .24, .53)
    rail_color = (.98, .32, .035) if weld else (.98, .47, .045)
    for station, y in (("Front", -SADDLE_OFFSET_M), ("Rear", SADDLE_OFFSET_M)):
        box(station+"Post", (.18, post_width, top-bottom),
            (0., y, (bottom+top)/2), post_color)
        for side, sign in (("Left", -1), ("Right", 1)):
            support_paths.append(box(station+side, rail, (sign*offset, y, -offset),
                                     rail_color, -sign * 45.))
            if weld:
                # Triangular cheek fills exactly the space below the rail.
                # Rotate the left cheek about Z to preserve mesh winding.
                span = rail[0] / math.sqrt(2.)
                x = -top - span
                cheek = UsdGeom.Mesh.Define(stage, root.AppendChild(station+side+"Cheek"))
                pts = [Gf.Vec3f(sign*(x+dx), y+sign*dy, top+dz)/scale
                       for dy in (-post_width/2, post_width/2)
                       for dx, dz in ((0., 0.), (span, 0.), (span, span))]
                cheek.CreatePointsAttr(pts)
                cheek.CreateFaceVertexCountsAttr([3, 3, 4, 4, 4])
                cheek.CreateFaceVertexIndicesAttr([0, 1, 2, 5, 4, 3, 0, 3, 4, 1, 1, 4, 5, 2, 2, 5, 3, 0])
                cheek.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                finish(cheek, post_color)
        if weld:
            sign_y = math.copysign(1., y)
            stop_y = PIPE_LENGTH_M/2 + WELD_JIG_END_GAP_M + .008
            box(station+"Stop", (.080, .016, -.010-bottom),
                (0., sign_y*stop_y, (bottom-.010)/2), (.21, .27, .32))
            for side, sign in (("Left", -1), ("Right", 1)):
                bolt = UsdGeom.Cylinder.Define(stage, root.AppendChild(station+side+"Bolt"))
                bolt.CreateAxisAttr(UsdGeom.Tokens.z)
                bolt.CreateRadiusAttr(.010 / scale)
                bolt.CreateHeightAttr(.009 / scale)
                bolt.AddTranslateOp().Set(Gf.Vec3d(sign*.094, sign_y*.275, bottom+.0045) / scale)
                finish(bolt, (.50, .56, .62))
    return dict(root_path=str(root), center_parent_m=list(center), meters_per_unit=scale,
                axis="Y", pipe_radius_m=PIPE_RADIUS_M, pipe_length_m=PIPE_LENGTH_M,
                height_m=height, base_size_m=list(base),
                saddle_offsets_y_m=[-SADDLE_OFFSET_M, SADDLE_OFFSET_M],
                center_opening_m=2*SADDLE_OFFSET_M-max(post_width, rail[1]),
                saddle_tilt_deg=45., rail_size_m=list(rail), physical=physical,
                support_paths=support_paths, collider_paths=collider_paths)
