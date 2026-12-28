"""World-mounted rotary positioner for a separate, already chucked pipe trial."""
import math

from .navigation_geometry import stage_meters_per_unit
from .pipe_fixture import PIPE_RADIUS_M, WELD_JIG_HEIGHT_M
from .pipe_lift import tube_mesh


def build_positioner(stage, fixture, center):
    """Constrain five degrees of freedom, leaving a powered +Y spindle.

    The joint models ideal no-slip chucking. Rotor details follow the dynamic
    body as graphics only so its authored mass and inertia remain unchanged.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    root = "/World/WeldPositioner"
    center = tuple(float(x) for x in center)
    pipe = stage.GetPrimAtPath(fixture["block_path"])
    meters = stage_meters_per_unit(stage)
    if (len(center) != 3 or not all(map(math.isfinite, center))
            or not stage.GetRootLayer().anonymous or UsdGeom.GetStageUpAxis(stage) != "Z"
            or not math.isclose(meters, 1., abs_tol=1e-6)
            or not math.isclose(UsdPhysics.GetStageKilogramsPerUnit(stage), 1., abs_tol=1e-6)
            or any(stage.GetPrimAtPath(p) for p in
                   (root, "/World/WeldJig", "/World/PipeCradle", "/World/WeldClamps"))
            or not pipe or not pipe.HasAPI(UsdPhysics.RigidBodyAPI)
            or UsdPhysics.RigidBodyAPI(pipe).GetKinematicEnabledAttr().Get()
            or fixture.get("pipe_attachment")):
        raise ValueError("expected a new rotary trial with a free pipe on a Z-up metre/kg stage")
    ops = UsdGeom.Xformable(pipe).GetOrderedXformOps()
    target = Gf.Vec3d(*center)/meters
    if (len(ops) != 1 or ops[0].GetOpType() != UsdGeom.XformOp.TypeTranslate
            or (ops[0].Get()-target).GetLength() > .00051):
        raise ValueError("the initial pipe pose must match the spindle axis")
    # Cancel the free-drop clearance once, before creating the physics scene.
    ops[0].Set(target)
    fixture.update(initial_clearance_m=0., pipe_attachment=True)
    base = UsdGeom.Xform.Define(stage, root)
    base.AddTranslateOp().Set(target)
    joint_path = root+"/Spindle"
    joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
    joint.CreateAxisAttr("Y")
    joint.CreateBody1Rel().SetTargets([pipe.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*target))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    joint.CreateLocalRot0Attr(Gf.Quatf(1.))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.))
    joint.CreateExcludeFromArticulationAttr(True)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(0.)
    drive.CreateDampingAttr(.002)
    drive.CreateMaxForceAttr(.15)
    drive.CreateTargetVelocityAttr(0.)
    drive.CreateTargetPositionAttr(0.)
    colliders, rotors, jaws, finishes = [], [], [], {}
    navy, cyan, amber = (.018, .047, .086), (.013, .25, .38), (.98, .36, .013)
    steel, silver, white = (.25, .35, .44), (.67, .75, .8), (.92, .95, .94)

    def finish(shape, color, static=False):
        if color not in finishes:
            mat = UsdShade.Material.Define(stage, root+f"/Finish_{len(finishes)}")
            shader = UsdShade.Shader.Define(stage, str(mat.GetPath())+"/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            metallic = .58 if color in (steel, silver) else .06
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.36)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            finishes[color] = mat
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        prim = shape.GetPrim()
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(finishes[color])
        if static:
            UsdPhysics.CollisionAPI.Apply(prim)
            if prim.IsA(UsdGeom.Mesh):
                # A static triangle mesh leaves the spindle bore open.
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.001/meters)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
            colliders.append(str(prim.GetPath()))

    def block(path, pos, dims, color, static=False):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*pos)/meters)
        shape.AddScaleOp().Set(Gf.Vec3f(*dims)/meters)
        finish(shape, color, static)

    def ring(path, y, width, outer, inner, color, static=False):
        verts, faces = tube_mesh(outer, width, outer-inner)
        shape = UsdGeom.Mesh.Define(stage, path)
        shape.CreatePointsAttr([Gf.Vec3f(*p)/meters for p in verts])
        shape.CreateFaceVertexIndicesAttr(faces)
        shape.CreateFaceVertexCountsAttr([4]*(len(faces)//4))
        shape.CreateSubdivisionSchemeAttr("none")
        shape.AddTranslateOp().Set(Gf.Vec3d(0., y, 0.)/meters)
        finish(shape, color, static)

    for side, sign in (("Near", 1), ("Far", -1)):
        y = sign*.225
        frame = root+"/"+side
        UsdGeom.Xform.Define(stage, frame).AddTranslateOp().Set(Gf.Vec3d(0., y, 0.)/meters)
        block(frame+"/Foot", (0., 0., .009-WELD_JIG_HEIGHT_M), (.245, .088, .018), navy, True)
        block(frame+"/Stand", (0., 0., -.10875), (.144, .040, .0515), cyan, True)
        ring(frame+"/Bearing", 0., .036, .098, .085, navy, True)
        ring(frame+"/Sleeve", 0., .020, .099, .0975, cyan)
        for i, end in enumerate((-1, 1)):
            ring(frame+f"/Seal{i}", end*.019, .002, .096, .085, steel)
            for k in range(8):
                a = math.tau*(k+.5)/8
                bolt = UsdGeom.Cylinder.Define(stage, frame+f"/Bolt{i}_{k}")
                bolt.CreateAxisAttr("Y")
                bolt.CreateRadiusAttr(.003/meters)
                bolt.CreateHeightAttr(.002/meters)
                bolt.AddTranslateOp().Set(Gf.Vec3d(.091*math.sin(a), end*.021, .091*math.cos(a))/meters)
                finish(bolt, silver)
            block(frame+f"/Anchor{i}", (end*.099, 0., -.1315), (.017, .024, .006), steel)
        rotor = fixture["block_path"]+"/"+side+"Chuck"
        rotors.append(rotor)
        UsdGeom.Xform.Define(stage, rotor).AddTranslateOp().Set(Gf.Vec3d(0., y, 0.)/meters)
        ring(rotor+"/Rotor", 0., .044, .0845, .071, silver)
        for j in range(3):
            jaw = rotor+f"/Jaw{j}"
            jaws.append(jaw)
            UsdGeom.Xform.Define(stage, jaw).AddRotateYOp().Set(120.*j)
            block(jaw+"/Pad", (0., 0., PIPE_RADIUS_M+.003), (.022, .039, .006), navy)
            block(jaw+"/Slide", (0., 0., .065), (.019, .038, .013), amber)
            for k, end in enumerate((-1, 1)):
                block(jaw+f"/Face{k}", (0., end*.023, .071), (.019, .008, .023), amber)

    paint = fixture["block_path"]+"/Index"
    UsdGeom.Xform.Define(stage, paint)
    ring(paint+"/Band", .180, .005, PIPE_RADIUS_M+.00025, PIPE_RADIUS_M-.0001, navy)
    for i in range(24):
        mark = paint+f"/Tick{i}"
        UsdGeom.Xform.Define(stage, mark).AddRotateYOp().Set(15.*i)
        width = .014 if i % 6 == 0 else .007
        block(mark+"/Scale", (0., .178-width/2, PIPE_RADIUS_M),
              (.0025, width, .0006), amber if i == 0 else white)
        if i % 8 == 0:
            block(mark+"/Stripe", (0., .091, PIPE_RADIUS_M),
                  (.003, .136, .0006), amber if i == 0 else white)
    return dict(root_path=root, joint_path=joint_path, pipe_path=fixture["block_path"],
                rotor_paths=rotors, jaw_paths=jaws, housing_colliders=colliders,
                center_m=center, axis=[0, 1, 0], angular_stiffness=0., angular_damping=.002,
                max_torque_nm=.15, feedback_gain_per_s=12., ideal_no_slip=True,
                physical_chuck_grip_verified=False, pipe_pose_writes_during_test=False)


def drive_positioner(stage, positioner, angle_rad, rate_rad_s):
    """Command angular speed with periodic error feedback across the +/- pi cut."""
    from pxr import Gf, UsdGeom, UsdPhysics

    if not math.isfinite(angle_rad) or not math.isfinite(rate_rad_s):
        raise ValueError("invalid spindle reference")
    prim = stage.GetPrimAtPath(positioner["pipe_path"])
    world = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    z = world.TransformDir(Gf.Vec3d.ZAxis())
    actual = math.atan2(z[0], z[2])
    error = math.remainder(angle_rad-actual, math.tau)
    command = math.degrees(rate_rad_s+positioner["feedback_gain_per_s"]*error)
    if not math.isfinite(command):
        raise ValueError("invalid spindle feedback")
    drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(positioner["joint_path"]), "angular")
    if (not drive or not drive.GetTargetPositionAttr().Set(math.degrees(angle_rad))
            or not drive.GetTargetVelocityAttr().Set(command)):
        raise RuntimeError("spindle drive unavailable")
    return command
