"""Synthetic force-driven side clamps for the stationary welding jig."""
import math

from fdw_sim.visualization.pipe_fixture import (
    PIPE_RADIUS_M, WELD_JIG_BASE_SIZE_M, WELD_JIG_HEIGHT_M,
)


def build_clamps(stage, center, material):
    """Add four independent world-anchored slides, without constraining the pipe.

    Each joint's positive local X points inward. The upper contact faces push
    slightly down toward the V rails. Dimensions and drive settings are for
    the synthetic jig only. The shaft and bore are visual details.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    center = tuple(float(v) for v in center)
    if len(center) != 3 or not all(map(math.isfinite, center)):
        raise ValueError("expected a finite seated pipe centre")
    root = "/World/WeldClamps"
    if (not stage.GetRootLayer().anonymous or stage.GetEditTarget().GetLayer() != stage.GetRootLayer()
            or stage.GetPrimAtPath(root) or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z
            or not math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1., abs_tol=1e-6)
            or not math.isclose(UsdPhysics.GetStageKilogramsPerUnit(stage), 1., abs_tol=1e-6)
            or not material or material.GetPrim().GetStage() != stage):
        raise ValueError("expected a fresh Z-up metre/kg experiment and its contact material")

    travel, stroke = .032, .038
    angle = 11.25
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    thickness, backing = .012, .010
    x0 = travel + (PIPE_RADIUS_M+thickness/2)*c
    z0 = (PIPE_RADIUS_M+thickness/2)*s
    bench = -WELD_JIG_HEIGHT_M
    top = bench + WELD_JIG_BASE_SIZE_M[2]
    steel, graphite = (.53, .62, .71), (.037, .055, .076)
    green, red, amber = (.018, .22, .175), (.88, .055, .015), (1., .48, .024)
    mass, stiffness, damping, force = .25, 1800., 42., 12.
    UsdGeom.Xform.Define(stage, root)
    bodies, pads, joints, opens, axes = [], [], [], [], []

    def box(path, dims, pos, color, tilt=0., *, contact=False):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if tilt:
            shape.AddRotateYOp().Set(tilt)
        shape.AddScaleOp().Set(Gf.Vec3f(*dims))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        prim.AddAppliedSchema("PhysxCollisionAPI")
        for name, value in (("contactOffset", .001), ("restOffset", 0.)):
            prim.CreateAttribute("physxCollision:"+name, Sdf.ValueTypeNames.Float).Set(value)
        if contact:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, UsdShade.Tokens.weakerThanDescendants, "physics")

    def cylinder(path, radius, length, pos, color, axis="X"):
        part = UsdGeom.Cylinder.Define(stage, path)
        part.CreateAxisAttr(axis)
        part.CreateHeightAttr(length)
        part.CreateRadiusAttr(radius)
        part.AddTranslateOp().Set(Gf.Vec3d(*pos))
        part.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    for station, y in (("Front", -.105), ("Rear", .105)):
        for side, sign in (("Left", -1), ("Right", 1)):
            path = root + "/" + station + side
            frame = UsdGeom.Xform.Define(stage, path)
            frame.AddTranslateOp().Set(Gf.Vec3d(*center) + Gf.Vec3d(0, y, 0))
            # A foot outside the jig supports the slide on the workbench.
            box(path+"/Foot", (.088, .070, top-bench), (sign*.204, 0., (bench+top)/2), green)
            box(path+"/Plate", (.130, .070, .012), (sign*.183, 0., top+.006), graphite)
            low, high = top+.012, z0-.028
            box(path+"/Post", (.048, .052, high-low), (sign*.166, 0., (high+low)/2), green)
            box(path+"/Housing", (.078, .058, .056), (sign*.176, 0., z0), red)
            box(path+"/Cap", (.008, .058, .056), (sign*.219, 0., z0), graphite)
            cylinder(path+"/Seal", .019, .008, (sign*.133, 0., z0), graphite)
            for j, offset in enumerate((-.022, .022)):
                cylinder(path+f"/Anchor{j}", .006, .006, (sign*.234, offset, low+.003), steel, "Z")
                cylinder(path+f"/TieRod{j}", .0035, .078, (sign*.176, offset, z0+.028), steel)

            body_path = path+"/Slide"
            body = UsdGeom.Xform.Define(stage, body_path)
            body.AddTranslateOp().Set(Gf.Vec3d(sign*x0, 0., z0))
            prim = body.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
            prim.AddAppliedSchema("PhysxRigidBodyAPI")
            prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
            prim.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.)
            pad_path = body_path+"/Pad"
            box(pad_path, (thickness, .044, .042), (0., 0., 0.), graphite, -sign*angle, contact=True)
            d = (thickness+backing)/2
            box(body_path+"/Carrier", (backing, .050, .050), (sign*d*c, 0., d*s), amber, -sign*angle)
            cylinder(body_path+"/Rod", .010, .085, (sign*.056, 0., 0.), steel)

            joint_path = path+"/JawDrive"
            joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
            joint.CreateBody1Rel().SetTargets([body_path])
            joint.CreateAxisAttr("X")
            joint.CreateLowerLimitAttr(0.)
            joint.CreateUpperLimitAttr(stroke)
            joint.CreateExcludeFromArticulationAttr(True)
            origin = (center[0]+sign*x0, center[1]+y, center[2]+z0)
            joint.CreateLocalPos0Attr(Gf.Vec3f(*origin))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
            rotation = Gf.Quatf(1.) if sign < 0 else Gf.Quatf(0., Gf.Vec3f.ZAxis())
            joint.CreateLocalRot0Attr(rotation)
            joint.CreateLocalRot1Attr(rotation)
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(stiffness)
            drive.CreateDampingAttr(damping)
            drive.CreateMaxForceAttr(force)
            drive.CreateTargetPositionAttr(0.)
            drive.CreateTargetVelocityAttr(0.)
            bodies.append(body_path)
            pads.append(pad_path)
            joints.append(joint_path)
            opens.append(list(origin))
            axes.append([-sign, 0, 0])
    return dict(root_path=root, body_paths=bodies, pad_paths=pads, joint_paths=joints,
                open_centers_m=opens, inward_axes=axes, tilt_deg=angle,
                stroke_m=stroke, travel_m=travel, nominal_command_m=travel+.002,
                mass_per_slide_kg=mass, stiffness_n_m=stiffness, damping_ns_m=damping,
                max_drive_force_n=force, real_clamp_calibration_verified=False)
