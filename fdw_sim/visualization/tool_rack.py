"""Synthetic vertical tool docks and gravity-loaded weld torch for an Isaac trial."""
import math

from fdw_sim.visualization.navigation_geometry import stage_meters_per_unit


TORCH_LENGTH_M = .250
TORCH_MASS_KG = .350
BENCH_TOP_M = -.05
COLLAR_BOTTOM_M = .026


def build_rack(stage, gripper_xyz, torch_xyz, gripper_base_path):
    """Both XYZs are parked flange centres in metres. The caller operates the locks.

    The structural blocks and lower collar rims participate in contact.
    The existing gripper keeps its original mass and pads.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    meters = stage_meters_per_unit(stage)
    kg = UsdPhysics.GetStageKilogramsPerUnit(stage)
    rack, torch = "/World/ToolRack", "/World/WeldTorch"
    grip = str(gripper_base_path)
    gripper = stage.GetPrimAtPath(grip)
    g, t = (tuple(float(x) for x in xyz) for xyz in (gripper_xyz, torch_xyz))
    if not stage.GetRootLayer().anonymous or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("tool rack requires a temporary Z-up stage")
    if (not gripper or not gripper.HasAPI(UsdPhysics.RigidBodyAPI)
            or gripper.IsInstance() or gripper.IsInstanceProxy()):
        raise ValueError("expected an editable gripper base rigid body")
    if not math.isfinite(kg) or kg <= 0 or any(
            len(p) != 3 or not all(math.isfinite(v) for v in p)
            or p[2] < BENCH_TOP_M + TORCH_LENGTH_M + .04 for p in (g, t)):
        raise ValueError("invalid rack coordinates or mass units")
    if abs(t[0]-g[0]) < .235:
        raise ValueError("insufficient horizontal separation between tool docks")
    if any(stage.GetPrimAtPath(p) for p in (rack, torch, grip+"/DockCollar")):
        raise ValueError("tool rack already present")

    dark = (.027, .052, .085)
    steel = (.42, .52, .61)
    silver = (.73, .81, .85)
    blue = (.015, .16, .65)
    yellow = (1., .54, .018)
    amber = (.98, .20, .012)
    copper = (.85, .27, .075)
    ivory = (.91, .91, .84)
    materials, colliders = {}, []

    def xform(path, position):
        x = UsdGeom.Xform.Define(stage, path)
        x.AddTranslateOp().Set(Gf.Vec3d(*position)/meters)
        return x.GetPrim()

    xform(rack, (0., 0., 0.))

    def finish(shape, color):
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if color not in materials:
            path = rack + "/Finish_" + str(len(materials))
            mat = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, path+"/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            metal = color in (steel, silver, copper)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.58 if metal else .08)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.28 if metal else .38)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            materials[color] = mat
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(materials[color])

    def cylinder(path, radius, bottom, top, color, xy=(0., 0.), *, collision=False):
        shape = UsdGeom.Cylinder.Define(stage, path)
        shape.CreateAxisAttr(UsdGeom.Tokens.z)
        shape.CreateRadiusAttr(radius/meters)
        shape.CreateHeightAttr((top-bottom)/meters)
        shape.AddTranslateOp().Set(Gf.Vec3d(*xy, (bottom+top)/2)/meters)
        finish(shape, color)
        if collision:
            prim = shape.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.001/meters)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
            colliders.append(path)

    rack_colliders = []

    def structural(path):
        prim = stage.GetPrimAtPath(path)
        UsdPhysics.CollisionAPI.Apply(prim)
        prim.AddAppliedSchema("PhysxCollisionAPI")
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.0005/meters)
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
        rack_colliders.append(path)

    def block(path, centre, size, color):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*centre)/meters)
        shape.AddScaleOp().Set(Gf.Vec3f(*size)/meters)
        finish(shape, color)
        if path.rsplit("/", 1)[1] not in ("Face", "Band", "Stripe"):
            structural(path)

    mid_x, mid_y = (g[0]+t[0])/2, (g[1]+t[1])/2
    length, width = abs(t[0]-g[0])+.265, abs(t[1]-g[1])+.297
    floor = BENCH_TOP_M+.018
    block(rack+"/Plinth", (mid_x, mid_y, floor-.009), (length, width, .018), dark)
    for name, (x, y, z), color in (("Gripper", g, blue), ("Torch", t, amber)):
        root = rack+"/"+name
        xform(root, (x, y, floor))
        h = z-floor-COLLAR_BOTTOM_M
        block(root+"/Bay", (0., 0., .002), (.234, .273, .004), steel)
        block(root+"/Insert", (0., 0., .005), (.232, .19, .002), dark)
        for side, sign in (("Front", -1), ("Rear", 1)):
            dest = root+"/"+side
            xform(dest, (0., sign*.110, 0.))
            block(dest+"/Foot", (0., 0., .010), (.226, .042, .012), color)
            for i, dx in enumerate((-.093, .093)):
                cylinder(dest+"/Bolt"+str(i), .007, .016, .022, silver, (dx, 0.))
            block(dest+"/Column", (-.065, 0., h/2), (.032, .032, h-.032), dark)
            block(dest+"/Face", (-.065, sign*.0165, h/2), (.018, .001, h-.060), steel)
            block(dest+"/Band", (-.065, 0., h-.053), (.034, .034, .013), color)
            block(dest+"/Bracket", (-.025, 0., h-.008), (.113, .036, .016), color)
            block(dest+"/Seat", (0., -sign*.036, h-.008), (.060, .036, .016), silver)
            block(dest+"/Stripe", (0., sign*.020, h-.008), (.046, .004, .009), yellow)

    # A straight reference torch, flange at z=0. TCP is the visible wire end.
    body = xform(torch, t)
    UsdPhysics.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(False)
    body.AddAppliedSchema("PhysxRigidBodyAPI")
    body.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(False)
    body.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.)
    body.AddAppliedSchema("PhysxContactReportAPI")
    body.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
    mass = UsdPhysics.MassAPI.Apply(body)
    mass.CreateMassAttr(TORCH_MASS_KG/kg)
    # Inertial approximation is a homogeneous 60 mm diameter cylinder.
    r = .030
    transverse = TORCH_MASS_KG*(3*r*r+TORCH_LENGTH_M**2)/12
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(transverse, transverse,
                                           TORCH_MASS_KG*r*r/2)/(kg*meters**2))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0., 0., -TORCH_LENGTH_M/2)/meters)
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1))
    for tool, sign, color in ((grip, 1, blue), (torch, -1, amber)):
        collar = tool+"/DockCollar"
        xform(collar, (0., 0., 0.))

        def ring(key, radius, a, b, paint):
            cylinder(collar+"/"+key, radius, min(a*sign, b*sign), max(a*sign, b*sign), paint)

        ring("Adapter", .047, 0., .012, steel)
        ring("Band", .082, .012, .022, color)
        ring("Rim", .082, .022, COLLAR_BOTTOM_M, silver)
        structural(collar+"/Rim")
        for i in range(8):
            a = math.pi*i/4
            cylinder(collar+"/Bolt"+str(i), .004, min(.008*sign,.012*sign),
                     max(.008*sign,.012*sign), dark, (.066*math.cos(a), .066*math.sin(a)))

    for name, radius, a, b, color, collides in (
            ("Socket", .042, .026, .049, dark, True),
            ("Shoulder", .038, .049, .059, silver, True),
            ("Housing", .031, .059, .127, blue, True),
            ("SafetyBand", .032, .068, .079, yellow, False),
            ("Cap", .031, .127, .137, steel, True),
            ("Neck", .017, .137, .186, copper, True),
            ("Insulator", .023, .186, .206, ivory, True),
            ("Nozzle", .018, .206, .236, copper, True),
            ("Tip", .010, .236, .243, dark, True),
            ("Wire", .0025, .243, TORCH_LENGTH_M, silver, True)):
        cylinder(torch+"/"+name, radius, -b, -a, color, collision=collides)
    for i in range(5):
        top = -.087-i*.007
        cylinder(torch+f"/Rib{i}", .034, top-.003, top, dark)
    for i in range(3):
        top = -.145-i*.012
        cylinder(torch+f"/CoolingRing{i}", .021, top-.005, top, steel)
    xform(torch+"/TCP", (0., 0., -TORCH_LENGTH_M))
    return dict(rack_path=rack, gripper_xyz_m=g, torch_xyz_m=t, torch_path=torch,
                tcp_path=torch+"/TCP", torch_length_m=TORCH_LENGTH_M,
                gripper_collar_path=grip+"/DockCollar", torch_collar_path=torch+"/DockCollar",
                torch_mass_kg=TORCH_MASS_KG, torch_collider_paths=colliders,
                rack_collision_enabled=True, structural_colliders=rack_colliders,
                calibrated_tcp=False, synthetic_tool=True)
