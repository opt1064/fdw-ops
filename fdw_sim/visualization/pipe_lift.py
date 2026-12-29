"""Isolated dock-relative FANUC experiment. Only the test tube sees gravity."""
import math
import numpy as np

from fdw_sim.visualization.pipe_fixture import (
    PIPE_RADIUS_M, PIPE_LENGTH_M, PIPE_DOCK_XY_M, PIPE_BASE_XYZ_M, CRADLE_HEIGHT_M,
    build_pipe_cradle)
from fdw_sim.visualization.handoff_reach import _ik
from fdw_sim.visualization.mounted_arm_motion_test import _rotation
from fdw_sim.visualization.pipe_lift_evidence import PHASES

TCP_Z_M = .0304775  # First 105 mm closing bracket in the measured unloaded pad sweep.
LIFT_M = .060
APPROACH_M = .100
WALL_M = .003
MOTION_SEQUENCE = ("APPROACH_OPEN", *PHASES, "RETRACT_OPEN")
DURATIONS = dict(zip(MOTION_SEQUENCE, (3., 1.5, 4., 4., 3.5, 4., 4., 1.5, 3.)))
APPROACH = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])


def seated_center(deck_height):
    if not math.isfinite(deck_height) or not .34 < deck_height < .37:
        raise ValueError("expected a measured MiR100 deck height")
    return np.array([*PIPE_DOCK_XY_M, deck_height + CRADLE_HEIGHT_M]) - PIPE_BASE_XYZ_M


def vertical_path(chain, base, tool, limits, center, *, tcp_z=TCP_Z_M):
    """Solve at 1 mm spacing from grasp to the open approach above the pipe."""
    goal = np.eye(4)
    goal[:3, :3] = APPROACH
    q = np.deg2rad([-172, 80, 65, 0, -80, 80])
    path = []
    for z in np.linspace(0, APPROACH_M, round(APPROACH_M * 1000) + 1):
        goal[:3, 3] = np.asarray(center) + [0., 0., tcp_z + z]
        q, xyz_error, angle_error = _ik(chain, base, tool, limits, goal, q)
        if (not np.isfinite(q).all() or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1])
                or not 0 <= xyz_error <= 1e-6 or not 0 <= angle_error <= 1e-6
                or (path and np.max(np.abs(q - path[-1])) > math.radians(1))):
            raise ValueError("discontinuous or invalid vertical pipe lift path")
        path.append(q)
    return np.asarray(path)


def targets(path, phase, fraction):
    def smooth(x):
        u = min(1., max(0., x))
        return u*u*(3.-2.*u)
    if not 0 <= fraction <= 1 or len(path) < 2:
        raise ValueError("expected normalized phase time and a valid path")
    grip, height = 0., 0.
    if phase in ("APPROACH_OPEN", "RETRACT_OPEN"):
        opened = smooth(fraction/.95)
        height = (1. - opened if phase == "APPROACH_OPEN" else opened) * APPROACH_M
    elif phase == "CLOSE_CONTACT":
        grip = smooth(fraction/.72)
    elif phase == "OPEN_RELEASE":
        grip = 1. - smooth(fraction/.72)
    elif phase in ("LIFT", "HOLD_UNSUPPORTED", "LOWER"):
        grip = 1.
        height = LIFT_M * (smooth(fraction/.92) if phase == "LIFT" else (
            1. - smooth(fraction/.92) if phase == "LOWER" else 1.))
    elif phase not in ("SETTLE_ON_SUPPORT", "REST_ON_SUPPORT"):
        raise ValueError("unknown pipe phase")
    x = height / APPROACH_M * (len(path)-1)
    i = min(int(x), len(path)-2)
    return path[i] + (x-i)*(path[i+1]-path[i]), math.radians(4 + 13*grip)


def initialize_arm(stage, mount, model, q, *, parked_gripper=None):
    """Author the initial arm pose once, before creating any physics views."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, Sdf
    from fdw_sim.visualization.robot_model_export import _usd_rigid_matrix
    if not stage.GetRootLayer().anonymous or not np.allclose(model.base_world, np.eye(4), atol=1e-6):
        raise ValueError("expected anonymous arm-base experiment")
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    for root in (mount["robot_path"], mount["gripper_root_path"]):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.AddAppliedSchema("PhysxRigidBodyAPI")
                prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)

    def position(prim, world):
        parent = _usd_rigid_matrix(UsdGeom.XformCache(), prim.GetParent(), meters)
        local = np.linalg.inv(parent) @ world
        local[:3, 3] /= meters
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTransformOp(opSuffix="pipeStart").Set(Gf.Matrix4d(*local.T.flatten().tolist()))

    pose = model.base_world.copy()
    for name, angle, (axis, p, c) in zip(model.names, q, model.joints):
        j = stage.GetPrimAtPath(mount["robot_path"] + "/joints/" + name)
        joint = UsdPhysics.RevoluteJoint(j)
        pose = pose @ p @ _rotation(axis, angle) @ c
        position(stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0]), pose)
        UsdPhysics.DriveAPI.Get(j, "angular").CreateTargetPositionAttr(math.degrees(angle))
        j.AddAppliedSchema("PhysicsJointStateAPI:angular")
        j.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(math.degrees(angle))
    gripper = stage.GetPrimAtPath(mount["gripper_root_path"])
    base = stage.GetPrimAtPath(mount["gripper_base_path"])
    cache = UsdGeom.XformCache()
    base_to_root = np.linalg.inv(_usd_rigid_matrix(cache, base, meters)) @ _usd_rigid_matrix(cache, gripper, meters)
    hand = (model.predict(q)[0] @ mount["desired_flange_to_base_matrix_m"] if parked_gripper is None
            else parked_gripper)
    position(gripper, hand @ base_to_root)


def tube_mesh(radius, length, wall, n=64):
    """Closed annulus, Y axis. The bore is visible. Exterior contact uses its convex hull."""
    if not 0 < wall < radius < math.inf or not 0 < length < math.inf or n < 16:
        raise ValueError("invalid tube dimensions")
    verts, indices = [], []
    for y, r in ((-length/2, radius), (length/2, radius),
                 (length/2, radius-wall), (-length/2, radius-wall)):
        for i in range(n):
            theta = 2*math.pi*i/n
            verts.append((r*math.cos(theta), y, r*math.sin(theta)))
    for j in range(4):
        a, b = j*n, (j+1)%4*n
        for i in range(n):
            k = (i+1)%n
            indices.extend([a+i, b+i, b+k, a+k])
    return verts, indices


def build_experiment(stage, center, mass, *, with_cradle=True, block_path="/World/TestPipe"):
    from pxr import Gf, UsdPhysics, UsdShade, UsdGeom, Sdf
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("expected a finite three-dimensional pipe center")
    meters, kg = UsdGeom.GetStageMetersPerUnit(stage), UsdPhysics.GetStageKilogramsPerUnit(stage)
    if not (0 < mass <= 1 and kg > 0 and math.isfinite(kg)):
        raise ValueError("synthetic pipe test requires a mass in (0,1] kg")
    material = UsdShade.Material.Define(stage, "/World/TestMaterial")
    phys = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    phys.CreateStaticFrictionAttr(.8)
    phys.CreateDynamicFrictionAttr(.8)
    phys.CreateRestitutionAttr(0.)
    cradle = (build_pipe_cradle(stage, "/World/PipeCradle", center, physical=True, material=material)
              if with_cradle else None)
    if stage.GetPrimAtPath(block_path):
        raise ValueError("pipe body path already in use")
    tube = UsdGeom.Mesh.Define(stage, block_path)
    verts, indices = tube_mesh(PIPE_RADIUS_M, PIPE_LENGTH_M, WALL_M)
    tube.CreatePointsAttr([Gf.Vec3f(*v)/meters for v in verts])
    tube.CreateFaceVertexCountsAttr([4]*(len(indices)//4))
    tube.CreateFaceVertexIndicesAttr(indices)
    tube.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    tube.CreateDisplayColorAttr([Gf.Vec3f(.13, .62, .76)])
    tube.AddTranslateOp().Set(Gf.Vec3d(*(center + [0., 0., .0005]))/meters)
    prim = tube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(False)
    inertia = UsdPhysics.MassAPI.Apply(prim)
    inertia.CreateMassAttr(mass/kg)
    rr = PIPE_RADIUS_M**2 + (PIPE_RADIUS_M-WALL_M)**2
    transverse = mass*(3*rr + PIPE_LENGTH_M**2)/12
    inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(transverse, mass*rr/2, transverse)/(kg*meters**2))
    inertia.CreateCenterOfMassAttr(Gf.Vec3f(0))
    inertia.CreatePrincipalAxesAttr(Gf.Quatf(1))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    for api, token, value in (("PhysxContactReportAPI", "physxContactReport:threshold", 0.),
                              ("PhysxRigidBodyAPI", "physxRigidBody:sleepThreshold", 0.),
                              ("PhysxCollisionAPI", "physxCollision:contactOffset", .001/meters),
                              ("PhysxCollisionAPI", "physxCollision:restOffset", 0.)):
        prim.AddAppliedSchema(api)
        prim.CreateAttribute(token, Sdf.ValueTypeNames.Float).Set(value)
    fixture = dict(block_path=str(prim.GetPath()), meters_per_unit=meters,
                kilograms_per_unit=kg, mass_kg=mass, wall_m=WALL_M, friction=.8,
                gravity_m_s2=9.81, robot_gravity_disabled=True, outer_collision="convexHull",
                initial_clearance_m=.0005, pipe_pose_writes_during_test=False, pipe_attachment=False,
                actual_material_verified=False, tcp_calibration_verified=False,
                physical_workshop_handoff_verified=False)
    if cradle is not None:
        fixture.update(support_paths=cradle["support_paths"], support_path=cradle["root_path"], cradle=cradle)
    return fixture
