"""Post-weld handoff in one physics scene. All distances are stage metres."""
import math

import numpy as np

from . import tool_change as change, pipe_transfer as transfer, weld_trace as weld
from .handoff_reach import _ik
from .inspection_evidence import PHASES
from .pipe_lift import TCP_Z_M, APPROACH
from .pipe_transfer import smooth, TARGET

EXCHANGE = dict(LEAVE_SEAM=4., OVER_RACK=4., ALIGN_TORCH=3., PARK_TORCH=3.,
                RELEASE_TORCH=1., BACK_OFF=2., OVER_GRIPPER=3., ENGAGE_GRIPPER=3.,
                LOCK_GRIPPER=1., EXTRACT=3., RETURN_TO_PIPE=6.)
TURN = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def durations(transit):
    return {**EXCHANGE, **dict(zip(PHASES, (3., 4., 4., 13., 4., 4., 3., transit,
                                            3., 4., 4., 16., 4., 4., 3.)))}


def validate_weld(report, expected):
    if (report["status"] != "PASSED_SIMULATED_WELD_TRACE" or report["errors"] != []
            or report["passed_phases"] != 7 or report["simulated_weld_trace_verified"] is not True
            or not math.isclose(report["fixture"]["mass_kg"], .25)
            or not math.isclose(report["sweep_deg"], 360., abs_tol=.1)
            or not np.allclose(report["target_m"], TARGET, atol=1e-6)
            or not np.allclose(report["flange_to_tcp"], weld.FLANGE_TCP, atol=1e-6)):
        raise ValueError("expected a successful matching 360 degree weld trace")
    last = report["samples"][-1]
    q = np.asarray(last["q_rad"], float)
    pose = np.asarray(last["pipe_pose"], float)
    if (last["phase"] != "RETRACT" or last["arc"] is not False or pose.shape != (4, 4)
            or not np.linalg.norm(pose[:3, 3]-TARGET) < .001
            or not np.linalg.norm(pose[:3, 1]-[0., 1., 0.]) < .001
            or q.shape != (6,) or not np.max(abs(q-expected)) < .005):
        raise ValueError("expected matching pipe pose, extinguished arc and retracted torch")
    return q


def _solve(model, seed, tool, goals):
    q = seed
    path = []
    for goal in goals:
        new, distance, angle = _ik(model.joints, model.base_world, tool, model.limits, goal, q)
        if (not 0 <= distance <= 1e-6 or not 0 <= angle <= 1e-6
                or not np.max(abs(q-new)) <= math.radians(1)
                or np.any(new < model.limits[:, 0]) or np.any(new > model.limits[:, 1])):
            raise ValueError(f"unreachable or discontinuous pose {goal[:3, 3]}")
        q = new
        path.append(q)
    return np.array(path)


def plan(model, source, receiver_target):
    """Solve the exit from the last weld angle without crossing the pipe."""
    initial = weld.plan(model)["RETRACT"][-1]
    rack = change.plan(model)
    pickup = transfer.plan_transfer(model, source)
    above = TARGET.copy()
    above[2] = .387
    up = .387-TARGET[2]-weld.PIPE_RADIUS_M-weld.GAP_M
    tool = model.terminal_to_flange @ weld.FLANGE_TCP
    leave = _solve(model, initial, tool, (
        weld.radial_frame((weld.START+weld.SWING)*(1-u), weld.CLEARANCE*(1-u)+up*u)
        for u in np.linspace(0., 1., 361)))
    high = np.array([.675, .60, .387])
    over = _solve(model, leave[-1], tool, (
        change.pose(np.eye(3), p) for p in np.linspace(above, high, 321)))
    align = _solve(model, over[-1], tool, (
        change.pose(np.eye(3), p) for p in np.linspace(high, weld.START_FLANGE-[0, 0, weld.TORCH_LENGTH_M], 201)))
    # The receiving arm faces +Y. Its approach to the vehicle is identical.
    start = transfer.path_points(source)["CLEAR_BENCH"][-1]
    end = receiver_target + [0., 0., .12]
    u = np.linspace(0., 1., 1001)[:, None]
    carry = start+u*(end-start)+4*u*(1-u)*[0., .40, 0.]

    def receive(seed, points):
        return _solve(model, seed, model.terminal_to_flange @ model.flange_to_tcp, (
            change.pose(APPROACH, p + [0, 0, TCP_Z_M]) for p in points))

    across = receive(pickup["CLEAR_BENCH"][-1], carry)
    # Seat the tube as the fingers roll outwards. A 1 mm extra wrist descent
    # compensates for the loaded pad travel, within the measured slip budget.
    def place(high, seat, seed):
        return receive(seed, np.linspace(high, seat-[0., 0., .001], 121))

    lower = place(end, receiver_target, across[-1])
    to_cradle = place(source+[0., 0., .1], source, pickup["LIFT"][-1])
    paths = dict(LEAVE_SEAM=leave, OVER_RACK=over, ALIGN_TORCH=align,
                 PARK_TORCH=rack["LIFT_TORCH"][::-1], BACK_OFF=rack["DOCK_TORCH"][::-1],
                 OVER_GRIPPER=rack["TO_TORCH"][::-1], ENGAGE_GRIPPER=rack["CLEAR_GRIPPER"][::-1],
                 EXTRACT=rack["DOCK_GRIPPER"][::-1], RETURN_TO_PIPE=rack["TO_GRIPPER_RACK"][::-1],
                 PICK_APPROACH=pickup["RETRACT_OPEN"][::-1], PICK_LIFT=pickup["LOWER"][::-1],
                 TO_AMR=(pickup["CARRY"][::-1], pickup["CLEAR_BENCH"][::-1]),
                 AMR_LOWER=to_cradle, AMR_CLEAR=to_cradle[::-1],
                 UNLOAD_APPROACH=pickup["APPROACH_OPEN"], UNLOAD_LIFT=pickup["LIFT"],
                 TO_INSPECTION=(pickup["CLEAR_BENCH"], across),
                 INSPECT_LOWER=lower, INSPECT_CLEAR=lower[::-1])
    prev = initial
    for phase, path in paths.items():
        if phase == "UNLOAD_APPROACH":
            prev = path[0]
        for part in (path if isinstance(path, tuple) else (path,)):
            if np.max(abs(part[0]-prev)) > 1e-4:
                raise ValueError(f"arm trajectory break before {phase}")
            prev = part[-1]
    return initial, paths


def command(paths, phase, fraction, previous):
    if phase not in (*EXCHANGE, *PHASES) or not 0 <= fraction <= 1:
        raise ValueError("unknown phase or invalid time")
    q = previous
    if phase == "RETURN_TO_PIPE":
        q, _ = change.command({"TO_GRIPPER_RACK": paths[phase][::-1]}, "TO_GRIPPER_RACK", 1.-fraction)
    elif phase in paths:
        path = paths[phase]
        if isinstance(path, tuple):
            corner = 9/13 if phase == "TO_AMR" else .25
            if fraction < corner:
                path, fraction = path[0], fraction/corner
            else:
                path, fraction = path[1], (fraction-corner)/(1.-corner)
        t = smooth(fraction/.88)*(len(path)-1)
        i = min(int(t), len(path)-2)
        q = path[i]+(path[i+1]-path[i])*(t-i)
    if phase.endswith("_CLOSE"):
        grip = smooth(fraction/.72)
    elif phase.endswith("_OPEN"):
        grip = 1.-smooth(fraction/.72)
    else:
        grip = float(phase.endswith(("_LIFT", "_LOWER")) or phase in ("TO_AMR", "TO_INSPECTION"))
    return q, math.radians(4 + 13*grip)


def check_seats(row, both=False):
    for tool in ("gripper", "torch"):
        if both or row["locks"][tool+"_rack"]:
            for side in ("Front", "Rear"):
                key = tool.title()+"_"+side
                if not -.0005 <= row["seat_gaps_m"].get(key, math.inf) <= .0005:
                    raise ValueError(f"unseated {key}")


def ownership(phase):
    released = phase not in list(EXCHANGE)[:4]
    mounted = phase not in list(EXCHANGE)[:8]
    return dict(torch_flange=not released, torch_rack=released, gripper_rack=not mounted,
                gripper_flange=mounted)


def check_locks(row):
    if row["locks"] != ownership(row["phase"]):
        raise ValueError("tool ownership mismatch")
    check_seats(row)
    for joint, enabled in {**row["locks"], "fk": True}.items():
        if enabled:
            key = joint.replace("_flange", "_mount")
            if not 0 <= row[key+"_error_m"] < .002 or not 0 <= row[key+"_error_rad"] < .02:
                raise ValueError(f"{key} pose mismatch")


def switch(locks, phase, rows, dt):
    from .gripper_mount_test import _local_joint_frame

    old, new, key, prev = {
        "RELEASE_TORCH": ("torch_flange", "torch_rack", "torch_rack", "PARK_TORCH"),
        "LOCK_GRIPPER": ("gripper_rack", "gripper_flange", "gripper_mount", "ENGAGE_GRIPPER")
    }[phase]
    n = math.ceil(.25/dt)
    if len(rows) < n or locks.state() != ownership(prev):
        raise ValueError("insufficient docking evidence")
    for row in rows[-n:]:
        check_seats(row, both=True)
        if (row["phase"] != prev or row["locks"] != ownership(prev)
                or not 0 <= row[key+"_error_m"] < .001 or not 0 <= row[key+"_error_rad"] < .01
                or not math.dist(row["flange_m"], rows[-1]["flange_m"]) < .0002):
            raise ValueError("docking mismatch at "+phase)
    joint = locks.joints[new]
    joint.GetPrim().SetActive(True)
    if new == "torch_rack":
        _local_joint_frame(joint, 0, locks.torch_home, locks.meters)
    if not locks.joints[old].GetJointEnabledAttr().Set(False) or not joint.GetJointEnabledAttr().Set(True):
        raise RuntimeError("failed to switch physical joint")


def build_carrier(stage, material):
    from pxr import Gf, UsdGeom, UsdPhysics
    from .pipe_fixture import BASE_SIZE_M, build_pipe_cradle, PIPE_BASE_XYZ_M, PIPE_DOCK_XY_M
    from .pipe_lift import seated_center
    from .scene_builder import SceneBuilder, SceneConfig

    meters = UsdGeom.GetStageMetersPerUnit(stage)
    root = "/World/Carrier"
    carrier = UsdGeom.Xform.Define(stage, root)
    # Kinematic tensor targets are not written back into USD by PhysX.
    # Drive only a nonphysical visual sibling from the measured tensor pose.
    display = UsdGeom.Xform.Define(stage, root+"Visual")
    scene = SceneBuilder(SceneConfig(root_prim_path=root+"Visual/Mobile"))
    if not scene.add_amr_usd("Mobile", "mir100", (0., 0., 0.)):
        raise RuntimeError("MiR100 visual asset is required")
    deck = scene.get_amr_deck("Mobile", "mir100")
    if deck["centered_radius_m"] < math.hypot(*BASE_SIZE_M[:2])/2:
        raise ValueError("MiR100 load surface too small")
    center = seated_center(deck["height_m"])
    ground = np.array([*PIPE_DOCK_XY_M, 0.])-PIPE_BASE_XYZ_M
    UsdGeom.Xformable(stage.GetPrimAtPath(root+"Visual/Mobile")).AddTranslateOp().Set(
        Gf.Vec3d(*(ground-center))/meters)
    carrier.AddTranslateOp().Set(Gf.Vec3d(*center)/meters)
    carrier.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.))
    UsdPhysics.RigidBodyAPI.Apply(carrier.GetPrim()).CreateKinematicEnabledAttr(True)
    cradle = build_pipe_cradle(stage, root+"/Cradle", (0., 0., 0.), physical=True, material=material)
    UsdGeom.Imageable(stage.GetPrimAtPath(root+"/Cradle")).MakeInvisible()
    visual = build_pipe_cradle(stage, root+"Visual/Cradle", (0., 0., 0.))
    op = display.AddTransformOp()
    op.Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(*center)/meters))

    def show(measured):
        from .robot_model_export import _usd_rigid_matrix
        matrix = measured.copy()
        matrix[:3, 3] /= meters
        op.Set(Gf.Matrix4d(*matrix.T.flatten().tolist()))
        seen = _usd_rigid_matrix(UsdGeom.XformCache(), stage.GetPrimAtPath(visual["root_path"]), meters)
        if not np.allclose(seen, measured, atol=1e-6, rtol=0.):
            raise RuntimeError("carrier display and rigid body disagree")
    return center, deck, cradle, show


def camera(phase, u, center, flange, vehicle):
    # Follow the measured object even as the camera changes from hand to bench views.
    if phase in EXCHANGE:
        if phase in ("LEAVE_SEAM", "OVER_RACK"):
            aim = np.array(flange)+[0., 0., -.13]
            return aim + [.49, 1.12, .45], aim
        aim = np.array([.65, .60, .253])
        if phase == "RETURN_TO_PIPE":
            aim += smooth(u)*np.array([-.49, .05, -.065])
        return aim + [.24-.67*(phase == "RETURN_TO_PIPE")*smooth(u), .92, .35], aim
    if phase == "TRANSPORT":
        return vehicle+[1.44, -2.04, 1.34], vehicle+[0., 0., -.14]
    if phase in ("TO_AMR", "TO_INSPECTION"):
        if phase == "TO_AMR":
            return np.array([-1.61, 2.42, 1.34]), np.array([-.41, .32, .16])
        return np.array([7.45, -6.52, 1.53]), np.array([9.90, -4.75, .21])
    aim = center + [0., 0., .063]
    offset = [-.89, .55, .32]
    if phase.startswith(("INSPECT_", "UNLOAD_")):
        offset = [-.46, -.94, .34]
    if phase == "INSPECT_CLEAR":
        offset = np.array(offset)+smooth(u)*np.array([-.34, -.54, .23])
    return aim+offset, aim


def show_seam_and_lane(stage, block_path, prior, route):
    """Noncolliding weld trace on the free body and guide markings on the floor."""
    from pxr import Gf, UsdGeom
    from .pipe_fixture import PIPE_BASE_XYZ_M
    from .weld_effects import _finish, _points

    meters = UsdGeom.GetStageMetersPerUnit(stage)
    pipe = UsdGeom.Mesh.Get(stage, block_path)
    pipe.CreateDisplayColorAttr([Gf.Vec3f(.058, .26, .33)])
    bead = UsdGeom.Mesh.Define(stage, block_path+"/VisualSeam")
    bead.CreateSubdivisionSchemeAttr("none")
    bead.CreateDoubleSidedAttr(True)
    _finish(bead, (.60, .35, .14), (0., 0., 0.), metal=.63)
    arc = [r for r in prior["samples"] if r["arc"]]
    angles = np.unwrap([r["actual_angle_rad"] for r in arc])
    if (len(angles) < 100 or not abs(np.degrees(angles[-1]-angles[0])-360) < .1
            or not np.max(np.abs(np.diff(angles))) < .05):
        raise ValueError("missing or discontinuous weld bead observations")
    # Re-project the prior surface samples into their local pipe frame.
    sections, faces = [], []
    for row in arc[::4]+[arc[-1]]:
        pose = np.asarray(row["pipe_pose"])
        local = pose[:3, :3].T @ (row["surface_m"]-pose[:3, 3])
        normal = pose[:3, :3].T @ row["normal"]
        height = .00175+.00024*math.cos(len(sections)*2.5)
        u = np.linspace(-1., 1., 7)
        section = (local+(height*(1.-u*u)-.00018)[:, None]*normal
                   +.0036*u[:, None]*np.array([0., 1., 0.]))
        if sections:
            offset = (len(sections)-1)*len(u)
            for i in range(offset, offset+len(u)-1):
                faces.extend([i, i+1, i+1+len(u), i+len(u)])
        sections.append(section/meters)
    _points(bead, np.array(sections))
    bead.CreateFaceVertexCountsAttr([4]*(len(faces)//4))
    bead.CreateFaceVertexIndicesAttr(faces)

    for leg, (a, b) in enumerate(zip(route.waypoints, route.waypoints[1:])):
        start = np.array([*a, .001])-PIPE_BASE_XYZ_M
        delta = np.array([*b, .001])-PIPE_BASE_XYZ_M-start
        direction = delta/np.linalg.norm(delta)
        lateral = np.cross(direction, [0., 0., 1.])
        for i, d in enumerate(np.arange(.10, np.linalg.norm(delta), .56)):
            for j, side in enumerate((-.70, .70)):
                mark = UsdGeom.Cube.Define(stage, f"/World/Lane/L{leg}_{i}_{j}")
                mark.CreateSizeAttr(1.)
                mark.AddTranslateOp().Set(Gf.Vec3d(*(start+direction*d+side*lateral))/meters)
                mark.AddRotateZOp().Set(math.degrees(math.atan2(direction[1], direction[0])))
                mark.AddScaleOp().Set(Gf.Vec3f(.32, .043, .001)/meters)
                mark.CreateDisplayColorAttr([Gf.Vec3f(.92, .53, .08)])
