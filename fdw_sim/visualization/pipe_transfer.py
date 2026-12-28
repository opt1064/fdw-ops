"""Plan and build the stationary west-dock to weld-jig experiment."""
import math

import numpy as np

from fdw_sim.visualization.handoff_reach import _ik
from fdw_sim.visualization.pipe_fixture import (
    PIPE_BASE_XYZ_M, JIG_WORLD_M, WELD_JIG_BASE_SIZE_M, WELD_JIG_HEIGHT_M)
from fdw_sim.visualization.pipe_lift import APPROACH, APPROACH_M, TCP_Z_M
from fdw_sim.visualization.pipe_transfer_evidence import PHASES

# Original input buffer centre, in workshop metres. The jig replaces that marker.
TARGET = np.array(JIG_WORLD_M) - PIPE_BASE_XYZ_M
TRAVEL_Z = TARGET[2] + .120
DURATIONS = dict(zip(PHASES, (4., 1., 4., 3., 4., 9., 1.5, 4., 4., 2., 3.)))


def check_destination(rows):
    """Allow legacy dock reports but never mix legacy and measured jig poses."""
    observed = sum("weld_jig" in row for row in rows)
    if not rows or observed not in (0, len(rows)):
        raise ValueError("incomplete jig observations")
    for row in rows:
        v = np.asarray(row.get("destination_world_m"), dtype=float)
        if v.shape != (3,) or not np.linalg.norm(v-JIG_WORLD_M) <= 1e-6:
            raise ValueError("workshop destination differs from welding jig")
        if "weld_jig" in row:
            jig = row["weld_jig"]
            if not isinstance(jig, dict) or jig.get("physical") is not False:
                raise ValueError("expected a schematic jig observation")
            for k, expected in (("seat_world_m", JIG_WORLD_M), ("axis_world", (0, 1, 0)),
                                ("footprint_m", WELD_JIG_BASE_SIZE_M[:2]),
                                ("bench_top_m", JIG_WORLD_M[2]-WELD_JIG_HEIGHT_M)):
                vector = np.asarray(jig.get(k), dtype=float)
                if vector.shape != np.shape(expected) or not np.linalg.norm(vector-expected) <= 1e-6:
                    raise ValueError(f"workshop weld jig mismatch: {k}")
    return {"destination_count": len(rows), "measured_jig_count": observed}


def build_target(stage, bench, fixture):
    """In this isolated stage, replace only the graphical input marker."""
    from pxr import UsdGeom, UsdPhysics, UsdShade
    from fdw_sim.visualization.pipe_fixture import build_weld_jig

    if not stage.GetRootLayer().anonymous:
        raise ValueError("expected an anonymous experiment")
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
    support = stage.GetPrimAtPath(bench + "/Workbench")
    area = cache.ComputeWorldBound(support).ComputeAlignedRange()
    lo, hi = np.array(area.GetMin()), np.array(area.GetMax())
    meters = fixture["meters_per_unit"]
    marker = stage.GetPrimAtPath(bench + "/InputBuffer")
    marked = cache.ComputeWorldBound(marker).ComputeAlignedRange()
    seat = np.asarray(marked.GetMidpoint())*meters
    seat[2] = hi[2]*meters+WELD_JIG_HEIGHT_M
    if not np.linalg.norm(TARGET-seat) <= 1e-6:
        raise ValueError("jig does not match measured bench and original input location")
    if not stage.RemovePrim(bench + "/InputBuffer"):
        raise RuntimeError("input marker removal failed")
    for name in ("Workbench", "OutputBuffer", "FanucBasePlate"):
        prim = stage.GetPrimAtPath(bench + "/" + name)
        UsdPhysics.CollisionAPI.Apply(prim)
    jig = build_weld_jig(stage, "/World/WeldJig", TARGET, physical=True,
                         material=UsdShade.Material.Get(stage, "/World/TestMaterial"))
    extent = np.asarray(jig["base_size_m"])[:2]/2
    if np.any(TARGET[:2]-extent < lo[:2]*meters) or np.any(TARGET[:2]+extent > hi[:2]*meters):
        raise ValueError("welding jig overhangs bench")
    fixture.update(jig=jig, target_support_paths=jig["support_paths"],
                   target_support_path=jig["root_path"], jig_world_m=JIG_WORLD_M,
                   bench_top_m=float(hi[2]*meters), original_marker_replaced=True,
                   welding_verified=False, clamping_verified=False)


def monitor_environment(stage, mount, fixture):
    """Request reports for arm or finger contacts with static geometry."""
    from pxr import Usd, UsdPhysics, Sdf
    for root in (mount["robot_path"], mount["gripper_root_path"]):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.AddAppliedSchema("PhysxContactReportAPI")
                prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
    fixture["monitor_robot_environment"] = True


def path_points(source):
    """Pipe centre reference, including nominal (no-load) open poses."""
    source = np.asarray(source, dtype=float)
    if source.shape != (3,) or not np.isfinite(source).all():
        raise ValueError("expected a finite source position")
    above = source+[0., 0., APPROACH_M]
    high = TARGET.copy()
    high[2] = TRAVEL_Z
    # The outermost pickup cannot be lifted straight to travel height. Pull
    # inward after clearing the rails and bend the carry away from the base.
    clear = np.array([source[0]+.140, source[1]+.090, TRAVEL_Z])
    u = np.linspace(0., 1., 701)[:, None]
    carry = clear + u*(high-clear) + 4*u*(1.-u)*[0., .130, 0.]
    return dict(LIFT=np.linspace(source, above, 101),
                CLEAR_BENCH=np.linspace(above, clear, 201), CARRY=carry,
                LOWER=np.linspace(high, TARGET, 121), RETRACT_OPEN=np.linspace(TARGET, TARGET+[0,0,APPROACH_M],101))


def plan_transfer(model, source):
    """Solve a continuous sequence, rejecting failed IK or any branch jump."""
    tool = model.terminal_to_flange @ model.flange_to_tcp
    goal = np.eye(4)
    goal[:3,:3] = APPROACH
    # +188 instead of the equivalent -172 lets J1 turn toward the bench
    # continuously without hitting the -190 degree mechanical limit.
    q = np.deg2rad([188, 80, 65, 0, -80, 80])
    previous = None
    paths = {}
    for phase, points in path_points(source).items():
        solutions = []
        for point in points:
            goal[:3, 3] = point + [0., 0., TCP_Z_M]
            q, xyz, angle = _ik(model.joints, model.base_world, tool, model.limits, goal, q)
            if (not np.isfinite(q).all() or not 0 <= xyz <= 1e-6 or not 0 <= angle <= 1e-6
                    or np.any(q < model.limits[:, 0]) or np.any(q > model.limits[:, 1])
                    or (previous is not None and np.max(np.abs(previous-q)) > math.radians(1))):
                raise ValueError(f"invalid or discontinuous IK for {phase} at {point}")
            solutions.append(q)
            previous = q
        paths[phase] = np.array(solutions)
    paths["APPROACH_OPEN"] = paths["LIFT"][::-1]
    return paths


def smooth(x):
    u = max(0., min(float(x), 1.))
    return u*u*(3.-2.*u)


def command(paths, phase, fraction):
    if phase not in PHASES or not 0 <= fraction <= 1:
        raise ValueError("invalid phase or time")
    if phase in paths:
        path = paths[phase]
        t = smooth(fraction / (.90 if phase == "LOWER" else .96)) * (len(path)-1)
        i = min(int(t), len(path)-2)
        q = path[i]+(t-i)*(path[i+1]-path[i])
    elif phase == "HOLD_ABOVE_JIG":
        q = paths["CARRY"][-1]
    elif phase in ("OPEN_RELEASE", "REST_ON_JIG"):
        q = paths["LOWER"][-1]
    else:
        q = paths["LIFT"][0]
    if phase == "CLOSE_CONTACT":
        grip = smooth(fraction/.72)
    elif phase == "OPEN_RELEASE":
        grip = 1.-smooth(fraction/.72)
    else:
        grip = float(phase in ("LIFT","CLEAR_BENCH","CARRY","HOLD_ABOVE_JIG","LOWER"))
    return q, math.radians(4+13*grip)


def camera_view(source, time_s):
    """Move the viewport only. The simulated pipe has no pose animation."""
    start = np.array(source)+[0.,0.,.055]
    end = TARGET+[0.,0.,.060]
    mid = np.array([-.41,.34,.135])
    near = np.array([-.92,.58,.25])
    wide = np.array([-1.45,2.32,1.31])
    # Transition from the cell overview into each close-up at a standstill.
    pickup = smooth(time_s/3.5) - smooth((time_s-9.)/5.)
    place = smooth((time_s-22.)/4.5) - smooth((time_s-36.)/3.5)
    # Keep the elbow in shot as the arm folds close to the base.
    carry = smooth((time_s-12.)/6.) - smooth((time_s-22.)/4.)
    focus = mid + pickup*(start-mid) + place*(end-mid) + [0., 0., .177*carry]
    eye = focus + wide + (pickup+place)*(near-wide)
    return eye, focus
