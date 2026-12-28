"""Plan the FANUC arm and spindle in the same pipe coordinate convention."""
import math
import numpy as np

from .handoff_reach import _ik
from .pipe_fixture import PIPE_RADIUS_M
from .pipe_transfer import TARGET, smooth
from .tool_change import DOWN, TORCH, pose
from .tool_rack import TORCH_LENGTH_M
from .weld_evidence import PHASES, GAP_M

DURATIONS = dict(zip(PHASES, (4., 6., 2.5, 1., 20., 1., 3.)))
START = -math.radians(36.)
SWING = math.radians(72.)
SPIN = SWING - math.tau
# Tool +Z points back from the wire. FANUC flange +X points down the torch.
FLANGE_TCP = pose(DOWN.T, [TORCH_LENGTH_M, 0., 0.])
START_FLANGE = TORCH + [0., 0., .100]
CLEARANCE = .065


def radial_frame(angle, clearance=0.):
    c, s = math.cos(angle), math.sin(angle)
    turn = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    return pose(turn, TARGET+turn[:, 2]*(PIPE_RADIUS_M+GAP_M+clearance))


def profile(seconds):
    """Trapezoidal speed, rounded into and out of the moving arc."""
    duration, ramp = DURATIONS["WELD"], .6
    t = min(max(seconds, 0.), duration)
    v = 1./(duration-ramp)
    if t < ramp:
        return .5*v*t*t/ramp, v*t/ramp
    if t > duration-ramp:
        return 1.-.5*v*(duration-t)**2/ramp, v*(duration-t)/ramp
    return v*(t-.5*ramp), v


def _targets(phase, x):
    # Exit the rack through its open slot before crossing over the gripper.
    # A straight vertical move at the outer station exceeds arm reach.
    start = START_FLANGE - [0., 0., TORCH_LENGTH_M]
    high = np.array([.675, .60, .387])
    above = np.array([TARGET[0], TARGET[1], .387])
    if phase == "CLEAR_RACK":
        return pose(np.eye(3), start+(high-start)*x)
    if phase == "ABOVE_SEAM":
        if x <= .52:
            return pose(np.eye(3), high+(above-high)*smooth(x/.52))
        u = smooth((x-.52)/.48)
        radius = (above[2]-TARGET[2])*(1-u)+(PIPE_RADIUS_M+GAP_M+CLEARANCE)*u
        return radial_frame(START*u, radius-PIPE_RADIUS_M-GAP_M)
    if phase == "APPROACH":
        return radial_frame(START, CLEARANCE*(1.-x))
    if phase == "PREFLOW":
        return radial_frame(START)
    if phase == "WELD":
        return radial_frame(START+SWING*x)
    if phase == "POSTFLOW":
        return radial_frame(START+SWING)
    if phase == "RETRACT":
        return radial_frame(START+SWING, CLEARANCE*x)
    raise ValueError("unknown phase")


def plan(model):
    q = np.deg2rad([46.124, 54.083, 57.079, 0., -92.996, 223.876])
    tool = model.terminal_to_flange @ FLANGE_TCP
    paths = {}
    for phase, count in zip(PHASES, (150, 620, 65, 1, 360, 1, 65)):
        branch = []
        for x in np.linspace(0., 1., count+1):
            goal = _targets(phase, x)
            new, distance, rotation = _ik(model.joints, model.base_world, tool, model.limits, goal, q)
            if (not np.isfinite(new).all() or not 0 <= distance <= 1.e-6 or not 0 <= rotation <= 1.e-6
                    or np.max(abs(new-q)) > math.radians(1.) or np.any(new < model.limits[:, 0])
                    or np.any(new > model.limits[:, 1])):
                raise ValueError(f"IK or joint discontinuity {phase} at {x}")
            q = new
            branch.append(q)
        paths[phase] = np.array(branch)
    return paths


def command(paths, phase, t):
    if not 0. <= t <= DURATIONS[phase]+1.e-8:
        raise ValueError("invalid phase time")
    u = t/DURATIONS[phase]
    if phase == "WELD":
        x, rate = profile(t)
        progress = x
    else:
        x = u if phase == "ABOVE_SEAM" else smooth(u)
        progress, rate = float(phase in ("POSTFLOW", "RETRACT")), 0.
    path = paths[phase]
    f = (len(path)-1)*x
    i = min(int(f), len(path)-2)
    return (path[i]+(f-i)*(path[i+1]-path[i]), progress*SPIN, rate*SPIN, START+math.tau*progress)


def validate_change(p, expected):
    if (p["status"] != "PASSED_SIMULATED_TOOL_CHANGE" or p["errors"] != []
            or p["simulated_tool_change_verified"] is not True or p["simulated_clamp_verified"] is not True
            or p["passed_phases"] != 11 or not math.isclose(p["rack"]["torch_length_m"], TORCH_LENGTH_M)
            or not math.isclose(p["fixture"]["mass_kg"], .25)
            or not np.allclose(p["target_m"], TARGET, atol=1e-6)):
        raise ValueError("incompatible tool change result")
    last = p["samples"][-1]
    q = np.array(last["q_rad"], dtype=float)
    if (last["phase"] != "VERIFY_TORCH" or q.shape != (6,) or not np.max(abs(expected-q)) < .005
            or last["locks"] != dict(gripper_rack=True, gripper_flange=False, torch_flange=True, torch_rack=False)
            or not np.linalg.norm(np.subtract(last["torch_tcp_m"], START_FLANGE-[0., 0., TORCH_LENGTH_M])) < .001
            or not np.linalg.norm(np.subtract(last["center_m"], TARGET)) < .002):
        raise ValueError("missing parked gripper, lifted torch or seated tube")
    return q


def camera_view(t):
    """Establish the cell, then move around the joint while the spindle turns."""
    a = smooth((t-1.)/3.8)
    b = smooth((t-5.6)/5.8)
    c = smooth((t-14.)/19.)
    d = smooth((t-34.)/3.)
    aim = TARGET + [.54*(1.-a)+.10*(a-b), -.03*(1.-a), .24-.171*b+.04*d]
    offset = np.array([.41, 1.16, .37])*(1.-a)+np.array([-.40, 1.53, .80])*(a-b)
    # Keep the torch axis oblique to the sight line, even at both ends.
    offset += np.array([-.175+.35*c, .382, .135])*b+np.array([.37, .11, .26])*d
    return aim+offset, aim


def start_mounted(stage, model, locks, q, *, expected_flange=START_FLANGE):
    """Initialize only before physics starts. The parked gripper remains on the rack."""
    from pxr import Gf, UsdGeom
    # The PhysX -> USD rotation writeback quantizes very small rotations near
    # the identity. Clock the axisymmetric torch body by 90 degrees about its
    # own axis so it never crosses that singularity. The wire frame is unchanged.
    from .gripper_mount_test import _local_joint_frame
    clocking = pose([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], [0., 0., 0.])
    locks.flange_to_torch = locks.flange_to_torch @ clocking
    expected = model.predict(q)[0] @ locks.flange_to_torch
    prim = stage.GetPrimAtPath(locks.rack["torch_path"])
    if not stage.GetRootLayer().anonymous or not np.allclose(expected[:3, 3], expected_flange, atol=.001):
        raise ValueError("invalid initial torch pose")
    matrix = expected.copy()
    matrix[:3, 3] /= locks.meters
    x = UsdGeom.Xformable(prim)
    translation, = x.GetOrderedXformOps()
    translation.Set(Gf.Vec3d(*matrix[:3, 3]))
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Matrix3d(*matrix[:3, :3].T.flatten().tolist()).ExtractRotation().GetQuat())
    for name, joint in locks.joints.items():
        use = name in ("gripper_rack", "torch_flange")
        joint.GetPrim().SetActive(True)
        joint.GetJointEnabledAttr().Set(use)
        if not use:
            joint.GetPrim().SetActive(False)
    _local_joint_frame(locks.joints["torch_flange"], 0,
                       model.terminal_to_flange @ locks.flange_to_torch, locks.meters)
    UsdGeom.Xformable(stage.GetPrimAtPath(locks.rack["tcp_path"])).AddRotateZOp().Set(-90.)


def body_pose(transform, meters):
    """PhysX tensor order is xyz + xyzw. Use measured poses for TCP and coverage."""
    a = np.asarray(transform, dtype=float)
    if a.shape != (7,) or not np.isfinite(a).all() or abs(np.linalg.norm(a[3:])-1.) > 1.e-5:
        raise ValueError("invalid tensor transform")
    x, y, z, w = a[3:] / np.linalg.norm(a[3:])
    rotation = [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]
    return pose(rotation, a[:3]*meters)


def observe_tip(arm_model, q, observed, torch_pose):
    """Compare dynamic tool, USD wire end and FK prediction independently."""
    if observed["locks"] != dict(gripper_rack=True, gripper_flange=False, torch_flange=True, torch_rack=False):
        raise RuntimeError("invalid tool lock state")
    for key in ("fk", "gripper_rack", "torch_mount"):
        if not 0 <= observed[key+"_error_m"] < .002 or not 0 <= observed[key+"_error_rad"] < .02:
            raise RuntimeError(f"tool or flange mismatch {key}")
    direction = -torch_pose[:3, 2]
    tip = torch_pose[:3, 3]+direction*TORCH_LENGTH_M
    fk = arm_model.predict(q)[0] @ FLANGE_TCP
    view_err = np.linalg.norm(tip-observed["torch_tcp_m"])
    fk_err = np.linalg.norm(tip-fk[:3, 3])
    if not view_err < .0001 or not fk_err < .001 or not np.linalg.norm(direction+fk[:3, 2]) < .01:
        raise RuntimeError(f"inconsistent TCP feedback: {view_err=} {fk_err=} {direction=}")
    return dict(tcp_m=tip.tolist(), direction=direction.tolist(), fk_tcp_m=fk[:3, 3].tolist(),
                mount_error_m=observed["torch_mount_error_m"], mount_error_rad=observed["torch_mount_error_rad"],
                display_error_m=float(view_err), fk_tcp_error_m=float(fk_err))
