"""FANUC linear seam trajectory in the measured, stationary pipe frame.

The joint is the pair of sheet edges at local +Z. Local +Y is the long axis.
No rotation is commanded on the workpiece, spindle, or bead. Units: m, rad, s.
"""
import math
import numpy as np

from fdw_sim.visualization import inspection_transfer as outbound
from fdw_sim.visualization.handoff_reach import _pose
from fdw_sim.visualization.pipe_fixture import PIPE_LENGTH_M, PIPE_RADIUS_M
from fdw_sim.visualization.pipe_transfer import TARGET, smooth
from fdw_sim.visualization.tool_change import pose
from fdw_sim.visualization.weld_trace import (
    CLEARANCE, DURATIONS, FLANGE_TCP, GAP_M, PHASES, START_FLANGE,
    TORCH_LENGTH_M, body_pose, observe_tip, profile,
)

HALF = PIPE_LENGTH_M / 2.
START_M, END_M = -HALF, HALF
from seam import configure_seam, joint

# Preserve legacy egress pose at height 122.5 mm above fixture centre, arc off.
_ABOVE = np.array([TARGET[0], TARGET[1], .387])
_RACK_CLEAR = np.array([.675, .60, .387])
_LIFTED_EXIT = TARGET + np.array([0., END_M, PIPE_RADIUS_M + GAP_M + CLEARANCE])
_RACK_TCP = START_FLANGE - [0., 0., TORCH_LENGTH_M]


def workpiece(body=None):
    """Reject an unseated or inverted tube instead of aiming at a fixed world seam."""
    p = pose(np.eye(3), TARGET) if body is None else _pose(body).copy()
    if (math.dist(p[:3, 3], TARGET) > .003 or p[1, 1] < math.cos(math.radians(1.))
            or p[2, 2] < math.cos(math.radians(20.))):
        raise ValueError("longitudinal seam outside planned fixture orientation")
    return p


def seam_frame(body, axial_m, clearance=0.):
    """Return a TCP frame. Its -Z unit vector points toward the butt joint."""
    if not START_M <= axial_m <= END_M or not 0. <= clearance <= CLEARANCE:
        raise ValueError("torch target outside the sheet joint")
    edge = joint()
    return body @ pose(np.eye(3), [edge.x, axial_m, edge.z + GAP_M + clearance])


def alignment(body):
    """Transform the material-fixed seam into the actual seated fixture pose."""
    body = workpiece(body)
    edge = joint()
    a, b = [(body @ [edge.x, y, edge.z, 1.])[:3] for y in (START_M,END_M)]
    if abs(np.linalg.norm(b-a)-PIPE_LENGTH_M) > 1.e-6:
        raise ValueError("invalid seam length")
    return dict(**edge.record(), start_world_m=a.tolist(), end_world_m=b.tolist(),
                normal_world=body[:3, 2].tolist(), grip_roll_deg=math.degrees(math.atan2(body[0,2],body[2,2])),
                torch_gap_m=GAP_M, pose=body.tolist())


def _blend(a, b, fraction):
    # Project the interpolated near-upright basis back onto SO(3). This is
    # used only with the arc off. During welding the material frame stays fixed.
    f = smooth(fraction)
    u, _, vt = np.linalg.svd(a[:3, :3]*(1.-f) + b[:3, :3]*f)
    return pose(u @ vt, a[:3, 3]*(1.-f) + b[:3, 3]*f)


def target(body, phase, x):
    """Geometric interpolation along each motion phase, including rack clearance."""
    if not 0 <= x <= 1:
        raise ValueError('invalid weld progress')
    if phase == 'CLEAR_RACK':
        return pose(np.eye(3), _RACK_TCP + x*(_RACK_CLEAR-_RACK_TCP))
    if phase == 'ABOVE_SEAM':
        if x <= .52:
            return pose(np.eye(3), _RACK_CLEAR + smooth(x/.52)*(_ABOVE-_RACK_CLEAR))
        return _blend(pose(np.eye(3), _ABOVE), seam_frame(body, START_M, CLEARANCE), (x-.52)/.48)
    if phase == 'APPROACH':
        return seam_frame(body, START_M, CLEARANCE*(1.-x))
    if phase == 'PREFLOW':
        return seam_frame(body, START_M)
    if phase == 'WELD':
        return seam_frame(body, START_M + PIPE_LENGTH_M*x)
    if phase == 'POSTFLOW':
        return seam_frame(body, END_M)
    if phase == 'RETRACT':
        # First move 45 mm outward along the material normal. Only then
        # return to the common exit pose, independent of this pipe's roll.
        if x <= .6:
            return seam_frame(body, END_M, .045*smooth(x/.6))
        return _blend(seam_frame(body, END_M, .045), pose(np.eye(3), _LIFTED_EXIT), (x-.6)/.4)
    raise ValueError("unknown longitudinal weld phase")


def plan(model, body=None):
    p = workpiece(body)
    tool = model.terminal_to_flange @ FLANGE_TCP
    q = np.deg2rad([46.124, 54.083, 57.079, 0., -92.996, 223.876])
    paths = {}
    for phase, count in zip(PHASES, (150, 650, 65, 1, 525, 1, 200)):
        goals = (target(p, phase, x) for x in np.linspace(0., 1., count+1))
        path = outbound._solve(model, q, tool, goals)
        paths[phase] = path
        q = path[-1]
    return paths


def command(paths, phase, t):
    """Return the arm vector, zero spindle angle/rate and signed axial target in metres."""
    if phase not in DURATIONS or not 0. <= t <= DURATIONS[phase]+1e-8:
        raise ValueError("invalid longitudinal weld phase/time")
    u = min(1., t / DURATIONS[phase])
    if phase == "WELD":
        progress = x = profile(t)[0]
    else:
        x = u if phase in ("ABOVE_SEAM", "RETRACT") else smooth(u)
        progress = float(phase in ("POSTFLOW", "RETRACT"))
    path = paths[phase]
    f = (len(path)-1)*x
    i = min(int(f), len(path)-2)
    q = path[i] + (f-i)*(path[i+1]-path[i])
    return q, 0., 0., START_M + PIPE_LENGTH_M*progress


def return_plan(model, source, receiver_target, welding):
    """Connect the new exit to the existing rack, gripper and transport paths."""
    # Retain the common transfer planner's validated park-and-pick paths,
    # replacing its original seam exit before dispatching any joint commands.
    _, paths = outbound.plan(model, source, receiver_target)
    initial = welding['RETRACT'][-1]
    tool = model.terminal_to_flange @ FLANGE_TCP
    goals = (pose(np.eye(3), p) for p in np.linspace(_LIFTED_EXIT, _ABOVE, 361))
    leave = outbound._solve(model, initial, tool, goals)
    if (np.max(abs(initial-leave[0])) > 1e-4 or
            np.max(abs(leave[-1]-paths['OVER_RACK'][0])) > 1e-4):
        raise ValueError("longitudinal exit disconnected from torch rack")
    paths['LEAVE_SEAM'] = leave
    return initial, paths


def camera_view(t):
    """See the full long edge from the open side of the jig, with +Y to screen right."""
    u = smooth((t-1.)/7.)
    aim = (1.-u)*np.array([.56, .60, .29]) + u*(TARGET + [0., 0., .088])
    offset = (1.-u)*np.array([.48, 1.1, .55]) + u*np.array([-.69, .14, .43])
    return aim+offset, aim
