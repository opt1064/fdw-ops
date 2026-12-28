"""Independent jig hold and automatic tool change trial, in FANUC base coordinates."""
import math

import numpy as np

from .handoff_reach import _ik
from .pipe_lift import APPROACH, APPROACH_M, TCP_Z_M
from .pipe_transfer import smooth, TARGET
from .tool_change_evidence import PHASES


GRIPPER = np.array([.545, .600, .330])
TORCH = np.array([.785, .600, .330])
DOWN = np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])
DURATIONS = dict(zip(PHASES, (3., 1.5, 6., 3., 1.5, 2., 3., 2.5, 1.5, 2., 2.)))
SWITCH = {"RELEASE_GRIPPER": ("gripper_flange", "gripper_rack", "gripper_rack"),
          "LOCK_TORCH": ("torch_rack", "torch_flange", "torch_mount")}


def pose(rotation, xyz):
    frame = np.eye(4)
    frame[:3, :3], frame[:3, 3] = rotation, xyz
    return frame


def plan(model):
    """Follow a vertical escape, traverse above the collar, then dock axially."""
    start = TARGET + [0., 0., APPROACH_M+TCP_Z_M+model.flange_to_tcp[0, 3]]
    q = np.deg2rad([89.12, 16.72, -6.29, 0, -66.99, 180.88])
    above = GRIPPER + [0, 0, .205]
    lift = start.copy()
    lift[2] = above[2]
    routes = {"TO_GRIPPER_RACK": [lift, above], "DOCK_GRIPPER": [GRIPPER],
              "CLEAR_GRIPPER": [GRIPPER+[0, 0, .110]], "TO_TORCH": [TORCH+[0, 0, .110]],
              "DOCK_TORCH": [TORCH], "LIFT_TORCH": [TORCH+[0, 0, .100]]}
    paths = {}
    for phase in PHASES:
        points = [start]
        for end in routes.get(phase, []):
            n = math.ceil(np.linalg.norm(end-start)/.002)
            points.extend(np.linspace(start, end, n+1)[1:])
            start = end
        solutions = []
        for point in points:
            new, xyz, angle = _ik(model.joints, model.base_world, model.terminal_to_flange,
                                  model.limits, pose(DOWN, point), q)
            if (not np.isfinite(new).all() or not 0 <= xyz <= 1e-6 or not 0 <= angle <= 1e-6
                    or np.any(new < model.limits[:, 0]) or np.any(new > model.limits[:, 1])
                    or np.max(np.abs(new-q)) > math.radians(1)):
                raise ValueError(f"invalid IK or branch change at {phase}, {point}")
            solutions.append(new)
            q = new
        paths[phase] = np.array(solutions)
    return paths


def command(paths, phase, fraction):
    if phase not in PHASES or not 0 <= fraction <= 1:
        raise ValueError("invalid phase or fraction")
    clamp = smooth((fraction-.2)/.65) if phase == "CLAMP_CLOSE" else 1.
    path = paths[phase]
    # Stop before changing direction at the top of the vertical escape.
    if phase == "TO_GRIPPER_RACK":
        corner = len(path)-1-math.ceil(np.linalg.norm(GRIPPER[:2]-TARGET[:2])/.002)
        if fraction <= .32:
            path, fraction = path[:corner+1], fraction/.32
        else:
            path, fraction = path[corner:], (fraction-.32)/.68
    elif phase.startswith("DOCK_"):
        fraction /= .8
    u = (len(path)-1)*smooth(fraction)
    i = math.floor(u)
    return path[i]+(path[min(i+1, len(path)-1)]-path[i])*(u-i), clamp


def validate_transfer(report, initial):
    """Accept only a matching released pipe and a clear wrist from the preceding trial."""
    if (report["status"] != "PASSED_SIMULATED_PIPE_TRANSFER" or report["errors"] != []
            or report["simulated_stationary_transfer_verified"] is not True
            or report["jig_support_before_open"] is not True or report["passed_phases"] != 11
            or not all(math.isclose(report[k], v, abs_tol=1e-6) for k, v in
                       (("mass_kg", .25), ("radius_m", .0525), ("length_m", .525)))):
        raise ValueError("expected a successful standard test pipe transfer")
    last = report["samples"][-1]
    center = np.asarray(last["center_m"], float)
    q = np.asarray(last["q_rad"], float)
    if (last["phase"] != "RETRACT_OPEN" or center.shape != (3,) or q.shape != (6,)
            or not np.allclose(center, report["final_center_m"], atol=1e-6)
            or not np.allclose(TARGET, report["target_m"], atol=1e-6)
            or not np.linalg.norm(center-TARGET) < .002 or not np.max(abs(q-initial)) < .005
            or not abs(last["finger_rad"]-math.radians(4)) < .01):
        raise ValueError("pipe seat or open retract pose does not match tool change")
    return q, center


def gate_dock(rows, phase, dt):
    """Check both sides of the docking interface before moving its constraint."""
    _, _, key = SWITCH[phase]
    n = math.ceil(.25/dt)
    prev = PHASES[PHASES.index(phase)-1]
    window = rows[-n:]
    expected = dict(gripper_flange=phase == "RELEASE_GRIPPER", gripper_rack=phase == "LOCK_TORCH",
                    torch_flange=False, torch_rack=True)
    if len(window) < n or any(r["phase"] != prev or r["locks"] != expected for r in window):
        raise ValueError("missing stable pre-switch ownership")
    for row in window:
        if (not 0 <= row[key+"_error_m"] < .001 or not 0 <= row[key+"_error_rad"] < .01
                or not np.linalg.norm(np.subtract(row["flange_m"], window[-1]["flange_m"])) < .0002):
            raise ValueError(f"wrist not settled at {phase}")


def camera_view(t):
    # Follow the hand from the clamp faces to the two tool stations.
    a, b = smooth((t-3.5)/4.), smooth((t-8.)/4.5)
    c = smooth((t-17.)/4.)
    eye = np.array([-.32, 1.19, .49]) + a*np.array([.85, .79, .30])
    aim = np.array([.16, .65, .125]) + a*np.array([.21, -.02, .17])
    eye += b*np.array([.29, -.47, -.31]) + c*np.array([.51, -.05, .16])
    aim += b*np.array([.20, -.03, -.05]) + c*np.array([.15, 0., .025])
    return eye, aim


class ToolLocks:
    """Interchangeable external PhysX constraints between distinct articulations."""
    def __init__(self, stage, mount, model, rack):
        from pxr import UsdGeom, UsdPhysics
        from .gripper_mount_test import _local_joint_frame

        self.stage = stage
        self.mount = mount
        self.rack = rack
        self.meters = UsdGeom.GetStageMetersPerUnit(stage)
        self.flange_to_torch = pose(DOWN.T, np.zeros(3))
        self.gripper_home = pose(APPROACH, GRIPPER)
        self.torch_home = pose(np.eye(3), TORCH)
        grip = UsdPhysics.FixedJoint.Get(stage, mount["mount_joint_path"])
        grip.CreateExcludeFromArticulationAttr(True)
        for path in mount["removed_gripper_articulation_roots"]:
            UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(path))
        self.joints = {"gripper_flange": grip}
        for name, body, frame, wrist in (
                ("gripper_rack", mount["gripper_base_path"], self.gripper_home, False),
                ("torch_rack", rack["torch_path"], self.torch_home, False),
                ("torch_flange", rack["torch_path"], model.terminal_to_flange @ self.flange_to_torch, True)):
            joint = UsdPhysics.FixedJoint.Define(stage, "/World/Lock_"+name)
            if wrist:
                joint.CreateBody0Rel().SetTargets([mount["terminal_body_path"]])
            joint.CreateBody1Rel().SetTargets([body])
            _local_joint_frame(joint, 0, frame, self.meters)
            _local_joint_frame(joint, 1, np.eye(4), self.meters)
            joint.CreateExcludeFromArticulationAttr(True)
            joint.CreateCollisionEnabledAttr(False)
            joint.CreateJointEnabledAttr(name == "torch_rack")
            self.joints[name] = joint
            if name != "torch_rack":
                joint.GetPrim().SetActive(False)

    def state(self):
        return {k: j.GetPrim().IsActive() and j.GetJointEnabledAttr().Get() for k, j in self.joints.items()}

    def switch(self, phase, rows, dt):
        from .tool_change_evidence import require_clamp, require_seats
        require_clamp(rows, TARGET, dt)
        gate_dock(rows, phase, dt)
        for row in rows[-math.ceil(.25/dt):]:
            require_seats(row, both=True)
        old, new, _ = SWITCH[phase]
        if self.state() != rows[-1]["locks"]:
            raise ValueError("lock state changed before handoff")
        # No simulation step, pose write or kinematic override between these edits.
        self.joints[new].GetPrim().SetActive(True)
        if not self.joints[old].GetJointEnabledAttr().Set(False):
            raise RuntimeError("release failed")
        if not self.joints[new].GetJointEnabledAttr().Set(True):
            raise RuntimeError("lock failed")

    def observe(self, model, q, clamps=None):
        from pxr import UsdGeom
        from .robot_model_export import _usd_rigid_matrix
        from .lula_model_validation import _pose_error

        cache = UsdGeom.XformCache()

        def read(path):
            return _usd_rigid_matrix(cache, self.stage.GetPrimAtPath(path), self.meters)

        flange = read(self.mount["flange_path"])
        grip = read(self.mount["gripper_base_path"])
        torch = read(self.rack["torch_path"])
        tcp = read(self.rack["tcp_path"])
        row = dict(locks=self.state(), flange_m=flange[:3, 3].tolist(), gripper_xyz_m=grip[:3, 3].tolist(),
                   torch_xyz_m=torch[:3, 3].tolist(), torch_tcp_m=tcp[:3, 3].tolist(),
                   torch_rise_m=float(torch[2, 3]-TORCH[2]))
        if clamps is not None:
            delta = np.array([read(p)[:3, 3] for p in clamps["body_paths"]])-clamps["open_centers_m"]
            row["clamp_stroke_m"] = np.sum(delta*clamps["inward_axes"], axis=1).tolist()
        for key, actual, expected in (
                ("fk", flange, model.predict(q)[0]),
                ("gripper_mount", grip, flange @ self.mount["desired_flange_to_base_matrix_m"]),
                ("gripper_rack", grip, self.gripper_home),
                ("torch_mount", torch, flange @ self.flange_to_torch),
                ("torch_rack", torch, self.torch_home)):
            err = _pose_error(actual, expected)
            row[key+"_error_m"] = err["position_error_m"]
            row[key+"_error_rad"] = err["orientation_error_rad"]
        return row


class RackContacts:
    """Admit only each collar on its own two seats. Forward other reports unchanged."""
    def __init__(self, rack, pipe_contact):
        self.pipe_contact = pipe_contact
        self.pairs = {}
        self.torch = rack["torch_path"]+"/"
        for tool in ("Gripper", "Torch"):
            rim = rack[tool.lower()+"_collar_path"]+"/Rim"
            for side in ("Front", "Rear"):
                seat = f"{rack['rack_path']}/{tool}/{side}/Seat"
                self.pairs[frozenset((rim, seat))] = tool+"_"+side
        self.begin_step()

    def begin_step(self):
        self.pipe_contact.begin_step()
        self.gaps = {}

    def callback(self, headers, data):
        pipe = self.pipe_contact
        try:
            rest = []
            for h in headers:
                if int(h.stage_id) != pipe.stage_id or h.type == pipe.lost_event or not h.num_contact_data:
                    continue
                pair = frozenset(str(pipe.decode(v)) for v in (h.collider0, h.collider1))
                name = self.pairs.get(pair)
                if name is None:
                    if any(p.startswith(self.torch) for p in pair):
                        raise ValueError(f"unexpected torch contact {sorted(pair)}")
                    rest.append(h)
                    continue
                for i in range(int(h.contact_data_offset), int(h.contact_data_offset+h.num_contact_data)):
                    gap = float(data[i].separation)*pipe.fixture["meters_per_unit"]
                    if not math.isfinite(gap) or gap < -.0005:
                        raise ValueError(f"invalid or penetrating seat {name}, {gap} m")
                    self.gaps[name] = min(gap, self.gaps.get(name, gap))
            pipe.callback(rest, data)
        except Exception as exc:
            pipe.error = f"{type(exc).__name__}: {exc}"
