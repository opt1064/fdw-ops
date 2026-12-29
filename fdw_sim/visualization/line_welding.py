"""Arc feedback and a progressive optical seam on the line's original dynamic pipe.

The FANUC, tool, pipe centre and pipe axis use live PhysX feedback. The V seats
and clamps hold the pipe still. Only the graphics of the seam and scale turn,
so a full lap here validates a prescribed rotary process, not a powered chuck.
"""
import math

import numpy as np

from . import weld_trace as trace
from .bead_specimen import _GAPS, _mesh
from .mounted_arm_motion_test import _rotation
from .pipe_fixture import PIPE_RADIUS_M
from .weld_effects import WeldEffects, _points
from .weld_evidence import evaluate_weld, gate_arc


def clock_parked_torch(stage, model, locks):
    """Clock the axially symmetric body and its two joints *before* physics.

    See weld_trace.start_mounted for the near-identity writeback issue. In
    this cell the torch starts parked on the rack, with the gripper mounted.
    """
    from pxr import Gf, UsdGeom
    from .gripper_mount_test import _local_joint_frame

    body = UsdGeom.Xformable(stage.GetPrimAtPath(locks.rack["torch_path"]))
    if (not stage.GetRootLayer().anonymous or locks.state() != dict(
            gripper_flange=True, gripper_rack=False, torch_rack=True, torch_flange=False)
            or len(body.GetOrderedXformOps()) != 1):
        raise ValueError("expected a fresh parked torch and mounted gripper")
    clock = _rotation("Z", math.pi/2.)
    locks.flange_to_torch = locks.flange_to_torch @ clock
    locks.torch_home = locks.torch_home @ clock
    body.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(math.sqrt(.5), Gf.Vec3d(0., 0., math.sqrt(.5))))
    UsdGeom.Xformable(stage.GetPrimAtPath(locks.rack["tcp_path"])).AddRotateZOp().Set(-90.)
    _local_joint_frame(locks.joints["torch_rack"], 0, locks.torch_home, locks.meters)
    wrist = locks.joints["torch_flange"]
    wrist.GetPrim().SetActive(True)
    _local_joint_frame(wrist, 0, model.terminal_to_flange @ locks.flange_to_torch, locks.meters)
    wrist.GetPrim().SetActive(False)


class _Arc(WeldEffects):
    def _deposit(self, *args, **kwargs):
        # Deposit directly on the pipe's visual sleeve, never a world copy.
        pass


def _material_frame(body, spin):
    """Preserve measured pipe tilt and origin, with optical zero at the crown."""
    if not math.isfinite(spin) or math.dist(body[:3, 3], trace.TARGET) > .002:
        raise ValueError("invalid spindle command or pipe outside jig")
    if body[1, 1] < math.cos(math.radians(1.)):
        raise ValueError("unexpected physical pipe axis")
    angle = spin-math.atan2(body[0, 2], body[2, 2])
    return body @ _rotation("Y", angle), angle


def _profile(gap_deg):
    """Half-degree sections with the same crown and test gaps as bead_specimen."""
    case = next((k for k, (_, width) in _GAPS.items() if gap_deg == width), None)
    if case is None:
        raise ValueError("unknown optical weld condition")
    center, width = _GAPS[case]
    angle = trace.START+np.arange(720)*math.tau/720
    normals = np.stack([np.sin(angle), np.zeros_like(angle), np.cos(angle)], axis=1)
    u = np.linspace(-1., 1., 9)
    ripple = np.cos(120*angle[:, None]+1.4*u**2)
    radius = PIPE_RADIUS_M+(.00175+.00015*ripple)*(1.-u**2)-.00018
    points = normals[:, None, :]*radius[:, :, None]
    points[:, :, 1] += .0036*u
    # Leave absent sectors unconnected, so the camera observes real geometry.
    present = abs((np.degrees(angle)+.25-center+180.) % 360.-180.) >= width/2.
    i = np.flatnonzero(present)[:, None]*len(u)+np.arange(len(u)-1)
    j = (i+len(u)) % (len(angle)*len(u))
    faces = np.stack([i, j, j+1, i+1], axis=-1).ravel().tolist()
    return angle, points, faces


class LineWeld:
    def __init__(self, stage, fixture, dt, gap_deg=0., *, fx=None):
        from pxr import Gf, UsdGeom, UsdPhysics

        self.rows = []
        self.dt = dt
        self.meters = UsdGeom.GetStageMetersPerUnit(stage)
        self.gap_deg = float(gap_deg)
        self.angles, self.profile, faces = _profile(self.gap_deg)
        self.count = 0
        self.last = None
        self.pipe_path = fixture["block_path"]
        body = UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(self.pipe_path))
        root = self.pipe_path+"/VisualSeam"
        if (not body or body.GetKinematicEnabledAttr().Get() or fixture.get("pipe_attachment")
                or stage.GetPrimAtPath(root)):
            raise ValueError("expected the original dynamic pipe without a seam")
        self.fx = _Arc(stage, dt) if fx is None else fx
        UsdGeom.Xform.Define(stage, root)
        sleeve = UsdGeom.Xform.Define(stage, root+"/Sleeve")
        self.turn = sleeve.AddRotateYOp(UsdGeom.XformOp.PrecisionDouble)
        self.turn.Set(0.)
        self.points = self.profile.copy()
        # Undeposited sections are recessed inside the 3 mm pipe wall.
        self.points[:, :, ::2] *= .95
        path = root+"/Sleeve/Bead"
        self._make_bead(stage, path, faces)
        ticks = root+"/Sleeve/Scale"
        self.scale_visibility = UsdGeom.Xform.Define(stage, ticks).CreateVisibilityAttr("invisible")
        for i in range(24):
            mark = ticks+f"/Tick{i}"
            UsdGeom.Xform.Define(stage, mark).AddRotateYOp().Set(15.*i)
            shape = UsdGeom.Cube.Define(stage, mark+"/Stripe")
            shape.CreateSizeAttr(1.)
            shape.AddTranslateOp().Set(Gf.Vec3d(0., .056, PIPE_RADIUS_M+.0002)/self.meters)
            shape.AddScaleOp().Set(Gf.Vec3f(.002, .023 if i % 6 == 0 else .010, .0005)/self.meters)
            color = (1., .42, .013) if i % 6 == 0 else (.84, .9, .94)
            shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    def _make_bead(self, stage, path, faces):
        from pxr import UsdGeom
        _mesh(stage, path, self.meters, self.points, faces,
              (.79, .26, .035), (.12, .028, .002), .28, .42)
        self.bead = UsdGeom.Mesh.Get(stage, path)
        self.bead.CreateVisibilityAttr("invisible")

    def _write_bead(self, stop):
        _points(self.bead, self.points/self.meters)

    def _deposit(self, row, frame):
        # At each angular crossing, interpolate the measured surface's axial
        # coordinate. The cylinder radius and bead shape are simulated inputs.
        angle = row["actual_angle_rad"]
        angle += math.tau*round((row["desired_angle_rad"]-angle)/math.tau)
        axial = float(frame[:3, 1] @ (row["surface_m"]-frame[:3, 3]))
        if self.last is None:
            self.last = angle, axial
            self.bead.GetVisibilityAttr().Set("inherited")
        stop = int(np.searchsorted(self.angles, angle, side="right"))
        if stop > self.count:
            prev, y = self.last
            patch = slice(self.count, stop)
            vals = np.interp(self.angles[patch], [prev, angle], [y, axial])
            self.points[patch] = self.profile[patch]
            self.points[patch, :, 1] += vals[:, None]
            self._write_bead(stop)
            self.count = stop
        self.last = angle, axial

    def update(self, phase, angle, material, model, q, locks, pipe, torch):
        """Call after each PhysX step using the two angles from trace.command."""
        body = trace.body_pose(pipe.get_transforms()[0], self.meters)
        tool = trace.body_pose(torch.get_transforms()[0], self.meters)
        frame, sleeve = _material_frame(body, angle)
        row = trace.observe_tip(model, q, locks.observe(model, q), tool)
        row.update(phase=phase, time_s=(len(self.rows)+1)*self.dt, q_rad=np.asarray(q).tolist(),
                   pipe_pose=frame.tolist(), body_pose=body.tolist(), fixture_rad=float(angle),
                   sleeve_rad=sleeve, desired_angle_rad=float(material))
        self.turn.Set(math.degrees(sleeve))
        if not self.rows:
            self.scale_visibility.Set("inherited")
        if phase == "WELD":
            row.update(gate_arc(row))
            self._deposit(row, frame)
            self.fx.update(row["tcp_m"], row["surface_m"], row["normal"], frame, True)
        else:
            self.fx.update(None, None, None, frame, False)
        row["arc"] = self.fx.active
        self.rows.append(row)
        return row

    def finish(self):
        result = evaluate_weld(self.rows, self.dt)
        if result["errors"] or self.fx.active or self.count != len(self.angles):
            raise ValueError(f"incomplete line weld ({self.count} sections): {result['errors']}")
        self.scale_visibility.Set("invisible")
        result.update(pipe_path=self.pipe_path, synthetic_gap_deg=self.gap_deg,
                      bead_sections=self.count, physical_rotation_verified=False,
                      prescribed_optical_rotation=True, pipe_pose_writes_during_test=False,
                      pose_fields={"body_pose": "PhysX pipe", "pipe_pose": "optical sleeve"},
                      max_fk_tcp_error_m=max(r["fk_tcp_error_m"] for r in self.rows),
                      max_display_error_m=max(r["display_error_m"] for r in self.rows))
        return result
