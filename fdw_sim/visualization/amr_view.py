"""Vehicle-following camera and time-aligned transport observations."""
from pathlib import Path
import json
import math

from fdw_sim.visualization.transfer_view import TransferCapture


def vehicle_snapshot(amrs, focus, t):
    rows = []
    for amr in amrs:
        x, y = map(float, amr.position)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("invalid vehicle position")
        rows.append(dict(amr_id=amr.amr_id, xy_m=[x, y], phase=amr.phase,
                         part_id=amr.payload_part_id, destination=amr.target_cell,
                         transfer=amr.transfer_command_id,
                         parking_error_m=math.dist((x, y), amr.parking_position),
                         footprint_radius_m=amr.footprint_radius))
    match = [r for r in rows if r["amr_id"] == focus]
    if len(match) != 1:
        raise ValueError(f"expected a unique vehicle {focus}")
    return dict(sim_time_sec=t, focus=focus, center_xy_m=match[0]["xy_m"], vehicles=rows)


class VehicleView:
    """Stay below the crane bridge and keep a constant heading during vehicle turns."""
    def __init__(self, sim, focus, directory=None):
        from omni.kit.viewport.utility import get_active_viewport
        from pxr import Gf, UsdGeom

        self.focus, self.amrs, self.Gf = focus, sim.material_cell.amrs, Gf
        stage = sim.visualizer.scene._stage
        self.meters = UsdGeom.GetStageMetersPerUnit(stage)
        self.floor = sim.visualizer._amr_current_world_pos(self.amrs[0])[2]
        camera = UsdGeom.Camera.Define(stage, "/World/FDW/VehicleCamera")
        camera.CreateFocalLengthAttr(18.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.03 / self.meters, 100 / self.meters))
        self.pose = camera.AddTransformOp()
        self.frames, self.error = [], None
        self._aim(vehicle_snapshot(self.amrs, focus, 0.))
        viewport = get_active_viewport()
        if viewport is None:
            raise RuntimeError("vehicle camera needs an active viewport")
        viewport.camera_path = camera.GetPath()
        self.capture = TransferCapture(viewport, directory, sim._dt, fps=6) if directory else None
        sim.add_step_hook(self.tick)

    def _aim(self, snap):
        Gf = self.Gf
        x, y = snap["center_xy_m"]
        target = Gf.Vec3d(x, y + .22, self.floor + .29) / self.meters
        eye = Gf.Vec3d(x - .65, y - 1.65, self.floor + 2.40) / self.meters
        self.pose.Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())

    def tick(self, dt, t):
        if self.error:
            return
        try:
            snap = vehicle_snapshot(self.amrs, self.focus, t + dt)
            self._aim(snap)
            if self.capture:
                self.capture.tick()
                if self.capture.steps % self.capture.stride == 0:
                    self.frames.append(snap)
        except Exception as exc:
            self.error = str(exc)
            raise

    def finish(self, app):
        if self.error:
            raise RuntimeError(self.error)
        if self.capture:
            report = self.capture.finish(app)
            report.update(focus=self.focus, frames=self.frames, physical_contact_verified=False)
            path = Path(report["directory"]).with_suffix(".json")
            path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            print(f"[AMR VIEW] saved: {path}", flush=True)
            if not report["complete"] or report["expected"] != len(self.frames):
                raise RuntimeError("incomplete AMR recording")
