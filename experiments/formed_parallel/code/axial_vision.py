"""Longitudinal weld appearance and full-length RGB inspection.

All seam geometry is fixed in the original dynamic workpiece frame. The
simulated defects remove actual quads from the display, never pixels
from a rendered image. No optical sleeve, spindle or body pose writeback.
"""
import hashlib
import math
from pathlib import Path

import numpy as np

from fdw_sim.cells.inspection.bead_disposition import run_disposition
from fdw_sim.cells.inspection.sort_release import RACK_BY_VERDICT
from fdw_sim.visualization.bead_specimen import _mesh
from fdw_sim.visualization.line_camera import LineCamera, SIZE, _inspection_lights
from fdw_sim.visualization.line_welding import _Arc
from fdw_sim.visualization.pipe_fixture import PIPE_LENGTH_M
from seam import joint
from fdw_sim.visualization.weld_effects import _points

# Fault injection in the visible geometry only. The inspector measures pixels.
GAPS_MM = {"TUBE_01": 22, "TUBE_02": 0, "TUBE_03": 65}
LENGTH_MM = round(1000*PIPE_LENGTH_M)
SAMPLE_TICKS = (1, 901, 1801, 2701, 3600)
FOCAL_MM = 31.


def _faces(mask, count):
    i = np.flatnonzero(mask)[:, None]*count + np.arange(count-1)
    return np.stack([i, i+1, i+1+count, i+count], axis=-1).ravel().tolist()


def _joint(stage, root, meters):
    """The measured open shell already has both physical edges. No false root overlay."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    pipe = stage.GetPrimAtPath(root.rsplit("/", 1)[0])
    # Match the sheet's turquoise finish without changing physics-purpose
    # material bindings, original rigid body, collision geometry or roll.
    mat = UsdShade.Material.Define(stage, root+"Finish")
    shader = UsdShade.Shader.Define(stage, root+"Finish/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.13, .62, .76))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.32)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.47)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(pipe).Bind(mat)
    UsdGeom.Xform.Define(stage, root)


def _profile():
    y = np.linspace(-PIPE_LENGTH_M/2, PIPE_LENGTH_M/2, LENGTH_MM+1)[:, None]
    u = np.linspace(-1., 1., 9)
    edge = joint()
    x = edge.x + (.5*edge.width+.0022)*u
    ripple = np.cos(2*math.pi*y/.0035+1.4*u*u)
    z = edge.bead_base(x)+(.00175+.00015*ripple)*(1.-u*u)-.00010
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


class _Pass:
    """Reveal bead only up to the most recent measured axial TCP position."""

    def __init__(self, stage, pipe, gap, fx, repair=False):
        from pxr import UsdGeom
        self.pipe_path = pipe
        self.gap, self.repair, self.fx = gap, repair, fx
        self.meters = UsdGeom.GetStageMetersPerUnit(stage)
        root = pipe+"/AxialJoint"
        if not repair:
            _joint(stage, root, self.meters)
        if type(gap) is not int or gap < 0 or gap > 120 or repair and not gap:
            raise ValueError("invalid synthetic longitudinal gap in mm")
        missing = np.zeros(LENGTH_MM, bool)
        start = LENGTH_MM//3-gap//2
        missing[start:start+gap] = True
        self.mask = missing if repair else ~missing
        self.profile = _profile()
        self.points = self.profile.copy()
        # Future sections collapse onto the current front, with zero area.
        self.points[:, :, 1] = -PIPE_LENGTH_M/2
        path = root+("/Repair" if repair else "/Bead")
        _mesh(stage, path, self.meters, self.points, _faces(self.mask, 9),
              (.94, .21, .022), (.24, .042, .002), .24, .44)
        self.bead = UsdGeom.Mesh.Get(stage, path)
        self.visible = self.bead.CreateVisibilityAttr("invisible")
        self.stop = 0
        self.last = None
        self.finished = False

    def update(self, body, tip, surface, normal, enabled):
        if self.finished:
            raise ValueError("pass already finished")
        body = np.asarray(body, float)
        if enabled:
            local = body[:3, :3].T @ (np.asarray(surface)-body[:3, 3])
            y = float(local[1])
            if (not np.allclose(local[[0, 2]], [joint().x, joint().z], atol=.00001)
                    or not np.allclose(body[:3, 2], normal, atol=.00001)
                    or not abs(y) <= PIPE_LENGTH_M/2+.001
                    or self.last is None and abs(y+PIPE_LENGTH_M/2) > .001
                    or self.last is not None and not -.000051 <= y-self.last <= .001001):
                raise ValueError("invalid axial weld surface or interrupted motion")
            self.last = y
            stop = round((y+PIPE_LENGTH_M/2)*1000)
            if y >= PIPE_LENGTH_M/2-.001:
                stop = LENGTH_MM
            if stop > self.stop:
                self.points[self.stop:stop+1] = self.profile[self.stop:stop+1]
                self.points[stop+1:] = self.profile[stop]
                _points(self.bead, self.points/self.meters)
                self.visible.Set("inherited")
                self.stop = stop
        self.fx.update(tip, surface, normal, body, enabled)

    def finish(self):
        if self.stop != LENGTH_MM or not self.finished and self.fx.active:
            raise ValueError("incomplete axial weld or arc still on")
        self.finished = True
        return dict(pipe_path=self.pipe_path, synthetic_gap_mm=0 if self.repair else self.gap,
                    retained_original_bead=self.repair, bead_sections=int(self.mask.sum()),
                    bead_total_sections=LENGTH_MM if self.repair else int(self.mask.sum()))



def _project(calibration):
    frame = np.array(calibration["camera_to_scene"], float)
    pose = np.array(calibration["measured_pipe_pose_m"], float)
    if abs(calibration["axis_angle_deg"]) >= 81.:
        raise ValueError("axial joint is hidden at this roll angle")
    # One location per millimetre, measured relative to the two physical ends.
    y = (np.arange(LENGTH_MM)+.5-LENGTH_MM/2)/1000.
    local = np.asarray(calibration["joint_midpoint_local_m"], float)
    if local.shape != (3,) or not np.isfinite(local).all() or not .048 < local[2] < .060:
        raise ValueError("invalid workpiece registration")
    line = pose[:3, 3]+pose[:3,:3]@(local+[0.,0.,.001])+y[:, None]*pose[:3, 1]
    camera = (line-frame[:3, 3]) @ frame[:3, :3]
    uv = ((np.asarray(SIZE)-1)/2 + np.array([1., -1.])*calibration["focal_px"]
          *camera[:, :2]/-camera[:, 2:])
    if (not np.isfinite(uv).all() or np.any(camera[:, 2] >= -.01)
            or np.any(uv < 24) or np.any(uv > np.asarray(SIZE)-25)
            or np.min(np.diff(uv[:, 0])) < 1.):
        raise ValueError("axial joint clipped or insufficient optical resolution")
    return np.rint(uv).astype(int).T


def _runs(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return boundaries.reshape(-1, 2)


def measure(rgb, calibration):
    """Estimate missing copper from actual pixels, with no part ID or gap input."""
    if rgb.shape != (SIZE[1], SIZE[0], 3) or rgb.dtype != np.uint8:
        raise ValueError("expected full-resolution RGB bytes")
    x, y = _project(calibration)
    band = rgb[y[:, None]+np.arange(-4, 5), x[:, None]].astype(int)
    r, g, b = band.transpose(2, 0, 1)
    copper = (r > 80) & (r > 1.16*g) & (g > 1.15*b) & (r-b > 38)
    # The turquoise wall must be visible just beneath the ridge. A missing
    # frame, occluder or background must not turn into a legitimate grade.
    below = rgb[y[:, None]+np.arange(10, 20), x[:, None]].astype(int)
    r, g, b = below.transpose(2, 0, 1)
    wall = ((b-r > 14) & (g-r > 12)).any(axis=1)
    missing = ~copper.any(axis=1)
    if wall.mean() < .94 or missing.mean() > .40:
        raise ValueError(f"unusable axial image: wall={wall.mean():.3f}, missing={missing.mean():.3f}")
    # Suppress isolated one-bin raster dropouts, retain all resolved gaps.
    runs = _runs(missing)
    resolved = runs[np.diff(runs, axis=1)[:, 0] > 1]
    return dict(gap_mm=int(np.diff(resolved, axis=1).sum()),
                missing_intervals_mm=resolved.tolist(), wall_samples=int(wall.sum()),
                detected_copper_samples=int((~missing).sum()),
                sample_begin_px=[int(x[0]), int(y[0])], sample_end_px=[int(x[-1]), int(y[-1])])


def summarize(rows):
    if [row["tick"] for row in rows] != list(SAMPLE_TICKS):
        raise ValueError("incomplete inspection series")
    gaps = [row["gap_mm"] for row in rows]
    if (any(type(g) is not int or g < 0 or g > LENGTH_MM for g in gaps)
            or max(gaps)-min(gaps) > 4):
        raise ValueError("inconsistent axial gap measurements")
    gap = int(np.median(gaps))
    # Prescribed demo score, not a claim about weld strength or conformance.
    return dict(valid=True, gap_mm=gap, score=max(0., 1.-gap/100.),
                measured_length_mm=LENGTH_MM, sample_ticks=list(SAMPLE_TICKS))


def decision(scan, part_id):
    """Use the existing inspection cell and routing permission gate."""
    if (scan.get("part_id") != part_id or scan.get("valid") is not True
            or type(scan.get("attempt")) is not int or scan["attempt"] not in (1, 2)
            or not scan.get("pipe_path")
            or any(row["part_id"] != part_id or row["pipe_path"] != scan["pipe_path"]
                   or row["attempt"] != scan["attempt"] for row in scan["observations"])
            or any(scan.get(k) != v for k, v in summarize(scan["observations"]).items())):
        raise ValueError("inspection identity, validity or measurement mismatch")
    batch = run_disposition([scan])
    result, = batch["results"]
    if result["part_id"] != part_id or not result["valid"]:
        raise ValueError("invalid disposition")
    rack = RACK_BY_VERDICT[result["verdict"]]
    if result["release_eligible"] != (rack == "SHIPPING"):
        raise ValueError("output permission mismatch")
    return dict(**result, rack=rack, quarantine_events=batch["quarantine_events"],
                attempt=scan["attempt"], pipe_path=scan["pipe_path"])


class _Camera(LineCamera):
    """Leave the real bench head in place and widen its field to both pipe ends."""

    def __init__(self, stage, camera_path):
        import carb
        import omni.replicator.core as rep
        import omni.timeline
        from pxr import UsdGeom

        self.stage, self.camera = stage, str(camera_path)
        cam = UsdGeom.Camera.Get(stage, self.camera)
        if not cam:
            raise ValueError("missing inspection head")
        cam.GetFocalLengthAttr().Set(FOCAL_MM)
        cam.GetHorizontalApertureAttr().Set(20.955)
        cam.GetVerticalApertureAttr().Set(20.955*SIZE[1]/SIZE[0])
        self.calibration = None
        self.rep = rep
        self.timeline = omni.timeline.get_timeline_interface()
        rep.orchestrator.set_capture_on_play(False)
        settings = carb.settings.get_settings()
        settings.set("/rtx/post/motionblur/enabled", False)
        settings.set("/rtx/post/motionblur/exposureFraction", 0.)
        settings.set("/rtx/post/aa/op", 0)
        settings.set("/omni/replicator/captureMotionBlur", False)
        self.product = rep.create.render_product(self.camera, SIZE, name="AxialScan")
        self.rgb = rep.annotators.get("rgb")
        self.rgb.attach(self.product)
        self._enable(False)

    def calibration_at(self, pose):
        cal = super().calibration_at(pose)
        cal.update(focal_length_mm=FOCAL_MM, **joint().record())
        return cal

    def capture(self, app, pose, path, first):
        from PIL import Image
        current = self.calibration_at(pose)
        if first:
            self.calibration = current
        if any(not np.allclose(current[key], self.calibration[key], atol=1e-7, rtol=0.)
               for key in ("camera_to_scene", "focal_px")):
            raise ValueError("inspection optics changed")
        with _inspection_lights(self.stage):
            for _ in range(6 if first else 2):
                self._exposure(app)
            rgb = self._exposure(app)
        if rgb is None:
            raise ValueError("missing RGB data")
        Image.fromarray(rgb).save(path, compress_level=1)
        return rgb, current


class AxialVision:
    """Preallocate one arc, one stationary sensor and material-fixed USD meshes."""

    def __init__(self, stage, fixtures_by_id, dt, gap_by_id,
                 camera_path="/World/InspectionBench/Head/Camera"):
        from pxr import UsdPhysics

        paths = {key: str(f["block_path"]) for key, f in fixtures_by_id.items()}
        if (not paths or paths.keys() != gap_by_id.keys() or len(set(paths.values())) != len(paths)
                or not math.isclose(dt, 1./120., abs_tol=1e-12, rel_tol=0.)):
            raise ValueError("expected one dynamic pipe per part and a 120 Hz clock")
        self.welds, self.repairs = {}, {}
        fx = _Arc(stage, dt)
        for key, path in paths.items():
            body = UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(path))
            if (not body or body.GetKinematicEnabledAttr().Get()
                    or fixtures_by_id[key].get("pipe_attachment")
                    or stage.GetPrimAtPath(path+"/AxialJoint")):
                raise ValueError("expected the original dynamic pipe without a seam")
            if fixtures_by_id[key]["profile_sha256"] != joint().profile_sha256:
                raise ValueError("inspection expected the original registered mesh")
            gap = gap_by_id[key]
            self.welds[key] = _Pass(stage, path, gap, fx)
            if gap:
                self.repairs[key] = _Pass(stage, path, gap, fx, repair=True)
        self.camera = _Camera(stage, camera_path)
        self.active = self.reader = None
        self.orders, self.pending = {}, {}

    @property
    def calibration(self):
        return self.camera.calibration

    def _complete(self):
        key, weld = self.active
        weld.finish()
        self.pending[key] = weld
        self.active = None

    def start(self, part_id, repair=None):
        if self.active is not None:
            self._complete()
        if part_id in self.pending or part_id not in self.welds:
            raise ValueError("unknown part or still pending inspection")
        weld = self.welds[part_id]
        if repair is not None:
            expected = self.orders.get(part_id)
            if (not expected or expected["verdict"] != "REWORK" or expected["attempt"] != 1
                    or expected["pipe_path"] != weld.pipe_path or not isinstance(repair, dict)
                    or any(repair.get(k) != v for k, v in expected.items())
                    or part_id not in self.repairs or self.repairs[part_id].finished):
                raise ValueError("repair requires that pipe's previous measured REWORK")
            weld = self.repairs[part_id]
        elif part_id in self.orders or weld.finished:
            raise ValueError("part has already been welded")
        self.active = part_id, weld
        return weld

    def scan_tick(self, app, pose, part_id, directory, tick, on_frame=None):
        """Acquire five full frames during the unchanged 30 s parallel slot."""
        directory = Path(directory)
        pose = np.asarray(pose, float)
        cam = self.camera
        if self.reader is None:
            if tick != 1:
                raise ValueError("inspection must begin at tick one")
            if self.active is not None and self.active[0] == part_id:
                self._complete()
            if part_id not in self.pending:
                raise ValueError("no completed weld to inspect")
            cam.pipe_path = self.pending[part_id].pipe_path
            (directory/"sensor").mkdir(parents=True)
            self.reader = part_id, directory
            self.tick, self.rows = 0, []
            self.initial = pose.copy()
            self.max_center = self.max_axis = 0.
            cam._enable(True)
        if (self.reader != (part_id, directory) or type(tick) is not int or tick != self.tick+1
                or pose.shape != (4, 4) or not np.isfinite(pose).all()):
            raise ValueError("inspection identity, tick or pose discontinuity")
        self.tick = tick
        self.max_center = max(self.max_center, math.dist(pose[:3, 3], self.initial[:3, 3]))
        self.max_axis = max(self.max_axis, math.dist(pose[:3, 1], self.initial[:3, 1]))
        if self.max_center > .00005 or self.max_axis > .001:
            raise ValueError("inspection drift outside bench calibration")
        if tick not in SAMPLE_TICKS:
            return None
        index = len(self.rows)
        attempt = 2 if self.pending[part_id].repair else 1
        path = directory/"sensor"/f"{index:05d}.png"
        rgb, cal = cam.capture(app, pose, path, index == 0)
        row = dict(part_id=part_id, pipe_path=cam.pipe_path, attempt=attempt, tick=tick,
                   image_index=index, rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                   calibration=cal, **measure(rgb, cal))
        self.rows.append(row)
        if on_frame:
            on_frame(index, rgb, row.copy())
        print(f"[AXIAL] {part_id} #{attempt} RGB {tick} gap={row['gap_mm']} mm", flush=True)
        if tick != SAMPLE_TICKS[-1]:
            return None
        scan = dict(part_id=part_id, pipe_path=cam.pipe_path, attempt=attempt,
                    observations=self.rows, max_center_drift_m=self.max_center,
                    max_axis_drift_rad=2*math.asin(.5*self.max_axis),
                    visual_seam_rotation=False, **summarize(self.rows))
        order = decision(scan, part_id)
        self.orders[part_id] = {k: order[k] for k in
                                ("part_id", "attempt", "pipe_path", "verdict", "valid", "score", "rack", "release_eligible")}
        del self.pending[part_id]
        self.reader = None
        cam._enable(False)
        return scan

    def close(self):
        self.camera._enable(False)
        self.camera.close()


def replay_scan(scan, directory):
    """Verify pixel digests and repeat the measurement from the recorded PNGs."""
    from PIL import Image

    for i, row in enumerate(scan["observations"]):
        path = Path(directory)/"sensor"/f"{i:05d}.png"
        with Image.open(path) as image:
            rgb = np.asarray(image)
        if i != row["image_index"] or hashlib.sha256(rgb.tobytes()).hexdigest() != row["rgb_sha256"]:
            raise ValueError("inspection RGB digest mismatch")
        if any(row.get(k) != v for k, v in measure(rgb, row["calibration"]).items()):
            raise ValueError("axial RGB measurement mismatch")
    return decision(scan, scan["part_id"])
