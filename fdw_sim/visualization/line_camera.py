"""Read the live bench camera while the transferred pipe rests in its V seats.

Only the visual seam and encoder rotate, with physics paused. The encoder
identifies the commanded view in the rendered pixels, independent of the
simulated weld condition. No pipe transforms or physics APIs are written.
"""
import hashlib
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from fdw_sim.cells.inspection.bead_vision import N, STEP_DEG, measure, summarize
from .bead_camera import SIZE, _index_band
from .robot_model_export import _usd_rigid_matrix


def _calibrate(frame, pose, focal_px, camera):
    pose = np.asarray(pose, float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0., 0., 0., 1.])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or not np.linalg.det(pose[:3, :3]) > .99999
            or np.linalg.norm(pose[:3, 1]-frame[:3, 0]) > .002):
        raise ValueError("expected a seated pipe with +Y pointing to camera right")
    ray = frame[:3, 3]-pose[:3, 3]
    view = frame[:3, :3].T @ -ray
    local = pose[:3, :3].T @ ray
    return dict(size_px=SIZE, focal_px=focal_px, center_camera_m=view.tolist(),
                axis_angle_deg=math.degrees(math.atan2(local[0], local[2])),
                camera_to_scene=frame.tolist(), camera_path=camera,
                focal_length_mm=65., measured_pipe_pose_m=pose.tolist())


def _prepare(stage, pipe_path, camera):
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    pipe = UsdGeom.Mesh.Get(stage, pipe_path)
    seam = UsdGeom.Xform.Get(stage, pipe_path + "/VisualSeam")
    cam = UsdGeom.Camera.Get(stage, camera)
    if not pipe or not cam or not seam or seam.GetOrderedXformOps():
        raise ValueError("expected the bench camera and original local pipe seam")
    cam.GetFocalLengthAttr().Set(65.)
    cam.GetHorizontalApertureAttr().Set(20.955)
    cam.GetVerticalApertureAttr().Set(20.955*SIZE[1]/SIZE[0])
    # Keep the original physics-purpose material binding and collision mesh.
    color = (.025, .19, .26)
    pipe.CreateDisplayColorAttr().Set([Gf.Vec3f(*color)])
    mat = UsdShade.Material.Define(stage, pipe_path + "/LineFinish")
    shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.32)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.47)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(pipe.GetPrim()).Bind(mat)

    rotation = seam.AddRotateYOp(UsdGeom.XformOp.PrecisionDouble)
    rotation.Set(0.)
    root = pipe_path + "/VisualSeam/Encoder"
    encoder = UsdGeom.Xform.Define(stage, root)
    offset = encoder.AddRotateYOp(UsdGeom.XformOp.PrecisionDouble)
    offset.Set(0.)
    # The original inspection encoder is modelled in metres.
    encoder.AddScaleOp().Set(Gf.Vec3f(1./meters))
    _index_band(stage, root, 0.)
    visibility = encoder.CreateVisibilityAttr()
    visibility.Set("invisible")
    return rotation, offset, visibility


@contextmanager
def _inspection_lights(stage):
    """Reduce overhead glare for the calibrated inspection exposure only."""
    from pxr import UsdLux
    changes = []
    try:
        for prim in stage.Traverse():
            if prim.IsA(UsdLux.DistantLight):
                intensity = UsdLux.DistantLight(prim).GetIntensityAttr()
                changes.append((intensity, intensity.Get()))
                intensity.Set(0.)
        yield
    finally:
        for intensity, value in changes:
            intensity.Set(value)


class LineCamera:
    """Preallocate the RGB channel before binding physics views."""

    def __init__(self, stage, pipe_path, camera_path="/World/InspectionBench/Head/Camera"):
        import carb
        import omni.replicator.core as rep
        import omni.timeline
        self.stage = stage
        self.rep = rep
        self.timeline = omni.timeline.get_timeline_interface()
        rep.orchestrator.set_capture_on_play(False)
        self.pipe_path, self.camera = str(pipe_path), str(camera_path)
        self.calibration = None
        self.rotation, self.offset, self.visibility = _prepare(stage, self.pipe_path, self.camera)
        settings = carb.settings.get_settings()
        settings.set("/rtx/post/motionblur/enabled", False)
        settings.set("/rtx/post/motionblur/exposureFraction", 0.)
        settings.set("/rtx/post/aa/op", 0)
        settings.set("/omni/replicator/captureMotionBlur", False)
        self.product = rep.create.render_product(self.camera, SIZE, name="LineScan")
        self.rgb = rep.annotators.get("rgb")
        self.rgb.attach(self.product)
        self._enable(False)

    def _enable(self, active):
        texture = getattr(self.product, "hydra_texture", None)
        if texture is not None:
            texture.set_updates_enabled(active)

    def close(self):
        self.rgb.detach()
        self.product.destroy()

    def _exposure(self, app):
        if not app.is_running():
            raise RuntimeError("interrupted inspection")
        # Request a render explicitly. With the timeline paused, app.update
        # alone does not execute the Replicator graph in headless Isaac.
        if self.timeline.is_playing():
            raise RuntimeError("camera requires paused manual physics")
        previous = self.timeline.get_current_time()
        self.rep.orchestrator.step(rt_subframes=1, delta_time=0., wait_for_render=True)
        if self.timeline.is_playing() or abs(self.timeline.get_current_time()-previous) > 1e-8:
            raise RuntimeError("camera advanced the physics timeline")
        data = self.rgb.get_data()
        if not isinstance(data, np.ndarray):
            raise ValueError(f"expected camera array, got {type(data)}")
        if data.size == 0:
            return None
        if data.shape not in ((540, 960, 3), (540, 960, 4)) or data.dtype != np.uint8:
            raise ValueError(f"bad sensor format {data.shape} {data.dtype}")
        return data[:, :, :3].copy()

    def calibration_at(self, pose):
        """Verify the live pose against the rendered body before sampling."""
        from pxr import UsdGeom
        meters = UsdGeom.GetStageMetersPerUnit(self.stage)
        cam = UsdGeom.Camera.Get(self.stage, self.camera)
        cache = UsdGeom.XformCache()
        frame = _usd_rigid_matrix(cache, cam.GetPrim(), meters)
        actual = _usd_rigid_matrix(cache, self.stage.GetPrimAtPath(self.pipe_path), meters)
        if not np.allclose(actual, pose, atol=.0001, rtol=0):
            raise ValueError("rendered pose differs from the measured pipe")
        focal_px = cam.GetFocalLengthAttr().Get()/cam.GetHorizontalApertureAttr().Get()*SIZE[0]
        return _calibrate(frame, pose, focal_px, self.camera)

    def scan(self, app, pose, part_id, directory, on_frame=None):
        """Measure 180 sectors and the return to zero, then restore the seam."""
        self.calibration = self.calibration_at(pose)
        directory = Path(directory)
        for name in ("sensor", "strips"):
            (directory/name).mkdir(parents=True)
        self.offset.Set(self.calibration["axis_angle_deg"])
        self.visibility.Set("inherited")
        try:
            self._enable(True)
            with _inspection_lights(self.stage):
                for _ in range(6):
                    self._exposure(app)
                for result in self.sample_steps(app, part_id, directory, on_frame):
                    if result is not None:
                        return result
                raise RuntimeError("inspection ended before closure")
        finally:
            self.rotation.Set(0.)
            self.visibility.Set("invisible")
            self._enable(False)

    def sample_steps(self, app, part_id, directory, on_frame, *, spin_correction=None):
        """One optical sector per iteration. Only closure yields a decision input."""
        from PIL import Image
        rows = []
        discarded = 0
        for k in range(N + 1):
            correction = spin_correction() if spin_correction is not None else 0.
            self.rotation.Set(k * STEP_DEG + correction)
            reason = "missing RGB"
            for retry in range(8):
                rgb = self._exposure(app)
                if rgb is None:
                    continue
                try:
                    row = measure(rgb, self.calibration)
                except ValueError as exc:
                    reason = str(exc)
                    continue
                if row["sector"] == k % N:
                    break
                if row["sector"] != k-1:
                    raise ValueError(f"unexpected optical index {row['sector']} at {k}")
                reason = "previous sector still visible"
            else:
                if rgb is not None:
                    Image.fromarray(rgb).save(directory/f"failed_{k:05d}.png")
                raise ValueError(f"inspection sector {k}: {reason}")
            discarded += retry
            if k == N:
                if row["gap"] != rows[0]["gap"]:
                    raise ValueError("inconsistent optical closure")
                Image.fromarray(rgb).save(directory/"closure.png", compress_level=1)
                break
            row.update(image_index=k, command_deg=k * STEP_DEG, retries=retry,
                       rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
            y = row["sample_y_px"]
            Image.fromarray(rgb[y-3:y+4]).save(directory/"strips"/f"{k:05d}.png")
            Image.fromarray(rgb).save(directory/"sensor"/f"{k:05d}.png", compress_level=1)
            rows.append(row)
            if on_frame is not None:
                on_frame(k, rgb, row.copy())
            if len(rows) % 45 == 0:
                print(f"[LINE] RGB {part_id} {len(rows)*STEP_DEG:.0f} deg", flush=True)
            yield None
        yield dict(part_id=part_id, observations=rows, closure_sector=row["sector"],
                   closure_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                   discarded_exposures=discarded, pipe_path=self.pipe_path,
                   visual_seam_rotation=True, physical_rotation_verified=False,
                   **summarize(rows))


def replay_scan(scan, calibration, directory, *, strips=False):
    """Re-measure the stored exposures of one pipe, including optical closure."""
    from PIL import Image
    directory = Path(directory)

    def read(path, *, digest):
        with Image.open(path) as image:
            raw = np.asarray(image)
        if hashlib.sha256(raw.tobytes()).hexdigest() != digest:
            raise ValueError(f"RGB digest mismatch at {path}")
        return raw

    if len(scan["observations"]) != N:
        raise ValueError("incomplete camera evidence")
    rows = []
    for k, saved in enumerate(scan["observations"]):
        if saved["image_index"] != k or saved["command_deg"] != k * STEP_DEG:
            raise ValueError(f"unexpected image order at sector {k}")
        name = f"{k:05d}.png"
        if strips:
            with Image.open(directory/"strips"/name) as image:
                raw = np.asarray(image)
            y = saved["sample_y_px"]
            if raw.shape != (7, 960, 3) or raw.dtype != np.uint8 or not 3 <= y < 537:
                raise ValueError(f"invalid camera strip at sector {k}")
            rgb = np.zeros((540, 960, 3), dtype=np.uint8)
            rgb[y-3:y+4] = raw
        else:
            rgb = read(directory/"sensor"/name, digest=saved["rgb_sha256"])
        row = measure(rgb, calibration)
        if any(saved[key] != value for key, value in row.items()):
            raise ValueError(f"inconsistent camera measurement at sector {k}")
        rows.append(row)
    result = summarize(rows)
    if any(scan[key] != value for key, value in result.items()):
        raise ValueError("inconsistent scan summary")
    closure = measure(read(directory/"closure.png", digest=scan["closure_sha256"]), calibration)
    if closure["sector"] != 0 or scan["closure_sector"] != 0 or closure["gap"] != rows[0]["gap"]:
        raise ValueError("inconsistent optical closure")
    return dict(part_id=scan["part_id"], **result)
