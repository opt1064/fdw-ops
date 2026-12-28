"""Transfer camera and optional recording of the actual simulation viewport."""
import math

import numpy as np


def _finished_png(path):
    """A queued capture may already exist on disk but still lack its final chunk."""
    try:
        with path.open("rb") as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                return False
            stream.seek(-12, 2)
            return stream.read() == b"\0\0\0\0IEND\xaeB\x60\x82"
    except OSError:
        return False


def frame_transfer(stage, fixture):
    """Look from the fingertip side so the wrist does not obscure the pedestals."""
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, UsdGeom

    start = np.asarray(fixture["initial_object_world_matrix_m"])[:3, 3]
    end = np.asarray(fixture["transfer"]["target_object_world_matrix_m"])[:3, 3]
    meters = fixture["meters_per_unit"]
    center = ((start + end) / 2 + [-.050, 0., .025]) / meters
    eye = center + np.array([.43, -.32, .235]) / meters
    matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*center), Gf.Vec3d(0, 0, 1))
    path = "/World/GripperTest/TransferCamera"
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateFocalLengthAttr(28.)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01/meters, 100/meters))
    camera.AddTransformOp().Set(matrix.GetInverse())
    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("transfer viewport unavailable")
    viewport.camera_path = path
    return viewport


class TransferCapture:
    """Sample the viewport at a divisor of the physics rate, without extra physics steps."""
    def __init__(self, viewport, directory, dt, *, fps=12):
        from omni.kit.viewport.utility import capture_viewport_to_file

        if not (math.isfinite(fps) and math.isfinite(dt) and fps > 0 and dt > 0):
            raise ValueError("expected positive recording rate and simulation step")
        self.fps = fps
        self.stride = round(1 / (fps * dt))
        if not math.isclose(self.stride * dt, 1/fps):
            raise ValueError(f"expected a multiple of {fps} Hz for recording")
        self.viewport = viewport
        self.directory = directory.resolve()
        self.directory.mkdir()
        self.capture = capture_viewport_to_file
        self.steps = self.count = 0
        self.error = None

    def tick(self):
        self.steps += 1
        if self.steps % self.stride or self.error:
            return
        try:
            path = self.directory / f"{self.count:05d}.png"
            self.capture(self.viewport, str(path))
            self.count += 1
        except Exception as exc:
            self.error = str(exc)

    def finish(self, app):
        # Only flush queued images after the physical trial has stopped.
        expected = self.steps // self.stride
        missing = set(range(self.count))
        for attempt in range(11):
            missing = {i for i in missing if not _finished_png(self.directory / f"{i:05d}.png")}
            if not missing or attempt == 10 or not app.is_running():
                break
            app.update()
        saved = self.count - len(missing)
        return {"directory": str(self.directory), "fps": self.fps, "saved": saved,
                "expected": expected, "error": self.error, "missing_or_incomplete": sorted(missing),
                "complete": not self.error and saved == self.count == expected > 0}
