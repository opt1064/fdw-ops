"""One bench camera sampling a seated pipe while the line keeps stepping."""
import math
from pathlib import Path

import numpy as np

from .line_camera import N, _inspection_lights
from .multi_vision import MultiVision
from .production_line import decision


SCAN_SEC = 30.
SCAN_TICKS = 3600
SAMPLE_TICKS = (*range(1, SCAN_TICKS, SCAN_TICKS//N), SCAN_TICKS)


class _Scan:
    """The visible encoder and bead turn together. The rigid pipe stays free."""

    def __init__(self, camera, app, part_id, directory, pose):
        self.cam, self.part_id, self.directory = camera, part_id, directory
        self.tick = 0
        self.ticks = []
        self.max_center = self.max_axis = self.max_roll = self.roll = 0.
        self.on_frame = None
        camera.calibration = camera.calibration_at(pose)
        self.start = np.array(pose, float)
        for name in ("sensor", "strips"):
            (directory/name).mkdir(parents=True)
        camera.offset.Set(camera.calibration["axis_angle_deg"])
        self.sectors = camera.sample_steps(app, part_id, directory, self._notify,
                                           spin_correction=lambda: self.roll)
        camera.visibility.Set("inherited")
        # Keep this render product alive for the entire sweep. Toggling it
        # for every sector creates hundreds of Kit viewport handles.
        camera._enable(True)

    def _notify(self, index, rgb, observation):
        if self.on_frame:
            self.on_frame(index, rgb, observation)

    def close(self):
        self.sectors.close()
        self.cam.rotation.Set(0.)
        self.cam.visibility.Set("invisible")
        self.cam._enable(False)

    def advance(self, app, pose, part_id, directory, tick, on_frame):
        if (self.part_id != part_id or self.directory != directory
                or type(tick) is not int or tick != self.tick+1 or tick > SCAN_TICKS):
            raise ValueError("inspection identity or tick discontinuity")
        self.tick = tick
        pose = np.asarray(pose, float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("invalid pipe pose during inspection")
        distance = math.dist(pose[:3, 3], self.start[:3, 3])
        axis = math.dist(pose[:3, 1], self.start[:3, 1])
        if distance > .00005 or axis > .001:
            raise ValueError("inspection drift outside fixed image calibration")
        self.max_center = max(self.max_center, distance)
        self.max_axis = max(self.max_axis, 2.*math.asin(.5*axis))
        if tick != SAMPLE_TICKS[len(self.ticks)]:
            return None

        cam = self.cam
        current = cam.calibration_at(pose)
        for key in ("camera_to_scene", "focal_px"):
            if not np.allclose(cam.calibration[key], current[key], atol=1.e-7, rtol=0.):
                raise ValueError("inspection camera moved")
        # Register encoder zero to the measured spin at each capture so that
        # 2-degree indexing remains relative to the same material coordinates.
        self.roll = math.remainder(current["axis_angle_deg"]-cam.calibration["axis_angle_deg"], 360.)
        if abs(self.roll) > .5:
            raise ValueError("excessive inspection roll")
        self.max_roll = max(self.max_roll, abs(self.roll))
        self.on_frame = on_frame
        with _inspection_lights(cam.stage):
            if not self.ticks:
                for _ in range(6):
                    cam._exposure(app)
            result = next(self.sectors)
        self.ticks.append(tick)
        if (result is not None) != (tick == SCAN_TICKS):
            raise ValueError("unexpected camera closure time")
        if result is not None:
            result.update(sample_ticks=self.ticks, max_center_drift_m=self.max_center,
                          max_axis_drift_rad=self.max_axis, max_spin_correction_deg=self.max_roll)
        return result


class ParallelVision(MultiVision):
    """Allow a completed weld to be inspected while the shared arc works elsewhere."""

    def __init__(self, stage, fixtures_by_id, dt, gap_by_id,
                 camera_path="/World/InspectionBench/Head/Camera"):
        if not math.isclose(dt, SCAN_SEC/SCAN_TICKS, abs_tol=1.e-12, rel_tol=0.):
            raise ValueError("parallel inspection requires 120 Hz")
        super().__init__(stage, fixtures_by_id, dt, gap_by_id, camera_path)
        self.pending = {}
        self.reader = None

    def _complete(self):
        part_id, weld = self.active
        # Check the arc while this part still owns it. The next weld may be
        # actively emitting sparks by the time the previous part is scanned.
        weld.finish()
        self.pending[part_id] = weld.pipe_path
        self.active = None

    def start(self, part_id, repair=None):
        if self.active is not None:
            self._complete()
        if part_id in self.pending:
            raise ValueError("inspection required before welding again")
        return super().start(part_id, repair)

    def scan(self, *args, **kwargs):
        raise ValueError("parallel production requires scan_tick")

    def scan_tick(self, app, pose, part_id, directory, tick, on_frame=None):
        """Call once after each fetched physics tick, numbered 1 through 3600."""
        directory = Path(directory)
        if self.reader is None:
            if type(tick) is not int or tick != 1:
                raise ValueError("inspection must begin at tick 1")
            if self.active is not None and self.active[0] == part_id:
                self._complete()
            if part_id not in self.pending:
                raise ValueError("no completed weld for this part")
            cam = self.camera
            cam.pipe_path = self.pending[part_id]
            cam.rotation, cam.offset, cam.visibility = self.bands[part_id]
            self.reader = _Scan(cam, app, part_id, directory, pose)
        try:
            scan = self.reader.advance(app, pose, part_id, directory, tick, on_frame)
            if scan is None:
                return None
            if scan["pipe_path"] != self.pending[part_id]:
                raise ValueError("camera part mismatch")
            order = decision(scan, part_id)
            self.orders[part_id] = {k: order[k] for k in
                                    ("part_id", "verdict", "valid", "score", "rack", "release_eligible")}
            del self.pending[part_id]
            return scan
        except BaseException:
            self._stop_scan()
            raise
        finally:
            if tick == SCAN_TICKS:
                self._stop_scan()

    def _stop_scan(self):
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    def close(self):
        self._stop_scan()
        super().close()
