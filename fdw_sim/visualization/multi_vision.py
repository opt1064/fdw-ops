"""One torch, one RGB sensor, and persistent optical seams on dynamic pipes."""
import numpy as np

from .line_camera import LineCamera, _prepare
from .line_welding import LineWeld, _profile
from .production_line import decision


class _Repair(LineWeld):
    """Run another measured lap. Deposit only the faces missing from pass one."""

    def __init__(self, stage, first):
        self.first = first
        self.pipe_path = first.pipe_path
        self.turn, self.scale_visibility = first.turn, first.scale_visibility
        self.dt, self.meters, self.fx = first.dt, first.meters, first.fx
        self.gap_deg = 0.
        self.angles, self.profile, faces = _profile(0.)
        self.rows, self.count, self.last = [], 0, None
        self.points = first.points.copy()  # still recessed, before physics
        original = np.asarray(first.bead.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)
        full = np.asarray(faces).reshape(-1, 4)
        # Each quad is uniquely identified by its first vertex. Two shared
        # edge rings must meet the first lap exactly, even with axial drift.
        missing = full[~np.isin(full[:, 0], original[:, 0])]
        self.edges = np.unique(np.intersect1d(original, missing)//self.profile.shape[1])
        self.quads = len(missing)
        if len(self.edges) != 2 or self.quads != first.gap_deg*2*(self.profile.shape[1]-1):
            raise ValueError("expected one contiguous optical gap")
        self._make_bead(stage, self.pipe_path+"/VisualSeam/Sleeve/Repair",
                        missing.ravel().tolist())

    def _write_bead(self, stop):
        reached = self.edges[self.edges < stop]
        self.points[reached] = self.first.points[reached]
        super()._write_bead(stop)

    def finish(self):
        result = super().finish()
        if (self.first.bead.ComputeVisibility() != "inherited"
                or self.bead.ComputeVisibility() != "inherited"
                or not np.array_equal(self.points[self.edges], self.first.points[self.edges])):
            raise ValueError("original bead or repair boundary lost")
        result.update(repair=True, prior_synthetic_gap_deg=self.first.gap_deg,
                      repair_quads=self.quads, retained_original_bead=True)
        return result


class MultiVision:
    """Allocate all meshes and the render product before binding tensor views."""

    def __init__(self, stage, fixtures_by_id, dt, gap_by_id,
                 camera_path="/World/InspectionBench/Head/Camera"):
        paths = {key: str(f["block_path"]) for key, f in fixtures_by_id.items()}
        if not paths or paths.keys() != gap_by_id.keys() or len(set(paths.values())) != len(paths):
            raise ValueError("expected one distinct dynamic pipe per part and gap")
        self.welds = {}
        self.repairs = {}
        fx = None
        for key, fixture in fixtures_by_id.items():
            weld = LineWeld(stage, fixture, dt, gap_by_id[key], fx=fx)
            self.welds[key] = weld
            fx = weld.fx
            if weld.gap_deg:
                self.repairs[key] = _Repair(stage, weld)
        first, *rest = paths
        self.bands = {key: _prepare(stage, paths[key], camera_path) for key in rest}
        self.camera = cam = LineCamera(stage, paths[first], camera_path)
        self.bands[first] = cam.rotation, cam.offset, cam.visibility
        self.orders = {}
        self.active = None

    @property
    def calibration(self):
        return self.camera.calibration

    def start(self, part_id, repair=None):
        if self.active is not None or part_id not in self.welds:
            raise ValueError("station busy or unknown part")
        weld = self.welds[part_id]
        if repair is not None and repair is not False:
            expected = self.orders.get(part_id)
            if (not isinstance(repair, dict) or not expected or expected["verdict"] != "REWORK"
                    or any(repair.get(k) != v for k, v in expected.items())
                    or part_id not in self.repairs or self.repairs[part_id].rows):
                raise ValueError("repair requires that pipe's first measured REWORK")
            weld = self.repairs[part_id]
        elif part_id in self.orders or weld.rows:
            raise ValueError("pipe has already been welded")
        self.active = part_id, weld
        return weld

    def scan(self, app, pose, part_id, directory, on_frame=None):
        if self.active is None or self.active[0] != part_id:
            raise ValueError("no matching weld to inspect")
        weld = self.active[1]
        weld.finish()  # require a complete measured pass, including on retries
        cam = self.camera
        cam.pipe_path = weld.pipe_path
        cam.rotation, cam.offset, cam.visibility = self.bands[part_id]
        scan = cam.scan(app, pose, part_id, directory, on_frame)
        if scan["pipe_path"] != weld.pipe_path:
            raise ValueError("camera part mismatch")
        order = decision(scan, part_id)
        self.orders[part_id] = {k: order[k] for k in
                                ("part_id", "verdict", "valid", "score", "rack", "release_eligible")}
        self.active = None
        return scan

    def close(self):
        self.camera.close()
