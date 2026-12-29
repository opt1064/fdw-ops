"""OpenUSD geometry with synthetic motion and scan data. No live RTX or PhysX."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from fdw_sim.cells.inspection.bead_vision import summarize
from fdw_sim.visualization import multi_vision as mv, weld_trace as trace
from fdw_sim.visualization.pipe_lift import build_experiment


class _Camera:
    def __init__(self, stage, path, camera):
        self.stage = stage
        self.rotation, self.offset, self.visibility = mv._prepare(stage, path, camera)
        self.calibration = None

    def scan(self, app, pose, part_id, directory, on_frame):
        from pxr import UsdGeom
        assert str(self.rotation.GetAttr().GetPrim().GetPath()) == self.pipe_path+"/VisualSeam"
        assert str(self.offset.GetAttr().GetPrim().GetPath()) == self.pipe_path+"/VisualSeam/Encoder"
        assert self.visibility.GetPrim() == self.offset.GetAttr().GetPrim()
        # Sample the topology of the exposed quads, independent of the gap input.
        present = set()
        for key in ("Bead", "Repair"):
            mesh = UsdGeom.Mesh.Get(self.stage, self.pipe_path+"/VisualSeam/Sleeve/"+key)
            if mesh and mesh.ComputeVisibility() == "inherited":
                starts = np.array(mesh.GetFaceVertexIndicesAttr().Get())[::4]
                assert not present.intersection(starts)
                present.update(starts)
        rows = []
        for k in range(180):
            missing = k*4*9 not in present
            rows.append(dict(sector=k, gap=missing, width_px=0 if missing else 22,
                             apparent_width_mm=0. if missing else 6.))
        self.calibration = {"current": part_id}
        return dict(part_id=part_id, pipe_path=self.pipe_path, observations=rows,
                    closure_sector=0, **summarize(rows))


def _trace(weld, offset=0.):
    pipe = SimpleNamespace(get_transforms=lambda: np.array([[*trace.TARGET, 0., 0., 0., 1.]]))
    torch = SimpleNamespace(get_transforms=lambda: wire)
    model = SimpleNamespace(predict=lambda q: (tip @ np.linalg.inv(trace.FLANGE_TCP), None))
    feedback = dict(locks=dict(gripper_rack=True, gripper_flange=False, torch_flange=True, torch_rack=False),
                    fk_error_m=0., fk_error_rad=0., gripper_rack_error_m=0., gripper_rack_error_rad=0.,
                    torch_mount_error_m=0., torch_mount_error_rad=0.)
    locks = SimpleNamespace(observe=lambda model, q: feedback)
    for phase in trace.PHASES:
        count = round(trace.DURATIONS[phase]/weld.dt)
        for i in range(1, count+1):
            x = i/count
            progress = float(phase in ("POSTFLOW", "RETRACT"))
            if phase == "WELD":
                x, _ = trace.profile(i*weld.dt)
                progress = x
            tip = trace._targets(phase, x)
            tip[1, 3] += offset
            feedback["torch_tcp_m"] = tip[:3, 3]
            a = math.atan2(tip[0, 2], tip[2, 2])/2
            wire = np.array([[*(tip[:3, 3]+tip[:3, 2]*.25), 0., math.sin(a), 0., math.cos(a)]])
            weld.update(phase, trace.SPIN*progress, trace.START+math.tau*progress,
                        model, np.zeros(6), locks, pipe, torch)
    return weld.finish()


def test_one_camera_one_arc_repair_on_original_tube(monkeypatch):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.Camera.Define(stage, "/Sensor")
    gaps = {"A": 11, "B": 0, "C": 36}
    fixtures = {k: build_experiment(stage, trace.TARGET, .25, with_cradle=False, block_path="/World/"+k)
                for k in gaps}
    monkeypatch.setattr(mv, "LineCamera", _Camera)
    station = mv.MultiVision(stage, fixtures, .025, gaps, "/Sensor")
    camera = station.camera
    paths = [p.GetPath() for p in stage.Traverse()]
    with pytest.raises(ValueError, match="measured REWORK"):
        station.start("A", repair={"part_id": "A", "verdict": "REWORK"})
    first = station.start("A")
    with pytest.raises(ValueError, match="busy"):
        station.start("B")
    with pytest.raises(ValueError, match="matching weld"):
        station.scan(None, None, "B", None)
    with pytest.raises(ValueError, match="incomplete"):
        station.scan(None, None, "A", None)
    _trace(first)
    saved = np.array(first.bead.GetPointsAttr().Get())
    order = mv.decision(station.scan(None, None, "A", None), "A")
    assert order["verdict"] == "REWORK"
    with pytest.raises(ValueError, match="measured REWORK"):
        station.start("C", repair=order)
    with pytest.raises(ValueError, match="measured REWORK"):
        station.start("A", repair=dict(order, score=1.))
    repair = station.start("A", repair=order)
    assert first.fx is repair.fx and first.turn is repair.turn
    assert repair.bead.ComputeVisibility() == "invisible"
    assert repair.rows == [] and first.rows
    result = _trace(repair, offset=.0004)
    assert result["repair_quads"] == 176 and result["retained_original_bead"]
    np.testing.assert_array_equal(saved, np.array(first.bead.GetPointsAttr().Get()))
    assert mv.decision(station.scan(None, None, "A", None), "A")["verdict"] == "PASS"
    with pytest.raises(ValueError, match="measured REWORK"):
        station.start("A", repair=order)
    for part, expected in (("B", "PASS"), ("C", "FAIL")):
        weld = station.start(part)
        assert weld.fx is first.fx
        _trace(weld)
        scan = station.scan(None, None, part, None)
        assert station.calibration["current"] == part and station.camera is camera
        order = mv.decision(scan, part)
        assert order["verdict"] == expected
        with pytest.raises(ValueError, match="measured REWORK"):
            station.start(part, repair=order)
    assert paths == [p.GetPath() for p in stage.Traverse()]
