"""Synthetic camera images in OpenUSD. Does not require RTX or Isaac."""
from types import SimpleNamespace

import numpy as np
import pytest

from fdw_sim.visualization.parallel_vision import ParallelVision, SAMPLE_TICKS, SCAN_TICKS
from fdw_sim.visualization.line_camera import replay_scan
from fdw_sim.visualization.production_line import decision
from fdw_sim.visualization.robot_model_export import _usd_rigid_matrix
from test_line_camera import _bench, _frame


def _station():
    cam, pose = _bench()
    cam._exposure = lambda _: _frame(round(cam.rotation.Get()/2.) % 180)
    station = ParallelVision.__new__(ParallelVision)
    station.camera = cam
    station.bands = dict(A=(cam.rotation, cam.offset, cam.visibility))
    station.welds = dict(A=SimpleNamespace(rows=[], pipe_path=cam.pipe_path, finish=lambda: None),
                         B=SimpleNamespace(rows=[], pipe_path="/World/B", finish=lambda: None))
    station.repairs = dict(A=SimpleNamespace(rows=[]))
    station.orders, station.pending = {}, {}
    station.active = station.reader = None
    return station, pose


def test_annotated_sectors_use_distinct_physics_ticks(tmp_path, monkeypatch):
    station, pose = _station()
    from PIL import Image
    from pxr import UsdLux
    light = UsdLux.DistantLight.Define(station.camera.stage, "/Sun").CreateIntensityAttr(1200.)
    calls = []
    cam = station.camera
    exposure = cam._exposure
    write = Image.Image.save

    def capture(app):
        assert light.Get() == 0.
        calls.append(tick)
        return exposure(app)

    def save(self, target, **kwargs):
        if target.parent.name != "sensor":
            write(self, target, **kwargs)

    changes = []
    monkeypatch.setattr(cam, "_enable", changes.append)
    cam._exposure = capture
    monkeypatch.setattr(Image.Image, "save", save)
    first = station.start("A")
    first.rows.append("complete")
    second = station.start("B")
    # The old workpiece is now decoupled from the arc, which the new
    # workpiece holds during the following 3,600 inspection ticks.
    first.finish = lambda: pytest.fail("re-checked previously released arc")
    second.finish = lambda: pytest.fail("interrupted the concurrent weld")
    emitted = []
    for tick in range(1, SCAN_TICKS+1):
        result = station.scan_tick(None, pose, "A", tmp_path, tick,
                                   lambda k, rgb, obs: emitted.append((k, tick)))
        assert (result is None) == (tick < SCAN_TICKS)
        assert station.active == ("B", second)
        assert light.Get() == 1200.
    assert changes == [True, False]  # One render product for the complete sweep.
    assert calls[:6] == [1]*6
    assert calls[6:] == result["sample_ticks"] == list(SAMPLE_TICKS)
    assert emitted == list(enumerate(range(1, 3600, 20)))
    assert result["closure_sector"] == 0 and result["max_center_drift_m"] == 0.
    assert result["gap_deg"] == replay_scan(result, station.calibration, tmp_path, strips=True)["gap_deg"]
    assert cam.visibility.Get() == "invisible" and cam.rotation.Get() == 0.
    assert not station.pending
    second.finish = lambda: None
    with pytest.raises(ValueError, match="measured REWORK"):
        station.start("A", dict(decision(result, "A"), score=1.))
    assert station.start("A", decision(result, "A")) is station.repairs["A"]
    assert station.pending == dict(B="/World/B")


def test_scan_can_start_before_concurrent_weld(tmp_path):
    station, pose = _station()
    station.start("A")
    station.scan_tick(None, pose, "A", tmp_path, 1)
    with pytest.raises(ValueError, match="inspection required"):
        station.start("A")
    second = station.start("B")
    assert station.active == ("B", second)
    assert station.scan_tick(None, pose, "A", tmp_path, 2) is None


@pytest.mark.parametrize("bad", ["wrong_pipe", "skipped", "repeat", "drift", "nan", "new_directory"])
def test_discontinuous_scan_aborts_before_grading(tmp_path, bad):
    station, pose = _station()
    station.start("A")
    station.scan_tick(None, pose, "A", tmp_path, 1)
    part, tick, directory = "A", 2, tmp_path
    if bad == "wrong_pipe":
        part = "B"
    if bad == "skipped":
        tick = 3
    if bad == "repeat":
        tick = 1
    if bad == "drift":
        pose[0, 3] += .0001
    if bad == "nan":
        pose[1, 1] = np.nan
    if bad == "new_directory":
        directory = tmp_path/"new"
    with pytest.raises(ValueError):
        station.scan_tick(None, pose, part, directory, tick)
    assert station.reader is None and station.orders == {}
    assert station.camera.visibility.Get() == "invisible" and station.camera.rotation.Get() == 0.


def test_small_spin_tracks_original_optical_zero_then_excessive_spin_stops(tmp_path):
    station, pose = _station()
    from pxr import UsdGeom
    cam = station.camera
    tube = UsdGeom.Mesh.Get(cam.stage, cam.pipe_path)
    roll = tube.GetOrderedXformOps()[-1]
    station.start("A")
    station.scan_tick(None, pose, "A", tmp_path, 1)
    roll.Set(17.1)
    pose = _usd_rigid_matrix(UsdGeom.XformCache(), tube.GetPrim(), 1.)
    for tick in range(2, 22):
        station.scan_tick(None, pose, "A", tmp_path, tick)
    assert cam.rotation.Get() == pytest.approx(1.9, abs=1e-5)
    assert roll.Get() == pytest.approx(17.1)
    roll.Set(19.)
    pose = _usd_rigid_matrix(UsdGeom.XformCache(), tube.GetPrim(), 1.)
    with pytest.raises(ValueError, match="inspection roll"):
        for tick in range(22, 42):
            station.scan_tick(None, pose, "A", tmp_path, tick)
    assert station.reader is None and not station.orders


def test_unfinished_trace_cannot_hand_off_arc_or_trigger_capture(tmp_path):
    station, pose = _station()
    first = station.start("A")

    def incomplete():
        raise ValueError("incomplete trace")

    first.finish = incomplete
    with pytest.raises(ValueError, match="incomplete trace"):
        station.start("B")
    with pytest.raises(ValueError, match="incomplete trace"):
        station.scan_tick(None, pose, "A", tmp_path, 1)
    assert station.active == ("A", first) and not station.pending
    assert not list(tmp_path.iterdir())
