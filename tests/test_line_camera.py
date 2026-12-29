"""Inspection of a single transported pipe in the live production scene."""
import math

import numpy as np
import pytest

from fdw_sim.visualization.inspection_bench import build_inspection_bench, SEAT_WORLD_M
from fdw_sim.visualization.line_camera import _prepare, LineCamera, replay_scan
from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M
from fdw_sim.visualization.pipe_lift import build_experiment
from fdw_sim.visualization.robot_model_export import _usd_rigid_matrix


def _bench(meters=1., spin_degrees=17.):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdShade
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    UsdGeom.SetStageUpAxis(stage, "Z")
    center = np.subtract(SEAT_WORLD_M, PIPE_BASE_XYZ_M)
    path = build_experiment(stage, center-[0., 0., .0005], .25, with_cradle=False)["block_path"]
    mesh = UsdGeom.Mesh.Get(stage, path)
    mesh.AddRotateZOp().Set(90.)
    mesh.AddRotateYOp().Set(spin_degrees)
    UsdGeom.Xform.Define(stage, path + "/VisualSeam")
    material = UsdShade.Material.Get(stage, "/World/TestMaterial")
    station = build_inspection_bench(stage, PIPE_BASE_XYZ_M, material)
    line = LineCamera.__new__(LineCamera)
    line.stage, line.pipe_path, line.camera = stage, path, station["camera_path"]
    line.rotation, line.offset, line.visibility = _prepare(stage, path, line.camera)
    line.product = None
    return line, _usd_rigid_matrix(UsdGeom.XformCache(), mesh.GetPrim(), meters)


@pytest.mark.parametrize("meters,spin", [(1., 17.), (.01, -145.)])
def test_encoder_tracks_measured_spin_without_moving_pipe(meters, spin, tmp_path):
    line, pose = _bench(meters, spin)
    from pxr import UsdGeom, UsdLux, UsdPhysics, UsdShade
    light = UsdLux.DistantLight.Define(line.stage, "/World/ShopKey").CreateIntensityAttr(3000.)
    dome = UsdLux.DomeLight.Define(line.stage, "/World/Sky").CreateIntensityAttr(500.)
    mount = line.stage.GetPrimAtPath(line.pipe_path)
    material = UsdShade.MaterialBindingAPI(mount).ComputeBoundMaterial("physics")[0]
    assert str(material.GetPath()) == "/World/TestMaterial"
    assert mount.HasAPI(UsdPhysics.RigidBodyAPI)
    assert mount.HasAPI(UsdPhysics.CollisionAPI)
    assert line.visibility.Get() == "invisible"

    def inspect(_):
        assert light.Get() == 0. and dome.Get() == 500.
        assert line.visibility.Get() == "inherited"
        cam = np.array(line.calibration["camera_to_scene"])
        to_eye = cam[:3, 3]-pose[:3, 3]
        to_eye /= np.linalg.norm(to_eye)
        band = line.stage.GetPrimAtPath(line.pipe_path + "/VisualSeam/Encoder")
        for sector in (0, 1, 47, 179):
            line.rotation.Set(2.*sector)
            local = np.array([math.sin(math.radians(-2*sector)), 0., math.cos(math.radians(-2*sector))])
            transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(band)).T
            np.testing.assert_allclose(transform[:3, :3] @ local * meters, to_eye, atol=1e-6)
            np.testing.assert_allclose(_usd_rigid_matrix(UsdGeom.XformCache(), mount, meters), pose)
        raise RuntimeError("interrupted")

    line._exposure = inspect
    with pytest.raises(RuntimeError, match="interrupted"):
        line.scan(None, pose, "T1", tmp_path)
    assert line.visibility.Get() == "invisible" and line.rotation.Get() == 0.
    assert light.Get() == 3000. and dome.Get() == 500.


@pytest.mark.parametrize("advance", ["play", "time"])
def test_render_cannot_advance_manual_physics(advance):
    from types import SimpleNamespace
    line = LineCamera.__new__(LineCamera)
    app = SimpleNamespace(is_running=lambda: True)
    playing, now = False, 1.
    line.timeline = SimpleNamespace(is_playing=lambda: playing, get_current_time=lambda: now)

    def step(**kwargs):
        nonlocal playing, now
        assert kwargs["delta_time"] == 0.
        if advance == "play":
            playing = True
        else:
            now += 1/120

    line.rep = SimpleNamespace(orchestrator=SimpleNamespace(step=step))
    with pytest.raises(RuntimeError, match="advanced"):
        line._exposure(app)


def test_mismatched_physics_pose_stops_before_camera_activation(tmp_path):
    line, pose = _bench()
    pose[0, 3] += .001
    with pytest.raises(ValueError, match="measured pipe"):
        line.scan(None, pose, "T1", tmp_path)
    assert line.visibility.Get() == "invisible"


def _frame(sector):
    rgb = np.empty((540, 960, 3), np.uint8)
    rgb[:] = [28, 85, 104]
    if sector not in range(37, 43):
        rgb[:, 469:491] = [195, 115, 45]
    for j, bit in enumerate([1, 0]+[(sector >> k) & 1 for k in range(8)]):
        x = round(479.5+(47+7*(j+.5))*2.978/(.933-.05285))
        rgb[266:274, x-9:x+10] = 185 if bit else 13
    return rgb


def test_each_optical_sector_is_graded_once(monkeypatch, tmp_path):
    line, pose = _bench()
    from PIL import Image
    monkeypatch.setattr(Image.Image, "save", lambda *args, **kwargs: None)
    exposures = iter([0]*6 + [0, 1, 1, 1] + list(range(2, 180)) + [0])
    line._exposure = lambda _: _frame(next(exposures))
    frames = []
    scan = line.scan(None, pose, "T1", tmp_path, lambda k, rgb, row: frames.append(row["sector"]))
    assert scan["valid"] and scan["gap_deg"] == 12.
    assert frames == list(range(180)) and scan["closure_sector"] == 0
    assert scan["discarded_exposures"] == 2


@pytest.mark.parametrize("bad,reason", [(0, "previous sector"), (2, "unexpected optical index")])
def test_stalled_or_skipped_sector_blocks_classification(tmp_path, bad, reason):
    line, pose = _bench()
    exposures = iter([0]*7+[bad]*8)
    line._exposure = lambda _: _frame(next(exposures))
    with pytest.raises(ValueError, match=reason):
        line.scan(None, pose, "T1", tmp_path)
    assert line.visibility.Get() == "invisible" and line.rotation.Get() == 0.


def test_replay_uses_sensor_and_closure_evidence(tmp_path, monkeypatch):
    from PIL import Image
    line, pose = _bench()
    line._exposure = lambda _: _frame(round(line.rotation.Get()/2) % 180)
    save = Image.Image.save

    def save_strips_and_closure(self, path, **kwargs):
        if path.parent.name != "sensor":
            save(self, path, **kwargs)

    monkeypatch.setattr(Image.Image, "save", save_strips_and_closure)
    scan = line.scan(None, pose, "T1", tmp_path)
    assert replay_scan(scan, line.calibration, tmp_path, strips=True)["gap_deg"] == 12.
    save(Image.fromarray(_frame(1)), tmp_path/"sensor"/"00000.png")
    with pytest.raises(ValueError, match="digest mismatch"):
        replay_scan(scan, line.calibration, tmp_path)
    scan["score"] = 1.
    with pytest.raises(ValueError, match="inconsistent scan"):
        replay_scan(scan, line.calibration, tmp_path, strips=True)
    scan["score"] = 1-scan["gap_mm"]/40.
    save(Image.fromarray(_frame(1)), tmp_path/"closure.png")
    with pytest.raises(ValueError, match="digest mismatch"):
        replay_scan(scan, line.calibration, tmp_path, strips=True)
