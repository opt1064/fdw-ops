"""Independent fleet geometry, travel, custody and clearance checks."""
import json
import math

import numpy as np
import pytest

from fdw_sim.visualization import inspection_transfer, line_supply, parallel_fleet as fleet
from fdw_sim.visualization.inspection_route import InspectionRoute
from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M
from fdw_sim.visualization.pipe_lift import seated_center
from fdw_sim.visualization.scene_builder import SceneBuilder
from test_inspection_route import _box, survey


SEAT = seated_center(.352)


@pytest.fixture
def data(survey):
    survey["docks"]["MATERIAL_CELL_01"] = list(line_supply.SOURCE_XY)
    return survey


def _pose(x, y, yaw):
    a = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    a[:2, :2] = [[c, -s], [s, c]]
    a[:2, 3] = np.array([x, y])-PIPE_BASE_XYZ_M[:2]
    a[2, 3] = SEAT[2]
    return a


def test_berth_approach_staging_and_all_stops(data):
    f = fleet.Fleet(data)
    json.dumps(f.audit, allow_nan=False)
    assert f.staging == (342.9, 411.4)
    assert f.enter_end_sec == 68.9
    assert f.sample_b(0.) == f.sample_b(50.) == fleet.BERTH
    stock = (*line_supply.SOURCE_XY, 0.)
    dock = (*line_supply.PIPE_DOCK_XY_M, 0.)
    for t in (68.9, 187., 201., 298.1, 303.1, 317.1, 485.1, 500.):
        assert f.sample_b(t) == pytest.approx(stock)
    for t in (229.3, 230.3, 269.8, 416.3, 417.3, 456.8):
        assert f.sample_b(t) == pytest.approx(dock)
    for t in (342.9, 380., 411.4):
        assert f.sample_b(t) == pytest.approx(fleet.STAGING)
    trajectory = np.array([f.sample_b(n/120) for n in range(486*120+1)])
    v = 120*np.diff(trajectory, axis=0)
    speed = np.linalg.norm(v[:, :2], axis=1)
    a = 120*np.diff(v, axis=0)
    assert not np.any((speed > 1e-8) & (np.abs(v[:, 2]) > 1e-8))
    assert speed.max() < .94 and np.abs(v[:, 2]).max() < .79
    assert np.linalg.norm(a[:, :2], axis=1).max() < .45 and abs(a[:, 2]).max() < .65
    assert speed.sum()/120 == pytest.approx(4*15.38+3.45+3.2)
    for invalid in (-1, math.inf, math.nan):
        with pytest.raises(ValueError):
            f.sample_b(invalid)


def test_berth_or_approach_obstruction(data):
    _box(data, "Environment/BerthObstruction", 15.3, 15.6, 8., 8.1)
    line_supply.SupplyRoute().audit(data)  # Not on the original one-carrier route.
    with pytest.raises(ValueError, match="BerthObstruction"):
        fleet.Fleet(data)
    with pytest.raises(ValueError, match="retracted feeder"):
        fleet._check_bank([(13.05, 4.9), (16., 4.9)], .932)


@pytest.mark.parametrize("start,end,expected_min", [
    (0., 50., 2.), (219.3, 230.3, 2.739953), (406.3, 417.3, 2.33)])
def test_weld_dock_exchanges(data, start, end, expected_min):
    route = InspectionRoute()
    f = fleet.Fleet(data)
    for n in range(round((end-start)*120)+1):
        t = start+n/120
        a = (f.feeds[0].sample("SUPPLY_TRANSPORT", np.clip((t-14.)/28.3, 0., 1.))
             if not start else route.sample(t-start))
        b = f.sample_b(t)
        assert f.check(t, _pose(*a), _pose(*b), a, SEAT) == pytest.approx(math.dist(a[:2], b[:2]))
    result = f.summary()
    json.dumps(result, allow_nan=False)
    assert result["min_center_distance_m"] == pytest.approx(expected_min, abs=1.e-5)
    assert result["min_envelope_gap_m"] >= .15
    assert result["min_center_distance_required_m"] == pytest.approx(1.7141486)


def test_reject_bad_feedback_or_unsafe_crossing_between_clear_endpoints(data):
    f = fleet.Fleet(data)
    a = _pose(19., 8.1, 0.)
    b = _pose(*fleet.BERTH)
    with pytest.raises(ValueError, match="no carrier"):
        f.summary()
    with pytest.raises(ValueError, match="tracking"):
        f.check(1., a, _pose(16.50, 8.1, .01), None, SEAT)
    with pytest.raises(ValueError, match="tracking"):
        f.check(1., a, _pose(16.50, 8.102, 0.), None, SEAT)
    with pytest.raises(ValueError, match="feedback"):
        f.check(1., a, b*np.nan, None, SEAT)
    with pytest.raises(ValueError, match="too close"):
        f.check(1., _pose(18.2, 8.1, 0.), b, None, SEAT)
    f.check(1., a, b, None, SEAT)
    with pytest.raises(ValueError, match="out-of-order"):
        f.check(1., a, b, None, SEAT)
    with pytest.raises(ValueError, match="too close"):
        f.check(2., _pose(14., 8.1, 0.), b, None, SEAT)


def test_long_loaded_hold_requires_support(data):
    f = fleet.Fleet(data)
    route, rows = f.feeds[2], []
    for phase, duration in route.durations.items():
        count = round(duration*120)
        for i in range(count):
            u = (i+1)/count
            t = 303.1+(len(rows)+1)/120
            x, y, yaw = f.sample_b(t)
            mobile = _pose(x, y, yaw)[:3, 3].tolist()
            fork = line_supply.fork_center(SEAT, phase, u).tolist()
            on_fork = fork[2] > SEAT[2]
            rows.append(dict(phase=phase, time_s=t, center_m=fork if on_fork else mobile,
                             infeed_m=fork, cradle_m=mobile, yaw_rad=yaw,
                             axis=[-math.sin(yaw), math.cos(yaw), 0.],
                             infeed_n=[.86*on_fork]*4, cradle_n=[.86*(not on_fork)]*4,
                             pads_n=[0., 0.], other_n=0.))
    assert route.check(rows, SEAT, 1/120)["status"] == "PASSED_SIMULATED_SUPPLY"
    for row in rows:
        if 380. <= row["time_s"] < 381.:
            row["cradle_n"] = [0.]*4
    with pytest.raises(ValueError, match="support"):
        route.check(rows, SEAT, 1/120)


@pytest.mark.parametrize("meters", [1., .01])
def test_distinct_kinematic_bodies_and_physical_rails(monkeypatch, meters):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    # Replace only the asset loader. Body, cradle and measured presentation
    # use the same OpenUSD implementation as the experiment.
    def new_scene(self, config):
        UsdGeom.Xform.Define(stage, config.root_prim_path)

    monkeypatch.setattr(SceneBuilder, "__init__", new_scene)
    monkeypatch.setattr(SceneBuilder, "add_amr_usd", lambda *args: True)
    monkeypatch.setattr(SceneBuilder, "get_amr_deck",
                        lambda *args: dict(centered_radius_m=.5, height_m=.352))
    _, _, first, _ = inspection_transfer.build_carrier(stage, None)
    seat, _, second, show = fleet.build_second(stage, None)
    assert seat == pytest.approx(SEAT)
    assert len(set(first["support_paths"]+second["support_paths"])) == 8
    for path in first["support_paths"]+second["support_paths"]:
        assert stage.GetPrimAtPath(path).HasAPI(UsdPhysics.CollisionAPI)
    for root in ("/World/Carrier", fleet.ROOT_B):
        assert UsdPhysics.RigidBodyAPI.Get(stage, root).GetKinematicEnabledAttr().Get()
    show(_pose(13.05, 8.1, math.pi/2))
    b = stage.GetPrimAtPath(fleet.ROOT_B)
    loc = np.array(b.GetAttribute("xformOp:translate").Get())*meters
    assert loc == pytest.approx(_pose(*fleet.BERTH)[:3, 3])
    with pytest.raises(ValueError, match="already present"):
        fleet.build_second(stage, None)
