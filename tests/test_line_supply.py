"""Analytic profiles, evidence rejection, and anonymous USD construction."""
import json
import math

import numpy as np
import pytest

from fdw_sim.visualization.line_supply import (
    SupplyRoute, SOURCE_XY, build_infeed, camera, command_infeed, fork_center, show_infeed,
)
from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M, PIPE_DOCK_XY_M, PIPE_RADIUS_M
from fdw_sim.visualization.pipe_lift import build_experiment, seated_center


SEAT = seated_center(.352)
DT = 1/120


def test_turning_stops_and_fork_clearance():
    route = SupplyRoute()
    assert route.sample("INFEED_SETTLE", 0.) == (*SOURCE_XY, 0.)
    assert route.sample("SUPPLY_DOCK", 1.) == (*PIPE_DOCK_XY_M, 0.)
    count = round(route.duration/DT)
    trajectory = np.array([route.sample("SUPPLY_TRANSPORT", i/count) for i in range(count+1)])
    velocity = np.diff(trajectory, axis=0)/DT
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    assert speed.sum()*DT == pytest.approx(15.38)
    assert speed.max() < .94 and abs(velocity[:, 2]).max() < .79
    assert not np.any((speed > 1e-8) & (abs(velocity[:, 2]) > 1e-8))
    last = None
    for phase in route.durations:
        if last is not None:
            assert fork_center(SEAT, phase, 0.) == pytest.approx(last)
        last = fork_center(SEAT, phase, 1.)
        eye, aim = camera(phase, .5, last, SEAT)
        assert np.isfinite([aim, eye]).all() and eye[2] > aim[2]
    assert fork_center(SEAT, "INFEED_LOWER", .58)[2] == pytest.approx(SEAT[2])
    assert last[2] < SEAT[2]-.10
    for bad in (-1., np.nan, 1.1):
        with pytest.raises(ValueError):
            route.sample("SUPPLY_TRANSPORT", bad)
        with pytest.raises(ValueError):
            fork_center(SEAT, "INFEED_SETTLE", bad)


@pytest.fixture(scope="module")
def trace():
    """Synthetic ideal motion for testing gates only."""
    route, rows = SupplyRoute(), []
    for phase, duration in route.durations.items():
        count = round(duration/DT)
        for i in range(count):
            u = (i+1)/count
            x, y, yaw = route.sample(phase, u)
            mobile = [x-PIPE_BASE_XYZ_M[0], y-PIPE_BASE_XYZ_M[1], SEAT[2]]
            fork = fork_center(SEAT, phase, u).tolist()
            on_fork = fork[2] > SEAT[2]
            rows.append(dict(phase=phase, time_s=(len(rows)+1)*DT, center_m=fork if on_fork else mobile,
                             infeed_m=fork, cradle_m=mobile, yaw_rad=yaw,
                             axis=[-math.sin(yaw), math.cos(yaw), 0.],
                             infeed_n=[.86*on_fork]*4, cradle_n=[.86*(not on_fork)]*4,
                             pads_n=[0., 0.], other_n=0.))
    return route, rows


def test_full_trace_and_phase_gates(trace):
    route, rows = trace
    end = 0
    for phase, duration in route.durations.items():
        end += round(duration/DT)
        measured = route.check(rows[:end], SEAT, DT)
        assert measured["last_phase"] == phase
        assert measured["status"] == ("PASSED_SIMULATED_SUPPLY" if end == len(rows) else "IN_PROGRESS")
    assert measured["steps"] == 5196
    assert measured["peak_position_error_m"] == 0.
    with pytest.raises(ValueError, match="incomplete"):
        route.check(rows[1:], SEAT, DT)


@pytest.mark.parametrize("index,change", [
    (110, dict(phase="SUPPLY_DOCK")), (60, dict(time_s=.1)),
    (1, dict(center_m=[0., 0., 0.])), (2500, dict(axis=[0., 1., .1])),
    (1000, dict(other_n=.5)), (3100, dict(pads_n=[.11, .0])),
    (2200, dict(infeed_n=[.2]*4)), (3200, dict(cradle_n=[1., np.nan, 1., 1.])),
    (1800, dict(infeed_m=[0., 0., 0.])), (2200, dict(cradle_m=[.0, .0, .0])),
    (119, dict(infeed_n=[.9, .8, 0., 0.])), (150, dict(rack_n={"REJECT": [.2]*4})),
])
def test_unsafe_or_incomplete_feedback_blocks_motion(trace, index, change):
    route, rows = trace
    bad = rows.copy()
    bad[index] = {**bad[index], **change}
    with pytest.raises(ValueError):
        route.check(bad[:120] if index < 120 else bad, SEAT, DT)


def test_loss_of_support_across_phases(trace):
    route, rows = trace
    bad = [dict(row, cradle_n=[0.]*4) if 1674 <= i < 1686 else row for i, row in enumerate(rows)]
    with pytest.raises(ValueError, match="support"):
        route.check(bad, SEAT, DT)


@pytest.mark.parametrize("meters", [1., .01])
def test_fork_geometry_and_visual_pose(meters):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World/Carrier").AddTranslateOp()
    fixture = build_experiment(stage, np.zeros(3), .25, with_cradle=False)
    poses = []
    setup = build_infeed(stage, UsdShade.Material.Get(stage, "/World/TestMaterial"), SEAT, fixture, poses.append)
    json.dumps(setup, allow_nan=False)
    assert poses[0][:3, 3] == pytest.approx(setup["dock_m"])
    assert UsdPhysics.RigidBodyAPI.Get(stage, setup["body_path"]).GetKinematicEnabledAttr().Get()
    assert not UsdPhysics.RigidBodyAPI.Get(stage, fixture["block_path"]).GetKinematicEnabledAttr().Get()
    assert len(set(setup["support_paths"])) == 4
    cache = UsdGeom.XformCache()
    start = np.asarray(setup["initial_fork_m"])
    for path in setup["support_paths"]:
        prim = stage.GetPrimAtPath(path)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        transform = cache.GetLocalToWorldTransform(prim)
        # Contact face sits at the indicated radius from the pipe axis.
        face = np.asarray(transform.Transform(Gf.Vec3d(0, 0, .5)))*meters-start
        assert math.hypot(face[0], face[2]) == pytest.approx(PIPE_RADIUS_M)
        assert abs(face[1])+.021 < .155
    targets = []

    class View:
        def set_kinematic_targets(self, targets_array, indices):
            assert indices.tolist() == [0]
            targets.append(targets_array[0, :3]*meters)

    command_infeed(View(), SEAT, "INFEED_LOWER", 1., meters)
    show_infeed(stage, targets[0].tolist())
    shown = stage.GetPrimAtPath("/World/InfeedDisplay").GetAttribute("xformOp:translate").Get()
    assert np.array(shown)*meters == pytest.approx(targets[0])
    # Display updates must not alter the dynamic body's authored pose.
    pipe = stage.GetPrimAtPath(fixture["block_path"]).GetAttribute("xformOp:translate").Get()
    assert np.asarray(pipe)*meters == pytest.approx(start+[0., 0., fixture["initial_clearance_m"]])
