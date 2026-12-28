"""Independent USD and motion checks for the stationary pipe transfer."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from fdw_sim.visualization import pipe_transfer as tr
from fdw_sim.visualization.pipe_lift import seated_center, build_experiment
from fdw_sim.visualization.mounted_arm_motion_test import _rotation
from test_navigation_geometry import _builder


SOURCE = seated_center(.353994727)


def test_jig_replaces_only_input_marker_and_adds_colliders():
    scene = _builder(root="/World/Station")
    from pxr import UsdPhysics
    stage = scene._stage
    bench = scene.add_cell_workbench("Weld", (.79, .65, -.85), size=(1.8, 1.8, .8))
    scene.add_pipe_base_plate("Weld", (-.79, -.65, .85))
    fixture = build_experiment(stage, SOURCE, .25)
    tr.build_target(stage, bench, fixture)
    assert not stage.GetPrimAtPath(bench + "/InputBuffer")
    for part in ("Workbench", "OutputBuffer", "FanucBasePlate"):
        assert stage.GetPrimAtPath(bench+"/"+part).HasAPI(UsdPhysics.CollisionAPI)
    assert fixture["bench_top_m"] == pytest.approx(-.05, abs=1e-6)
    assert fixture["jig"]["center_parent_m"] == pytest.approx([.16, .65, .1025])
    assert len(set(fixture["support_paths"] + fixture["target_support_paths"])) == 8
    assert not fixture["pipe_attachment"]
    assert not any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse())


@pytest.mark.parametrize("delta", [(.01,0,0), (0,.02,0), (0,0,.001)])
def test_bad_bench_location_rejected_before_changing_input(delta):
    scene = _builder()
    bench = scene.add_cell_workbench("Weld", tuple(np.array([.79,.65,-.85])+delta),
                                     size=(1.8,1.8,.8))
    with pytest.raises(ValueError, match="measured bench"):
        tr.build_target(scene._stage, bench, {"meters_per_unit":1})
    assert scene._stage.GetPrimAtPath(bench+"/InputBuffer")


def test_check_destination():
    row = dict(destination_world_m=tr.JIG_WORLD_M)
    assert tr.check_destination([row])["measured_jig_count"] == 0
    jig = dict(physical=False, seat_world_m=tr.JIG_WORLD_M, axis_world=[0.,1.,0.],
               footprint_m=[.23,.60], bench_top_m=.8)
    measured = dict(**row, weld_jig=jig)
    assert tr.check_destination([measured])["measured_jig_count"] == 1
    with pytest.raises(ValueError):
        tr.check_destination([row, measured])
    with pytest.raises(ValueError):
        tr.check_destination([row, dict(destination_world_m=[24.47,10.75,.9])])
    with pytest.raises(ValueError):
        tr.check_destination([dict(**row, weld_jig=dict(jig, axis_world=[0.,0.,1.]))])


def _model():
    def pose(x=0., y=0., z=0., flip=None):
        m = np.eye(4)
        m[:3, 3] = x, y, z
        if flip:
            m[:3, :3] = np.diag(flip)
        return m

    x, z = [1, -1, -1], [-1, -1, 1]
    chain = [(axis, parent, pose(flip=flip)) for axis, parent, flip in zip(
        "ZYYXYX", [pose(z=.245), pose(), pose(z=.54, flip=x), pose(flip=z),
                   pose(x=.54, flip=x), pose(y=-.15, flip=z)], [None, None, x, z, x, z])]
    return SimpleNamespace(joints=chain, base_world=pose(), terminal_to_flange=pose(x=.16),
                           flange_to_tcp=pose(x=.158)@_rotation("Y", math.pi/2),
                           limits=np.deg2rad([[-190,190],[-179,179],[-71,251],
                                             [-190,190],[-179,179],[-225,225]]))


def test_continuous_transfer_and_correct_endpoint_via_independent_fk():
    arm = _model()
    paths = tr.plan_transfer(arm, SOURCE)
    previous = None
    for phase in tr.PHASES:
        start = tr.command(paths, phase, 0)
        if previous is not None:
            np.testing.assert_allclose(start[0], previous[0], atol=1e-8)
            assert start[1] == pytest.approx(previous[1])
        previous = tr.command(paths, phase, 1)
        if phase in ("LIFT", "CLEAR_BENCH", "CARRY", "HOLD_ABOVE_JIG", "LOWER"):
            assert start[1] == previous[1] == pytest.approx(math.radians(17))
    assert tr.command(paths, "APPROACH_OPEN", 0)[0][0] > np.pi
    assert previous[1] == pytest.approx(math.radians(4))
    for name, points in tr.path_points(SOURCE).items():
        assert np.max(abs(np.diff(paths[name],axis=0))) < math.radians(1)
        for q, expected in zip(paths[name], points):
            tcp = np.eye(4)
            tcp[2,3] = .245
            for axis, angle, shift in zip("ZYYXYX", q*[1,1,-1,-1,-1,-1],
                    [(0,0,0),(0,0,.54),(0,0,0),(.54,0,0),(0,-.15,0),(.318,0,0)]):
                tcp = tcp@_rotation(axis, angle)
                tcp[:3,3] += tcp[:3,:3]@shift
            tcp = tcp@_rotation("Y", math.pi/2)
            np.testing.assert_allclose(tcp[:3,3], expected+[0,0,tr.TCP_Z_M], atol=1e-6, rtol=0)
            np.testing.assert_allclose(tcp[:3,:3], tr.APPROACH, atol=1e-6, rtol=0)
        if name == "CARRY":
            assert np.allclose(points[:,2], tr.TRAVEL_Z)
            assert np.min(np.linalg.norm(points[:,:2],axis=1)) > .53
    with pytest.raises(ValueError):
        tr.command(paths, "UNKNOWN", .1)
    with pytest.raises(ValueError):
        tr.command(paths, "CARRY", math.nan)


def test_reject_ik_branch_jump(monkeypatch):
    q = iter([np.zeros(6),np.full(6,.05)])
    monkeypatch.setattr(tr, "_ik", lambda *args: (next(q),0.,0.))
    with pytest.raises(ValueError, match="discontinuous"):
        tr.plan_transfer(_model(), SOURCE)
