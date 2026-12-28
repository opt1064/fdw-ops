"""Independent kinematics and sequencing checks for the live rotary seam trial."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from fdw_sim.visualization import weld_trace as trace
from fdw_sim.visualization.mounted_arm_motion_test import _rotation
from test_pipe_transfer import _model
from test_tool_change_path import _flange


@pytest.fixture(scope="module")
def paths():
    return trace.plan(_model())


def test_measured_change_must_match_parked_tool(paths):
    q = paths["CLEAR_RACK"][0]
    locks = dict(gripper_rack=True, gripper_flange=False, torch_flange=True, torch_rack=False)
    sample = dict(phase="VERIFY_TORCH", q_rad=q.tolist(), locks=locks, center_m=trace.TARGET.tolist(),
                  torch_tcp_m=[.785, .6, .18])
    report = dict(status="PASSED_SIMULATED_TOOL_CHANGE", errors=[], passed_phases=11,
                  simulated_tool_change_verified=True, simulated_clamp_verified=True,
                  rack=dict(torch_length_m=.25), fixture=dict(mass_kg=.25), target_m=trace.TARGET.tolist(),
                  samples=[sample])
    np.testing.assert_allclose(trace.validate_change(report, q), q)
    for bad in (dict(status="FAILED"), dict(simulated_clamp_verified=False), dict(passed_phases=10),
                dict(errors=["test"]), dict(rack=dict(torch_length_m=.22))):
        with pytest.raises(ValueError):
            trace.validate_change({**report, **bad}, q)
    for bad in (dict(phase="LOCK_TORCH"), dict(locks={**locks, "gripper_flange": True}),
                dict(q_rad=[math.nan]*6), dict(torch_tcp_m=[0., 0., 0.]), dict(center_m=[0., 0., 0.])):
        with pytest.raises(ValueError):
            trace.validate_change({**report, "samples": [{**sample, **bad}]}, q)


def test_continuous_path_and_weld_tip(paths):
    previous = None
    for phase in trace.PHASES:
        path = paths[phase]
        if previous is not None:
            np.testing.assert_allclose(path[0], previous, atol=2e-6)
        previous = path[-1]
        assert np.max(abs(np.diff(path, axis=0))) < math.radians(1.)
    for t in np.linspace(0., 20., 81):
        q, spin, rate, angle = trace.command(paths, "WELD", t)
        f = _flange(q)
        tip = f[:3, 3]+f[:3, 0]*.250
        local = _rotation("Y", -spin)[:3, :3] @ (tip-trace.TARGET)
        np.testing.assert_allclose(local, np.array([math.sin(angle), 0., math.cos(angle)])*.0575, atol=3e-6)
        np.testing.assert_allclose((f@trace.FLANGE_TCP)[:3, 3], tip)
        assert -.27 < rate <= 0
    assert spin == pytest.approx(math.radians(-288.))
    assert angle-trace.START == pytest.approx(2*math.pi)


@pytest.mark.parametrize("t", [-1, 0, .3, .6, 1, 10, 19.4, 19.8, 20, 21])
def test_velocity_consistent(t):
    p, v = trace.profile(t)
    assert 0 <= p <= 1 and v >= 0
    h = 1.e-5
    assert (trace.profile(t+h)[0]-trace.profile(t-h)[0])/(2*h) == pytest.approx(v, abs=1e-6)


def test_physics_feedback_independent_wire_checks():
    body = trace.body_pose([.1, .2, .3, 0., math.sin(.2), 0., math.cos(.2)], 1.)
    np.testing.assert_allclose(body[:3, :3], _rotation("Y", .4)[:3, :3])
    tip = body[:3, 3]-.25*body[:3, 2]
    fixture = dict(locks=dict(gripper_rack=True, gripper_flange=False, torch_flange=True, torch_rack=False),
                   torch_tcp_m=tip, fk_error_m=0., fk_error_rad=0., gripper_rack_error_m=0.,
                   gripper_rack_error_rad=0., torch_mount_error_m=0., torch_mount_error_rad=0.)
    robot = SimpleNamespace(predict=lambda q: (body@trace.pose(trace.DOWN, [0., 0., 0.]), None))
    np.testing.assert_allclose(trace.observe_tip(robot, None, fixture, body)["tcp_m"], tip)
    for bad in (dict(torch_tcp_m=tip+.001), dict(torch_mount_error_rad=.2),
                dict(locks={**fixture["locks"], "torch_rack": True})):
        with pytest.raises(RuntimeError):
            trace.observe_tip(robot, None, {**fixture, **bad}, body)
    with pytest.raises(ValueError):
        trace.body_pose([0]*7, 1.)
