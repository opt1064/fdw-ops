"""Offline IK, sequencing and interlocks using the idealized six-axis arm."""
import math

import numpy as np
import pytest

from fdw_sim.visualization import tool_change as change
from fdw_sim.visualization.mounted_arm_motion_test import _rotation
from fdw_sim.visualization.tool_change_evidence import PHASES
from fdw_sim.visualization.pipe_transfer import TARGET
from test_pipe_transfer import _model


def _flange(q):
    """Direct FK for test_pipe_transfer's ideal chain, independent of its IK."""
    pose = np.eye(4)
    pose[2, 3] = .245
    for axis, angle, translation in zip("ZYYXYX", q*[1, 1, -1, -1, -1, -1],
            [(0, 0, 0), (0, 0, .54), (0, 0, 0), (.54, 0, 0), (0, -.15, 0), (.16, 0, 0)]):
        pose = pose @ _rotation(axis, angle)
        pose[:3, 3] += pose[:3, :3] @ translation
    return pose


@pytest.fixture(scope="module")
def plan():
    model = _model()
    return model, change.plan(model)


def test_continuous_phases_and_clamp_hold(plan):
    model, paths = plan
    previous = None
    for phase in PHASES:
        commands = [change.command(paths, phase, u) for u in np.linspace(0., 1., 101)]
        q, clamp = map(np.array, zip(*commands))
        assert q.shape == (101, 6) and np.isfinite(q).all()
        assert (q >= model.limits[:, 0]).all() and (q <= model.limits[:, 1]).all()
        if previous is not None:
            np.testing.assert_allclose(q[0], previous, atol=1e-7)
        previous = q[-1]
        if phase == "CLAMP_CLOSE":
            assert clamp[[0, -1]] == pytest.approx([0., 1.])
            assert np.all(np.diff(clamp) >= 0)
        else:
            assert np.allclose(clamp, 1.)
        if phase in ("CLAMP_CLOSE", "CLAMP_HOLD", "RELEASE_GRIPPER", "LOCK_TORCH", "VERIFY_TORCH"):
            assert np.allclose(q, q[0])
    for path in paths.values():
        if len(path) > 1:
            assert np.max(np.abs(np.diff(path, axis=0))) <= math.radians(1.)


@pytest.mark.parametrize("phase,fraction", [("BAD", .5), ("TO_TORCH", -.1),
                                            ("DOCK_TORCH", math.nan), ("CLAMP_CLOSE", 1.001)])
def test_bad_commands(plan, phase, fraction):
    with pytest.raises(ValueError):
        change.command(plan[1], phase, fraction)


def test_vertical_escape_docking_and_lift_via_independent_fk(plan):
    model, paths = plan
    grip, torch = change.GRIPPER, change.TORCH
    poses = {phase: np.array([_flange(q) for q in path]) for phase, path in paths.items()}
    for matrices in poses.values():
        assert np.allclose(matrices[:, :3, :3], change.DOWN, atol=1e-6, rtol=0)
    start = TARGET + [0, 0, change.APPROACH_M + change.TCP_Z_M + model.flange_to_tcp[0, 3]]
    np.testing.assert_allclose(poses["CLAMP_CLOSE"][0, :3, 3], start, atol=1e-6)
    escape = poses["TO_GRIPPER_RACK"][:, :3, 3]
    assert np.all((np.linalg.norm(escape[:, :2]-start[:2], axis=1) < 1e-6)
                  | (escape[:, 2] >= grip[2]+.205-1e-6))
    for phase, station in (("DOCK_GRIPPER", grip), ("DOCK_TORCH", torch)):
        xyz = poses[phase][:, :3, 3]
        assert np.allclose(xyz[:, :2], station[:2], atol=1e-6, rtol=0)
        assert np.all(np.diff(xyz[:, 2]) < 0)
        np.testing.assert_allclose(xyz[-1], station, atol=1e-6)
        # The final quarter-second needs a stationary wrist for the lock check.
        q, _ = change.command(paths, phase, 1-.25/change.DURATIONS[phase])
        np.testing.assert_allclose(q, paths[phase][-1], atol=1e-9)
    assert np.allclose(poses["TO_TORCH"][:, 2, 3], torch[2]+.110, atol=1e-6)
    np.testing.assert_allclose(poses["VERIFY_TORCH"][-1, :3, 3], torch+[0, 0, .100], atol=1e-6)


@pytest.mark.parametrize("jump,position,angle", [(.05, 0, 0), (math.nan, 0, 0),
                                                (0, 1e-4, 0), (0, 0, 1e-4)])
def test_ik_jump_or_bad_residual_stops_planning(monkeypatch, jump, position, angle):
    monkeypatch.setattr(change, "_ik", lambda *args: (args[-1]+jump, position, angle))
    with pytest.raises(ValueError, match="IK"):
        change.plan(_model())


@pytest.fixture
def transfer(plan):
    initial = plan[1]["CLAMP_CLOSE"][0]
    last = dict(phase="RETRACT_OPEN", center_m=TARGET.tolist(), q_rad=(initial+.0001).tolist(),
                finger_rad=math.radians(4))
    report = dict(status="PASSED_SIMULATED_PIPE_TRANSFER", errors=[], passed_phases=11,
                  simulated_stationary_transfer_verified=True, jig_support_before_open=True,
                  mass_kg=.25, radius_m=.0525, length_m=.525, samples=[last],
                  final_center_m=TARGET.tolist(), target_m=TARGET.tolist())
    return report, initial


def test_resume_from_measured_retraction(transfer):
    report, initial = transfer
    q, center = change.validate_transfer(report, initial)
    np.testing.assert_array_equal(q, report["samples"][-1]["q_rad"])
    np.testing.assert_array_equal(center, TARGET)


@pytest.mark.parametrize("bad", [
    {"status": "FAILED"}, {"errors": ["lost support"]}, {"passed_phases": 10},
    {"simulated_stationary_transfer_verified": False}, {"jig_support_before_open": False},
    {"mass_kg": .5}, {"radius_m": math.nan}, {"length_m": .55},
    {"target_m": (TARGET+.01).tolist()}, {"final_center_m": (TARGET+.01).tolist()},
])
def test_reject_incompatible_transfer(transfer, bad):
    report, initial = transfer
    with pytest.raises(ValueError):
        change.validate_transfer({**report, **bad}, initial)


@pytest.mark.parametrize("bad", [
    {"phase": "OPEN"}, {"center_m": (TARGET+[.003, 0, 0]).tolist()},
    {"q_rad": [0.]*6}, {"q_rad": [math.nan]*6}, {"finger_rad": math.radians(17)},
])
def test_reject_incompatible_retraction(transfer, bad):
    report, initial = transfer
    last = report["samples"][-1]
    last.update(bad)
    report["final_center_m"] = last["center_m"]
    with pytest.raises(ValueError):
        change.validate_transfer(report, initial)


@pytest.mark.parametrize("phase,dock,old,new,key", [
    ("RELEASE_GRIPPER", "DOCK_GRIPPER", "gripper_flange", "gripper_rack", "gripper_rack"),
    ("LOCK_TORCH", "DOCK_TORCH", "torch_rack", "torch_flange", "torch_mount"),
])
def test_require_continuous_stable_dock_before_switch(phase, dock, old, new, key):
    dt = 1/120
    locks = dict(gripper_flange=phase == "RELEASE_GRIPPER", gripper_rack=phase == "LOCK_TORCH",
                 torch_rack=True, torch_flange=False)
    row = {"phase": dock, "locks": locks, "flange_m": [0., 0., .33],
           key+"_error_m": .00015, key+"_error_rad": .002}
    rows = [row]*30
    change.gate_dock([{"phase": "PREVIOUS"}]+rows, phase, dt)
    with pytest.raises(ValueError):
        change.gate_dock(rows[1:], phase, dt)
    for bad in ({"phase": phase}, {"locks": {**locks, old: False}}, {"locks": {**locks, new: True}},
                {key+"_error_m": .001}, {key+"_error_rad": .01}, {key+"_error_m": math.nan},
                {"flange_m": [.0003, 0., .33]}):
        with pytest.raises(ValueError):
            change.gate_dock([{**row, **bad}]+rows[1:], phase, dt)
