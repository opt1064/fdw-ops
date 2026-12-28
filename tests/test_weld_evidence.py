"""The path audit uses measured TCP and workpiece poses, never the effect geometry."""
import json
import math

import numpy as np
import pytest

from fdw_sim.visualization.weld_evidence import PHASES, evaluate_weld, gate_arc


DT = .04
ORIGIN = np.array([.16, .65, .1025])
N = 500


def _y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def _step(phase, u, *, gap=.005, y=0., tilt=0., turn=-320., sweep=360., command=None):
    spin = math.radians(turn*u)
    angle = math.radians(-20.+sweep*u)
    world = _y(spin+angle)
    pose = np.eye(4)
    pose[:3, :3] = _y(spin)
    pose[:3, 3] = ORIGIN
    return dict(phase=phase, arc=phase == "WELD", pipe_pose=pose.tolist(),
                tcp_m=(ORIGIN+world @ [0., y, .0525+gap]).tolist(),
                direction=(world @ _y(math.radians(tilt)) @ [0., 0., -1.]).tolist(),
                fixture_rad=spin, desired_angle_rad=angle if command is None else command,
                mount_error_m=1.e-5, mount_error_rad=1.e-4)


def _trial(progress=lambda i: i/(N-1), **kwargs):
    rows = []
    for phase in PHASES:
        if phase == "WELD":
            rows.extend(_step(phase, progress(i), **kwargs) for i in range(N))
        else:
            after = phase in ("POSTFLOW", "RETRACT")
            for i in range(10):
                gap = .005+.003*(i if phase == "RETRACT" else 0.)
                rows.append(_step(phase, float(after), gap=gap, **kwargs))
    for i, row in enumerate(rows):
        row["time_s"] = DT*(i+1)
    return rows


def _fail(rows, name=""):
    result = evaluate_weld(rows, DT)
    assert result["status"] == "FAILED" and not result["simulated_weld_trace_verified"]
    assert name in result["errors"][0], result


def test_one_material_lap_despite_short_arm_sweep_and_twice_crossing_angle_wrap():
    rows = _trial(y=.030)
    for row in rows:
        row["desired_angle_rad"] %= math.tau
    result = evaluate_weld(rows, DT, seam_y_m=.030)
    assert result["status"] == "PASSED_SIMULATED_WELD_TRACE"
    assert result["passed_phases"] == 7 and result["steps"] == len(rows)
    assert result["simulated_weld_trace_verified"]
    assert not any(result[k] for k in ("tcp_calibration_verified", "welding_verified", "weld_quality_verified"))
    assert result["seam_length_m"] == pytest.approx(math.pi*.105)
    assert result["sweep_deg"] == pytest.approx(360.)
    assert result["fixture_sweep_deg"] == pytest.approx(-320.)
    assert result["torch_sweep_deg"] == pytest.approx(40.)
    assert result["arc_time_s"] == pytest.approx(20.)
    assert result["min_gap_m"] == pytest.approx(.005)
    assert result["max_tracking_error_m"] < 1e-10 and result["max_tilt_deg"] < 1e-10
    assert result["mean_travel_speed_m_s"] == pytest.approx(math.pi*.105/((N-1)*DT))
    json.dumps(result, allow_nan=False)


def test_gate_reconstructs_surface_before_effects_are_enabled():
    row = _step("WELD", .25, gap=.0041, y=.0005, tilt=1.)
    del row["arc"]
    m = gate_arc(row)
    outward = _y(math.radians(-10.))[:, 2]
    np.testing.assert_allclose(m["normal"], outward, atol=1e-12)
    np.testing.assert_allclose(m["surface_m"], ORIGIN+.0525*outward+[0., .0005, 0.])
    assert m["tracking_error_m"] == pytest.approx(math.hypot(.0009, .0005))
    assert m["actual_angle_rad"] == pytest.approx(math.radians(70.))
    assert m["tilt_deg"] == pytest.approx(1.)
    assert m["axial_error_m"] == pytest.approx(.0005)


@pytest.mark.parametrize("kwargs", [
    {"gap": .0039}, {"gap": .0061}, {"gap": -.001}, {"tilt": -3.1}, {"tilt": 180.},
    {"y": -.0021}, {"command": math.nan}, {"command": math.radians(-15.)},
])
def test_gate_blocks_arc_outside_the_tcp_window(kwargs):
    with pytest.raises(ValueError):
        gate_arc(_step("WELD", 0., **kwargs))


@pytest.mark.parametrize("invalid", [
    dict(phase="PREFLOW"), dict(mount_error_m=-.01), dict(mount_error_rad=.04),
    dict(direction=[0., 0., 0.]), dict(direction=[math.nan]*3), dict(fixture_rad=math.inf),
    dict(tcp_m=[0., .16]), dict(pipe_pose=np.diag([1., -1., 1., 1.])),
    dict(pipe_pose=np.diag([1., 1., 1., 2.])), dict(pipe_pose=np.diag([1., 1., 1.1, 1.])),
    dict(pipe_pose=np.diag([-1., 1., 1., 1.])), dict(fixture_rad=0.), dict(tcp_m=None),
])
def test_gate_checks_real_rigid_frames_and_lock_evidence(invalid):
    with pytest.raises(ValueError):
        gate_arc({**_step("WELD", .25), **invalid})


@pytest.mark.parametrize("invalid", [
    dict(sweep=0., turn=0.), dict(sweep=358.), dict(sweep=720.), dict(sweep=-360.),
    dict(turn=-360.), dict(turn=0.)])
def test_closed_endpoint_and_wrong_number_of_turns_do_not_certify_travel(invalid):
    _fail(_trial(**invalid))


@pytest.mark.parametrize("index,key,value", [
    (3, "phase", "WELD"), (0, "arc", True), (40, "arc", False), (-1, "arc", True),
    (50, "arc", 1), (-1, "time_s", math.nan), (11, "time_s", DT),
    (38, "desired_angle_rad", math.nan), (55, "desired_angle_rad", 1.),
    (39, "direction", [0., 1., 0.]), (-11, "tcp_m", [0., 1., 0.]),
    (310, "fixture_rad", -3.), (-1, "mount_error_m", .003),
])
def test_dropouts_off_phase_arc_and_invalid_feedback(index, key, value):
    rows = _trial()
    rows[index][key] = value
    _fail(rows)


def test_timestamps_and_late_retract_required():
    rows = _trial()
    for r in rows[-10:]:
        r["tcp_m"] = rows[-11]["tcp_m"]
    _fail(rows, "clearance")
    del rows[50]
    _fail(rows, "physics steps")
    _fail(rows[:-10], "phase")


def test_relative_tracking_fails_if_whole_scene_moves():
    rows = _trial()
    r = rows[61]
    r["pipe_pose"][0][3] += .003
    r["tcp_m"][0] += .003
    _fail(rows, "axis translated")


def test_one_turn_with_stall_is_rejected_even_if_all_commanded_points_match():
    def progress(i):
        return (i-min(15, max(0, i-200)))/(N-1-15)
    _fail(_trial(progress), "continuous travel")


def test_unwrapped_rotation_jumps_reverse_and_skipped_material_rejected():
    rows = _trial()
    rows[205]["fixture_rad"] += math.tau
    _fail(rows, "positioner")
    _fail(_trial(lambda i: (i+(1.8 if i == 203 else 0))/(N-1)), "discontinuous")
    _fail(_trial(lambda i: (i+(.6 if i == 140 else 0))/(N-1)), "discontinuous")
