"""Synthetic feedback for the clamp interlock and exclusive tool lock checks."""
import json
import math

import pytest

from fdw_sim.visualization.tool_change_evidence import PHASES, evaluate_change, require_clamp


DT = .025
SEAT = [.16, .65, .1025]
STEPS = 20


@pytest.fixture
def rows():
    samples = []
    for i, phase in enumerate(PHASES):
        for k in range(STEPS):
            t = (k+1)/STEPS
            g, w = i < 4, i >= 8
            rise = .1*t if i == 9 else (.1 if i == 10 else 0.)
            locks = dict(gripper_flange=g, gripper_rack=not g, torch_flange=w, torch_rack=not w)
            samples.append(dict(
                phase=phase, center_m=SEAT.copy(), axis=[0., -1., 0.],
                clamp_n=[3., 4., 4., 3.] if i else [0.]*4, jig_n=[1., .5, 1., 1.],
                other_n=0., locks=locks, torch_rise_m=rise,
                seat_gaps_m={tool+"_"+side: 0. for tool, parked in (("Gripper", not g), ("Torch", i <= 8))
                             if parked for side in ("Front", "Rear")},
                gripper_mount_error_m=0. if i < 5 else .25,
                gripper_mount_error_rad=0. if i < 5 else .1,
                gripper_rack_error_m=.1*(1-t) if i == 3 else (.3 if i < 3 else 0.),
                gripper_rack_error_rad=0.,
                torch_mount_error_m=.1*(1-t) if i == 7 else (.3 if i < 7 else 0.),
                torch_mount_error_rad=0., torch_rack_error_m=rise, torch_rack_error_rad=0.))
    return samples


def test_success(rows):
    report = evaluate_change(rows, SEAT, DT)
    assert report["status"] == "PASSED_SIMULATED_TOOL_CHANGE"
    assert report["errors"] == []
    assert report["passed_phases"] == 11
    assert report["min_pad_forces_n"] == [3., 4., 4., 3.]
    assert report["min_saddle_forces_n"] == [1.5, 2.]
    assert report["torch_rise_m"] == .1
    assert report["simulated_clamp_verified"] and report["simulated_tool_change_verified"]
    assert not any(report[k] for k in ("hardware_lock_verified", "tcp_calibration_verified", "welding_verified"))
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("phase,seat,gap", [
    ("CLAMP_HOLD", "Torch_Rear", .0008), ("RELEASE_GRIPPER", "Gripper_Front", math.nan),
    ("LOCK_TORCH", "Torch_Front", -.001), ("VERIFY_TORCH", "Torch_Rear", 0.),
    ("LIFT_TORCH", "Gripper_Rear", None)])
def test_interlock_rejects_missing_or_invalid_seat_contact(rows, phase, seat, gap):
    row = next(r for r in rows if r["phase"] == phase)
    if gap is None:
        del row["seat_gaps_m"][seat]
    else:
        row["seat_gaps_m"][seat] = gap
    result = evaluate_change(rows, SEAT, DT)
    assert result["status"] == "FAILED" and seat in result["errors"][0]


def test_clamp_gate_validates_only_last_half_second(rows):
    assert require_clamp(rows[:40], SEAT, DT)["hold_sec"] == .5
    with pytest.raises(ValueError):
        require_clamp(rows[20:39], SEAT, DT)
    for r in rows[20:24]:
        r["clamp_n"][3] = .14
    with pytest.raises(ValueError):
        require_clamp(rows[:40], SEAT, DT)


@pytest.mark.parametrize("i,key,value", [
    (0, "center_m", [0.,0.,0.]), (1, "other_n", .1), (2, "axis", [1.,0.,0.]),
    (2, "center_m", [math.nan]*3), (3, "axis", [0., .999, .04]),
    (3, "gripper_rack_error_m", .0021), (3, "gripper_rack_error_rad", .021),
    (0, "gripper_mount_error_m", .003), (1, "torch_rack_error_rad", .021),
    (4, "gripper_rack_error_m", .01), (5, "clamp_n", [-1.,1.,1.,1.]),
    (5, "torch_rise_m", .01), (5, "torch_mount_error_m", math.inf),
    (6, "gripper_rack_error_rad", .03), (7, "torch_mount_error_rad", .05),
    (8, "torch_mount_error_m", .003), (9, "torch_mount_error_rad", .03),
    (10, "gripper_rack_error_m", .004), (10, "torch_rise_m", .09),
    (10, "jig_n", [1., 1.]), (10, "other_n", None), (8, "torch_rise_m", .1),
    (5, "gripper_mount_error_m", .0001), (10, "torch_rack_error_m", .003),
    (9, "torch_rise_m", .01),
])
def test_bad_feedback(rows, i, key, value):
    rows[(i+1)*STEPS-1][key] = value
    report = evaluate_change(rows, SEAT, DT)
    assert report["status"] == "FAILED" and report["errors"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("i,lock", [(3, "gripper_flange"), (4, "gripper_rack"),
                                    (4, "gripper_flange"), (5, "torch_flange"),
                                    (7, "torch_rack"), (8, "torch_rack"),
                                    (9, "torch_flange"), (10, "gripper_flange")])
def test_wrong_lock_for_single_step(rows, i, lock):
    locks = rows[i*STEPS+1]["locks"]
    locks[lock] = not locks[lock]
    report = evaluate_change(rows, SEAT, DT)
    assert not report["simulated_tool_change_verified"] and report["errors"]


@pytest.mark.parametrize("fault", ["missing", "short", "stale", "switch", "nonboolean",
                                   "missing_saddle", "missing_pad", "alternate", "drift"])
def test_failed_trial(rows, fault):
    if fault == "missing":
        del rows[40:60]
    elif fault == "short":
        rows.pop()
    elif fault == "stale":
        rows[-1]["phase"] = "CLAMP_HOLD"
    elif fault == "switch":
        rows[73], rows[89] = rows[89], rows[73]
    elif fault == "nonboolean":
        rows[14]["locks"]["gripper_flange"] = 1
    elif fault == "drift":
        rows[-1]["center_m"][0] += .0025
    else:
        # No individual phase contains a 100 ms failure. The window spanning
        # the change from the rack to the new tool must still be checked.
        for i in range(158, 162):
            if fault == "missing_saddle":
                rows[i]["jig_n"] = [1., 1., 0., 0.]
            else:
                rows[i]["clamp_n"][i%2 if fault == "alternate" else 0] = 0.
    report = evaluate_change(rows, SEAT, DT)
    assert report["status"] == "FAILED" and report["errors"]
    json.dumps(report, allow_nan=False)
