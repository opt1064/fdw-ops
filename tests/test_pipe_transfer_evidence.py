"""Synthetic contact sequences exercise the judge without claiming a physical transfer."""
import json
import math

import numpy as np
import pytest

from fdw_sim.visualization.pipe_transfer_evidence import PHASES, PipeTransferEvidence


SOURCE = np.array([-1.08, 0., -.096])
TARGET = np.array([.16, .65, .1025])
TRAVEL_Z = .205


def trial(fault=None):
    dt = .025
    judge = PipeTransferEvidence(dt, .25, .0525, .525, SOURCE, TARGET, TRAVEL_Z)
    high_source = SOURCE + [.12, 0., TRAVEL_Z-SOURCE[2]]
    high_target = TARGET + [0., 0., TRAVEL_Z-TARGET[2]]
    lifted = SOURCE + [0., 0., .1]
    waypoints = [SOURCE, SOURCE, SOURCE, SOURCE, lifted, high_source, high_target,
                 high_target, TARGET, TARGET, TARGET, TARGET]
    for j, phase in enumerate(PHASES):
        if phase == "CARRY" and fault == "missing":
            continue
        n = 100 if phase == "CARRY" else 40
        if fault == "short" and phase == "HOLD_ABOVE_JIG":
            n = 19
        for i in range(n):
            u = (i+1)/n
            pos = waypoints[j] + (waypoints[j+1]-waypoints[j])*min(1., u/.9)
            tcp = pos + [0., 0., .03048]
            axis = [0., -1., 0.]
            left = right = 6. if 2 <= j <= 7 else 0.
            src = [1., .5, .5, 1.] if math.dist(pos, SOURCE) < .001 else [0.]*4
            jig = [.5, .5, .5, 1.] if math.dist(pos, TARGET) < .001 else [0.]*4
            other = 0.
            if phase == "APPROACH_OPEN":
                if fault != "no_approach":
                    tcp[2] += (1-u)*.1
                if fault == "approach_collision":
                    left = 1.
            if phase == "SETTLE_ON_SUPPORT" and fault == "unseated":
                src = [0., 0., 1.5, 1.5]
            if phase == "LIFT" and fault == "fake_lift":
                src[1] = 3.
            if phase == "CLEAR_BENCH":
                if fault == "edge_contact":
                    other = .1
                if fault == "across_boundary" and i >= n-2:
                    left = 0.
            if phase == "CARRY":
                if fault == "across_boundary" and i < 2:
                    left = 0.
                elif fault == "one_sided":
                    left, right = (0., 6.) if i%2 else (6., 0.)
                elif fault == "slip":
                    pos[1] += .0031
                elif fault == "other_contact":
                    other = 1.
                elif fault == "drags_jig":
                    jig[0] = 1.
                elif fault == "tilt":
                    axis = [0., math.cos(.1), math.sin(.1)]
                elif fault == "teleport" and u < .5:
                    pos[:], tcp[:] = high_source, high_source + [0., 0., .03048]
                elif fault == "vary_height":
                    tcp[2] += .006
                    pos[2] += .006
                elif fault == "nan":
                    src[1] = math.nan
                elif fault == "bad_rails":
                    jig = [0.]*3
                elif fault == "bad_axis":
                    axis = [0., 0., 0.]
                elif fault == "jitter" and i%10 == 0:
                    left = right = 0.
            if phase == "HOLD_ABOVE_JIG" and fault == "drift":
                pos[1] += u*.003
                tcp[1] += u*.003
            if phase == "LOWER":
                if fault == "drop_before_contact":
                    jig = [0.]*4
                if fault == "missing_rear_before_open":
                    jig[2:] = [0., 0.]
                if fault == "one_missing_sample" and i == n-1:
                    left = 0.
                if fault == "lost_pad":
                    right = 0.
            if phase == "OPEN_RELEASE" and fault == "bounce":
                pos[2] += math.sin(u*math.pi)*.006
            if phase == "REST_ON_JIG":
                if fault == "still_gripped":
                    left = 6.
                elif fault == "stale_amr":
                    src[3] = 1.
                elif fault == "bad_load":
                    jig = [.1]*4
                elif fault == "front_only":
                    jig = [1.5, 1.5, 0., 0.]
                elif fault == "missing_jig":
                    jig = [0.]*4
            if phase == "RETRACT_OPEN":
                if fault != "no_retract":
                    tcp[2] += .1*u
                if fault == "pulled_away":
                    pos[0] += .004*u
                elif fault == "recontact" and i == 2:
                    right = 1.
                elif fault == "lift_off_jig" and i < 8:
                    jig = [0.]*4
            judge.update(phase, pos, axis, tcp, left, right, src, jig, other)
            # Simulate reuse of backend buffers.
            pos[:] = np.nan
            jig[:] = [math.nan]*4
    result = judge.result()
    assert judge.result() == result
    json.dumps(result, allow_nan=False)
    return result


@pytest.mark.parametrize("noise", [None, "jitter"])
def test_measured_transfer_and_release(noise):
    result = trial(noise)
    assert result["errors"] == []
    assert result["status"] == "PASSED_SIMULATED_PIPE_TRANSFER"
    assert result["passed_phases"] == 11
    assert result["measured_lift_m"] == pytest.approx(.1)
    assert result["measured_carry_m"] == pytest.approx(math.hypot(1.12, .65))
    assert result["measured_transfer_m"] == pytest.approx(math.hypot(1.24, .65))
    assert result["final_position_error_m"] < 1e-9
    assert result["max_slip_m"] < 1e-9


@pytest.mark.parametrize("fault", [
    "missing", "short", "approach_collision", "unseated", "fake_lift", "edge_contact",
    "across_boundary", "one_sided", "slip", "other_contact", "drags_jig", "tilt", "teleport",
    "vary_height", "nan", "bad_rails", "bad_axis", "drift", "drop_before_contact", "lost_pad",
    "bounce", "still_gripped", "stale_amr", "bad_load", "front_only", "missing_jig", "no_retract",
    "pulled_away", "recontact", "no_approach", "lift_off_jig",
    "missing_rear_before_open", "one_missing_sample",
])
def test_transfer_rejects_faults(fault):
    result = trial(fault)
    assert result["status"] == "FAILED" and result["errors"]
    if fault == "across_boundary":
        assert "lost bilateral contact across motion" in result["errors"][0]


def test_empty_and_invalid_fixture():
    for bad in (0., math.nan, 1.):
        with pytest.raises(ValueError):
            PipeTransferEvidence(bad, .25, .0525, .525, SOURCE, TARGET, TRAVEL_Z)
    for target, height in ((SOURCE, TRAVEL_Z), (TARGET, .103), (TARGET, math.nan), ([1, 2], TRAVEL_Z)):
        with pytest.raises(ValueError):
            PipeTransferEvidence(.01, .25, .0525, .525, SOURCE, target, height)
    judge = PipeTransferEvidence(.01, .25, .0525, .525, SOURCE, TARGET, TRAVEL_Z)
    assert judge.result()["status"] == "FAILED"
