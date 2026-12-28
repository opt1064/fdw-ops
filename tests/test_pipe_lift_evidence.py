"""Synthetic trajectories check evidence handling, never physical performance."""
import json
import math

import numpy as np
import pytest

from fdw_sim.visualization.pipe_lift_evidence import PHASES, PipeLiftEvidence


def _trial(fault=None):
    evidence = PipeLiftEvidence(1/120, .1, .0525, .525, .06)
    for phase in PHASES:
        hold = phase == "HOLD_UNSUPPORTED"
        if fault == "missing" and phase == "LIFT":
            continue
        n = (359 if fault == "short" else 360) if hold else 120
        for i in range(n):
            height = {"LIFT": (i+1)/n, "LOWER": 1-(i+1)/n,
                      "HOLD_UNSUPPORTED": 1.}.get(phase, 0.)*.06
            pos = np.array([1., 2., .754 + height])
            tcp = pos + [0., 0., .03]
            axis = [0., 1., 0.]
            closed = phase in ("CLOSE_CONTACT", "LIFT", "HOLD_UNSUPPORTED", "LOWER")
            left = right = 2. if closed else 0.
            support = 1.2 if height < .0001 else 0.
            other = 0.
            if phase == "REST_ON_SUPPORT" and fault == "unsupported":
                support = 0.
            if phase == "REST_ON_SUPPORT" and fault == "still_held":
                left = 1.
            if phase == "LOWER" and fault == "drop":
                left = right = 0.
            if phase == "LIFT" and fault == "ghost_support":
                support = 1.
            if phase == "OPEN_RELEASE" and fault == "hopped":
                pos[2] += .01*math.sin((i+1)*math.pi/n)
            if phase == "LIFT" and fault == "teleported":
                pos[2], tcp[2], support = .814, .844, 0.
            if hold:
                if fault == "left_lost" and 115 <= i < 127:
                    left = 0.
                elif fault == "alternate":
                    left, right = (0., 2.) if i % 2 else (2., 0.)
                elif fault == "jitter" and i % 10 == 0:
                    left = right = 0.
                elif fault == "hidden_support" and i == 73:
                    other = 1.
                elif fault == "supported" and i == 73:
                    support = .1
                elif fault == "tilted":
                    axis = [0., math.cos(.1), math.sin(.1)]
                elif fault == "slip":
                    tcp[2] += .0031
                elif fault == "nan":
                    left = float("nan")
                elif fault == "negative":
                    support = -.001
                elif fault == "missing_axis":
                    axis = [0., 0., 0.]
            if fault == "no_lift":
                pos[2], tcp[2] = .754, .784
            evidence.update(phase, pos, axis, tcp, left, right, support, other)
            pos[:] = np.nan  # buffers may be reused by the backend
    result = evidence.result()
    assert result == evidence.result()
    json.dumps(result, allow_nan=False)
    return result


@pytest.mark.parametrize("noise", [None, "jitter"])
def test_bilateral_lift_and_release(noise):
    result = _trial(noise)
    assert result["status"] == "PASSED_SIMULATED_PIPE_LIFT"
    assert result["passed_phases"] == 7
    assert result["measured_lift_m"] == pytest.approx(.06)
    assert result["hold_sec"] == 3.
    assert result["errors"] == []


@pytest.mark.parametrize("fault", ["short", "missing", "left_lost", "alternate", "slip", "unsupported",
                                   "no_lift", "still_held", "drop", "hidden_support", "supported", "tilted",
                                   "nan", "negative", "missing_axis", "ghost_support", "hopped", "teleported"])
def test_rejects_missing_or_false_grasp_evidence(fault):
    result = _trial(fault)
    assert result["status"] == "FAILED" and result["errors"]


def test_empty_report_and_invalid_fixture():
    with pytest.raises(ValueError):
        PipeLiftEvidence(0., .1, .0525, .525, .06)
    with pytest.raises(ValueError):
        PipeLiftEvidence(1/120, math.nan, .0525, .525, .06)
    assert PipeLiftEvidence(1/120, .1, .0525, .525, .06).result()["status"] == "FAILED"
