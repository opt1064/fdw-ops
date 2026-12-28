"""Synthetic measurements exercise the two handoffs without an Isaac runtime."""
import json
import math

import numpy as np
import pytest

from fdw_sim.visualization.inspection_evidence import PHASES, InspectionEvidence


DT = .025
SOURCE = np.array([0., 0., .95])
WELD_DOCK = np.array([.4, 0., .75])
INSPECT_DOCK = np.array([2.4, 0., .75])
TARGET = np.array([2.4, .4, .95])


def measurements():
    start, end = WELD_DOCK, INSPECT_DOCK
    high = [0., 0., .12]
    clear = [0., 0., .10]
    path = [SOURCE, SOURCE, SOURCE, SOURCE+high, start+clear, start, start, start,
            end, end, end, end+clear, TARGET+high, TARGET, TARGET, TARGET]
    tick = 0
    for j, phase in enumerate(PHASES):
        n = 120 if phase == "TRANSPORT" else 40
        for i in range(n):
            tick += 1
            u = min(1., (i+1)/(n-5))
            center = path[j] + (path[j+1]-path[j])*u
            tcp = center + [0., 0., .0304775]
            if phase.endswith("APPROACH"):
                tcp[2] += .1*(1.-u)
            if phase.endswith("CLEAR"):
                tcp[2] += .1*u
            grip = 1 <= j <= 4 or 9 <= j <= 12
            s = u if j == 7 else float(j > 7)
            cradle = start + s*(end-start)
            yaw = s*math.pi/2

            def force(seat):
                return [.5, 1., 1., .5] if math.dist(center, seat) < .001 else [0.]*4

            yield dict(phase=phase, time_s=tick*DT, center_m=center, tcp_m=tcp,
                       axis=[-math.sin(yaw), math.cos(yaw), 0.], yaw_rad=yaw,
                       pads_n=[5., 4.] if grip else [0., 0.], other_n=0.,
                       source_n=force(SOURCE), target_n=force(TARGET),
                       cradle_n=force(cradle), cradle_m=cradle)


def trial(rows):
    judge = InspectionEvidence(DT, SOURCE, TARGET)
    for row in rows:
        judge.update(row)
    result = judge.result()
    assert result == judge.result()
    json.dumps(result, allow_nan=False)
    return result


def test_complete_transfer_with_live_gates():
    judge = InspectionEvidence(DT, SOURCE, TARGET)
    for row in measurements():
        if row["phase"].endswith("_LIFT") and next(reversed(judge.data)) != row["phase"]:
            judge.require_pick()
        if row["phase"].endswith("_OPEN") and next(reversed(judge.data)) != row["phase"]:
            judge.require_release()
        judge.update(row)
        row["center_m"][:] = np.nan
        row["pads_n"][:] = [math.nan]*2
    result = judge.result()
    assert result["errors"] == []
    assert result["status"] == "PASSED_SIMULATED_INSPECTION_TRANSFER"
    assert result["passed_phases"] == 15
    assert result["transport_path_m"] == pytest.approx(2.)
    assert result["max_transport_error_m"] < 1e-9
    assert result["max_slip_m"] < 1e-9
    assert result["final_position_error_m"] < 1e-9


@pytest.mark.parametrize("phase,field,value,code", [
    ("PICK_APPROACH", "axis", [0., 0., 0.], "unit"),
    ("PICK_APPROACH", "source_n", [0., 0., 2., 2.], "min_front"),
    ("PICK_CLOSE", "pads_n", [2., 0.], "min_closed_pad"),
    ("PICK_LIFT", "source_n", [0., 0., .2, 0.], "airborne"),
    ("TO_AMR", "source_n", [1.]*4, "unexpected_support"),
    ("TO_AMR", "tcp_m", [1., 1., 1.], "slip"),
    ("AMR_LOWER", "cradle_n", [1., 1., 0., 0.], "release blocked"),
    ("AMR_OPEN", "cradle_n", [.1]*4, "min_support"),
    ("AMR_CLEAR", "pads_n", [1., 0.], "released_pad"),
    ("TRANSPORT", "axis", [0., 1., 0.], "axis_error"),
    ("TRANSPORT", "cradle_n", [1.5, 1.5, 0., 0.], "min_rear"),
    ("TRANSPORT", "pads_n", [2., 2.], "released_pad"),
    ("TRANSPORT", "cradle_m", WELD_DOCK, "max_transport_error"),
    ("TRANSPORT", "other_n", .02, "peak_other"),
    ("TRANSPORT", "yaw_rad", math.nan, "yaw_rad"),
    ("TRANSPORT", "time_s", 0., "step"),
    ("UNLOAD_APPROACH", "cradle_n", [0.]*4, "min_support"),
    ("UNLOAD_CLOSE", "pads_n", 4., "invalid pads_n"),
    ("UNLOAD_LIFT", "cradle_n", [1., 1., 0., 0.], "airborne"),
    ("TO_INSPECTION", "target_n", [0., 0., 1., 1.], "unexpected_support"),
    ("TO_INSPECTION", "pads_n", [5., -1.], "negative"),
    ("INSPECT_LOWER", "target_n", [1.]*3, "invalid target_n"),
    ("INSPECT_OPEN", "target_n", [1., 1., 0., 0.], "min_rear"),
    ("INSPECT_CLEAR", "center_m", TARGET+[0., .0031, 0.], "seat_error"),
    ("INSPECT_CLEAR", "tcp_m", TARGET, "tcp_raise"),
])
def test_reject_bad_measurements(phase, field, value, code):
    rows = list(measurements())
    for row in rows:
        if row["phase"] == phase:
            row[field] = value
    result = trial(rows)
    assert result["status"] == "FAILED"
    assert code in str(result["errors"])


@pytest.mark.parametrize("phase", ["PICK_CLOSE", "UNLOAD_CLOSE", "AMR_LOWER", "INSPECT_LOWER"])
def test_gate_blocks_single_missed_final_contact(phase):
    rows = list(measurements())
    last = max(i for i, r in enumerate(rows) if r["phase"] == phase)
    rows[last]["pads_n"][0] = 0.
    judge = InspectionEvidence(DT, SOURCE, TARGET)
    for row in rows[:last+1]:
        judge.update(row)
    gate = judge.require_pick if phase.endswith("CLOSE") else judge.require_release
    with pytest.raises(ValueError, match="blocked"):
        gate()
    assert trial(rows)["status"] == "FAILED"


@pytest.mark.parametrize("phase,field", [("AMR_LOWER", "cradle_n"), ("INSPECT_LOWER", "target_n")])
def test_release_requires_both_saddles_for_full_tail(phase, field):
    rows = list(measurements())
    last = max(i for i, r in enumerate(rows) if r["phase"] == phase)
    rows[last-3][field][:2] = [0., 0.]
    judge = InspectionEvidence(DT, SOURCE, TARGET)
    for row in rows[:last+1]:
        judge.update(row)
    with pytest.raises(ValueError, match="release blocked"):
        judge.require_release()
    assert trial(rows)["status"] == "FAILED"


def test_moving_window_crosses_phase_boundary_and_rejects_alternating_pads():
    rows = list(measurements())
    i = next(i for i, r in enumerate(rows) if r["phase"] == "TO_AMR")
    rows[i]["pads_n"][0] = 0.
    assert trial(rows)["errors"] == []  # A single noisy tick inside a carry.
    for k in range(i-2, i+2):
        rows[k]["pads_n"][k%2] = 0.
    assert "min_bilateral" in str(trial(rows)["errors"])


def test_missing_rear_support_straddling_transport():
    rows = list(measurements())
    i = next(i for i, r in enumerate(rows) if r["phase"] == "TRANSPORT")
    for row in rows[i-2:i+2]:
        row["cradle_n"] = [1.5, 1.5, 0., 0.]
    assert "TRANSPORT: min_rear" in str(trial(rows)["errors"])


def test_lateral_drift_during_vertical_lower():
    rows = list(measurements())
    i = next(i for i, r in enumerate(rows) if r["phase"] == "AMR_LOWER")
    for key in ("center_m", "tcp_m"):
        rows[i+10][key][0] += .0051
    assert "max_xy_error" in str(trial(rows)["errors"])


def test_sagging_mid_carry_cannot_pass_on_correct_endpoint():
    rows = list(measurements())
    segment = [r for r in rows if r["phase"] == "TO_INSPECTION"]
    for i, row in enumerate(segment):
        for key in ("center_m", "tcp_m"):
            row[key][2] -= .16*math.sin(math.pi*i/(len(segment)-1))
    assert "min_cradle_clearance" in str(trial(rows)["errors"])


def test_invalid_configuration_trace_and_gate_timing():
    for dt in (0., 1., math.nan):
        with pytest.raises(ValueError):
            InspectionEvidence(dt, SOURCE, TARGET)
    with pytest.raises(ValueError):
        InspectionEvidence(DT, SOURCE, SOURCE)
    judge = InspectionEvidence(DT, SOURCE, TARGET)
    with pytest.raises(ValueError):
        judge.require_release()
    with pytest.raises(ValueError):
        judge.require_pick()
    assert trial([])["status"] == "FAILED"
    rows = list(measurements())
    assert trial(rows[:-40])["status"] == "FAILED"
    assert trial(rows[:-39])["status"] == "FAILED"
    assert trial(rows[40:])["status"] == "FAILED"
    del rows[0]["axis"]
    assert trial(rows)["status"] == "FAILED"
