"""Synthetic measurements of three simultaneous bodies. No Isaac runtime required."""
import json
import math

import numpy as np
import pytest

from fdw_sim.visualization.pipe_lift import APPROACH_M, TCP_Z_M
from fdw_sim.visualization.pipe_transfer_evidence import PHASES
from fdw_sim.visualization.sort_evidence import SortEvidence
from fdw_sim.visualization.sort_transfer import DURATIONS, RACKS, RETURN_SEC, SOURCES, TRAVEL_Z


DT = 1/120


def orders():
    # Deliberately different from the demonstration's scan order.
    return [dict(part_id="A", verdict="FAIL", rack="REJECT"),
            dict(part_id="B", verdict="PASS", rack="SHIPPING"),
            dict(part_id="C", verdict="REWORK", rack="REWELD")]


def measurements():
    batch = orders()
    targets = [np.array(RACKS[o["rack"]]) for o in batch]
    tick = 0
    for i, (pick, goal) in enumerate(zip(SOURCES, targets)):
        lifted = pick + [0., 0., APPROACH_M]
        start = np.array([*pick[:2], TRAVEL_Z])
        end = np.array([*goal[:2], TRAVEL_Z])
        path = dict(LIFT=(pick, lifted), CLEAR_BENCH=(lifted, start),
                    CARRY=(start, end), HOLD_ABOVE_JIG=(end, end), LOWER=(end, goal))
        phases = (["RETURN_OPEN"] if i else []) + list(PHASES)
        for phase in phases:
            duration = RETURN_SEC if phase == "RETURN_OPEN" else DURATIONS[phase]
            count = round(duration/DT)
            seat = goal if phase in ("OPEN_RELEASE", "REST_ON_JIG", "RETRACT_OPEN") else pick
            a, b = path.get(phase, (seat, seat))
            for step in range(1, count+1):
                tick += 1
                u = step/count
                # Allow time on the destination saddles before the jaws open.
                center = a + (b-a)*min(1., u/.75)
                tcp = center + [0., 0., TCP_Z_M]
                if phase == "APPROACH_OPEN":
                    tcp[2] += (1-u)*APPROACH_M
                elif phase == "RETRACT_OPEN":
                    tcp[2] += (TRAVEL_Z-goal[2])*u
                elif phase == "RETURN_OPEN":
                    prev = np.array([*targets[i-1][:2], TRAVEL_Z])
                    tcp = prev + (lifted-prev)*u + [0., 0., TCP_Z_M]
                pipes = []
                for k, order in enumerate(batch):
                    pos = center if k == i else targets[k] if k < i else SOURCES[k]
                    grip = k == i and (phase in path or phase == "CLOSE_CONTACT")
                    pipes.append(dict(
                        part_id=order["part_id"], center_m=pos.tolist(), axis=[0., 1., 0.],
                        pads_n=[5., 4.] if grip else [0., 0.], other_n=0.,
                        source_n=[1.]*4 if math.dist(pos, SOURCES[k]) < .001 else [0.]*4,
                        target_n=[1.]*4 if math.dist(pos, targets[k]) < .001 else [0.]*4))
                yield dict(index=i, phase=phase, time_s=tick*DT, tcp_m=tcp.tolist(), pipes=pipes)


def test_sort_reordered_batch_tracks_rack_occupancy_and_complete_feedback():
    judge = SortEvidence(orders(), DT)
    for row in measurements():
        judge.update(row)
    result = judge.finish()
    json.dumps(result, allow_nan=False)
    assert result["simulated_sort_verified"]
    assert result["verified_steps"] == round(row["time_s"]/DT)
    assert result["occupancy"] == {"REJECT": "A", "SHIPPING": "B", "REWELD": "C"}
    assert result["parked_peak_error_m"] == pytest.approx([0.]*3)
    assert len(result["transfers"]) == 3
    for move in result["transfers"]:
        assert move["passed_phases"] == len(PHASES) and move["errors"] == []
        assert move["final_center_m"] == pytest.approx(RACKS[move["rack"]])
    with pytest.raises(ValueError, match="extra sample"):
        judge.update(row)


@pytest.mark.parametrize("invalid", [dict(part_id="B"), dict(verdict="PASS"),
                                     dict(verdict="PASS", rack="SHIPPING")])
def test_duplicate_or_misrouted_orders_blocked(invalid):
    batch = orders()
    batch[0].update(invalid)
    with pytest.raises(ValueError):
        SortEvidence(batch, DT)


@pytest.mark.parametrize("change", [dict(index=1), dict(phase="CARRY"), dict(time_s=0.),
                                    dict(time_s=math.nan), dict(pipes=[])])
def test_incomplete_or_out_of_sequence_feedback(change):
    judge = SortEvidence(orders(), DT)
    row = next(measurements())
    with pytest.raises(ValueError):
        judge.update({**row, **change})
    with pytest.raises(ValueError, match="incomplete"):
        judge.finish()


@pytest.mark.parametrize("change", [
    dict(part_id="B"), dict(other_n=1.), dict(pads_n=[math.nan, 0.]),
    dict(axis=[0., 0., 0.]), dict(center_m=[math.nan]*3), dict(source_n=[1.]*3),
])
def test_invalid_pipe_measurement_is_rejected(change):
    row = next(measurements())
    row["pipes"][0].update(change)
    with pytest.raises(ValueError):
        SortEvidence(orders(), DT).update(row)


@pytest.mark.parametrize("phase,k,change,reason", [
    ("CLOSE_CONTACT", 0, dict(pads_n=[3., 0.]), "lift blocked"),
    ("LOWER", 0, dict(target_n=[1., 1., 0., 0.]), "release blocked"),
    ("CARRY", 0, dict(pads_n=[0., 4.]), "bilateral"),
    ("REST_ON_JIG", 0, dict(pads_n=[1., 0.]), "peak_pad"),
    ("CARRY", 1, dict(pads_n=[0., 1.]), "disturbance"),
    ("CARRY", 2, dict(source_n=[0., 0., 1., 1.]), "lost support"),
    ("APPROACH_OPEN", 1, dict(axis=[0., math.nan, 0.]), "invalid pipe axis"),
    ("APPROACH_OPEN", 2, dict(axis=[0., 2., 0.]), "invalid pipe axis"),
    ("RETURN_OPEN", 0, dict(axis=[1., 0., 0.]), "invalid pipe axis"),
    ("RETURN_OPEN", 0, dict(center_m=SOURCES[0].tolist()), "disturbance"),
    ("RETURN_OPEN", 0, dict(target_n=[1., 1., 0., 0.]), "lost support"),
    ("RETURN_OPEN", 0, dict(source_n=[1.]*4), "disturbance"),
])
def test_contact_gates_and_inactive_tubes(phase, k, change, reason):
    judge = SortEvidence(orders(), DT)
    with pytest.raises(ValueError, match=reason):
        for row in measurements():
            if row["phase"] == phase:
                row["pipes"][k].update(change)
            judge.update(row)
    with pytest.raises(ValueError, match="incomplete"):
        judge.finish()


def test_slip_during_transfer_cannot_pass_on_correct_final_rack():
    judge = SortEvidence(orders(), DT)
    with pytest.raises(ValueError, match="max_slip_m"):
        for row in measurements():
            if row["phase"] == "CARRY":
                row["tcp_m"][0] += .01
            judge.update(row)


@pytest.mark.parametrize("tcp", [[0., 0.], [0., 0., math.nan]])
def test_return_between_transfers_requires_measured_tcp(tcp):
    judge = SortEvidence(orders(), DT)
    with pytest.raises(ValueError, match="sorting feedback"):
        for row in measurements():
            if row["phase"] == "RETURN_OPEN":
                row["tcp_m"] = tcp
            judge.update(row)
