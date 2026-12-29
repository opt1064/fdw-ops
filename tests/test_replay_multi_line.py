"""Audit fixtures exercise tampered metadata, missing ticks and custody changes."""
import copy
import gzip
import json
import math

import numpy as np
import pytest

from scripts import replay_multi_line as audit


def test_full_width_bank_requires_free_workshop_area():
    rack = dict(obstacle_id="CantileverRack", xmin=14.425, xmax=17.875, ymin=1., ymax=3.)
    nav = dict(obstacles=[rack], bounds=[0., 36.1, 0., 12.4],
               boundary_polygon=[[0., 0.], [36.1, 0.], [36.1, 12.4], [0., 12.4]])
    audit._check_envelope(nav, [[13.29, .942]], .933)
    with pytest.raises(ValueError, match="CantileverRack"):
        audit._check_envelope(dict(nav, obstacles=[dict(rack, ymax=3.28)]), [], .933)
    with pytest.raises(ValueError, match="parking"):
        audit._check_envelope(nav, [[14., 2.5]], .933)
    with pytest.raises(ValueError, match="outside"):
        audit._check_envelope(dict(nav, bounds=[0., 16., 0., 12.4]), [], .933)


def _report():
    feed, route = audit.supply.SupplyRoute(), audit.InspectionRoute()
    cycles, segments, occupied, steps = [], [], {}, 0
    for number, (i, attempt, verdict, slot) in enumerate([
            (0, 1, "REWORK", "REWELD"), (0, 2, "PASS", "SHIPPING"),
            (1, 1, "PASS", "SHIPPING2"), (2, 1, "FAIL", "REJECT")], 1):
        part = audit.PARTS[i]
        gap = audit.batch.GAPS[part] if attempt == 1 else 0
        cycle = dict(part_id=part, attempt=attempt, decision=dict(verdict=verdict), slot=slot,
                     welding=dict(repair=attempt == 2, synthetic_gap_deg=gap),
                     scan=dict(gap_deg=gap), supply=dict(status="PASSED_SIMULATED_SUPPLY"))
        cycles.append(cycle)
        plan = audit.batch.processing(feed, route, i, attempt, audit.supply.INDEX_SEC)
        if verdict == "REWORK":
            cycle["rework_pickup"] = {"status": "PASSED_SIMULATED_REWORK_RELOAD"}
            plan.extend(("RELOAD", name, s) for name, s in audit.motion.RELOAD_DURATIONS.items())
            plan.append(("BACK", "BACK_LOADED", route.duration))
        else:
            occupied[slot] = part
            if i < 2:
                plan.extend(("RESET", name, s) for name, s in audit.motion.RESET_DURATIONS.items())
                plan.extend([("BACK", "BACK_EMPTY", route.duration), ("BACK", "BACK_STOCK", feed.duration)])
        for group, phase, seconds in plan:
            if group == "VISION":
                cycle["scan_step"] = steps
            begin = steps
            steps += round(seconds/audit.DT)
            segments.append(dict(cycle=number, part_id=part, group=group, phase=phase, begin=begin, end=steps))
    report = dict(dt_sec=audit.DT, cycles=cycles, sequence=segments, occupancy=occupied,
                  physics=dict(completed_physics_steps=steps, explicit_physics_time_sec=steps*audit.DT,
                               manual_step_failed=False, physics_step_backend="direct_physx_simulate_fetch"))
    report["summary"] = audit.batch.finish(report, steps)
    return report


def test_schedule_requires_one_loaded_return_and_two_empty_returns():
    report = _report()
    feed, route = audit.supply.SupplyRoute(), audit.InspectionRoute()
    seq = audit._schedule(report, feed, route)
    assert [s["phase"] for s in seq if s["group"] == "BACK"] == [
        "BACK_LOADED", "BACK_EMPTY", "BACK_STOCK", "BACK_EMPTY", "BACK_STOCK"]
    assert sum(s["phase"] == "INDEX_BANK" for s in seq) == 2
    assert sum(s["phase"] == "RGB_SCAN" for s in seq) == 4
    for change in ("timing", "skip", "identity", "camera", "duplicate", "repair", "pickup", "summary"):
        bad = copy.deepcopy(report)
        if change == "timing":
            bad["sequence"][0]["end"] -= 1
        elif change == "skip":
            next(s for s in bad["sequence"] if s["phase"] == "BACK_LOADED")["phase"] = "BACK_EMPTY"
        elif change == "identity":
            bad["cycles"][1]["part_id"] = "TUBE_03"
        elif change == "camera":
            bad["cycles"][1]["scan_step"] -= 1
        elif change == "duplicate":
            bad["occupancy"]["SHIPPING2"] = "TUBE_01"
        elif change == "repair":
            bad["cycles"][1]["welding"]["repair"] = False
        elif change == "pickup":
            del bad["cycles"][0]["rework_pickup"]
        else:
            bad["summary"]["reworks"] = 0
        with pytest.raises(ValueError):
            audit._schedule(bad, feed, route)


def test_phase_files_require_exact_time_order_and_size(tmp_path):
    path = tmp_path/"0003.jsonl.gz"
    seg = dict(phase="BACK_LOADED", group="BACK", begin=87, end=89)
    rows = [dict(phase="BACK_LOADED", group="BACK", time_s=i*audit.DT) for i in (88, 89)]

    def write(data):
        with gzip.open(path, "wt", encoding="utf8") as stream:
            for row in data:
                stream.write(json.dumps(row)+"\n")

    write(rows)
    assert list(audit._rows(path, seg)) == list(enumerate(rows, 88))
    for data in (rows[:1], rows[::-1], rows+rows, [dict(rows[0], phase="BACK_EMPTY"), rows[1]]):
        write(data)
        with pytest.raises(ValueError):
            list(audit._rows(path, seg))
    path.write_text('{"status":"FAILED"}', encoding="utf8")
    with pytest.raises(ValueError, match="did not complete"):
        audit.replay(path)


def _state():
    mobile = audit.seated_center(.352)
    outputs = {slot: dict(center_stage_m=(audit.BASE+audit.delivery.TURN @ point).tolist())
               for slot, point in audit.motion.RACKS.items()}
    state = audit._Custody(outputs, mobile, audit.supply.SupplyRoute(), audit.InspectionRoute())
    forks = audit.supply.fork_centers(mobile, 0, "INFEED_SETTLE", 1.).tolist()
    row = dict(group="SUPPLY", phase="INFEED_SETTLE", q_rad=[0.]*6, receiver_rad=[0.]*6, tcp_m=[0.]*3,
               center_m=forks[0], axis=[0., 1., 0.], forks_m=forks, infeed_m=forks[0],
               cradle_m=audit.supply.single._dock(mobile).tolist(), yaw_rad=0., pads_n=[0.]*2,
               infeed_n=[.86]*4, cradle_n=[0.]*4, target_n=[0.]*4, source_n=[0.]*4, clamp_n=[0.]*4,
               rack_n={k: [0.]*4 for k in outputs}, other_n=0.,
               idle={part: dict(center_m=forks[i], axis=[0., 1., 0.], pads_n=[0.]*2,
                                support_n=[.86]*4, slot=None, fork_m=forks[i])
                     for i, part in enumerate(audit.PARTS) if i})
    return state, row


def test_inactive_slots_and_active_arm_telemetry_are_mandatory():
    state, row = _state()
    state.update(row, "TUBE_01", 119, 119/120)
    for field in ("missing", "q", "force", "moved", "fork", "id", "AMR", "rack"):
        bad = copy.deepcopy(row)
        idle = bad["idle"]["TUBE_03"]
        if field == "missing":
            del bad["idle"]["TUBE_02"]
        elif field == "q":
            bad["receiver_rad"][5] = math.pi
        elif field == "force":
            idle["support_n"] = [.9, .9, 0., 0.]
        elif field == "moved":
            idle["center_m"] = [0.]*3
        elif field == "fork":
            idle["fork_m"] = row["infeed_m"]
        elif field == "id":
            idle["slot"] = "SHIPPING"
        elif field == "AMR":
            bad["yaw_rad"] = float("nan")
        else:
            bad["rack_n"]["SHIPPING"] = [.8]*4
        with pytest.raises(ValueError):
            copy.deepcopy(state).update(bad, "TUBE_01", 120, 1.)


def test_physical_identity_continues_from_idle_to_active_role():
    state, row = _state()
    state.update(row, "TUBE_01", 120, 1.)
    old = state.outputs["SHIPPING"]["center_stage_m"]
    state.occupied["SHIPPING"] = "TUBE_01"
    state.last["TUBE_01"] = old, [-1., 0., 0.]
    row["idle"]["TUBE_01"] = dict(center_m=old, axis=[-1., 0., 0.], pads_n=[0.]*2,
                                  support_n=[.86]*4, slot="SHIPPING")
    row["idle"].pop("TUBE_02")
    forks = audit.supply.fork_centers(state.mobile, 1, "INDEX_BANK", 0.).tolist()
    row.update(group="INDEX", phase="INDEX_BANK", forks_m=forks, center_m=forks[1])
    row["idle"]["TUBE_01"]["fork_m"] = forks[0]
    state.update(row, "TUBE_02", 1001, 0.)
    row["idle"]["TUBE_01"]["slot"] = "REJECT"
    with pytest.raises(ValueError, match="wrong location"):
        state.update(row, "TUBE_02", 1002, 0.)
    row["idle"]["TUBE_01"]["slot"] = "SHIPPING"
    state.last["TUBE_02"] = np.add(forks[1], [.02, 0., 0.]), row["axis"]
    with pytest.raises(ValueError, match="TUBE_02"):
        state.update(row, "TUBE_02", 1003, 0.)


def test_reverse_routes_are_measured_and_cannot_be_substituted():
    state, row = _state()
    for phase in ("BACK_LOADED", "BACK_EMPTY", "BACK_STOCK"):
        x, y, yaw = (state.feed.sample("SUPPLY_TRANSPORT", .65) if phase == "BACK_STOCK"
                     else state.route.sample(.65*state.route.duration))
        cradle = [x-audit.PIPE_BASE_XYZ_M[0], y-audit.PIPE_BASE_XYZ_M[1], state.mobile[2]]
        row.update(group="BACK", phase=phase, cradle_m=cradle, yaw_rad=yaw)
        state._transport(row, .35)
        with pytest.raises(ValueError, match="departed"):
            state._transport(row, .95)


def test_camera_pose_must_be_bound_to_the_selected_pipe(tmp_path):
    clear = [dict(center_m=audit.SEAT.tolist(), axis=[-1., 0., 0.], target_n=[.8]*4,
                  infeed_n=[0.]*4, clamp_n=[0.]*4, cradle_n=[0.]*4, source_n=[0.]*4,
                  pads_n=[0.]*2, receiver_rad=[0.]*6) for _ in range(2)]
    clear[-1]["receiver_rad"][-1] = -math.tau
    data = dict(calibration=dict(measured_pipe_pose_m=np.eye(4)), scan=dict(pipe_path="/World/TUBE_02"),
                pipe_path="/World/TUBE_01")
    with pytest.raises(ValueError, match="identity"):
        audit._vision(data, clear, "/World/InspectionBench/Head/Camera", tmp_path, False)
