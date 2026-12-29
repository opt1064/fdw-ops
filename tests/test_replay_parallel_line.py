"""Tamper tests for joining simultaneous work back to one physics history."""
from copy import deepcopy
import gzip
import json

import pytest

from scripts import replay_parallel_line as replay
from test_inspection_route import survey


@pytest.fixture
def fleet(survey):
    survey["docks"]["MATERIAL_CELL_01"] = list(replay.supply.SOURCE_XY)
    return replay.Fleet(survey)


def _report(fleet):
    plan = replay.schedule.plan(fleet, replay.InspectionRoute())
    cycles = []
    for i, (part, verdict, slot) in enumerate(zip(
            (*replay.PARTS, replay.PARTS[0]), ("REWORK", "PASS", "FAIL", "PASS"),
            ("REWELD", "SHIPPING", "REJECT", "SHIPPING2")), 1):
        path = "/World/"+part
        end = next(s["end"] for s in plan if s["group"] == "VISION" and s["cycle"] == i)
        cycles.append(dict(part_id=part, pipe_path=path, attempt=2 if i == 4 else 1, slot=slot,
                           decision=dict(part_id=part, verdict=verdict), scan_step=end,
                           scan=dict(part_id=part, pipe_path=path, sample_ticks=list(replay.SAMPLE_TICKS),
                                     gap_deg=0 if i == 4 else replay.batch.GAPS[part]),
                           supply=dict(status="PASSED_SIMULATED_SUPPLY"),
                           welding=dict(pipe_path=path, retained_original_bead=i == 4),
                           rework_pickup={"ok": True}))
    summary = replay.parallel_metrics.analyze(plan, cycles)
    steps = summary["steps"]
    return dict(sequence=plan, cycles=cycles, dt_sec=replay.DT, summary=summary,
                occupancy={c["slot"]: c["part_id"] for c in cycles[1:]},
                physics=dict(completed_physics_steps=steps, explicit_physics_time_sec=steps*replay.DT,
                             manual_step_failed=False, physics_step_backend="direct_physx_simulate_fetch"))


def test_clock_routing_and_metrics_must_reconcile(fleet):
    report, route = _report(fleet), replay.InspectionRoute()
    assert replay._schedule(report, fleet, route) == report["sequence"]
    for change in ("carrier", "ticks", "missing", "camera", "repair", "slot", "wait", "yield", "resource"):
        bad = deepcopy(report)
        if change == "carrier":
            next(s for s in bad["sequence"] if s["carrier"] == "B")["carrier"] = "A"
        elif change == "ticks":
            bad["physics"]["completed_physics_steps"] -= 1
        elif change == "missing":
            bad["sequence"].pop()
        elif change == "camera":
            bad["cycles"][0]["scan_step"] -= 1
        elif change == "repair":
            bad["cycles"][3]["welding"]["retained_original_bead"] = False
        elif change == "slot":
            bad["occupancy"]["SHIPPING"] = "TUBE_01"
        elif change == "wait":
            bad["summary"]["waits"]["infeed"]["total_s"] = 0.
        elif change == "yield":
            bad["summary"]["passed"] += 1
        else:
            bad["summary"]["resources"]["camera"]["busy_s"] -= 1.
        with pytest.raises(ValueError):
            replay._schedule(bad, fleet, route)


def _write(path, rows):
    with gzip.open(path, "wt", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row)+"\n")


def test_phase_files_merge_by_tick_including_empty_returns(tmp_path):
    path = tmp_path/"record.json"
    path.with_suffix(".ticks").mkdir()
    phases = [("VISION", "RGB_SCAN", 0, 3), ("BACK", "BACK_EMPTY", 0, 3),
              ("TRACE", "WELD", 1, 3), ("SUPPLY", "SUPPLY_TRANSPORT", 1, 2)]
    plan = [dict(group=g, phase=p, begin=a, end=b, part_id=part)
            for (g, p, a, b), part in zip(phases, (replay.PARTS[0], *replay.PARTS))]
    for i, s in enumerate(plan):
        if not replay.schedule.vacant(s):
            rows = [dict(group=s["group"], phase=s["phase"], time_s=t*replay.DT)
                    for t in range(s["begin"]+1, s["end"]+1)]
            _write(path.with_suffix(".ticks")/f"{i:04d}.jsonl.gz", rows)
    worlds = [{"step": i} for i in (1, 2, 3)]
    _write(path.with_suffix(".world.gz"), worlds)
    assert [len(rows) for _, _, _, rows in replay._frames(path, plan)] == [1, 3, 2]
    for broken in (worlds[::-1], worlds[:2], worlds+worlds):
        _write(path.with_suffix(".world.gz"), broken)
        with pytest.raises(ValueError):
            list(replay._frames(path, plan))
    _write(path.with_suffix(".world.gz"), worlds)
    _write(path.with_suffix(".ticks")/"0003.jsonl.gz", rows+rows)
    with pytest.raises(ValueError, match="extra"):
        list(replay._frames(path, plan))
    path.write_text('{"status":"FAILED"}', encoding="utf8")
    with pytest.raises(ValueError, match="did not complete"):
        replay.replay(path)


def _pose(xyyaw, mobile):
    x, y, yaw = xyyaw
    origin = replay.multi.PIPE_BASE_XYZ_M
    return [x-origin[0], y-origin[1], float(mobile[2]), yaw]


def test_world_links_both_arms_two_amrs_and_all_three_pipes(fleet):
    seat = replay.seated_center(.352)
    state = replay._World({}, seat, fleet, replay.InspectionRoute())
    s = replay.schedule.plan(fleet, replay.InspectionRoute())[0]
    forks = replay.supply.fork_centers(seat, 0, s["phase"], 0.).tolist()
    tubes = {part: dict(center_m=forks[i], axis=[0., 1., 0.], pads_n=[0., 0.], slot=None,
                        support_n=[.86]*4 if i else [], kind="waiting" if i else "active")
             for i, part in enumerate(replay.PARTS)}
    world = dict(forks_m=forks, tubes=tubes, q_rad=[0.]*6, receiver_rad=[0.]*6,
                 carriers=[_pose(state.carrier, seat), _pose(fleet.sample_b(0.), seat)])
    row = dict(group="SUPPLY", phase=s["phase"], infeed_m=forks[0], center_m=forks[0],
               cradle_m=world["carriers"][0][:3], yaw_rad=0., axis=[0., 1., 0.], tcp_m=[0.]*3,
               q_rad=[0.]*6, receiver_rad=[0.]*6, pads_n=[0., 0.], source_n=[0.]*4,
               cradle_n=[0.]*4, clamp_n=[0.]*4, infeed_n=[.86]*4, target_n=[0.]*4,
               rack_n={k: [0.]*4 for k in replay.motion.RACKS}, other_n=0., other_cradle_n=[0.]*4)
    state.update(1, world, [s], {"TUBE_01": row})
    for change in ("arm", "active", "missing", "support", "force", "amr_a", "amr_b", "wrong_amr", "idle"):
        scene, active = deepcopy(world), deepcopy(row)
        if change == "arm":
            active["receiver_rad"][1] = .01
        elif change == "active":
            active["center_m"] = forks[1]
        elif change == "missing":
            del scene["tubes"]["TUBE_02"]
        elif change == "support":
            scene["tubes"]["TUBE_03"]["support_n"][-2:] = [0., 0.]
        elif change == "force":
            active["source_n"][1] = float("nan")
        elif change == "amr_a":
            active["cradle_m"] = world["carriers"][1][:3]
        elif change == "amr_b":
            scene["carriers"][1][0] += .003
        elif change == "wrong_amr":
            active["other_cradle_n"][0] = .1
        else:
            scene["tubes"]["TUBE_02"]["slot"] = "REWELD"
        with pytest.raises(ValueError):
            deepcopy(state).update(13, scene, [s], {"TUBE_01": active})


def test_exposure_schedule_and_physical_drift(monkeypatch, tmp_path):
    rows = [dict(center_m=[0., 0., 0.], axis=[1., 0., 0.]) for _ in range(replay.SCAN_TICKS)]
    scan = dict(sample_ticks=list(replay.SAMPLE_TICKS), max_axis_drift_rad=0.,
                max_center_drift_m=.00001, max_spin_correction_deg=.1)
    rows[-1]["center_m"][1] = .00001
    monkeypatch.setattr(replay.multi, "_vision", lambda c, clear, *args: clear[-1])
    args = ([], rows, "camera", tmp_path, False)
    assert replay._vision(dict(scan=scan), *args) is rows[0]
    for change in (dict(sample_ticks=list(range(1, 182))), dict(max_center_drift_m=.00002),
                   dict(max_spin_correction_deg=1.)):
        with pytest.raises(ValueError):
            replay._vision(dict(scan=dict(scan, **change)), *args)
    rows[2500]["axis"][1] = .0011
    with pytest.raises(ValueError, match="drift"):
        replay._vision(dict(scan=scan), *args)


def test_actual_loaded_translation_and_arc_are_required(fleet):
    report = _report(fleet)
    report["cycles"][1]["weld_samples"] = [dict(arc=True) for _ in range(4500)]
    overlap = replay._Overlap(report)
    window, = overlap.windows
    rows = {part: dict(phase=p) for part, p in zip(replay.PARTS, ("RGB_SCAN", "WELD", "SUPPLY_TRANSPORT"))}
    for step in range(window["begin"]+1, window["end"]+1):
        x, y, yaw = fleet.sample_b(step*replay.DT)
        world = dict(carriers=[None, [x, y, 0., yaw]], tubes={"TUBE_03": dict(center_m=[x, y, .0002])})
        overlap.update(step, world, rows)
    measured = overlap.result()
    assert measured["overlap_s"] == pytest.approx(14.2)
    assert measured["translating_camera_sectors"] == 48
    assert measured["straight_pipe_03_displacement_m"] == pytest.approx(5.2)
    overlap.weld[step-overlap.trace-1]["arc"] = False
    with pytest.raises(ValueError, match="simultaneous"):
        overlap.update(step, world, rows)
    overlap.load = 0.
    with pytest.raises(ValueError, match="loaded"):
        overlap.result()
    with pytest.raises(ValueError, match="synchronized"):
        replay._Overlap(dict(report, synchronized_views=[dict(step=100, sector=42)]))
