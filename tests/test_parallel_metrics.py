"""Time accounting on the shared physics clock, no rendering required."""
import copy
from types import SimpleNamespace

import pytest

from fdw_sim.visualization import multi_line, multi_motion, multi_supply, parallel_metrics as metrics
from fdw_sim.visualization.inspection_route import InspectionRoute
from fdw_sim.visualization import parallel_line, parallel_fleet


def _serial():
    feed, route = multi_supply.SupplyRoute(), InspectionRoute()
    cycles, sequence, ticks = [], [], 0
    for i, attempt, verdict in [(0, 1, "REWORK"), (0, 2, "PASS"), (1, 1, "PASS"), (2, 1, "FAIL")]:
        part = f"TUBE_{i+1:02d}"
        cycles.append(dict(part_id=part, attempt=attempt, decision=dict(verdict=verdict)))
        plan = multi_line.processing(feed, route, i, attempt, multi_supply.INDEX_SEC)
        if verdict == "REWORK":
            plan.extend(("RELOAD", p, d) for p, d in multi_motion.RELOAD_DURATIONS.items())
            plan.append(("BACK", "BACK_LOADED", route.duration))
        elif i != 2:
            plan.extend(("RESET", p, d) for p, d in multi_motion.RESET_DURATIONS.items())
            plan.extend([("BACK", "BACK_EMPTY", route.duration), ("BACK", "BACK_STOCK", feed.duration)])
        for group, phase, duration in plan:
            end = ticks + round(duration*120)
            sequence.append(dict(group=group, phase=phase, part_id=part, cycle=len(cycles), begin=ticks, end=end))
            ticks = end
    return dict(status="PASSED_SIMULATED_MULTI_LINE", errors=[], cycles=cycles, sequence=sequence,
                physics=dict(completed_physics_steps=ticks), dt_sec=1/120)


def _parallel():
    """Use the runner's schedule and carrier routes without an Isaac session."""
    feed = multi_supply.SupplyRoute
    fleet = SimpleNamespace(enter_end_sec=68.9, feeds=[feed(), feed(), parallel_fleet.StagedSupply()])
    segments = parallel_line.plan(fleet, InspectionRoute())
    return segments, _serial()["cycles"]


def test_equivalent_serial_seconds_and_denominators():
    report = _serial()
    original = copy.deepcopy(report)
    stats = metrics.analyze(metrics.serial_segments(report), report["cycles"])
    assert report == original
    assert stats["steps"] == 193608 + 4*30*120
    assert stats["completed"] == 3 and stats["inspections"] == 4 and stats["reworks"] == 1
    assert stats["duration_s"] == 1733.4
    assert stats["throughput_per_hour"] == pytest.approx(3*3600/1733.4)
    assert stats["good_per_hour"] == pytest.approx(2*3600/1733.4)
    assert stats["final_yield"] == 2/3 and stats["first_pass_yield"] == 1/3
    assert stats["triple_overlap_s"] == 0
    assert stats["resources"]["camera"]["busy_s"] == 120
    assert stats["resources"]["arc"]["busy_s"] == 80
    assert stats["resources"]["A"]["details_s"] == {"loaded": 250.9, "empty": 123.0}
    assert "B" not in stats["resources"]
    assert stats["waits"]["raw"]["mean_s"] == pytest.approx(748.6)
    assert stats["waits"]["rework"]["count"] == 1
    assert stats["waits"]["rework"]["total_s"] == 0
    assert stats["mean_lead_s"] == pytest.approx(1257.4)


def test_overlap_only_when_loaded_drive_with_arc_and_inspection():
    segments, cycles = _parallel()
    decisions = {(c["part_id"], c["attempt"]): c["decision"]["verdict"] for c in cycles}
    data = metrics.analyze(reversed(segments), decisions)
    assert data["triple_windows"] == [dict(begin=round(317.1*120), end=round(331.3*120))]
    assert data["triple_overlap_s"] == 14.2
    assert data["triple_translation_s"] == 8.
    assert data["triple_translation_windows"] == [dict(begin=round(320.6*120), end=round(328.6*120))]
    assert metrics.analyze(list(metrics._split_staged(segments)), cycles) == data
    assert data["resources"]["B"]["blocked_details_s"]["staged"] == 68.5
    assert data["resources"]["B"]["details_s"]["loaded"] == 28.3+30.7
    assert data["resources"]["inspection_robot"]["blocked_details_s"]["scan_clearance"] == 120.
    assert data["resources"]["weld_robot"]["details_s"]["tool_change"] == 218.
    for value in data["resources"].values():
        assert value["idle_s"]+value["occupied_s"] == pytest.approx(data["duration_s"])
        assert sum(value["details_s"].values()) == pytest.approx(value["busy_s"])
        assert sum(value["blocked_details_s"].values()) == pytest.approx(value["blocked_s"])
        assert value["busy_s"]+value["blocked_s"] == pytest.approx(value["occupied_s"])
        assert 0 <= value["utilization_pct"] <= value["occupancy_pct"] <= 100


def test_raw_repair_and_staging_queues_are_not_tool_or_camera_time():
    data = metrics.analyze(*_parallel())
    assert data["duration_s"] == 1167.4
    assert data["waits"]["raw"]["total_s"] == pytest.approx(182+298.1)
    assert data["waits"]["infeed"]["mean_s"] == pytest.approx(68.5/3)
    assert data["waits"]["rework"]["total_s"] == 374.
    assert data["waits"]["weld"]["count"] == 4
    for stage in ("weld", "outbound", "inspection", "scan", "sorting"):
        assert data["waits"][stage]["total_s"] == 0
    for part in data["parts"]:
        passes = [p for p in data["passes"] if p["part_id"] == part["part_id"]]
        assert part["lead_s"] == pytest.approx(sum(p["service_s"]+sum(p["wait_s"].values()) for p in passes))
    original = _serial()
    serial = metrics.analyze(metrics.serial_segments(original), original["cycles"])
    comparison = metrics.compare(serial, data)
    assert comparison["duration_saved_s"] == pytest.approx(566.)
    assert comparison["throughput_gain_pct"] == pytest.approx(100*(1733.4/1167.4-1))
    assert comparison["wait_saved_s"]["rework"] == -374.


def test_bookings_clock_and_unmatched_experiments_fail_closed():
    rows, cycles = _parallel()
    overlap = dict(rows[0], begin=round(201*120), end=round(220*120))
    with pytest.raises(ValueError, match="double booking"):
        metrics.analyze(rows+[overlap], cycles)
    with pytest.raises(ValueError):
        metrics.analyze(rows, cycles[:-1])
    with pytest.raises(ValueError):
        metrics.analyze(rows, cycles+[cycles[-1]])
    with pytest.raises(ValueError):
        metrics.analyze([s for s in rows if s["phase"] != "WELD"], cycles)
    report = _serial()
    for scan in (-1, 0, 1.003, float("nan")):
        with pytest.raises(ValueError):
            metrics.serial_segments(report, scan)
    wrong = metrics.analyze(metrics.serial_segments(report, 31), cycles)
    with pytest.raises(ValueError):
        metrics.compare(metrics.analyze(rows, cycles), wrong)
    report["sequence"][2]["begin"] += 1
    with pytest.raises(ValueError):
        metrics.serial_segments(report)
