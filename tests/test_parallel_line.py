"""Allocation and identity invariants for the parallel production cell."""
import math

import pytest

from fdw_sim.visualization import line_supply, parallel_fleet, parallel_line as line
from fdw_sim.visualization.inspection_route import InspectionRoute
from fdw_sim.visualization.parallel_vision import SAMPLE_TICKS
from test_inspection_route import survey


@pytest.fixture
def production(survey):
    survey["docks"]["MATERIAL_CELL_01"] = list(line_supply.SOURCE_XY)
    fleet, route = parallel_fleet.Fleet(survey), InspectionRoute()
    return fleet, route, line.plan(fleet, route)


def test_no_forked_custody_or_uncommanded_physics_interval(production):
    _, _, schedule = production
    free_at = {}
    until = 0
    for s in schedule:
        assert s["begin"] <= until and s["begin"] < s["end"]
        until = max(until, s["end"])
        if line.vacant(s):
            assert s["carrier"] in ("A", "B")
            continue
        assert free_at.get(s["part_id"], 0) <= s["begin"]
        free_at[s["part_id"]] = s["end"]
    assert until == 140088
    assert set(free_at) == set(line.PARTS)
    assert free_at["TUBE_01"] == until


def test_exposures_share_loaded_motion_and_active_weld(production):
    fleet, _, plan = production
    scan, = [s for s in plan if s["cycle"] == 1 and s["group"] == "VISION"]
    arc, = [s for s in plan if s["cycle"] == 2 and s["phase"] == "WELD"]
    feed, = [s for s in plan if s["cycle"] == 3 and s["phase"] == "SUPPLY_TRANSPORT"]
    assert feed["carrier"] == "B"
    shots = [scan["begin"]+t for t in SAMPLE_TICKS[:-1]
             if max(arc["begin"], feed["begin"]) < scan["begin"]+t <= min(arc["end"], feed["end"])]
    assert len(shots) == 85
    xy = [fleet.sample_b(t/line.HZ)[:2] for t in shots]
    assert math.dist(xy[0], xy[-1]) > 4.
    assert shots[-1] < fleet.staging[0]*line.HZ


def test_a_holds_weld_dock_until_ready_then_shuttles_to_inspection(production):
    fleet, route, schedule = production
    feed = fleet.feeds[0]
    pose = feed.sample("INFEED_SETTLE", 0.)
    for s in schedule:
        if s["carrier"] != "A":
            continue
        begin = line.drive_a([s], s["begin"], pose, feed, route)
        assert begin == pytest.approx(pose, abs=1.e-9)
        pose = line.drive_a([s], s["end"], pose, feed, route)
        if s["phase"] in ("AMR_CLEAR", "BACK_EMPTY", "BACK_LOADED") and s["group"] != "RELOAD":
            assert pose == pytest.approx(route.sample(0.))
    assert pose == pytest.approx(route.sample(route.duration))


def test_reviewed_rework_happens_after_new_parts(production):
    _, _, p = production
    def at(turn, phase):
        s, = [s for s in p if s["cycle"] == turn and s["phase"] == phase]
        return s
    back = at(1, "BACK_LOADED")
    assert back["part_id"] == "TUBE_01" and back["carrier"] == "A"
    assert at(1, "SEEK_REWELD")["begin"] == max(s["end"] for s in p if s["cycle"] == 3)
    assert back["end"] == next(s["begin"] for s in p if s["cycle"] == 4)
    assert all(s["group"] not in ("INDEX", "SUPPLY") for s in p if s["cycle"] == 4)
