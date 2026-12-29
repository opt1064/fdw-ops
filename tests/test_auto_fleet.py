"""Scheduled trajectories, including swept clearance between samples."""
import json
import math
from itertools import pairwise

import numpy as np
import pytest

from fdw_sim.visualization import auto_fleet as fleet
from fdw_sim.visualization.auto_reference import load_reference
from test_inspection_route import _box


def _drive(name, phase, begin, duration, group="BACK"):
    return dict(carrier=name, group=group, phase=phase, begin=round(begin*120),
                end=round((begin+duration)*120), part_id=f"TUBE_0{1 if name == 'A' else 2}", attempt=1)


def _roundtrip(offset=25.9):
    return [
        _drive("A", "SUPPLY_TRANSPORT", 0, 28.3, "SUPPLY"),
        _drive("B", "ENTER_STOCK", 50, 18.9),
        _drive("A", "TRANSPORT", 110, 33.2, "DELIVER"),
        _drive("B", "SUPPLY_TRANSPORT", 105, 28.3, "SUPPLY"),
        _drive("A", "BACK_LOADED", 150, 41),
        _drive("B", "TRANSPORT", 150+offset, 33.2, "DELIVER"),
        _drive("A", "BACK_LOADED", 191, 4.9),
        _drive("B", "BYPASS_STOCK", 220, 66.8),
    ]


def test_repair_and_empty_bypass_geometry():
    outer, inner = fleet.repair_routes()
    empty = fleet.bypass_route()
    assert empty[:len(outer)] == outer
    assert outer[-1].end == inner[0].start == (20.9, 10.1, 0.)
    assert inner[-1].end == (23.23, 10.1, 0.)
    assert empty[-1].end == (*fleet.SOURCE_XY, 0.)
    for route in (outer+inner, empty):
        assert all(a.end == b.start for a, b in pairwise(route))
        for leg in route:
            if leg.start[:2] != leg.end[:2]:
                x, y, yaw = leg.start
                assert yaw == leg.end[2]
                assert abs((leg.end[0]-x)*math.sin(yaw)-(leg.end[1]-y)*math.cos(yaw)) < 1.e-9
            else:
                assert 0 < abs(leg.end[2]-leg.start[2]) <= 1.61


def test_full_horizon_clearance_and_survey_obstruction():
    ref = load_reference()
    rows = _roundtrip()
    report = fleet.audit(rows, ref)
    json.dumps(report, allow_nan=False)
    assert report["samples"] == rows[-1]["end"]+1
    assert report["min_center_distance_m"] == pytest.approx(2.)
    assert report["min_envelope_gap_m"] > .15
    assert report["repair_durations_s"] == [41., 4.9]
    assert report["bypass_stock_duration_s"] == 66.8
    assert report["static_route_verified"] and not report["wheel_physics_verified"]
    _box(ref["survey"], "BypassBlocked", 20.85, 20.95, 6.3, 6.4)
    with pytest.raises(ValueError, match="BypassBlocked"):
        fleet.audit(rows, ref)


def test_empty_direct_and_stationary_handoffs():
    rows = [_drive("A", "INFEED_LOWER", 0, 5, "SUPPLY"),
            _drive("A", "SUPPLY_TRANSPORT", 5, 28.3, "SUPPLY"),
            _drive("A", "SUPPLY_DOCK", 33.3, 1, "SUPPLY"),
            _drive("A", "APPROACH_OPEN", 34.3, 4, "LOAD"),
            _drive("A", "TRANSPORT", 39, 33.2, "DELIVER"),
            _drive("A", "TO_INSPECTION", 72.2, 16, "DELIVER"),
            _drive("A", "BACK_EMPTY", 90, 33.2),
            _drive("A", "BACK_STOCK", 123.2, 28.3)]
    ref = load_reference()
    assert fleet.audit(rows, ref)["samples"] == 151.5*120+1
    with pytest.raises(ValueError, match="wrong dock"):
        fleet.audit(rows[:1]+rows[2:], ref)


def test_conflicts_and_discontinuous_motion_rejected():
    ref = load_reference()
    dist, at = fleet._closest(np.array([[-2., 0.], [2., 0.]]))
    assert dist == 0 and at == .5/120
    with pytest.raises(ValueError, match="too close"):
        fleet.audit(_roundtrip(offset=12), ref)
    with pytest.raises(ValueError, match="incomplete loaded"):
        fleet.audit(_roundtrip()[:-2], ref)
    rows = _roundtrip()
    rows[-2]["part_id"] = "TUBE_03"
    with pytest.raises(ValueError, match="changed part"):
        fleet.audit(rows, ref)
    rows = _roundtrip()
    rows[-1]["end"] -= 1
    with pytest.raises(ValueError, match="duration"):
        fleet.audit(rows, ref)
