"""Use the surveyed west staging lane for loaded returns only."""
from itertools import pairwise
import math

from fdw_sim.visualization import parallel_fleet as fleet
from fdw_sim.visualization.auto_fleet import (
    _closest, _profile, _reverse, _station, _trace, bypass_route)
from fdw_sim.visualization.inspection_route import InspectionRoute, _Leg, _DRIVE, _verify_survey
from fdw_sim.visualization.parallel_metrics import HZ


def repair_routes():
    """Back out diagonally to the west lane without intermediate stops."""
    weld, _, inspect = InspectionRoute.waypoints
    bay = fleet.STAGING
    south = (bay[0], 4.83)  # Clear the surveyed forming machine.
    yaw = math.atan2(inspect[1]-south[1], inspect[0]-south[0])
    poses = ((*inspect, math.pi/2), (*inspect, yaw), (*south, yaw),
             (*south, math.pi/2), (*bay[:2], math.pi/2), bay, (*weld, 0.))
    legs = tuple(_Leg.build(a, b) for a, b in pairwise(poses))
    return legs[:-1], legs[-1:]


def _static(vehicles, survey):
    """Check the reverse walk as the survey requires W and I endpoints."""
    bypass, approach = repair_routes()
    poses = [bypass[0].start, *(leg.end for leg in bypass+approach)]
    points = [a[:2] for a, b in pairwise(poses) if a[:2] != b[:2]]+[poses[-1][:2]]
    route = _verify_survey(survey, list(reversed(points)))
    fleet._check_bank(points, route["obstacle_inflation_m"])
    feed, outbound = vehicles.feeds[0].legs, InspectionRoute()._legs
    routes = dict(ENTER_STOCK=vehicles.enter, BACK_STOCK=_reverse(feed), BYPASS_STOCK=bypass_route(),
                  BACK_EMPTY=_reverse(outbound), SUPPLY_TRANSPORT=feed,
                  TRANSPORT=outbound, RETURN_TO_BAY=bypass, ENTER_WELD=approach)
    return routes, points


def audit(sequence, reference):
    """Reject unreachable handoffs, temporal conflicts and intersecting envelopes."""
    sequence = sorted(sequence, key=lambda s: s["begin"])
    if not sequence or reference["dt_sec"] != 1/HZ:
        raise ValueError("missing motion or incompatible clock")
    for s in sequence:
        needs_vehicle = s["group"] in ("SUPPLY", "LOAD", "DELIVER", "BACK", "RELOAD")
        if (type(s["begin"]) is not int or type(s["end"]) is not int or not 0 <= s["begin"] < s["end"]
                or s["carrier"] not in (None, "A", "B")
                or needs_vehicle != (s["carrier"] is not None)):
            raise ValueError("invalid fleet assignment")
    vehicles = fleet.Fleet(reference["survey"])
    routes, points = _static(vehicles, reference["survey"])
    profiles = {key: _profile(tuple(legs)) for key, legs in routes.items()}
    horizon = max(s["end"] for s in sequence)
    a, b = (_trace(name, sequence, routes, profiles, horizon) for name in "AB")
    distance, when = _closest(a-b)
    # Each swept-disk centre deviates from its interpolation chord by at
    # most max_abs_acceleration * dt² / 8. Turns occur in place.
    bound = 2*_DRIVE[1]/(8*HZ**2)
    if distance-bound < vehicles.required:
        raise ValueError(f"AMRs too close at {when:.5f}s: {distance:.6f} m")
    return dict(status="PASSED_SCHEDULED_FLEET", samples=horizon+1,
                static_route_verified=True, wheel_physics_verified=False,
                obstacle_count=vehicles.audit["obstacle_count"],
                min_center_distance_m=distance, closest_time_s=when,
                min_envelope_gap_m=distance-2*vehicles.radius,
                min_center_distance_required_m=vehicles.required,
                interpolation_error_bound_m=bound, repair_waypoints_m=points,
                bypass_stock_duration_s=len(profiles["BYPASS_STOCK"])/HZ,
                repair_durations_s=[len(profiles[k])/HZ for k in ("RETURN_TO_BAY", "ENTER_WELD")])
