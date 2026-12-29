"""Check commanded two-carrier motion on the measured workshop footprint.

These are planar stop/turn/drive profiles for a schedule, with the loaded
envelope retained even on empty legs. No wheel or payload physics is run.
"""
from functools import lru_cache
from itertools import pairwise
import math

import numpy as np

from . import parallel_fleet as fleet
from .inspection_route import InspectionRoute, _Leg, _DRIVE, _verify_survey
from .line_supply import SOURCE_XY, SupplyRoute
from .parallel_metrics import HZ


def repair_routes():
    """Reverse out of inspection, bypass the weld berth, then enter from west."""
    weld, corner, inspect = InspectionRoute.waypoints
    bay = fleet.STAGING
    south = (bay[0], corner[1])
    yaw = math.atan2(inspect[1]-corner[1], inspect[0]-corner[0])
    poses = ((*inspect, math.pi/2), (*inspect, yaw), (*corner, yaw), (*corner, 0.),
             (*south, 0.), (*south, math.pi/2), (*bay[:2], math.pi/2), bay, (*weld, 0.))
    legs = tuple(_Leg.build(a, b) for a, b in pairwise(poses))
    return legs[:-1], legs[-1:]


def _reverse(legs):
    return tuple(_Leg.build(leg.end, leg.start) for leg in reversed(legs))


def bypass_route():
    """Empty inspection return via the holding bay, avoiding the weld dock."""
    to_bay, _ = repair_routes()
    back = _reverse(SupplyRoute().legs[:-1])
    return to_bay+(_Leg.build(fleet.STAGING, back[0].start),)+back


@lru_cache(maxsize=16)
def _profile(legs):
    return np.array([leg.sample(i/HZ)[:2] for leg in legs
                     for i in range(round(leg.duration*HZ))])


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


def _station(group, phase):
    weld, _, inspect = InspectionRoute.waypoints
    if group == "SUPPLY" and phase.startswith("INFEED_"):
        return (*SOURCE_XY, 0.)
    if group == "RELOAD" or (group == "DELIVER" and (
            phase.startswith(("UNLOAD_", "INSPECT_")) or phase == "TO_INSPECTION")):
        return (*inspect, math.pi/2)
    if group in ("DELIVER", "LOAD") or (group, phase) == ("SUPPLY", "SUPPLY_DOCK"):
        return (*weld, 0.)
    raise ValueError(f"unknown fleet operation {group}/{phase}")


def _trace(name, sequence, routes, profiles, steps):
    pose = (*SOURCE_XY, 0.) if name == "A" else fleet.BERTH
    trace = np.empty((steps+1, 2))
    cursor, waiting = 0, None
    for s in sequence:
        if s["carrier"] != name:
            continue
        begin, end = s["begin"], s["end"]
        if not cursor <= begin < end:
            raise ValueError(f"AMR {name} overlapping assignments")
        trace[cursor:begin] = pose[:2]
        phase = s["phase"]
        if phase == "BACK_LOADED":
            job = (s["part_id"], s["attempt"])
            if waiting is None:
                phase, waiting = "RETURN_TO_BAY", job
            elif waiting == job:
                phase, waiting = "ENTER_WELD", None
            else:
                raise ValueError(f"AMR {name} loaded return changed part")
        elif waiting is not None:
            raise ValueError(f"AMR {name} left the repair bay without its load")
        if phase in routes:
            legs = routes[phase]
            if pose != legs[0].start or end-begin != len(profiles[phase]):
                raise ValueError(f"AMR {name} inconsistent start or duration for {phase} at {begin/HZ}s")
            trace[begin:end] = profiles[phase]
            pose = legs[-1].end
        else:
            if pose != _station(s["group"], phase):
                raise ValueError(f"AMR {name} at wrong dock for {phase} at {begin/HZ}s")
            trace[begin:end] = pose[:2]
        cursor = end
    if waiting is not None:
        raise ValueError(f"AMR {name} incomplete loaded return")
    trace[cursor:] = pose[:2]
    return trace


def _closest(relative):
    """Minimize relative distance on every 1/120 s chord, including stops."""
    delta = np.diff(relative, axis=0)
    length2 = np.einsum("ij,ij->i", delta, delta)
    dot = np.einsum("ij,ij->i", relative[:-1], delta)
    fraction = np.divide(-dot, length2, out=np.zeros_like(dot), where=length2 > 0.)
    fraction.clip(0., 1., out=fraction)
    near = relative[:-1]+fraction[:, None]*delta
    distance2 = np.einsum("ij,ij->i", near, near)
    step = int(distance2.argmin())
    return math.sqrt(distance2[step]), float((step+fraction[step])/HZ)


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
