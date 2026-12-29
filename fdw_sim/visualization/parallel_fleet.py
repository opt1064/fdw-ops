"""Two MiR100 carriers sharing the weld dock, with a loaded staging stop.

Times are seconds from the first physics tick's start. Route queries return
workshop XY and yaw. PhysX feedback matrices use the welding-arm stage origin.
"""
from itertools import pairwise
import math

import numpy as np

from ..cells.material.traffic import StaticObstacle, blocked_obstacle_ids
from . import line_supply, multi_supply
from .inspection_route import InspectionRoute, _Leg, _verify_survey
from .pipe_fixture import PIPE_BASE_XYZ_M, PIPE_DOCK_XY_M


ROOT_B = "/World/CarrierB"
BERTH = (16.50, 8.10, 0.)
ENTER_SEC = 50.
SUPPLY_STARTS = (0., 187., 303.1)
EMPTY_RETURNS = (269.8, 456.8)
STAGING = (20.9, PIPE_DOCK_XY_M[1], 0.)
_STOCK = line_supply.SOURCE_XY
_DRIVE_OFFSET = 14.  # Fork settles, extends, lowers and retracts before departure.


def build_second(stage, material):
    """Author the second independent deck, four V rails and visual sibling."""
    from pxr import Gf, UsdGeom
    from .inspection_transfer import build_carrier

    if stage.GetPrimAtPath(ROOT_B) or stage.GetPrimAtPath(ROOT_B+"Visual"):
        raise ValueError("second carrier already present")
    seat, deck, cradle, show = build_carrier(stage, material, root=ROOT_B)
    pose = np.eye(4)
    pose[:2, 3] = np.subtract(BERTH[:2], PIPE_BASE_XYZ_M[:2])
    pose[2, 3] = seat[2]
    op = stage.GetPrimAtPath(ROOT_B).GetAttribute("xformOp:translate")
    if not op.Set(Gf.Vec3d(*pose[:3, 3])/UsdGeom.GetStageMetersPerUnit(stage)):
        raise RuntimeError("failed to place second carrier at berth")
    show(pose)
    return seat, deck, cradle, show


class StagedSupply(line_supply.SupplyRoute):
    """Same load, turns and rail checks as a direct feed, with a dock hold."""
    def __init__(self):
        super().__init__()
        final = self.legs.pop()
        into = _Leg.build(final.start, STAGING)
        out = _Leg.build(STAGING, final.end)
        self.duration = 99.2
        self.durations["SUPPLY_TRANSPORT"] = self.duration
        self.legs.append(into)
        self.hold_start = round(sum(leg.duration for leg in self.legs), 1)
        self.hold_end = round(self.duration-out.duration, 1)
        if self.hold_end <= self.hold_start:
            raise ValueError("insufficient time for staging")
        self.legs.append(out)

    def sample(self, phase, u):
        if phase != "SUPPLY_TRANSPORT":
            return super().sample(phase, u)
        if not 0 <= u <= 1:
            raise ValueError("invalid staged transport time")
        t = self.duration*u
        if t <= self.hold_start:
            return super().sample(phase, u)
        if t <= self.hold_end:
            return STAGING
        return self.legs[-1].sample(t-self.hold_end)


def _check_bank(points, margin):
    # During arrival and departure the three slides are fully retracted.
    # The active fork reaches the dock only after the vehicle has stopped.
    x, y = _STOCK
    width = (multi_supply.COUNT-1)*multi_supply.PITCH_M+.351
    bed = StaticObstacle("retracted bank", x+line_supply._REACH-.101,
                         x+3.001, y-width, y+width).inflated(margin)
    for a, b in pairwise(points):
        if blocked_obstacle_ids(a, b, [bed]):
            raise ValueError("vehicle overlaps retracted feeder")
    return bed.bounds


class Fleet:
    """Carrier A follows the line controller. B independently supplies 02 and 03."""
    def __init__(self, survey):
        direct = line_supply.SupplyRoute()
        staged = StagedSupply()
        self.feeds = (direct, line_supply.SupplyRoute(), staged)
        start = SUPPLY_STARTS[2]+_DRIVE_OFFSET
        self.staging = tuple(round(start+t, 1) for t in (staged.hold_start, staged.hold_end))
        # B reverses west and then south, with stationary turns to keep the
        # swept footprint completely outside the bank and return rail line.
        corner = (_STOCK[0], BERTH[1])
        poses = (BERTH, (*corner, 0.), (*corner, math.pi/2),
                 (*_STOCK, math.pi/2), (*_STOCK, 0.))
        self.enter = tuple(_Leg.build(a, b) for a, b in pairwise(poses))
        self.enter_end_sec = round(ENTER_SEC+sum(leg.duration for leg in self.enter), 1)
        self.drive_windows = []
        for feed, release, back in zip(self.feeds[1:], SUPPLY_STARTS[1:], EMPTY_RETURNS):
            if (list(feed.durations)[-2] != "SUPPLY_TRANSPORT"
                    or sum(list(feed.durations.values())[:-2]) != _DRIVE_OFFSET):
                raise ValueError("supply fork timing changed")
            self.drive_windows.append((round(release+_DRIVE_OFFSET, 1), back, feed))
        direct.audit(survey)
        # Traverse both new branches in the static survey, including the
        # stationary berth and the stop on the original inbound lane.
        lane = (*direct.waypoints[:2], STAGING[:2], PIPE_DOCK_XY_M)
        points = (*reversed(lane), corner, BERTH[:2], corner, *lane,
                  *InspectionRoute.waypoints[1:])
        static = _verify_survey(survey, points)
        bed = _check_bank(points, static["obstacle_inflation_m"])
        self.radius = static["sweep_radius_m"]
        self.required = 2*self.radius+static["clearance_m"]
        self.audit = dict(static, static_route_verified=True, wheel_physics_verified=False,
                          berth_m=BERTH[:2], approach_m=[BERTH[:2], corner, _STOCK],
                          staged_route_m=lane, staging_window_s=self.staging,
                          staging_wait_s=round(self.staging[1]-self.staging[0], 1),
                          min_center_distance_required_m=self.required,
                          entry_window_s=(ENTER_SEC, self.enter_end_sec),
                          empty_return_windows_s=[(t, round(t+direct.duration, 1)) for t in EMPTY_RETURNS],
                          retracted_bank_exclusion_m=bed)
        self.minimum = math.inf
        self.closest_at = None
        self.peak_error = 0.
        self.count = 0
        self.previous = None

    def sample_b(self, t):
        if not math.isfinite(t) or t < 0.:
            raise ValueError("invalid fleet time")
        if t <= ENTER_SEC:
            return BERTH
        if t < self.enter_end_sec:
            elapsed = t-ENTER_SEC
            for leg in self.enter:
                if elapsed <= leg.duration:
                    return leg.sample(elapsed)
                elapsed -= leg.duration
        direct = self.feeds[0]
        for start, back, feed in self.drive_windows:
            if t < start:
                break
            if t < back:
                return feed.sample("SUPPLY_TRANSPORT", min(1., (t-start)/feed.duration))
            if t < back+direct.duration:
                # Empty travel retraces the direct path, without a loaded stop.
                return direct.sample("SUPPLY_TRANSPORT", max(0., 1.-(t-back)/direct.duration))
        return (*_STOCK, 0.)

    def check(self, t, pose_a, pose_b, expected_a, mobile_seat):
        """Check each measured pose and both swept disks between observations."""
        pose_a, pose_b = np.asarray(pose_a), np.asarray(pose_b)
        for actual, expected in ((pose_a, expected_a), (pose_b, self.sample_b(t))):
            if actual.shape != (4, 4) or not np.isfinite(actual).all():
                raise ValueError("invalid carrier feedback")
            if expected is None:  # A can be checked by the main controller.
                continue
            x, y, yaw = expected
            goal = (x-PIPE_BASE_XYZ_M[0], y-PIPE_BASE_XYZ_M[1], mobile_seat[2])
            error = math.dist(actual[:3, 3], goal)
            heading = math.atan2(actual[1, 0], actual[0, 0])
            if not (error <= .001 and abs(math.remainder(heading-yaw, math.tau)) <= .001):
                raise ValueError("carrier tracking failure")
            self.peak_error = max(self.peak_error, error)
        dx, dy = (float(pose_b[i, 3]-pose_a[i, 3]) for i in (0, 1))
        distance = math.hypot(dx, dy)
        closest, when = distance, t
        if self.previous is not None:
            prev, x, y = self.previous
            if not t > prev:
                raise ValueError("out-of-order carrier feedback")
            vx, vy = dx-x, dy-y
            speed2 = vx*vx+vy*vy
            if speed2 > 0.:
                fraction = min(1., max(0., -(x*vx+y*vy)/speed2))
                closest = math.hypot(x+fraction*vx, y+fraction*vy)
                when = prev+fraction*(t-prev)
        if not closest >= self.required:
            raise ValueError(f"AMRs too close at {when:.5f}s: {closest:.6f} m")
        if closest < self.minimum:
            self.minimum, self.closest_at = closest, when
        self.previous = (t, dx, dy)
        self.count += 1
        return distance

    def summary(self):
        if self.count == 0:
            raise ValueError("no carrier observations")
        return dict(samples=self.count, min_center_distance_m=self.minimum,
                    min_envelope_gap_m=self.minimum-2*self.radius,
                    min_center_distance_required_m=self.required,
                    closest_time_s=self.closest_at, max_position_error_m=self.peak_error)
