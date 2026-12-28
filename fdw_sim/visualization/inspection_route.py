"""Stop, turn and drive from the welding dock to the inspection dock.

Refresh the workshop survey from the repository root before the isolated test:
    "$ISAACSIM_PYTHON_EXE" -m fdw_sim.visualization.inspection_route fdw_sim/logs/inspection_nav.json

Only the survey needs Isaac. The route moves a kinematic carrier. A successful
map audit says nothing about wheel dynamics or retention of the free pipe.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import pairwise
import math

from fdw_sim.cells.material.material_cell import AMR, MaterialCell
from fdw_sim.cells.material.traffic import StaticObstacle, blocked_obstacle_ids
from fdw_sim.visualization.inspection_bench import SUPPORT_XY_BOUNDS_M
from fdw_sim.visualization.pipe_fixture import (
    CRADLE_HEIGHT_M, PIPE_DOCK_XY_M, PIPE_LENGTH_M, PIPE_RADIUS_M,
)

INSPECTION_DOCK_XY_M = (34.6, 4.4)
_NO_SURVEY = object()
_JERK_TIME = .2  # seconds to ramp acceleration up or down
_DRIVE = (.93, .44)  # m/s, m/s²
_TURN = (.78, .63)  # rad/s, rad/s²


@dataclass(frozen=True)
class _Leg:
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    duration: float
    ramp: float

    @classmethod
    def build(cls, start, end):
        turn = start[:2] == end[:2]
        speed, acceleration = _TURN if turn else _DRIVE
        distance = abs(end[2] - start[2]) if turn else math.dist(start[:2], end[:2])
        ramp = speed / acceleration + _JERK_TIME
        # The two symmetric ramps cover exactly one ramp at cruise speed.
        # Round up to frame boundaries shared by 30, 60, 120 and 240 Hz.
        duration = math.ceil(10 * max(2 * ramp, distance / speed + ramp)) / 10
        return cls(start, end, duration, ramp)

    def sample(self, t):
        if t <= 0:
            return self.start
        if t >= self.duration:
            return self.end
        u = min(t, self.duration - t)
        j, r = _JERK_TIME, self.ramp
        if u < r:
            # Integrate the three constant-jerk intervals (+J, 0, -J)
            # for unit cruise speed. Mirror this displacement on braking.
            s = (u**3 - max(0., u-j)**3 - max(0., u-r+j)**3) / (6*j*(r-j))
        else:
            s = u - r/2
        fraction = s / (self.duration - r)
        if t > self.duration/2:
            fraction = 1 - fraction
        return tuple(a + (b-a)*fraction for a, b in zip(self.start, self.end))


class InspectionRoute:
    """Absolute workshop XY in metres and continuous yaw in radians."""

    # Leave the west side vertically. Cross the aisle between the inspection
    # workbench and the CNC bender without turning on a loaded moving deck.
    waypoints = (PIPE_DOCK_XY_M, (PIPE_DOCK_XY_M[0], 4.75), INSPECTION_DOCK_XY_M)

    def __init__(self):
        poses = [(*self.waypoints[0], 0.)]
        for a, b in pairwise(self.waypoints):
            yaw = math.atan2(b[1]-a[1], b[0]-a[0])
            poses.extend([(*a, yaw), (*b, yaw)])
        poses.append((*self.waypoints[-1], math.pi/2))
        self._legs = tuple(_Leg.build(a, b) for a, b in pairwise(poses))
        self.duration = round(sum(leg.duration for leg in self._legs), 1)

    def sample(self, t: float) -> tuple[float, float, float]:
        """Clamp finite simulation time to the two stationary dock poses."""
        if not math.isfinite(t):
            raise ValueError("expected finite route time")
        for leg in self._legs:
            if t <= leg.duration:
                return leg.sample(t)
            t -= leg.duration
        return self._legs[-1].end

    def audit(self, survey=_NO_SURVEY) -> dict:
        """An omitted survey describes the profile. A supplied survey must pass."""
        report = dict(status="PROFILE_ONLY", static_route_verified=False,
                      waypoints_m=self.waypoints, duration_s=self.duration,
                      leg_durations_s=[leg.duration for leg in self._legs],
                      distance_m=sum(math.dist(a, b) for a, b in pairwise(self.waypoints)),
                      speed_limit_m_s=_DRIVE[0], acceleration_limit_m_s2=_DRIVE[1],
                      yaw_speed_limit_rad_s=_TURN[0], yaw_acceleration_limit_rad_s2=_TURN[1])
        if survey is not _NO_SURVEY:
            try:
                report.update(_verify_survey(survey, self.waypoints))
            except (KeyError, TypeError, IndexError, OverflowError) as exc:
                raise ValueError(f"invalid workshop survey: {exc}") from exc
            report.update(status="PASSED", static_route_verified=True)
        return report


def _verify_survey(data, waypoints):
    nav = data["navigation"]
    if (nav["source"] != "usd" or nav["units"] != "meters"
            or type(nav["floor_height_m"]) not in (float, int) or nav["floor_height_m"] != 0):
        raise ValueError("expected a measured metre-scale workshop at Z=0")
    docks = data["docks"]
    if (tuple(docks["WELDING_CELL_01"]) != waypoints[0]
            or tuple(docks["INSPECTION_CELL_01"]) != waypoints[-1]):
        raise ValueError("workshop docks differ from the inspection route")
    boxes = [StaticObstacle(**item) for item in nav["obstacles"]]
    ids = [box.obstacle_id for box in boxes]
    required = {"/World/FDW/" + path for path in (
        "Cells/WELDING_CELL_01/Workbench", "Cells/WELDING_CELL_01/RobotArm",
        "Cells/INSPECTION_CELL_01/Workbench", "Layout/MetalForming_Machine",
        "Layout/CNC_Pipe_Bender", "Environment/OverheadCrane/Hook")}
    if (not required.issubset(ids) or len(set(ids)) != len(ids)
            or ids != [name for name, paths in nav["source_paths"] if paths]):
        raise ValueError("incomplete static workshop survey")

    def pair(key):
        x, y = data[key]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (x, y)):
            raise ValueError(f"invalid {key} dimensions")
        return x, y

    body, payload, offset = pair("footprint"), pair("payload"), pair("offset")
    clearance, height = data["clearance"], data["height"]
    # Preserve the full workshop reservation, even though the actual centred
    # tube and its V saddles occupy much less space than the reserved load.
    if (body[0] < 1.2 or body[1] < .8 or payload[0] < 2*PIPE_RADIUS_M or payload[1] < PIPE_LENGTH_M
            or any(type(v) not in (int, float) for v in (height, clearance, data["radius"]))
            or not math.isfinite(clearance) or clearance < .15
            or not math.isfinite(height) or height < .37 + CRADLE_HEIGHT_M + PIPE_RADIUS_M):
        raise ValueError("insufficient loaded MiR100 envelope")
    radius = AMR("survey", footprint_size=body, payload_footprint_size=payload,
                 payload_offset=offset).footprint_radius
    if not math.isfinite(radius) or not math.isclose(radius, data["radius"], abs_tol=1e-9):
        raise ValueError("inconsistent loaded MiR100 sweep radius")
    margin = radius + clearance
    bounds = MaterialCell._inset_bounds(nav["bounds"], margin)
    boundary = nav["boundary_polygon"]
    if not bounds or not boundary or not data["bays"]:
        raise ValueError("missing workshop bounds or parking bays")
    obstacles = [box.inflated(margin) for box in boxes]
    # The isolated receiver extends south of the surveyed workbench. Include
    # its support and plate plus 1 mm for single-precision USD dimensions.
    support = StaticObstacle("ReceiverSupport", *SUPPORT_XY_BOUNDS_M)
    obstacles.append(support.inflated(margin + .001))
    obstacles.extend((bay, 2*radius + clearance) for bay in data["bays"])
    for a, b in pairwise(waypoints):
        blocked = blocked_obstacle_ids(a, b, obstacles, bounds=bounds,
                                       convex_boundary=boundary, boundary_margin=margin)
        if blocked:
            raise ValueError(f"blocked inspection route {a} to {b}: {blocked}")
    return dict(source=nav["source"], obstacle_count=len(boxes), bounds_m=nav["bounds"],
                surveyed_height_m=height, parking_bays_m=data["bays"], footprint_m=body,
                payload_m=payload, payload_offset_m=offset, sweep_radius_m=radius,
                clearance_m=clearance, obstacle_inflation_m=margin,
                additional_receiver_support_bounds_m=support.bounds)


def _survey(output):
    """Load the regular workshop in headless mode without dispatching jobs."""
    import json
    from pathlib import Path
    from scripts.run_poc1 import build_simulation, load_config

    config = Path(__file__).resolve().parents[1] / "config" / "poc1_quality_disposition.yaml"
    sim = build_simulation(load_config(config), mode_override="isaac", headless_override=True)
    sim.config.motion_execution = "schematic"
    sim.config.use_real_robot = sim.config.pipe_handoff = True
    sim.config.enable_ik = sim.config.enable_sparks = False
    sim.start()
    try:
        viz, cell = sim.visualizer, sim.material_cell
        amr = cell.amrs[0]
        height = max(max(viz.scene.get_amr_height(a.amr_id) for a in cell.amrs),
                     max(d["height_m"] for d in viz._amr_decks.values()) +
                     CRADLE_HEIGHT_M - PIPE_RADIUS_M + viz.config.amr_payload_height_m)
        navigation = viz.scene.get_static_navigation_map(robot_height_m=height)
        survey = dict(navigation=asdict(navigation), docks=cell.dock_positions,
                      bays=[a.parking_position for a in cell.amrs], footprint=amr.footprint_size,
                      payload=amr.payload_footprint_size, offset=amr.payload_offset,
                      clearance=cell.clearance_m, radius=amr.footprint_radius, height=height)
        result = InspectionRoute().audit(survey)
        # Isaac shuts down the interpreter on some builds. Persist first.
        output.write_text(json.dumps(survey, allow_nan=False), encoding="utf-8")
        print("[INSPECTION ROUTE]", json.dumps(result, allow_nan=False), flush=True)
    finally:
        sim.stop()


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Survey and check the loaded inspection route")
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    # Keep the positional JSON filename out of Kit's stage-loading arguments.
    del sys.argv[1:]
    _survey(output)
