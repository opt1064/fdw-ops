"""Kinematics and analytic swept-clearance checks independent of Isaac."""
from dataclasses import asdict
import json
import math

import numpy as np
import pytest

from fdw_sim.cells.material.traffic import StaticObstacle
from fdw_sim.visualization.inspection_route import InspectionRoute


def test_stops_and_heading_on_loaded_route():
    route = InspectionRoute()
    report = route.audit()
    assert not report["static_route_verified"]
    assert route.sample(-1.) == route.sample(0.) == (23.23, 10.10, 0.)
    assert route.sample(route.duration) == route.sample(100.) == (34.6, 4.4, math.pi/2)
    for t in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            route.sample(t)
    for stop in np.cumsum(report["leg_durations_s"]):
        assert math.dist(route.sample(stop-.001), route.sample(stop+.001)) < 2e-9

    hz = 240
    n = round(route.duration*hz)
    poses = np.array([route.sample(i/hz) for i in range(n+1)])
    velocity = np.diff(poses, axis=0)*hz
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    assert speed.sum()/hz == pytest.approx(report["distance_m"], abs=1e-8)
    assert .9 < speed.max() < .95
    assert .75 < abs(velocity[:, 2]).max() < .8
    assert not np.any((speed > 1e-8) & (abs(velocity[:, 2]) > 1e-8))
    heading = np.column_stack((np.cos(poses[:-1, 2]), np.sin(poses[:-1, 2])))
    assert velocity[:, :2] == pytest.approx(speed[:, None]*heading, abs=1e-8)
    acceleration = np.diff(velocity, axis=0)*hz
    assert np.linalg.norm(acceleration[:, :2], axis=1).max() < .45
    assert abs(acceleration[:, 2]).max() < .65
    assert abs(np.diff(acceleration, axis=0)*hz).max() < 3.2


def _box(data, name, *bounds):
    nav = data["navigation"]
    path = "/World/FDW/" + name
    nav["obstacles"].append(asdict(StaticObstacle(path, *bounds)))
    nav["source_paths"].append([path, [path]])


@pytest.fixture
def survey():
    # Small synthetic subset for exercising the survey parser. The CLI checks
    # all USD obstacles from the actual headless workshop before writing JSON.
    footprint = [1.2, 1.003275]
    nav = dict(source="usd", units="meters", floor_height_m=0.,
               obstacles=[], source_paths=[], bounds=[0., 36.1, 0., 12.4],
               boundary_polygon=[[0., 0.], [36.1, 0.], [36.1, 12.4], [0., 12.4]])
    data = dict(navigation=nav, docks=dict(WELDING_CELL_01=[23.23, 10.1],
                                           INSPECTION_CELL_01=[34.6, 4.4]),
                bays=[[13.29, .942], [22.11, .942]], footprint=footprint, height=1.7015,
                payload=[1.2, .8], offset=[0., 0.], radius=math.hypot(*footprint)/2, clearance=.15)
    _box(data, "Cells/WELDING_CELL_01/Workbench", 24.2, 26., 9.85, 11.65)
    _box(data, "Cells/WELDING_CELL_01/RobotArm", 24.208, 25.01, 9.80, 10.195)
    _box(data, "Cells/INSPECTION_CELL_01/Workbench", 33.7, 35.5, 5.55, 7.35)
    _box(data, "Environment/OverheadCrane/Hook", 21.92, 22.08, 7.12, 7.28)
    _box(data, "Layout/MetalForming_Machine", 26., 28.75, 1.9, 3.6)
    _box(data, "Layout/CNC_Pipe_Bender", 29.8, 35.65, 1.7, 3.4)
    return data


def test_whole_sweep_and_new_support(survey):
    route = InspectionRoute()
    result = route.audit(survey)
    json.dumps(result, allow_nan=False)
    assert result["static_route_verified"]
    assert result["obstacle_inflation_m"] == pytest.approx(.9320743)
    # The receiver extends beyond the regular inspection table.
    with pytest.raises(ValueError, match="ReceiverSupport"):
        route.audit(dict(survey, clearance=.165))
    # A thin intrusion at the side of the second leg misses the centre line.
    _box(survey, "Needle", 29.01, 29.011, 5.405, 5.406)
    with pytest.raises(ValueError, match="Needle"):
        route.audit(survey)


def test_survey_cannot_shrink_or_ignore_the_load(survey):
    route = InspectionRoute()
    with pytest.raises(ValueError, match="radius"):
        route.audit(dict(survey, radius=.6))
    with pytest.raises(ValueError, match="envelope"):
        route.audit(dict(survey, payload=[1.2, .4]))
    with pytest.raises(ValueError, match="Workbench"):
        route.audit(dict(survey, payload=[1.2, .8], offset=[.15, 0.], radius=.85))
    with pytest.raises(ValueError, match="disk"):
        route.audit(dict(survey, bays=[[23.23, 7.5]]))
    with pytest.raises(ValueError, match="docks"):
        route.audit(dict(survey, docks=dict(survey["docks"], INSPECTION_CELL_01=[34.5, 4.4])))


def test_missing_map_geometry_and_boundary_intersections(survey):
    route = InspectionRoute()
    nav = survey["navigation"]
    with pytest.raises(ValueError, match="invalid"):
        route.audit(json.loads("null"))
    with pytest.raises(ValueError, match="envelope"):
        route.audit(dict(survey, height=True))
    with pytest.raises(ValueError, match="measured"):
        route.audit(dict(survey, navigation=dict(nav, source="layout_fixture")))
    with pytest.raises(ValueError, match="map_boundary"):
        route.audit(dict(survey, navigation=dict(nav, bounds=[0., 35., 0., 12.4])))
    with pytest.raises(ValueError, match="map_boundary"):
        route.audit(dict(survey, navigation=dict(nav,
                    boundary_polygon=[[0., 0.], [35., 0.], [35., 12.4], [0., 12.4]])))
    nav["obstacles"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        route.audit(survey)
