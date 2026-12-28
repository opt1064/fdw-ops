"""Passive dock geometry only: no Isaac, physics simulation or grasp authorization."""
import json
import math
from unittest.mock import Mock

import pytest

from fdw_sim.messaging.bus import InMemoryBus
from fdw_sim.visualization.handoff_geometry import measure_handoff_geometry
from fdw_sim.visualization.scene_builder import SceneBuilder, SceneConfig
from fdw_sim.visualization.workshop_visualizer import WorkshopVisualizer, WorkshopVizConfig


@pytest.fixture
def workshop():
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, Sdf

    scene = SceneBuilder.__new__(SceneBuilder)
    scene.config = SceneConfig(root_prim_path="/World/FDW")
    scene._Usd, scene._UsdGeom, scene._Gf, scene._UsdShade, scene._Sdf = Usd, UsdGeom, Gf, UsdShade, Sdf
    scene._cell_prims, scene._part_prims, scene._material_cache = {}, {}, {}
    scene._stage = stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.Xform.Define(stage, "/World/FDW")
    cell = scene.add_cell_workbench("W", (25.1, 10.75, 0), size=(1.8, 1.8, .8))
    scene.add_part("pipe", (25.1, 8.7, .28))
    arm = cell + "/RobotArm"
    UsdGeom.Xform.Define(stage, arm).AddTranslateOp().Set((0, -.3, .85))
    # Synthetic rigid chain. Each Jn is expressed in its own parent body.
    offsets = [(0, 0, .245), (0, 0, 0), (0, 0, .54), (0, 0, 0), (.54, 0, 0), (0, -.15, 0)]
    for i in range(7):
        body = UsdGeom.Xform.Define(stage, f"{arm}/L{i}")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        if i:
            joint = UsdPhysics.RevoluteJoint.Define(stage, f"{arm}/J{i}")
            joint.CreateBody0Rel().SetTargets([f"{arm}/L{i-1}"])
            joint.CreateBody1Rel().SetTargets([f"{arm}/L{i}"])
            joint.CreateLocalPos0Attr().Set(offsets[i-1])
    UsdGeom.Xform.Define(stage, arm + "/L6/flange").AddTranslateOp().Set((.16, 0, 0))
    return scene


def _delivery(scene, mode):
    viz = WorkshopVisualizer(InMemoryBus(), WorkshopVizConfig(use_real_robot=True, motion_execution=mode))
    viz.scene = scene
    viz.register_cell("W", "welding", (25.1, 10.75, 0))
    viz._material_cell = Mock()
    # Deliberately different AMR coordinates: the source must be the actual USD part.
    viz._on_amr_delivered("pipe", "W", (0, 0, 0), "AMR1", "transfer_1")
    viz._material_cell.confirm_pickup.assert_not_called()
    json.dumps(viz.handoff_geometry_reports, allow_nan=False)
    return viz


@pytest.mark.parametrize("mode", ["verified", "schematic"])
def test_delivery_observation_does_not_change_motion_or_custody(workshop, mode):
    before = workshop._stage.GetRootLayer().ExportToString()
    viz = _delivery(workshop, mode)
    assert workshop._stage.GetRootLayer().ExportToString() == before
    assert bool(viz._pick_context) == (mode == "schematic")
    assert bool(viz._blocked_deliveries) == (mode == "verified")
    report, = viz.handoff_geometry_reports
    assert report["status"] == "MEASURED" and not report["errors"]
    assert report["transfer_id"] == "transfer_1" and report["motion_execution"] == mode
    assert not report["physical_handoff_verified"]
    assert report["payload_center_world_m"] == pytest.approx([25.1, 8.7, .28])
    assert report["destination_world_m"] == pytest.approx([24.47, 10.75, .9525])
    assert report["horizontal_distance_m"] == pytest.approx(math.hypot(.63, 2.05))
    assert report["vertical_delta_m"] == pytest.approx(.6725)
    assert report["payload"]["length_m"] == pytest.approx(.525)
    assert report["payload"]["transverse_diameters_m"] == pytest.approx([.105, .105])
    assert report["destination_vertical_gap_to_buffer_m"] == pytest.approx(0, abs=1e-7)
    assert "nominal_payload_below_buffer_top" not in report["blockers"]
    assert {"payload_not_dynamic", "payload_collision_unavailable", "input_buffer_collision_unavailable",
            "outside_fixture_horizontal_range", "outside_fixture_same_height_transfer",
            "different_from_test_block_shape"} <= set(report["blockers"])
    assert report["arm_base_world_m"] == pytest.approx([25.1, 10.45, .85])
    reach = report["reach_screen"]
    assert reach["pivot_world_m"] == pytest.approx([25.1, 10.45, 1.095])
    assert reach["flange_radius_upper_bound_m"] == pytest.approx(1.39)
    assert reach["minimum_extra_reach_from_flange_m"] == pytest.approx(math.hypot(1.75, .815) - 1.39)


def test_world_units_and_destination_use_parts_parent(workshop):
    from pxr import UsdGeom, UsdPhysics
    stage = workshop._stage
    UsdGeom.SetStageMetersPerUnit(stage, .01)
    root = UsdGeom.Xform(stage.GetPrimAtPath("/World/FDW"))
    root.AddTranslateOp().Set((100, 200, 300))
    root.AddRotateZOp().Set(90)
    parts = UsdGeom.Xform.Define(stage, "/World/FDW/Parts")
    parts.AddTranslateOp().Set((10, 0, 0))
    pipe = stage.GetPrimAtPath(workshop.get_part_path("pipe"))
    UsdPhysics.RigidBodyAPI.Apply(pipe)
    UsdPhysics.CollisionAPI.Apply(pipe)
    report = _delivery(workshop, "verified").handoff_geometry_reports[0]
    assert report["payload_center_world_m"] == pytest.approx([.913, 2.351, 3.0028])
    assert report["destination_world_m"] == pytest.approx([.8925, 2.3447, 3.009525])
    assert report["arm_base_world_m"] == pytest.approx([.8955, 2.251, 3.0085])
    assert report["payload"]["length_m"] == pytest.approx(.00525)
    assert report["status"] == "PARTIAL" and "buffer_height_unknown" in report["blockers"]
    assert "destination_vertical_gap_to_buffer_m" not in report
    assert report["reach_screen"]["flange_radius_upper_bound_m"] == pytest.approx(.0139)
    assert "payload_not_dynamic" not in report["blockers"]
    assert "payload_collision_unavailable" not in report["blockers"]
    assert not report["physical_handoff_verified"]


def test_invalid_chain_keeps_payload_measurement_but_omits_reach(workshop):
    from pxr import UsdPhysics
    joint = UsdPhysics.Joint(workshop._stage.GetPrimAtPath(workshop.get_cell_path("W") + "/RobotArm/J3"))
    joint.CreateJointEnabledAttr(False)
    result = _delivery(workshop, "verified").handoff_geometry_reports[0]
    assert result["status"] == "PARTIAL" and result["errors"]
    assert result["reach_screen"] is None and result["arm_base_world_m"] is None
    assert result["vertical_delta_m"] == pytest.approx(.6725)


def test_legacy_pipe_height_intersects_marker(workshop):
    result = measure_handoff_geometry(workshop, "W", "pipe", (24.47, 10.75, .95), "fanuc_crx10ia")
    assert result["destination_vertical_gap_to_buffer_m"] == pytest.approx(-.0025, abs=1e-7)
    assert "nominal_payload_below_buffer_top" in result["blockers"]


def test_cube_reports_actual_bottom_of_rotated_box(workshop):
    from pxr import UsdGeom
    workshop.add_part("box", (25.1, 8.7, .28), size=.1, shape="cube")
    box = UsdGeom.Cube(workshop._stage.GetPrimAtPath(workshop.get_part_path("box")))
    box.AddRotateXOp().Set(45)
    report = measure_handoff_geometry(workshop, "W", "box", (24.47, 10.75, .95), "fanuc_crx10ia")
    assert report["status"] == "MEASURED"
    assert report["destination_vertical_gap_to_buffer_m"] == pytest.approx(.05-.05*math.sqrt(2), abs=1e-7)
    assert "nominal_payload_below_buffer_top" in report["blockers"]


def test_invalid_payload_never_exports_nonfinite_dimensions(workshop):
    from pxr import UsdGeom
    prim = workshop._stage.GetPrimAtPath(workshop.get_part_path("pipe"))
    UsdGeom.Cylinder(prim).GetRadiusAttr().Set(math.nan)
    result = measure_handoff_geometry(workshop, "W", "pipe", (1, 2, 3), "fanuc_crx10ia")
    assert result["status"] == "UNAVAILABLE" and result["errors"]
    json.dumps(result, allow_nan=False)


def test_fake_scene_records_failure_without_blocking_existing_schematic():
    viz = _delivery(object(), "schematic")
    assert "W" in viz._pick_context
    report, = viz.handoff_geometry_reports
    assert report["status"] == "UNAVAILABLE" and report["errors"]
    assert report["payload_center_world_m"] is None
