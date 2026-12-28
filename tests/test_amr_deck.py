"""OpenUSD deck placement checks, without contact simulation."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fdw_sim.messaging.bus import InMemoryBus
from fdw_sim.visualization.workshop_visualizer import WorkshopVisualizer, WorkshopVizConfig
from test_navigation_geometry import _builder


def _mir(scene, *, x=0., y=0., top=.354, half=.2):
    from pxr import UsdGeom
    stage = scene._stage
    root = "/World/FDW/AMRs/Mir"
    scene._amr_prims["A"] = root
    UsdGeom.Xform.Define(stage, root)
    for name in ("mir_100_base", "mir_100_base_1"):
        mesh = UsdGeom.Mesh.Define(stage, f"{root}/Geometry/base_footprint/{name}/{name}")
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreatePointsAttr([(x+a*half, y+b*half, top) for a, b in
                               ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        mesh.CreateFaceVertexCountsAttr([3, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    # An accessory above the deck must not determine the payload center.
    accessory = UsdGeom.Cube.Define(stage, root + "/Sensor")
    accessory.CreateSizeAttr(.02)
    accessory.AddTranslateOp().Set((-.25, .25, .6))
    return root


@pytest.mark.parametrize("asset, expected", [("mir100", .354), ("placeholder", .2)])
def test_centered_pipe_uses_actual_deck_and_measured_height(monkeypatch, asset, expected):
    scene = _builder()
    scene.add_amr_usd = lambda *a, **kw: _mir(scene)
    monkeypatch.setattr("fdw_sim.visualization.workshop_visualizer.SceneBuilder", lambda cfg: scene)
    cfg = WorkshopVizConfig(use_real_amr=asset == "mir100", show_ceiling_lights=False,
                            show_factory_walls=False, show_workshop_layout=False, show_robot_arm=False,
                            use_real_robot=True, skip_auto_camera=True)
    viz = WorkshopVisualizer(InMemoryBus(), cfg)
    viz.register_amr("A", (2., 3., 0.), heading=.6)
    viz.register_cell("W", "welding", (5., 3., 0.))
    amr = SimpleNamespace(amr_id="A", position=(5., 1.), heading=1.1, payload_part_id="P",
                          last_delivered_command_id="delivery", last_delivered_part_id="P",
                          last_delivered_to="W")
    viz._material_cell = Mock(amrs=[amr], payload_geometry_issues={}, validated_payloads=set())
    scene.get_static_navigation_map = Mock(return_value=SimpleNamespace(
        obstacles=(), bounds=(-20,20,-20,20), source="test", floor_height_m=1.,
        boundary_polygon=((-20,-20),(20,-20),(20,20),(-20,20))))
    viz.build_scene()
    height = scene.get_static_navigation_map.call_args.kwargs["robot_height_m"]
    assert height == pytest.approx(expected + cfg.amr_payload_height_m)
    # A different diameter must not inherit the nominal 52.5 mm radius.
    original = scene.add_part
    scene.add_part = lambda *a, **kw: original(*a, size=.2, **kw)
    viz.spawn_part("P", "test", "W")
    viz._update_amr_positions(.1)
    row, = viz.handoff_geometry_reports
    assert "weld_jig" not in row
    assert scene._stage.GetPrimAtPath(scene.get_cell_path("W") + "/InputBuffer")
    assert row["payload_center_world_m"] == pytest.approx([5., 1., 1. + expected + .07])
    assert row["amr_deck"]["payload_bottom_gap_m"] == pytest.approx(0., abs=1e-7)
    assert row["amr_deck"]["top_world_z_m"] == pytest.approx(1. + expected)
    assert row["amr_deck"]["source"] == asset
    assert not row["amr_deck"]["physical_contact_verified"]


@pytest.mark.parametrize("kwargs", [dict(x=.4), dict(half=.001), dict(top=-.2)])
def test_mir_deck_rejects_offset_tiny_or_invalid_surface(kwargs):
    scene = _builder()
    _mir(scene, **kwargs)
    with pytest.raises(ValueError, match="height|surface"):
        scene.get_amr_deck("A", "mir100")


def test_mir_deck_requires_both_surfaces_to_agree_and_leaves_other_assets_alone():
    scene = _builder()
    from pxr import UsdGeom
    root = _mir(scene)
    path = root + "/Geometry/base_footprint/mir_100_base_1/mir_100_base_1"
    UsdGeom.Mesh(scene._stage.GetPrimAtPath(path)).AddTranslateOp().Set((0, 0, .05))
    with pytest.raises(ValueError, match="disagree"):
        scene.get_amr_deck("A", "mir100")
    scene._stage.RemovePrim(path)
    with pytest.raises(ValueError, match="missing"):
        scene.get_amr_deck("A", "mir100")
    assert scene.get_amr_deck("A", "nova_carter") is None


def _pipe_workshop(monkeypatch, half=.222, **overrides):
    scene = _builder()
    from pxr import UsdGeom

    def robot(cell_id, robot_name, offset):
        # A visual stand-in for measuring mount placement, without a kinematic chain.
        path = scene.get_cell_path(cell_id) + "/RobotArm"
        base = UsdGeom.Xform.Define(scene._stage, path)
        base.AddTranslateOp().Set(offset)
        UsdGeom.Cube.Define(scene._stage, path + "/Base").CreateSizeAttr(.2)
        return base

    scene.add_real_robot_arm = robot
    scene.add_amr_usd = lambda *a, **kw: _mir(scene, half=half)
    scene.get_static_navigation_map = Mock(wraps=scene.get_static_navigation_map)
    monkeypatch.setattr("fdw_sim.visualization.workshop_visualizer.SceneBuilder", lambda cfg: scene)

    def screen(stage, path, meters, center):
        frame = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
        matrix = [[frame[i][j] for i in range(4)] for j in range(4)]
        return list(frame.ExtractTranslation()), {"base_world_matrix_m": matrix}

    monkeypatch.setattr("fdw_sim.visualization.handoff_geometry._fanuc_screen", screen)
    cfg = WorkshopVizConfig(pipe_handoff=True, use_real_robot=True, enable_ik=False,
                            skip_auto_camera=True, enable_sparks=False, show_workshop_layout=False,
                            show_ceiling_lights=False, show_factory_walls=False,
                            amr_footprint_size=(1.2, 1.0032751), **overrides)
    viz = WorkshopVisualizer(InMemoryBus(), cfg)
    viz.register_cell("WELDING_CELL_01", "welding", (25.1, 10.75, 0.))
    viz.register_amr("A", (2., 3., 0.), heading=.6)
    amr = SimpleNamespace(amr_id="A", position=(2., 3.), heading=.6, payload_part_id=None,
                          last_delivered_command_id=None, last_delivered_part_id=None,
                          last_delivered_to=None)
    viz._material_cell = Mock(amrs=[amr], payload_geometry_issues={}, validated_payloads=set())
    viz.build_scene()
    return viz, scene, amr


def test_west_pipe_dock_seat_mount_and_turning_envelope(monkeypatch):
    viz, scene, amr = _pipe_workshop(monkeypatch)
    from pxr import Usd, UsdGeom
    cell = "WELDING_CELL_01"
    assert viz._navigation_docks[cell] == pytest.approx((23.23, 10.1))
    assert scene.get_static_navigation_map.call_args.kwargs["robot_height_m"] == pytest.approx(
        .354 + .4 - .0525 + viz.config.amr_payload_height_m)
    path = scene.get_cell_path(cell)
    base = scene.local_point_to_world_meters((0., 0., 0.), path + "/RobotArm")
    assert base == pytest.approx((24.31, 10.10, .85))
    plate = scene._stage.GetPrimAtPath(path + "/FanucBasePlate")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(plate).ComputeAlignedRange()
    assert tuple(bounds.GetMin()) == pytest.approx((24.205, 9.99, .8))
    assert tuple(bounds.GetMax()) == pytest.approx((24.415, 10.21, .85))
    viz.spawn_part("P", "test", cell)
    amr.payload_part_id = "P"
    for heading, position in ((.62, (20., 9.)), (-1.1, (23.23, 10.1))):
        amr.position, amr.heading = position, heading
        viz._update_amr_positions(.02)
        for root in (viz._pipe_cradles["A"]["root_path"], scene.get_part_path("P")):
            assert scene.local_point_to_world_meters((0., 0., 0.), root) == pytest.approx((*position, .754))
        end = scene.local_point_to_world_meters((0., 1., 0.), viz._pipe_cradles["A"]["root_path"])
        assert end == pytest.approx((position[0], position[1]+1, .754))
    amr.last_delivered_command_id, amr.last_delivered_part_id, amr.last_delivered_to = "cmd", "P", cell
    viz._update_amr_positions(.02)
    row, = viz.handoff_geometry_reports
    assert row["status"] == "MEASURED" and row["errors"] == []
    assert row["amr_deck"]["payload_bottom_gap_m"] == pytest.approx(.3475)
    cradle = row["pipe_cradle"]
    assert cradle["cradle_center_error_m"] == pytest.approx(0., abs=1e-7)
    assert cradle["deck_support_margin_m"] > .003
    assert cradle["footprint_m"] == pytest.approx((.18, .41))
    assert cradle["axis_world"] == pytest.approx((0, 1, 0))
    assert cradle["world_y_alignment_assumed"]
    assert not cradle["physical"] and not row["physical_handoff_verified"]
    jig = row["weld_jig"]
    assert jig["root_path"] == path + "/WeldJig"
    assert not scene._stage.GetPrimAtPath(path + "/InputBuffer")
    assert scene._stage.GetPrimAtPath(path + "/OutputBuffer")
    assert not jig["physical"] and not jig["collider_paths"]
    assert jig["seat_world_m"] == pytest.approx((24.47, 10.75, .9525))
    assert jig["seat_world_m"] == pytest.approx(row["destination_world_m"])
    assert jig["axis_world"] == pytest.approx((0., 1., 0.))
    assert jig["bench_top_m"] == pytest.approx(.8)
    assert jig["footprint_m"] == pytest.approx((.23, .60))
    assert jig["seat_error_m"] < 1e-6
    assert row["destination_vertical_gap_to_buffer_m"] == pytest.approx(0., abs=1e-6)
    assert "no_validated_workshop_grasp_adapter" in row["blockers"]
    viz._material_cell.confirm_pickup.assert_not_called()


@pytest.mark.parametrize("options,reason", [
    (dict(half=.20), "cannot support"),
    (dict(amr_clearance_m=.22), "refusing relocation"),
    (dict(use_real_amr=False), "MiR100"),
    (dict(amr_asset_name="nova_carter"), "MiR100"),
    (dict(robot_name="ur10"), "FANUC"),
])
def test_pipe_handoff_rejects_incompatible_or_obstructed_layout(monkeypatch, options, reason):
    with pytest.raises(ValueError, match=reason):
        _pipe_workshop(monkeypatch, **options)


@pytest.mark.parametrize("changed,reason", [
    ("arm", "FANUC pose"), ("cradle", "dock are not aligned"), ("pipe", "world-Y pipe"),
    ("jig", "weld jig seat"), ("rail", "weld jig rail"),
])
def test_delivery_detects_rotated_mount_or_pipe(monkeypatch, changed, reason):
    viz, scene, amr = _pipe_workshop(monkeypatch)
    from pxr import UsdGeom
    cell = "WELDING_CELL_01"
    viz.spawn_part("P", "test", cell)
    paths = {"arm": scene.get_cell_path(cell) + "/RobotArm",
             "cradle": viz._pipe_cradles["A"]["root_path"],
             "jig": scene.get_cell_path(cell) + "/WeldJig",
             "rail": scene.get_cell_path(cell) + "/WeldJig/FrontLeft",
             "pipe": scene.get_part_path("P")}
    if changed == "rail":
        scene._set_translate(paths[changed], (-.044, -.18, -.05))
    else:
        UsdGeom.Xformable(scene._stage.GetPrimAtPath(paths[changed])).AddRotateZOp().Set(5.)
    amr.position, amr.payload_part_id = (23.23, 10.1), "P"
    amr.last_delivered_command_id, amr.last_delivered_part_id, amr.last_delivered_to = "cmd", "P", cell
    viz._update_amr_positions(.02)
    row, = viz.handoff_geometry_reports
    assert row["status"] == "PARTIAL"
    assert any(reason in error for error in row["errors"])
    viz._material_cell.confirm_pickup.assert_not_called()
