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
