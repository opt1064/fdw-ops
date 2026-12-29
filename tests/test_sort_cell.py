"""Inspect the actual USD body definitions and support transforms before PhysX starts."""
from itertools import combinations

import numpy as np
import pytest

from fdw_sim.visualization import scene_builder
from fdw_sim.visualization.sort_transfer import build_cell, RACKS, SOURCES


def test_three_independent_pipes_and_six_static_seats(monkeypatch):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, "Z")

    class Room:
        def __init__(self, config):
            pass

        def add_ground_plane(self, **kwargs):
            pass

    monkeypatch.setattr(scene_builder, "SceneBuilder", Room)
    orders = [dict(measured_offset_m=[0., 0., 0.], synthetic_gap_deg=width,
                   synthetic_gap_center_deg=angle, rack=rack)
              for rack, width, angle in [("REWELD", 11., 117.), ("REJECT", 36., 260.), ("SHIPPING", 0., None)]]
    fixtures, racks = build_cell(stage, orders)
    cache = UsdGeom.XformCache()
    assert not any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse())
    assert len([p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]) == 3
    bounds = []
    for f, order, pos in zip(fixtures, orders, SOURCES):
        body = stage.GetPrimAtPath(f["block_path"])
        assert body.HasAPI(UsdPhysics.CollisionAPI)
        assert not UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get()
        assert UsdPhysics.MassAPI(body).GetMassAttr().Get()*UsdPhysics.GetStageKilogramsPerUnit(stage) == pytest.approx(.25)
        assert cache.GetLocalToWorldTransform(body).ExtractTranslation() == pytest.approx(pos+[0, 0, .0005])
        assert not any(c.HasAPI(UsdPhysics.CollisionAPI) for c in body.GetChildren())
        assert f["target_support_paths"] == racks[order["rack"]]["support_paths"]
        for key, seat in (("support_path", pos), ("target_support_path", RACKS[order["rack"]])):
            root = stage.GetPrimAtPath(f[key])
            center = np.array(cache.GetLocalToWorldTransform(root).ExtractTranslation())
            assert center == pytest.approx(seat, abs=1e-6)
            bounds.append(center[:2])
    for a, b in combinations(bounds, 2):
        assert np.any(abs(a-b) > [.230, .600])
