"""Geometry and contact ownership for the three destination racks."""
import json

import numpy as np
import pytest

from fdw_sim.visualization.sort_racks import RACKS, build_sort_racks


def _stage(scale=1.):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, scale)
    UsdGeom.SetStageUpAxis(stage, "Z")
    return stage


@pytest.mark.parametrize("scale", [1., .01])
def test_separate_static_racks_and_identifiable_markers(scale):
    stage = _stage(scale)
    from pxr import UsdGeom, UsdPhysics, UsdShade
    material = UsdShade.Material.Define(stage, "/World/Material")
    racks = build_sort_racks(stage, material)
    json.dumps(racks, allow_nan=False)
    assert set(racks) == {"SHIPPING", "REWELD", "REJECT"}
    bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])

    def extent(path):
        box = bounds.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        return np.array([box.GetMin(), box.GetMax()])*scale

    colliders, colors = set(), set()
    right = .07
    for name in ("SHIPPING", "REWELD", "REJECT"):
        rack = racks[name]
        root = rack["root_path"]
        low, high = extent(root)
        assert right < low[0] < high[0] < 1.87
        right = high[0]
        assert -.90 < low[1] < high[1] < .90
        assert low[2] == pytest.approx(-.05, abs=1e-6)
        assert extent(root+"/Base")[0, 2] == pytest.approx(-.05, abs=1e-6)
        center = np.array(RACKS[name])
        assert rack["center_parent_m"] == pytest.approx(center)
        assert len(set(rack["support_paths"])) == 4
        assert set(rack["support_paths"]) <= set(rack["collider_paths"])
        for i, path in enumerate(rack["support_paths"]):
            mid = extent(path).mean(axis=0)
            assert mid[1]-center[1] == pytest.approx(-.18 if i < 2 else .18)
            assert np.linalg.norm((mid-center)[[0, 2]]) == pytest.approx(.0625)
        for path in rack["collider_paths"]:
            prim = stage.GetPrimAtPath(path)
            assert prim.HasAPI(UsdPhysics.CollisionAPI) and path not in colliders
            bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            assert bound.GetPath() == material.GetPath()
            colliders.add(path)
        # All placards must clear the pipe end by at least 50 mm.
        assert extent(root+"/Placard")[1, 1] < center[1]-rack["pipe_length_m"]/2-.05
        symbol = UsdGeom.Mesh.Get(stage, root+"/Placard/Symbol")
        color = symbol.GetDisplayColorAttr().Get()[0]
        assert color == UsdGeom.Cube.Get(stage, root+"/Base").GetDisplayColorAttr().Get()[0]
        colors.add(tuple(color))
    assert len(colors) == 3
    assert not any(p.HasAPI(UsdPhysics.RigidBodyAPI) or p.IsA(UsdPhysics.Joint)
                   for p in stage.Traverse())
    assert {str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)} == colliders


def test_invalid_rack_build_is_rejected_before_authoring():
    stage = _stage()
    from pxr import UsdGeom, UsdShade
    other = _stage()
    with pytest.raises(ValueError, match="material"):
        build_sort_racks(stage, UsdShade.Material.Define(other, "/Material"))
    UsdGeom.SetStageUpAxis(stage, "Y")
    with pytest.raises(ValueError, match="Z-up"):
        build_sort_racks(stage, None)
    assert not list(stage.Traverse())
    UsdGeom.SetStageUpAxis(stage, "Z")
    build_sort_racks(stage, None)
    with pytest.raises(ValueError, match="already exist"):
        build_sort_racks(stage, None)
