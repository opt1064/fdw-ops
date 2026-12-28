"""OpenUSD geometry checks for the independent inspection receiver."""
import json

import numpy as np
import pytest

from fdw_sim.visualization.inspection_bench import build_inspection_bench, SUPPORT_XY_BOUNDS_M


ORIGIN = np.array([24.31, 10.10, .85])


def _stage(scale=1.):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, scale)
    UsdGeom.SetStageUpAxis(stage, "Z")
    return stage


@pytest.mark.parametrize("scale", [1., .01])
def test_rotated_bench_jig_and_south_footing(scale):
    stage = _stage(scale)
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    material = UsdShade.Material.Define(stage, "/World/TestMaterial")
    cell = build_inspection_bench(stage, ORIGIN, material)
    json.dumps(cell, allow_nan=False)
    bench, jig = cell["bench_path"], cell["root_path"]
    bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])

    def extent(path):
        box = bounds.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        return np.array([box.GetMin(), box.GetMax()])*scale + ORIGIN

    low, high = extent(bench+"/Workbench")
    assert low == pytest.approx([33.70, 5.55, 0.], abs=1e-6)
    assert high == pytest.approx([35.50, 7.35, .8], abs=1e-6)
    assert cell["bench_top_m"] + ORIGIN[2] == pytest.approx(high[2])
    assert extent(jig+"/Base")[0, 2] == pytest.approx(high[2])
    assert np.all(extent(jig)[0, :2] >= low[:2])
    assert np.all(extent(jig)[1, :2] <= high[:2])
    foot, plate = extent(bench+"/Footing"), extent(bench+"/FanucBasePlate")
    assert (foot[0, 0], foot[1, 0], foot[0, 1], plate[1, 1]) == pytest.approx(
        SUPPORT_XY_BOUNDS_M, abs=1e-6)
    assert foot[0, 2] == pytest.approx(0., abs=1e-6)
    assert foot[1, 1] == pytest.approx(low[1])
    assert foot[1, 2] == pytest.approx(plate[0, 2])
    assert foot[0, 1] <= plate[0, 1] < low[1] < plate[1, 1]
    assert foot[0, 0] <= plate[0, 0] < plate[1, 0] <= foot[1, 0]
    base = np.r_[plate.mean(axis=0)[:2], plate[1, 2]]
    assert base == pytest.approx([34.60, 5.48, .85])
    assert cell["base_m"] == pytest.approx(base - ORIGIN, abs=1e-6)

    tf = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(jig))
    seat = np.array(tf.ExtractTranslation())*scale
    assert seat + ORIGIN == pytest.approx([34.05, 6.16, .9525])
    assert cell["seat_m"] == pytest.approx(seat)
    assert tuple(tf.TransformDir(Gf.Vec3d(0., 1., 0.))) == pytest.approx([-1., 0., 0.])
    assert len(set(cell["support_paths"])) == 4
    for path in cell["support_paths"]:
        center = extent(path).mean(axis=0)
        assert abs(center[0]-seat[0]-ORIGIN[0]) == pytest.approx(.18)
        assert np.linalg.norm((center-ORIGIN-seat)[1:]) == pytest.approx(.0525+.010)
    for path in cell["collider_paths"] + cell["bench_colliders"]:
        prim = stage.GetPrimAtPath(path)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        assert bound.GetPath() == material.GetPath()
    assert not any(p.HasAPI(UsdPhysics.RigidBodyAPI) or p.IsA(UsdPhysics.Joint)
                   for p in stage.Traverse())


def test_optics_look_at_seat_and_stay_out_of_pickup_volume():
    stage = _stage()
    from pxr import Gf, UsdGeom, UsdLux
    cell = build_inspection_bench(stage, ORIGIN, None)
    camera = UsdGeom.Camera.Get(stage, cell["camera_path"])
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim())
    forward = transform.TransformDir(Gf.Vec3d(0., 0., -1.))
    target = np.array(cell["seat_m"]) - transform.ExtractTranslation()
    assert tuple(forward) == pytest.approx(target/np.linalg.norm(target))
    assert sum(p.IsA(UsdLux.RectLight) for p in stage.Traverse()) == 2
    bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
    for name in ("Mast", "MastFoot", "Crossbar", "Head"):
        prim = stage.GetPrimAtPath(cell["bench_path"]+"/"+name)
        low = bounds.ComputeWorldBound(prim).ComputeAlignedRange().GetMin()
        assert low[1]-cell["seat_m"][1] > .65


def test_invalid_inputs_leave_stage_unchanged():
    stage = _stage()
    from pxr import UsdGeom, UsdShade
    for bad in ([1., 2.], [0., np.nan, 3.]):
        with pytest.raises(ValueError, match="origin"):
            build_inspection_bench(stage, bad, None)
    other = _stage()
    with pytest.raises(ValueError, match="material"):
        build_inspection_bench(stage, ORIGIN, UsdShade.Material.Define(other, "/Material"))
    UsdGeom.SetStageUpAxis(stage, "Y")
    with pytest.raises(ValueError, match="Z-up"):
        build_inspection_bench(stage, ORIGIN, None)
    assert not list(stage.Traverse())
    UsdGeom.SetStageUpAxis(stage, "Z")
    build_inspection_bench(stage, ORIGIN, None)
    with pytest.raises(ValueError, match="already exists"):
        build_inspection_bench(stage, ORIGIN, None)
