"""Geometry and units for the uncalibrated tool-change scene, without Kit."""
import json
import math

import pytest

from fdw_sim.visualization.tool_rack import build_rack

G = (.54, .6, .33)
T = (.84, .6, .33)


def _stage(meters=1., kg=1.):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    UsdPhysics.SetStageKilogramsPerUnit(stage, kg)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    grip = UsdGeom.Xform.Define(stage, "/Grip")
    grip.AddTranslateOp().Set(Gf.Vec3d(*G)/meters)
    grip.AddRotateXOp().Set(180)
    UsdPhysics.RigidBodyAPI.Apply(grip.GetPrim())
    return stage


@pytest.mark.parametrize("meters,kg", [(1., 1.), (.01, .001)])
def test_flange_to_tip_and_mass_properties(meters, kg):
    stage = _stage(meters, kg)
    from pxr import UsdGeom, UsdPhysics
    r = build_rack(stage, G, T, "/Grip")
    json.dumps(r, allow_nan=False)
    assert not r["calibrated_tcp"] and r["synthetic_tool"]
    assert r["torch_length_m"] == pytest.approx(.250)
    body = stage.GetPrimAtPath(r["torch_path"])
    tcp = stage.GetPrimAtPath(r["tcp_path"])
    assert tcp.GetParent() == body
    cache = UsdGeom.XformCache()
    assert tuple(cache.GetLocalToWorldTransform(body).ExtractTranslation()*meters) == pytest.approx(T)
    tip = tuple(cache.GetLocalToWorldTransform(tcp).ExtractTranslation()*meters)
    assert tip == pytest.approx((T[0], T[1], T[2]-.250))
    assert body.HasAPI(UsdPhysics.RigidBodyAPI)
    assert not UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get()
    assert body.GetAttribute("physxRigidBody:disableGravity").Get() is False
    inertia = UsdPhysics.MassAPI(body)
    assert inertia.GetMassAttr().Get()*kg == pytest.approx(.35)
    assert tuple(inertia.GetCenterOfMassAttr().Get()*meters) == pytest.approx((0., 0., -.125))
    diag = tuple(inertia.GetDiagonalInertiaAttr().Get()*(kg*meters**2))
    transverse = .35*(3*.03**2+.25**2)/12
    assert diag == pytest.approx((transverse, transverse, .35*.03**2/2))
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert r["rack_collision_enabled"]
    structural = set(r["structural_colliders"])
    assert {str(p.GetPath()) for p in colliders} == set(r["torch_collider_paths"]) | structural
    assert all(p.GetParent() == body and p.IsA(UsdGeom.Cylinder) for p in colliders
               if str(p.GetPath()) not in structural)
    for name in ("Gripper", "Torch"):
        assert r[name.lower()+"_collar_path"]+"/Rim" in structural
        for side in ("Front", "Rear"):
            assert f"{r['rack_path']}/{name}/{side}/Seat" in structural
    assert not any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse())
    assert not stage.GetPrimAtPath("/Grip").HasAPI(UsdPhysics.MassAPI)


@pytest.mark.parametrize("meters", [1., .01])
def test_visual_collars_sit_on_rack_without_blocking_vertical_lift(meters):
    stage = _stage(meters)
    from pxr import UsdGeom
    r = build_rack(stage, G, T, "/Grip")
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])

    def bounds(path):
        bb = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        return tuple(bb.GetMin()*meters), tuple(bb.GetMax()*meters)

    assert bounds(r["rack_path"])[0][2] == pytest.approx(-.05)
    assert bounds(r["torch_path"]+"/Wire")[0][2] == pytest.approx(T[2]-.25)
    for key, (x,y,z) in (("Gripper", G), ("Torch", T)):
        bottom, top = bounds(r[key.lower()+"_collar_path"])
        assert bottom == pytest.approx((x-.082, y-.082, z-.026))
        assert top == pytest.approx((x+.082, y+.082, z))
        for direction in ("Front", "Rear"):
            low, high = bounds(f"{r['rack_path']}/{key}/{direction}/Seat")
            assert high[2] == pytest.approx(bottom[2], abs=1e-7)
            assert low[0] < x < high[0]
            # Each seat extends under the collar rim while clearing the tool's shank.
            assert .045 < min(abs(low[1]-y), abs(high[1]-y)) < .082
    with pytest.raises(ValueError, match="already present"):
        build_rack(stage, G, T, "/Grip")


@pytest.mark.parametrize("t", [G, (.84, .6, .2), (.84, math.nan, .3), (.84, .6)])
def test_unsafe_geometry_fails_before_building(t):
    stage = _stage()
    with pytest.raises(ValueError):
        build_rack(stage, G, t, "/Grip")
    assert not stage.GetPrimAtPath("/World/WeldTorch")
    assert not stage.GetPrimAtPath("/World/ToolRack")
    assert not stage.GetPrimAtPath("/Grip/DockCollar")
