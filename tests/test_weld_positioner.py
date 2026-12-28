"""Rotary fixture geometry, drive semantics and no-slip assumption."""
import json
import math

import pytest

from fdw_sim.visualization.pipe_lift import build_experiment
from fdw_sim.visualization.weld_positioner import build_positioner, drive_positioner


CENTER = (.16, .65, .1025)


@pytest.fixture
def scene():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, .9999999776482582)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, "Z")
    fixture = build_experiment(stage, CENTER, .25, with_cradle=False)
    return stage, fixture


def test_spindle_and_housing(scene):
    from pxr import Usd, UsdGeom, UsdPhysics
    stage, fixture = scene
    pipe = stage.GetPrimAtPath(fixture["block_path"])
    mass = UsdPhysics.MassAPI(pipe)
    inertia = mass.GetDiagonalInertiaAttr().Get()
    p = build_positioner(stage, fixture, CENTER)
    json.dumps(p, allow_nan=False)
    assert fixture["initial_clearance_m"] == 0.
    assert fixture["pipe_attachment"] and not fixture["pipe_pose_writes_during_test"]
    assert p["ideal_no_slip"] and not p["physical_chuck_grip_verified"]
    assert not UsdPhysics.RigidBodyAPI(pipe).GetKinematicEnabledAttr().Get()
    assert mass.GetMassAttr().Get() == .25
    assert mass.GetDiagonalInertiaAttr().Get() == inertia
    joint = UsdPhysics.RevoluteJoint.Get(stage, p["joint_path"])
    assert joint.GetAxisAttr().Get() == "Y"
    assert not joint.GetBody0Rel().GetTargets()
    assert joint.GetBody1Rel().GetTargets() == [pipe.GetPath()]
    assert joint.GetExcludeFromArticulationAttr().Get()
    assert joint.GetLowerLimitAttr().Get() == -math.inf
    assert joint.GetUpperLimitAttr().Get() == math.inf
    assert tuple(joint.GetLocalPos0Attr().Get()) == pytest.approx(CENTER)
    assert len(p["jaw_paths"]) == 6
    assert len(p["rotor_paths"]) == 2
    assert all(stage.GetPrimAtPath(path).GetParent() == pipe for path in p["rotor_paths"])
    assert not any(prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI)
                   for prim in Usd.PrimRange(pipe) if prim != pipe)
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
    for path in p["housing_colliders"]:
        prim = stage.GetPrimAtPath(path)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        if prim.IsA(UsdGeom.Mesh):
            assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "none"
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            assert min(math.hypot(v[0], v[2])*meters for v in points) > .084
        else:
            bb = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
            assert bb.GetMax()[2]*meters < CENTER[2]-.0525
            assert bb.GetMin()[2]*meters >= -.050001


@pytest.mark.parametrize("degrees", [-300., -180., -45., 0., 181., 270., 360.])
def test_feedback_crosses_half_turn_without_position_writes(scene, degrees):
    from pxr import UsdGeom, UsdPhysics
    stage, fixture = scene
    p = build_positioner(stage, fixture, CENTER)
    pipe = stage.GetPrimAtPath(p["pipe_path"])
    # Supply a measured orientation independently from the drive command.
    UsdGeom.Xformable(pipe).AddRotateYOp().Set(degrees)
    before = UsdGeom.XformCache().GetLocalToWorldTransform(pipe)
    command = drive_positioner(stage, p, math.radians(degrees-.01), math.radians(-15))
    assert command == pytest.approx(-15.-.01*p["feedback_gain_per_s"], abs=1e-5)
    drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(p["joint_path"]), "angular")
    assert drive.GetTargetPositionAttr().Get() == pytest.approx(degrees-.01)
    assert drive.GetTargetVelocityAttr().Get() == pytest.approx(command)
    assert drive.GetDampingAttr().Get() > 0 and drive.GetStiffnessAttr().Get() == 0
    assert before == UsdGeom.XformCache().GetLocalToWorldTransform(pipe)


@pytest.mark.parametrize("angle,rate", [(math.nan, 0.), (0., math.inf)])
def test_nonfinite_commands_rejected(scene, angle, rate):
    stage, fixture = scene
    p = build_positioner(stage, fixture, CENTER)
    with pytest.raises(ValueError):
        drive_positioner(stage, p, angle, rate)


@pytest.mark.parametrize("case", ["clamped", "kinematic", "duplicate", "off_axis"])
def test_invalid_scene_rejected(scene, case):
    from pxr import UsdPhysics, UsdGeom
    stage, fixture = scene
    pipe = stage.GetPrimAtPath(fixture["block_path"])
    center = CENTER
    if case == "clamped":
        UsdGeom.Xform.Define(stage, "/World/WeldClamps")
    elif case == "kinematic":
        UsdPhysics.RigidBodyAPI(pipe).GetKinematicEnabledAttr().Set(True)
    elif case == "duplicate":
        build_positioner(stage, fixture, CENTER)
    else:
        center = (.2, .65, .1025)
    with pytest.raises(ValueError):
        build_positioner(stage, fixture, center)
