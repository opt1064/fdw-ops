"""Read back the clamp geometry and joint frames independently of the PhysX run."""
import itertools
import json
import math

import pytest

from fdw_sim.visualization.pipe_fixture import PIPE_RADIUS_M, WELD_JIG_HEIGHT_M
from fdw_sim.visualization.pipe_transfer import TARGET
from fdw_sim.visualization.weld_clamps import build_clamps


def _stage():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdShade
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, .9999999776)
    return stage, UsdShade.Material.Define(stage, "/Material")


def test_clamp_drive_frames_tangent_pads_and_force_limits():
    stage, mat = _stage()
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    info = build_clamps(stage, TARGET, mat)
    json.dumps(info, allow_nan=False)
    cache = UsdGeom.XformCache()
    for key in ("body_paths", "pad_paths", "joint_paths"):
        assert len(set(info[key])) == len(info[key]) == 4
    assert 0 < info["travel_m"] < info["nominal_command_m"] < info["stroke_m"]
    assert len([p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]) == 4
    assert len([p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]) == 4
    for i, (end, side) in enumerate(itertools.product((-1, 1), repeat=2)):
        pad = stage.GetPrimAtPath(info["pad_paths"][i])
        slide = stage.GetPrimAtPath(info["body_paths"][i])
        joint = UsdPhysics.PrismaticJoint.Get(stage, info["joint_paths"][i])
        drive = UsdPhysics.DriveAPI.Get(joint.GetPrim(), "linear")
        assert not joint.GetBody0Rel().GetTargets()
        assert joint.GetBody1Rel().GetTargets() == [slide.GetPath()]
        assert joint.GetLowerLimitAttr().Get() == 0.
        assert joint.GetUpperLimitAttr().Get() == pytest.approx(info["stroke_m"])
        assert joint.GetAxisAttr().Get() == "X"
        assert joint.GetExcludeFromArticulationAttr().Get()
        assert slide.GetAttribute("physxRigidBody:disableGravity").Get()
        assert not UsdPhysics.RigidBodyAPI(slide).GetKinematicEnabledAttr().Get()
        assert UsdPhysics.MassAPI(slide).GetMassAttr().Get() == pytest.approx(.25)
        assert drive.GetTypeAttr().Get() == "force"
        assert drive.GetTargetPositionAttr().Get() == drive.GetTargetVelocityAttr().Get() == 0.
        estimate = drive.GetStiffnessAttr().Get() * (info["nominal_command_m"]-info["travel_m"])
        assert 3. <= estimate <= 5. < drive.GetMaxForceAttr().Get()
        assert drive.GetDampingAttr().Get() > 0
        assert pad.HasAPI(UsdPhysics.CollisionAPI) and pad.GetParent() == slide
        bound, _ = UsdShade.MaterialBindingAPI(pad).ComputeBoundMaterial("physics")
        assert bound.GetPath() == mat.GetPath()
        world = cache.GetLocalToWorldTransform(slide)
        zero = world.Transform(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
        assert tuple(zero) == pytest.approx(info["open_centers_m"][i], abs=1e-7)
        assert tuple(zero) == pytest.approx(tuple(joint.GetLocalPos0Attr().Get()), abs=1e-7)
        dx = Gf.Vec3d(joint.GetLocalRot0Attr().Get().Transform(Gf.Vec3f.XAxis()))
        assert tuple(dx) == (-side, 0., 0.)
        assert tuple(dx) == tuple(info["inward_axes"][i])
        assert joint.GetLocalRot1Attr().Get() == joint.GetLocalRot0Attr().Get()
        matrix = cache.GetLocalToWorldTransform(pad)
        normal = matrix.TransformDir(dx).GetNormalized()
        face = matrix.Transform(dx*.5) + info["travel_m"]*dx
        axis = Gf.Vec3d(*TARGET) + Gf.Vec3d(0., end*.105, 0.)
        assert tuple(face+normal*PIPE_RADIUS_M) == pytest.approx(tuple(axis), abs=1e-7)
        assert normal[2] == pytest.approx(-math.sin(math.radians(11.25)))
        assert all(abs(matrix.Transform(Gf.Vec3d(*p))[0]-TARGET[0]) > PIPE_RADIUS_M+.020
                   for p in itertools.product((-.5, .5), repeat=3))


def test_posts_clear_gripper_corridor_and_fit_between_v_stations():
    stage, mat = _stage()
    from pxr import Usd, UsdGeom
    info = build_clamps(stage, TARGET, mat)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    roots = list(stage.GetPrimAtPath(info["root_path"]).GetChildren())
    assert len(roots) == 4
    for prim in roots:
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = bounds.GetMin(), bounds.GetMax()
        assert lo[2] == pytest.approx(TARGET[2]-WELD_JIG_HEIGHT_M, abs=1e-7)
        # West edge of the 1.8 m bench in the base-relative frame.
        assert -.11 < lo[0] < hi[0] < 1.69
        assert (hi[1] - TARGET[1]) * (lo[1] - TARGET[1]) > 0.
        for y in (lo[1], hi[1]):
            assert .069 < abs(y - TARGET[1]) < .155


def test_reject_bad_setup_and_duplicate_before_edit():
    stage, mat = _stage()
    from pxr import UsdGeom
    other, other_mat = _stage()
    assert other != stage
    with pytest.raises(ValueError):
        build_clamps(stage, [math.nan]*3, mat)
    with pytest.raises(ValueError):
        build_clamps(stage, TARGET, other_mat)
    UsdGeom.SetStageMetersPerUnit(stage, .01)
    with pytest.raises(ValueError):
        build_clamps(stage, TARGET, mat)
    assert not stage.GetPrimAtPath("/World/WeldClamps")
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    build_clamps(stage, TARGET, mat)
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(ValueError):
        build_clamps(stage, TARGET, mat)
    assert stage.GetRootLayer().ExportToString() == before
