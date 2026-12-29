"""Standalone geometry and feedback checks for the integrated weld station."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from fdw_sim.visualization import line_welding as weld, tool_change, weld_trace as trace
from fdw_sim.visualization.mounted_arm_motion_test import _joint_frame, _rotation
from fdw_sim.visualization.pipe_lift import build_experiment
from fdw_sim.visualization.tool_rack import build_rack


@pytest.fixture
def stage():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, "Z")
    return stage


def test_parked_body_clocking_preserves_world_tool_tip_and_joint_poses(stage):
    from pxr import UsdGeom, UsdPhysics
    grip = UsdGeom.Xform.Define(stage, "/Grip")
    UsdPhysics.RigidBodyAPI.Apply(grip.GetPrim())
    UsdPhysics.FixedJoint.Define(stage, "/GripLock")
    rack = build_rack(stage, tool_change.GRIPPER, tool_change.TORCH, "/Grip")
    mount = dict(mount_joint_path="/GripLock", removed_gripper_articulation_roots=[],
                 gripper_base_path="/Grip", terminal_body_path="/Wrist")
    model = SimpleNamespace(terminal_to_flange=np.eye(4))
    locks = tool_change.ToolLocks(stage, mount, model, rack)
    tip = stage.GetPrimAtPath(rack["tcp_path"])
    before = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(tip))
    previous = locks.state()
    weld.clock_parked_torch(stage, model, locks)
    after = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(tip))
    np.testing.assert_allclose(before, after, atol=1.e-7)
    assert previous == locks.state()
    with pytest.raises(ValueError):
        weld.clock_parked_torch(stage, model, locks)
    locks.joints["torch_flange"].GetPrim().SetActive(True)
    for name, expected in (("torch_rack", locks.torch_home), ("torch_flange", locks.flange_to_torch)):
        np.testing.assert_allclose(_joint_frame(locks.joints[name], 0, 1.), expected, atol=1.e-6)
    np.testing.assert_allclose(locks.torch_home[:3, :3], _rotation("Z", math.pi/2)[:3, :3], atol=1.e-7)


@pytest.mark.parametrize("width,center", [(0, 0), (11, 117), (36, 260)])
def test_recessed_segments_and_seam_gaps(stage, width, center):
    from pxr import UsdGeom
    fixture = build_experiment(stage, trace.TARGET, .25, with_cradle=False)
    cell = weld.LineWeld(stage, fixture, 1/120, width)
    assert not UsdGeom.Xform.Get(stage, fixture["block_path"]+"/VisualSeam").GetOrderedXformOps()
    assert cell.bead.ComputeVisibility() == "invisible"
    assert np.max(np.linalg.norm(cell.points[:, :, ::2], axis=2)) < weld.PIPE_RADIUS_M
    faces = np.array(cell.bead.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)
    assert len(faces) == (720-width*2)*8
    mids = cell.profile.reshape(-1, 3)[faces].mean(1)
    theta = np.degrees(np.arctan2(mids[:, 0], mids[:, 2]))
    assert abs((theta-center+180) % 360-180).min() == pytest.approx(width/2+.25, abs=.001)
    with pytest.raises(ValueError, match="incomplete line weld"):
        cell.finish()


def test_invalid_conditions():
    with pytest.raises(ValueError, match="unknown optical"):
        weld._profile(42.)
    pose = _rotation("Y", .1)
    pose[:3, 3] = trace.TARGET
    for arg in (math.inf, math.nan):
        with pytest.raises(ValueError):
            weld._material_frame(pose, arg)
    with pytest.raises(ValueError):
        weld._material_frame(pose @ _rotation("X", .1), 0.)
    with pytest.raises(ValueError):
        weld._material_frame(np.eye(4), 0.)


def test_full_dynamic_feedback_and_progressive_bead_without_body_writes(stage):
    from pxr import Usd, UsdGeom, UsdPhysics
    dt = .025
    fixture = build_experiment(stage, trace.TARGET, .25, with_cradle=False)
    cell = weld.LineWeld(stage, fixture, dt, 11)
    root = stage.GetPrimAtPath(fixture["block_path"])
    initial = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(root))
    prim_paths = [p.GetPath() for p in stage.Traverse()]
    body = np.array([[*trace.TARGET, 0., math.sin(.23), 0., math.cos(.23)]])
    pipe = SimpleNamespace(get_transforms=lambda: body)
    torch = SimpleNamespace(get_transforms=lambda: wire)
    obs = dict(locks=dict(gripper_rack=True, gripper_flange=False, torch_flange=True, torch_rack=False),
               fk_error_m=0., fk_error_rad=0., gripper_rack_error_m=0.,
               gripper_rack_error_rad=0., torch_mount_error_m=0., torch_mount_error_rad=0.)
    locks = SimpleNamespace(observe=lambda model, q: obs)
    model = SimpleNamespace(predict=lambda q: (tip @ np.linalg.inv(trace.FLANGE_TCP), None))
    for phase in trace.PHASES:
        count = round(trace.DURATIONS[phase]/dt)
        for i in range(1, count+1):
            if phase == "WELD":
                x, _ = trace.profile(i*dt)
                progress = x
            else:
                x = i/count
                progress = float(phase in ("POSTFLOW", "RETRACT"))
            tip = trace._targets(phase, x)
            obs["torch_tcp_m"] = tip[:3, 3]
            a = math.atan2(tip[0, 2], tip[2, 2])/2
            wire = np.array([[*(tip[:3, 3]+tip[:3, 2]*.25), 0., math.sin(a), 0., math.cos(a)]])
            cell.update(phase, trace.SPIN*progress, trace.START+math.tau*progress,
                        model, np.zeros(6), locks, pipe, torch)
            if phase == "WELD" and i == count//2:
                assert cell.count == pytest.approx(360, abs=1)
                assert cell.bead.ComputeVisibility() == "inherited"
                assert cell.fx.active
    report = cell.finish()
    assert report["prescribed_optical_rotation"]
    assert not report["physical_rotation_verified"]
    assert report["sweep_deg"] == pytest.approx(360, abs=.1)
    assert report["torch_sweep_deg"] == pytest.approx(72, abs=.1)
    assert report["bead_sections"] == 720
    assert not cell.fx.active
    assert [p.GetPath() for p in stage.Traverse()] == prim_paths
    for prim in Usd.PrimRange(root):
        if prim != root:
            assert not prim.HasAPI(UsdPhysics.CollisionAPI)
    final = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(root))
    np.testing.assert_allclose(final, initial)
