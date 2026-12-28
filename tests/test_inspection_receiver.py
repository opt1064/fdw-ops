"""Two independent articulated trees on an in-memory USD stage."""
import numpy as np
import pytest

pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from fdw_sim.visualization.gripper_motion_test import articulation_root_paths
from fdw_sim.visualization.gripper_mount_test import mount_fanuc_gripper, mount_frame_observation
from fdw_sim.visualization.inspection_receiver import build_receiver
from fdw_sim.visualization.mounted_arm_motion_test import _joint_frame
from test_gripper_mount_test import assembly


def test_receiver_reference_is_scoped_and_world_anchor_tracks_mount(assembly):
    stage, arm, hand, setup = assembly
    # Match the CRX joint paths and the articulation API on its world joint.
    UsdGeom.Scope.Define(arm, "/Robot/joints")
    edit = Sdf.BatchNamespaceEdit()
    for i in range(1, 7):
        edit.Add(f"/Robot/J{i}", f"/Robot/joints/J{i}")
    assert arm.GetRootLayer().Apply(edit)
    for i in range(1, 7):
        joint = UsdPhysics.RevoluteJoint.Get(arm, f"/Robot/joints/J{i}")
        joint.CreateLowerLimitAttr(-180.)
        joint.CreateUpperLimitAttr(180.)
        joint.CreateLocalPos0Attr((.1, 0., 0.))
    arm.GetDefaultPrim().RemoveAPI(UsdPhysics.ArticulationRootAPI)
    anchor = UsdPhysics.FixedJoint.Define(arm, "/Robot/root_joint")
    anchor.CreateBody1Rel().SetTargets(["/Robot/base"])
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    setup["pad_paths"] = [setup["base_path"]+"/"+side for side in ("Left", "Right")]
    material = UsdShade.Material.Define(hand, "/Robotiq_2F_140/Rubber")
    for path in setup["pad_paths"]:
        pad = UsdGeom.Cube.Define(hand, path)
        UsdShade.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(material)
    source = arm.GetRootLayer().identifier
    first = mount_fanuc_gripper(stage, source, setup)
    before = mount_frame_observation(stage, first)
    angles = [.1, -.3, .4, .2, .3, -.2]
    args = (stage, hand.GetRootLayer().identifier, hand.GetDefaultPrim().GetPath(),
            setup, source, angles, [10.29, -4.62, 0.])
    second, pads = build_receiver(*args)
    assert set(articulation_root_paths(stage)) == {
        first["arm_articulation_path"], second["arm_articulation_path"]}
    assert mount_frame_observation(stage, first) == before
    assert mount_frame_observation(stage, second)["forward_alignment_dot"] == pytest.approx(1.)
    joint = UsdPhysics.FixedJoint.Get(stage, second["arm_world_anchors"][0])
    np.testing.assert_allclose(_joint_frame(joint, 0, 1.),
                               [[0., -1., 0., 10.29], [1., 0., 0., -4.62],
                                [0., 0., 1., 0.], [0., 0., 0., 1.]], atol=1e-6)
    assert not stage.GetPrimAtPath(second["disabled_gripper_world_anchor"])
    fixed = UsdPhysics.FixedJoint.Get(stage, second["mount_joint_path"])
    assert list(map(str, fixed.GetBody0Rel().GetTargets())) == [second["terminal_body_path"]]
    assert list(map(str, fixed.GetBody1Rel().GetTargets())) == [second["gripper_base_path"]]
    assert pads == ["/World/Receiver"+path for path in setup["pad_paths"]]
    for pad in pads:
        bound, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(pad)).ComputeBoundMaterial()
        assert str(bound.GetPath()) == second["gripper_root_path"]+"/Rubber"
    root = stage.GetPrimAtPath("/World/Receiver")
    for prim in Usd.PrimRange(root):
        for rel in prim.GetRelationships():
            for target in rel.GetTargets():
                assert target.HasPrefix(root.GetPath())
                assert stage.GetPrimAtPath(target.GetPrimPath())
    with pytest.raises(ValueError, match="new receiver"):
        build_receiver(*args)
