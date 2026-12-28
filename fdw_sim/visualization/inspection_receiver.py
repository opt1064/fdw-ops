"""Prepare an independent, pre-mounted FANUC for the inspection station."""
import numpy as np

from .gripper_motion_test import compose_gripper_experiment
from .gripper_mount_test import _local_joint_frame, mount_fanuc_gripper
from .mounted_arm_motion_test import UsdMountedArmModel, _joint_frame
from .navigation_geometry import stage_meters_per_unit
from .pipe_lift import initialize_arm
from .robot_model_export import _usd_rigid_matrix


def build_receiver(stage, identifier, default, setup, robot_source, q, base_m):
    """Place the arm and gripper under one rotated root before PhysX starts.

    Reuse the single-arm builder on a scratch stage. Copy only the authored
    assembly overrides, retaining external references for meshes, materials
    and instanceable links. Never import another scene or the old hand anchor.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    root = "/World/Receiver"
    layer = stage.GetRootLayer()
    if (not layer.anonymous or stage.GetEditTarget().GetLayer() != layer
            or UsdGeom.GetStageUpAxis(stage) != "Z" or stage.GetPrimAtPath(root)):
        raise ValueError("expected a new receiver on a temporary Z-up stage")
    q, base_m = np.asarray(q, dtype=float), np.asarray(base_m, dtype=float)
    if (q.shape != (6,) or base_m.shape != (3,)
            or not np.isfinite(q).all() or not np.isfinite(base_m).all()):
        raise ValueError("expected six receiver angles and a finite mounting position")
    meters = stage_meters_per_unit(stage)
    scratch = Usd.Stage.CreateInMemory()
    compose_gripper_experiment(scratch, identifier, meters=meters, up_axis="Z",
                               default_prim_path=default)
    mount = mount_fanuc_gripper(scratch, robot_source, setup)
    model = UsdMountedArmModel(scratch, mount)
    if np.any(q < model.limits[:, 0]) or np.any(q > model.limits[:, 1]):
        raise ValueError("receiver posture outside joint limits")
    initialize_arm(scratch, mount, model, q)
    placement = np.eye(4)
    placement[:3, 3] = base_m
    placement[:2, :2] = [[0., -1.], [1., 0.]]
    for path in mount["arm_world_anchors"]:
        anchor = UsdPhysics.FixedJoint.Get(scratch, path)
        _local_joint_frame(anchor, 0, placement @ _joint_frame(anchor, 0, meters), meters)

    receiver = UsdGeom.Xform.Define(stage, root)
    receiver.SetResetXformStack(True)
    receiver.AddTranslateOp().Set(Gf.Vec3d(*base_m)/meters)
    receiver.AddRotateZOp().Set(90.)
    hand = mount["gripper_root_path"]
    for path in ("/World", hand):
        if not Sdf.CopySpec(scratch.GetRootLayer(), path, layer, root+path):
            raise RuntimeError("failed to copy receiver assembly overrides")
    # The Robotiq source was a sublayer on the scratch stage. Scope its
    # reference to the gripper itself, excluding the top-level fixed joint.
    stage.DefinePrim(root+hand).GetReferences().AddReference(identifier, Sdf.Path(hand))
    # CopySpec remaps targets under each copied subtree. This joint alone
    # crosses from /World to the independent top-level Robotiq asset.
    fixed = UsdPhysics.FixedJoint.Get(stage, root+mount["mount_joint_path"])
    fixed.CreateBody0Rel().SetTargets([root+mount["terminal_body_path"]])
    fixed.CreateBody1Rel().SetTargets([root+mount["gripper_base_path"]])
    for key, value in mount.items():
        if key.endswith("_path") or key == "disabled_gripper_world_anchor":
            mount[key] = root+value
        elif key in ("arm_world_anchors", "removed_gripper_articulation_roots"):
            mount[key] = [root+path for path in value]
    pads = [root+path for path in setup["pad_paths"]]
    if len(pads) != 2 or not all(stage.GetPrimAtPath(path) for path in pads):
        raise ValueError("receiver pad references are incomplete")
    actual = UsdMountedArmModel(stage, mount)
    tcp = _usd_rigid_matrix(UsdGeom.XformCache(), stage.GetPrimAtPath(mount["tcp_candidate_path"]), meters)
    if (not np.allclose(actual.base_world, placement, atol=1e-6, rtol=0)
            or not np.allclose(tcp, placement @ model.predict(q)[1], atol=1e-6, rtol=0)):
        raise ValueError("receiver base or gripper placement mismatch")
    return mount, pads
