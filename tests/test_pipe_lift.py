"""Offline pipe fixture and target checks, independent of contact telemetry."""
from collections import Counter
import math

import numpy as np
import pytest

from fdw_sim.visualization import pipe_lift as lift
from fdw_sim.visualization.mounted_arm_motion_test import _rotation


def test_tube_mesh_is_a_watertight_annulus_with_outward_faces():
    n = 32
    vertices, indices = lift.tube_mesh(.0525, .525, .003, n)
    points = np.asarray(vertices)
    faces = np.asarray(indices).reshape(-1, 4)
    assert points.shape == (4*n, 3) and faces.shape == (4*n, 4)
    assert set(indices) == set(range(len(points)))
    radii = np.linalg.norm(points[:, [0, 2]], axis=1)
    np.testing.assert_allclose(radii, np.repeat([.0525, .0495], 2*n))
    np.testing.assert_allclose(points[:, 1], np.repeat([-.2625, .2625, .2625, -.2625], n))
    edges = Counter((a, b) for f in faces for a, b in zip(f, np.roll(f, -1)))
    assert all(count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())
    corners = points[faces]
    normals = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    radial = (normals * corners.mean(axis=1)).sum(axis=1)
    assert (radial[:n] > 0).all() and (radial[2*n:3*n] < 0).all()
    assert (normals[n:2*n, 1] > 0).all() and (normals[3*n:, 1] < 0).all()


@pytest.mark.parametrize("dims", [(.05, .5, .05, 64), (.05, .5, 0., 64),
                                  (.05, 0., .003, 64), (.05, .5, .003, 15)])
def test_invalid_tube(dims):
    with pytest.raises(ValueError):
        lift.tube_mesh(*dims)


def test_seated_center_uses_measured_height_in_the_robot_base_frame():
    for height in (.35, .353994727, .36):
        world = lift.seated_center(height) + lift.PIPE_BASE_XYZ_M
        np.testing.assert_allclose(world, [*lift.PIPE_DOCK_XY_M, height + .4])
    for bad in (.28, .34, .37, math.nan, math.inf):
        with pytest.raises(ValueError):
            lift.seated_center(bad)


@pytest.mark.parametrize("meters,kg", [(1., 1.), (.01, .001)])
def test_dynamic_tube_and_static_saddles_in_stage_units(meters, kg):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    UsdPhysics.SetStageKilogramsPerUnit(stage, kg)
    center = lift.seated_center(.354)
    for mass in (0., -1., 1.01, math.nan):
        with pytest.raises(ValueError):
            lift.build_experiment(stage, center, mass)
    assert not list(stage.Traverse())
    mass = .075
    info = lift.build_experiment(stage, center, mass)
    tube = stage.GetPrimAtPath(info["block_path"])
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert bodies == [tube] and not UsdPhysics.RigidBodyAPI(tube).GetKinematicEnabledAttr().Get()
    assert not any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse())
    assert not info["pipe_attachment"] and not info["pipe_pose_writes_during_test"]
    assert not info["physical_workshop_handoff_verified"] and not info["actual_material_verified"]
    assert len(info["support_paths"]) == 4
    for path in [info["block_path"], *info["support_paths"]]:
        prim = stage.GetPrimAtPath(path)
        assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        assert UsdPhysics.MaterialAPI(mat.GetPrim()).GetStaticFrictionAttr().Get() == pytest.approx(info["friction"])
    assert UsdPhysics.MeshCollisionAPI(tube).GetApproximationAttr().Get() == "convexHull"
    span = np.ptp(np.array(UsdGeom.Mesh(tube).GetPointsAttr().Get()), axis=0)*meters
    np.testing.assert_allclose(span, [.105, .525, .105], atol=1e-7)
    xyz = UsdGeom.XformCache().GetLocalToWorldTransform(tube).ExtractTranslation()
    np.testing.assert_allclose(np.asarray(xyz)*meters, center + [0., 0., .0005], atol=1e-7)
    inertia = UsdPhysics.MassAPI(tube)
    assert inertia.GetMassAttr().Get()*kg == pytest.approx(mass)
    rr = .0525**2 + (.0525-info["wall_m"])**2
    iz = mass*(3*rr + .525**2)/12
    diag = np.array(inertia.GetDiagonalInertiaAttr().Get()) * kg * meters**2
    np.testing.assert_allclose(diag, [iz, mass*rr/2, iz], rtol=1e-6)


def test_vertical_path_reproduces_101_tcp_frames_by_forward_kinematics():
    # Idealized signed joint axes, independent of any installed USD robot.
    def pose(x=0., y=0., z=0., flip=None):
        m = np.eye(4)
        m[:3, 3] = x, y, z
        if flip:
            m[:3, :3] = np.diag(flip)
        return m

    x, z = [1, -1, -1], [-1, -1, 1]
    chain = [(axis, parent, pose(flip=flip)) for axis, parent, flip in zip(
        "ZYYXYX", [pose(z=.245), pose(), pose(z=.54, flip=x), pose(flip=z),
                   pose(x=.54, flip=x), pose(y=-.15, flip=z)], [None, None, x, z, x, z])]
    limits = np.tile([-3.5, 3.5], (6, 1))
    tool = pose(x=.318) @ _rotation("Y", math.pi/2)
    center = lift.seated_center(.354)
    path = lift.vertical_path(chain, np.eye(4), tool, limits, center)
    assert path.shape == (101, 6)
    assert np.max(np.abs(np.diff(path, axis=0))) <= math.radians(1.)
    for i, row in enumerate(path):
        tcp = pose(z=.245)
        for axis, q, offset in zip("ZYYXYX", row * [1, 1, -1, -1, -1, -1],
                                   [pose(), pose(z=.54), pose(), pose(x=.54), pose(y=-.15), pose(x=.318)]):
            tcp = tcp @ _rotation(axis, q) @ offset
        tcp = tcp @ _rotation("Y", math.pi/2)
        np.testing.assert_allclose(tcp[:3, 3], center+[0., 0., lift.TCP_Z_M + i*.001], atol=1e-6, rtol=0)
        np.testing.assert_allclose(tcp[:3, :3], lift.APPROACH, atol=1e-6, rtol=0)


@pytest.mark.parametrize("fault", ["jump", "outside", "joint_nan", "position_nan", "angle"])
def test_vertical_path_rejects_invalid_ik_feedback(monkeypatch, fault):
    q = np.zeros(6)
    q[0] = dict(jump=.02, outside=-4., joint_nan=math.nan).get(fault, 0.)
    responses = iter([(np.zeros(6), 0., 0.), (q, math.nan if fault == "position_nan" else 0.,
                                               .001 if fault == "angle" else 0.)])
    monkeypatch.setattr(lift, "_ik", lambda *args: next(responses))
    with pytest.raises(ValueError):
        lift.vertical_path([], np.eye(4), np.eye(4), np.tile([-3., 3.], (6, 1)), np.zeros(3))


def test_approach_and_retraction_stay_open_and_separate_from_loaded_lift():
    path = np.repeat(np.arange(101.)[:, None], 6, axis=1)
    assert lift.MOTION_SEQUENCE == ("APPROACH_OPEN", "SETTLE_ON_SUPPORT", "CLOSE_CONTACT", "LIFT",
                                    "HOLD_UNSUPPORTED", "LOWER", "OPEN_RELEASE", "REST_ON_SUPPORT",
                                    "RETRACT_OPEN")
    assert all(lift.DURATIONS[name] > 0 for name in lift.MOTION_SEQUENCE)
    assert lift.DURATIONS["HOLD_UNSUPPORTED"] >= 3.
    heights = [100., 0., 0., 0., 60., 60., 0., 0., 0., 100.]
    grips = [4., 4., 4., 17., 17., 17., 17., 4., 4., 4.]
    for i, phase in enumerate(lift.MOTION_SEQUENCE):
        series = [lift.targets(path, phase, t) for t in np.linspace(0., 1., 101)]
        for values, expected in [(np.array([q[0] for q, _ in series]), heights),
                                 (np.rad2deg([a for _, a in series]), grips)]:
            begin, end = expected[i:i+2]
            assert values[[0, -1]] == pytest.approx([begin, end])
            sign = np.sign(end-begin) or 1
            assert (sign*np.diff(values) >= -1e-10).all()
    for phase, fraction in [("bad", .5), ("LIFT", -.1), ("LIFT", 1.1), ("LIFT", math.nan)]:
        with pytest.raises(ValueError):
            lift.targets(path, phase, fraction)
