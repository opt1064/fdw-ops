"""Inspect USD effect geometry and enable gating without a GPU."""
import math

import numpy as np
import pytest

from fdw_sim.visualization.weld_effects import WeldEffects


def _stage(meters=1.):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    UsdGeom.SetStageUpAxis(stage, "Z")
    return stage


def _pose(angle):
    c, s = math.cos(angle), math.sin(angle)
    pose = np.eye(4)
    pose[:3, :3] = [[c, 0., s], [0., 1., 0.], [-s, 0., c]]
    pose[:3, 3] = [.16, .65, .1025]
    return pose


def _step(fx, angle, enabled=True):
    p = _pose(angle)
    n = np.array([0., 0., 1.])
    point = p[:3, 3]+.0525*n
    fx.update(point+.005*n, point, n, p, enabled)


def test_enable_immediately_gates_arc_sparks_and_light():
    stage = _stage()
    from pxr import UsdGeom, UsdLux, UsdPhysics
    fx = WeldEffects(stage, 1./120)
    active = "/World/WeldEffects/Active/"
    power = UsdLux.SphereLight.Get(stage, active+"ArcLight").GetIntensityAttr()
    streak = UsdGeom.Mesh.Get(stage, active+"Gold")
    assert not fx.active and power.Get() == 0.
    assert streak.ComputeVisibility() == "invisible"
    prim_paths = [p.GetPath() for p in stage.Traverse()]
    _step(fx, 0.)
    assert fx.active and power.Get() > 0.
    assert streak.ComputeVisibility() == "inherited"
    first = np.asarray(streak.GetPointsAttr().Get())
    _step(fx, .002)
    second = np.asarray(streak.GetPointsAttr().Get())
    _step(fx, .004)
    third = np.asarray(streak.GetPointsAttr().Get())
    # Every sixth vertex is a particle head. No respawns in the first 2 steps.
    acceleration = (third[::6]-2*second[::6]+first[::6])*120**2
    np.testing.assert_allclose(acceleration[:, 2], -9.81, atol=.005)
    assert np.max(abs(acceleration[:, :2])) < .005
    fx.update(None, None, None, _pose(.004), False)
    assert not fx.active and power.Get() == 0.
    assert streak.ComputeVisibility() == "invisible"
    assert [p.GetPath() for p in stage.Traverse()] == prim_paths
    assert not any(p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI)
                   for p in stage.Traverse())


@pytest.mark.parametrize("meters", [1., .01])
def test_motion_is_relative_to_pipe_and_never_bridges_an_arc_outage(meters):
    stage = _stage(meters)
    from pxr import UsdGeom, Gf
    fx = WeldEffects(stage, 1./120)
    for _ in range(8):
        _step(fx, 0.)
    assert fx.bead_count == 1 and fx.bead.ComputeVisibility() == "invisible"
    _step(fx, .04)
    assert fx.bead_count == 2 and fx.bead.ComputeVisibility() == "inherited"
    # Outer bead ridge follows the first measured workpiece patch after rotation.
    first = fx.bead.GetPointsAttr().Get()[4]
    _step(fx, math.pi/2, enabled=False)
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(fx.bead.GetPrim())
    world = np.asarray(transform.Transform(Gf.Vec3d(first)))*meters
    assert world[0] == pytest.approx(.16+.054, abs=.0004)
    assert world[1:] == pytest.approx([.65, .1025])
    faces = fx.bead.GetFaceVertexIndicesAttr()
    original = list(faces.Get())
    _step(fx, math.pi/2)
    assert list(faces.Get()) == original
    _step(fx, math.pi/2+.04)
    indices = list(faces.Get())
    assert len(indices) == 2*len(original)
    assert min(indices[len(original):]) > max(original)


def test_full_turn_is_drawn_only_from_transmitted_samples():
    stage = _stage()
    fx = WeldEffects(stage, 1./120)
    for a in np.linspace(0., 2.*math.pi, 361):
        _step(fx, a)
    assert 170 <= fx.bead_count <= 181
    points = np.asarray(fx.bead.GetPointsAttr().Get())[4::9]
    angles = np.unwrap(np.arctan2(-points[:, 0], points[:, 2]))
    assert angles[-1]-angles[0] == pytest.approx(2.*math.pi, abs=.025)
    assert np.max(np.diff(angles)) < .04
    assert np.max(abs(points[:, 1])) < 1.e-6


def test_trace_finishes_at_last_arc_on_patch_even_after_rotation():
    stage = _stage()
    fx = WeldEffects(stage, 1./120)
    for a in (0., .04, .05):
        _step(fx, a)
    assert fx.bead_count == 2
    _step(fx, .1, False)
    assert fx.bead_count == 3
    last = np.asarray(fx.bead.GetPointsAttr().Get())[-5]
    assert math.atan2(-last[0], last[2]) == pytest.approx(.05, abs=1.e-6)
    _step(fx, .2, False)
    assert fx.bead_count == 3


def test_invalid_effects_input():
    stage = _stage()
    for dt in [math.nan, 0., -.2]:
        with pytest.raises(ValueError):
            WeldEffects(stage, dt)
    fx = WeldEffects(stage, .01)
    with pytest.raises(ValueError):
        WeldEffects(stage, .01)
    with pytest.raises(ValueError):
        fx.update(None, None, None, np.full((4, 4), math.nan), False)
    with pytest.raises(ValueError):
        fx.update([0, 0, 0], [1., 0., 0.], [0., 0., 0.], _pose(0.), True)
