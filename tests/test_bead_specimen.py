"""OpenUSD geometry checks for optical-only, pipe-relative inspection specimens."""
import json
import math

import numpy as np
import pytest

from fdw_sim.visualization.bead_specimen import build_specimen


@pytest.fixture
def stage():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    s = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(s, 1.)
    UsdGeom.SetStageUpAxis(s, "Z")
    return s


@pytest.fixture
def prior():
    # A moving fixture makes a world-coordinate copy of the surface invalid.
    rows = []
    for angle in np.linspace(-np.pi/5., 1.8*np.pi, 721):
        c, s = math.cos(-.8*angle), math.sin(-.8*angle)
        pose = np.eye(4)
        pose[:3, :3] = [[c, 0., s], [0., 1., 0.], [-s, 0., c]]
        pose[:3, 3] = [.16, .65, .1025]
        normal = pose[:3, :3] @ [math.sin(angle), 0., math.cos(angle)]
        surface = pose[:3, 3]+normal*.0525+[0., .0003, 0.]
        rows.append(dict(arc=True, phase="WELD", pipe_pose=pose.tolist(),
                         surface_m=surface.tolist(), normal=normal.tolist()))
    return dict(status="PASSED_SIMULATED_WELD_TRACE", errors=[],
                simulated_weld_trace_verified=True, samples=rows)


@pytest.mark.parametrize("case,center,width", [("baseline", 0., 0.), ("short_gap", 117., 11.),
                                              ("long_gap", 260., 36.)])
def test_surface_samples_and_intentional_mesh_gaps(stage, prior, case, center, width):
    from pxr import UsdGeom, UsdPhysics, UsdShade
    root = "/World/Part"
    obj = build_specimen(stage, root, prior, [0., 0., 0.], case)
    assert json.loads(json.dumps(obj.metadata))["synthetic_gap_deg"] == width
    mesh = UsdGeom.Mesh.Get(stage, root+"/Bead")
    points = np.asarray(mesh.GetPointsAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)
    # Measured axial offset must survive local reprojection.
    assert points[:, 1].min() == pytest.approx(-.0033)
    assert points[:, 1].max() == pytest.approx(.0039)
    # Identify actual gaps from surface face centres, ignoring unused vertices.
    centers = points[faces].mean(axis=1)
    angles = np.degrees(np.arctan2(centers[:, 0], centers[:, 2]))
    distances = abs((angles-center+180.) % 360.-180.)
    assert distances.min() == pytest.approx(width/2+.25, abs=.005)
    assert len(faces) == (720-2*width)*8
    for name in ("Tube", "Bead"):
        material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(root+"/"+name)).ComputeBoundMaterial()
        assert material and str(material.GetPath()).startswith(root+"/")
    for p in stage.Traverse():
        assert not p.HasAPI(UsdPhysics.CollisionAPI)
        assert not p.HasAPI(UsdPhysics.RigidBodyAPI)


@pytest.mark.parametrize("meters", [1., .01])
def test_angle_convention_and_nominal_size(stage, prior, meters):
    from pxr import UsdGeom, Gf
    center = np.array([34.05, 6.16, .9525])
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    obj = build_specimen(stage, "/World/Part", prior, center, "baseline")
    tube = UsdGeom.Mesh.Get(stage, "/World/Part/Tube")
    points = np.asarray(tube.GetPointsAttr().Get())*meters
    np.testing.assert_allclose(np.ptp(points, axis=0), [.105, .525, .105], atol=1e-6)
    assert np.hypot(points[:, 0], points[:, 2]).min() == pytest.approx(.0495)
    for angle in (0., 90., 180., 360.):
        obj.set_angle(angle)
        transform = UsdGeom.XformCache().GetLocalToWorldTransform(tube.GetPrim())
        np.testing.assert_allclose(np.array(transform.ExtractTranslation())*meters, center)
        np.testing.assert_allclose(transform.TransformDir(Gf.Vec3d(0, 1, 0)), [-1., 0., 0.], atol=1e-6)
        a = math.radians(angle)
        np.testing.assert_allclose(transform.TransformDir(Gf.Vec3d(0, 0, 1)),
                                   [0., math.sin(a), math.cos(a)], atol=1e-6)
    with pytest.raises(ValueError):
        obj.set_angle(float("nan"))


@pytest.mark.parametrize("bad", ["missing", "invalid", "radius", "sample_loss", "case"])
def test_invalid_upstream_never_authors_a_sample(stage, prior, bad):
    if bad == "missing":
        prior["samples"] = []
    if bad == "invalid":
        prior["errors"].append("failed")
    if bad == "radius":
        prior["samples"][11]["surface_m"][0] += .005
    if bad == "sample_loss":
        del prior["samples"][50:60]
    with pytest.raises(ValueError):
        build_specimen(stage, "/World/Part", prior, [0., 0., 0.], "bad" if bad == "case" else "baseline")
    assert not stage.GetPrimAtPath("/World/Part")
