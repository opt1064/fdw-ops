"""Read the authored cradle geometry back through OpenUSD, without a physics step."""
import itertools
import json
import math

import pytest

from fdw_sim.visualization.pipe_fixture import (
    CRADLE_HEIGHT_M, PIPE_LENGTH_M, PIPE_RADIUS_M, build_pipe_cradle,
    WELD_JIG_HEIGHT_M, WELD_JIG_END_GAP_M, build_weld_jig,
)


def _stage(meters=1.):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    return stage


@pytest.mark.parametrize("meters", [1., .01])
@pytest.mark.parametrize("physical", [True, False])
def test_pipe_faces_tangent_to_both_sides_and_open_at_centre(meters, physical):
    stage = _stage(meters)
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    parent = UsdGeom.Xform.Define(stage, "/Fixture")
    parent.AddTranslateOp().Set(Gf.Vec3d(2., -1., .1) / meters)
    parent.AddRotateZOp().Set(37.)
    center = Gf.Vec3d(1.3, -.7, .754)
    root = "/Fixture/Cradle"
    mat = UsdShade.Material.Define(stage, "/ExistingMaterial") if physical else None
    info = build_pipe_cradle(stage, root, center, physical=physical, material=mat)
    json.dumps(info, allow_nan=False)
    assert len(info["support_paths"]) == len(set(info["support_paths"])) == 4
    assert len(info["collider_paths"]) == (7 if physical else 0)
    assert info["center_opening_m"] == pytest.approx(.310)
    assert (PIPE_RADIUS_M, PIPE_LENGTH_M, CRADLE_HEIGHT_M) == (.0525, .525, .4)
    cache = UsdGeom.XformCache()
    contacts = set()
    for prim in stage.GetPrimAtPath(root).GetChildren():
        path = str(prim.GetPath())
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not prim.HasAPI(UsdPhysics.MassAPI)
        assert prim.HasAPI(UsdPhysics.CollisionAPI) == physical
        if physical:
            assert path in info["collider_paths"]
            bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            assert bound.GetPath() == mat.GetPath()
        else:
            assert not prim.HasAPI(UsdShade.MaterialBindingAPI)
        transform = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(parent.GetPrim()).GetInverse()
        half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        corners = [transform.Transform(Gf.Vec3d(*p)) * meters - center
                   for p in itertools.product([-half, half], repeat=3)]
        if path == root + "/Base":
            assert min(c[2] for c in corners) == pytest.approx(-.400, abs=1e-7)
            assert max(math.hypot(c[0], c[1]) for c in corners) < .444 / 2
            assert max(abs(c[0]) for c in corners) == pytest.approx(.090, abs=1e-7)
            assert max(abs(c[1]) for c in corners) == pytest.approx(.199, abs=1e-7)
        else:
            assert min(abs(c[1]) for c in corners) >= .155-1e-7
            assert max(abs(c[1]) for c in corners) < PIPE_LENGTH_M / 2
        if path not in info["support_paths"]:
            assert max(c[2] for c in corners) < -PIPE_RADIUS_M
            if path.endswith("Post"):
                assert max(abs(c[0]) for c in corners) <= info["base_size_m"][0]/2 + 1e-7
                assert max(abs(c[1]) for c in corners) <= info["base_size_m"][1]/2 + 1e-7
            continue

        point = transform.Transform(Gf.Vec3d(0., 0., half)) * meters - center
        sign = math.copysign(1, point[0])
        contacts.add((sign, round(point[1], 6)))
        normal = transform.TransformDir(Gf.Vec3d.ZAxis()).GetNormalized()
        # Positive separation from each face after a pure vertical lift.
        for lift in (0., .01):
            axis = Gf.Vec3d(0., point[1], lift)
            assert Gf.Dot(axis-point, normal) == pytest.approx(PIPE_RADIUS_M + lift / math.sqrt(2), abs=1e-7)
        assert math.hypot(point[0], point[2]) == pytest.approx(PIPE_RADIUS_M, abs=1e-7)
        assert all(Gf.Dot(c-point, normal) <= 1e-7 for c in corners)
    assert contacts == set(itertools.product([-1, 1], [-.18, .18]))


def test_cradle_rejects_nonfinite_centres_or_duplicate_roots_before_edit():
    stage = _stage()
    for bad in ((1., 2.), (1., math.inf, 2.), (1., 0., math.nan)):
        with pytest.raises(ValueError, match="centre"):
            build_pipe_cradle(stage, "/Cradle", bad)
        assert not stage.GetPrimAtPath("/Cradle")
    info = build_pipe_cradle(stage, "/Cradle", (1, 2, 3), physical=True)
    assert len(info["collider_paths"]) == 7
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(ValueError, match="new absolute"):
        build_pipe_cradle(stage, "/Cradle", (0, 0, 0))
    assert stage.GetRootLayer().ExportToString() == before


@pytest.mark.parametrize("meters", [1., .01])
@pytest.mark.parametrize("physical", [True, False])
def test_weld_jig_is_supported_and_matches_source_seat(meters, physical):
    stage = _stage(meters)
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    center = Gf.Vec3d(24.47, 10.75, .9525)
    root = "/Jig"
    mat = UsdShade.Material.Define(stage, "/Contact") if physical else None
    jig = build_weld_jig(stage, root, center, physical=physical, material=mat)
    source = build_pipe_cradle(stage, "/AMR", center)
    json.dumps(jig, allow_nan=False)
    assert jig["height_m"] == WELD_JIG_HEIGHT_M == .1525
    assert jig["center_opening_m"] == source["center_opening_m"] == pytest.approx(.310)
    assert jig["support_paths"] == [s.replace("/AMR", root) for s in source["support_paths"]]
    assert len(jig["collider_paths"]) == (17 if physical else 0)
    cache = UsdGeom.XformCache()
    points = {}
    for prim in stage.GetPrimAtPath(root).GetChildren():
        name = prim.GetName()
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert prim.HasAPI(UsdPhysics.CollisionAPI) == physical
        if physical:
            assert str(prim.GetPath()) in jig["collider_paths"]
            bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            assert bound.GetPath() == mat.GetPath()
        world = cache.GetLocalToWorldTransform(prim)
        if name.endswith("Cheek"):
            corners = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if physical:
                assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull"
        else:
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), Usd.TimeCode.Default())
            corners = itertools.product(*zip(*extent))
        points[name] = [world.Transform(Gf.Vec3d(*c))*meters-center for c in corners]
        assert max(abs(c[0]) for c in points[name]) <= .1150001
        assert max(abs(c[1]) for c in points[name]) <= .3000001

    def bounds(name, axis=2):
        values = [v[axis] for v in points[name]]
        return min(values), max(values)

    def profile(point):
        return point[2]-abs(point[0])

    eps = 1e-7
    base_min, base_max = bounds("Base")
    assert base_min + center[2] == pytest.approx(.8, abs=eps)
    for station, ysign in (("Front", -1), ("Rear", 1)):
        zmin, zmax = bounds(station+"Post")
        assert zmin == pytest.approx(base_max, abs=eps)
        stop = station+"Stop"
        assert bounds(stop) == pytest.approx((base_max, -.010), abs=eps)
        gap = min(ysign*p[1] for p in points[stop])-PIPE_LENGTH_M/2
        assert gap == pytest.approx(WELD_JIG_END_GAP_M, abs=eps) and gap >= .010
        for side in ("Left", "Right"):
            rail = station+side
            assert bounds(rail+"Bolt")[0] == pytest.approx(base_max, abs=eps)
            assert bounds(rail+"Cheek")[0] == pytest.approx(zmax, abs=eps)
            # Cheek's hypotenuse and the underside of the inclined V insert
            # share exactly four corners, with no gap or solid intersection.
            lower_face = -(PIPE_RADIUS_M+jig["rail_size_m"][2])*math.sqrt(2.)
            assert min(map(profile, points[rail])) == pytest.approx(lower_face, abs=eps)
            assert max(map(profile, points[rail+"Cheek"])) == pytest.approx(lower_face, abs=eps)
            assert sum(any((a-b).GetLength() < eps for a in points[rail])
                       for b in points[rail+"Cheek"]) == 4
            assert cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root+"/"+rail)) == \
                cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/AMR/"+rail))
