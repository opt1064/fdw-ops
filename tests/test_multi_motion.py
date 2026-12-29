"""Receiver reach, branches, rack geometry and negative rework transfer evidence."""
import math
from itertools import combinations

import numpy as np
import pytest

from fdw_sim.visualization import inspection_transfer as delivery, multi_motion as motion
from fdw_sim.visualization import sort_transfer as sort
from fdw_sim.visualization.inspection_bench import BASE_WORLD_M, build_inspection_bench
from fdw_sim.visualization.mounted_arm_motion_test import UsdMountedArmModel
from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M
from fdw_sim.visualization.pipe_lift import TCP_Z_M
from test_pipe_transfer import SOURCE, _model


BASE = np.asarray(BASE_WORLD_M)-PIPE_BASE_XYZ_M
DT = .025


@pytest.mark.parametrize("meters", [1., .01])
def test_output_rails_are_distinct_and_on_the_bench(meters):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    UsdGeom.SetStageUpAxis(stage, "Z")
    material = UsdShade.Material.Define(stage, "/World/Material")
    station = build_inspection_bench(stage, PIPE_BASE_XYZ_M, material)
    outputs = motion.build_outputs(stage, material, station["base_m"])
    assert list(outputs) == ["SHIPPING", "SHIPPING2", "REJECT", "REWELD"]
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
    worktop = cache.ComputeWorldBound(stage.GetPrimAtPath(station["bench_path"]+"/Workbench")).ComputeAlignedRange()
    low, high = np.asarray([worktop.GetMin(), worktop.GetMax()])*meters
    bounds, colors, supports = [], {}, set()
    for name, rack in dict(outputs, INPUT=station).items():
        path = rack["root_path"]
        if name != "INPUT":
            assert rack["center_stage_m"] == pytest.approx(BASE+delivery.TURN @ motion.RACKS[name])
            badge = UsdGeom.Gprim.Get(stage, path+"/Placard/Board")
            colors[name] = tuple(badge.GetDisplayColorAttr().Get()[0])
        box = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        lo, hi = np.array([box.GetMin(), box.GetMax()])*meters
        assert lo[2] == pytest.approx(high[2], abs=1e-6)
        assert np.all(lo[:2] > low[:2]) and np.all(hi[:2] < high[:2])
        bounds.append((lo, hi))
        for rail in rack["support_paths"]:
            assert stage.GetPrimAtPath(rail).HasAPI(UsdPhysics.CollisionAPI)
            supports.add(rail)
    assert len(supports) == 20
    assert colors["SHIPPING"] == colors["SHIPPING2"]
    assert len(set(colors.values())) == 3
    for (a, b), (c, d) in combinations(bounds, 2):
        assert np.any((a > d) | (b < c))


@pytest.fixture(scope="module")
def kinematics():
    arm = _model()
    arm.predict = lambda q: UsdMountedArmModel.predict(arm, q)
    _, paths = delivery.plan(arm, SOURCE, sort.SEAT)
    return arm, paths


@pytest.mark.parametrize("rack", list(motion.RACKS))
def test_continuous_sort_and_reset_or_regrasp(kinematics, rack):
    arm, paths = kinematics
    sorting = motion.plan_sort(arm, rack)
    rework = rack == "REWELD"
    legs = motion.plan_return(arm, sorting, paths, rework)
    assert {p: s for p, s, _ in legs} == (motion.RELOAD_DURATIONS if rework else motion.RESET_DURATIONS)

    def center(q):
        return arm.predict(q)[1][:3, 3]-[0, 0, TCP_Z_M]

    assert center(sorting["LOWER"][-1]) == pytest.approx(
        np.asarray(motion.RACKS[rack])-[0, 0, .001], abs=2e-6)
    previous = np.r_[sorting["RETRACT_OPEN"][-1], math.radians(4)]
    for phase, seconds, sample in legs:
        q, jaw = sample(0.)
        assert np.r_[q, jaw] == pytest.approx(previous, abs=1e-4)
        for u in np.linspace(0., 1., round(seconds/DT)+1):
            q, jaw = sample(u)
            assert np.all((arm.limits[:, 0] <= q) & (q <= arm.limits[:, 1]))
            assert np.max(np.abs(np.r_[q, jaw]-previous)) < DT*.60
            previous = np.r_[q, jaw]
            if phase == "WRIST_RESTORE":
                assert jaw == pytest.approx(math.radians(4))
                assert center(q)[2] >= sort.SEAT[2]+.119
            if phase in ("PICK_LIFT", "TO_AMR", "AMR_LOWER"):
                assert jaw == pytest.approx(math.radians(17))
                assert arm.predict(q)[1][:3, :3] == pytest.approx(delivery.APPROACH, abs=5e-6)
        if phase == "PICK_CLOSE":
            assert center(q) == pytest.approx(motion.RACKS["REWELD"], abs=2e-6)
        if phase == "AMR_LOWER":
            assert center(q) == pytest.approx(SOURCE-[0, 0, .001], abs=2e-6)
    assert previous == pytest.approx(np.r_[paths["UNLOAD_APPROACH"][0], math.radians(4)], abs=1e-4)


def test_broken_branch_blocks_return(kinematics):
    arm, paths = kinematics
    sorting = motion.plan_sort(arm, "SHIPPING")
    with pytest.raises(ValueError, match="discontinuous"):
        motion.plan_return(arm, sorting, dict(paths, UNLOAD_APPROACH=paths["UNLOAD_APPROACH"]+.05))
    with pytest.raises(ValueError):
        motion.plan_return(arm, sorting, paths, rework=True)


def _reload(fault=None):
    audit = motion.ReturnAudit(DT, BASE, SOURCE)
    seat = np.asarray(motion.RACKS["REWELD"])
    above = seat+[0., 0., .153]
    clear = SOURCE+[0., 0., .10]
    centers = [seat, seat, seat, seat, above, clear, SOURCE, SOURCE, SOURCE]
    tick = 0
    for i, (phase, duration) in enumerate(motion.RELOAD_DURATIONS.items()):
        audit.before(phase)
        n = round(duration/DT)
        for j in range(n):
            tick += 1
            t = min(1., j/(n-10))
            center = centers[i]*(1-t)+centers[i+1]*t
            offset = [.153, .153*(1.-t), 0., 0., 0., 0., 0., .10*t][i]
            pos = BASE+delivery.TURN @ center

            def rail(point):
                return [1.]*4 if math.dist(point, center) < .001 else [0.]*4

            racks = {k: rail(p) for k, p in motion.RACKS.items()}
            row = dict(phase=phase, time_s=tick*DT, center_m=pos, tcp_m=pos+[0, 0, TCP_Z_M+offset],
                       cradle_m=BASE+delivery.TURN @ SOURCE, axis=[-1., 0., 0.], yaw_rad=math.pi/2,
                       pads_n=[3., 4.] if 2 <= i <= 5 else [0., 0.], other_n=0.,
                       rack_n=racks, cradle_n=rail(SOURCE), source_n=[0.]*4, target_n=[0.]*4,
                       infeed_n=[0.]*4, clamp_n=[0.]*4)
            if fault and fault[0] == phase:
                row.update(fault[1])
            audit.update(row)
    return audit.finish()


def test_rework_requires_both_contacts_and_clearance_before_amr():
    result = _reload()
    assert result["status"] == "PASSED_SIMULATED_REWORK_RELOAD"
    assert result["max_slip_m"] < 1e-10
    assert result["steps"] == {k: round(v/DT) for k, v in motion.RELOAD_DURATIONS.items()}


@pytest.mark.parametrize("fault", [
    ("WRIST_RESTORE", dict(pads_n=[1., 0.])),
    ("PICK_CLOSE", dict(pads_n=[4., 0.])),
    ("PICK_LIFT", dict(axis=[0., 1., 0.])),
    ("TO_AMR", dict(target_n=[0., 1., 0., 1.])),
    ("TO_AMR", dict(clamp_n=[0., 0., 0., 1.])),
    ("AMR_LOWER", dict(cradle_n=[1., 1., 0., 0.])),
    ("AMR_OPEN", dict(cradle_m=BASE)),
    ("AMR_CLEAR", dict(pads_n=[0., .3])),
])
def test_failed_reload_blocks_drive(fault):
    with pytest.raises(ValueError):
        _reload(fault)
