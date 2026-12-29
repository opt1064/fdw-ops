"""Kinematics, negative feedback cases and anonymous OpenUSD construction."""
import json

import numpy as np
import pytest

from fdw_sim.visualization import line_supply, multi_supply as supply
from fdw_sim.visualization.pipe_fixture import PIPE_LENGTH_M
from fdw_sim.visualization.pipe_lift import build_experiment, seated_center

SEAT = seated_center(.352)


def test_all_three_handoffs_share_one_dock_without_pose_jumps():
    previous = None
    route = supply.SupplyRoute()
    for index in range(3):
        phases = list(route.durations)
        if index:
            phases.insert(0, "INDEX_BANK")
        for phase in phases:
            start = supply.fork_centers(SEAT, index, phase, 0.)
            if previous is not None:
                assert start == pytest.approx(previous)
            previous = supply.fork_centers(SEAT, index, phase, 1.)
            for u in np.linspace(0., 1., 31):
                targets = supply.fork_centers(SEAT, index, phase, u)
                assert np.diff(targets[:, 1]).min() > PIPE_LENGTH_M+.10
                if phase != "INDEX_BANK":
                    assert targets[index] == pytest.approx(line_supply.fork_center(SEAT, phase, u))
                for j, target in enumerate(targets):
                    if j != index or phase == "INDEX_BANK":
                        assert target[0] == pytest.approx(start[j, 0])
                        assert target[2] == pytest.approx(start[j, 2])
                if phase == "INFEED_LOWER":
                    assert targets[index, :2] == pytest.approx(route.sample(phase, u)[:2] -
                                                             np.array(line_supply.PIPE_BASE_XYZ_M[:2]))
                supply.check_forks(targets, SEAT, index, phase, u)
                eye, aim = supply.camera(phase, u, targets[index], SEAT)
                assert eye[2] > aim[2] and np.isfinite([eye, aim]).all()


def test_bank_motion_is_smooth_with_clearance_from_empty_carrier():
    dt = 1/120
    dock = line_supply.fork_center(SEAT, "INFEED_LOWER", .58)
    for i in (1, 2):
        path = np.array([supply.fork_centers(SEAT, i, "INDEX_BANK", t)
                         for t in np.linspace(0., 1., round(supply.INDEX_SEC/dt)+1)])
        assert (path[:, :, 0]-dock[0]).min() > 1.17
        assert path[-1, i, 1] == pytest.approx(dock[1])
        velocity = np.diff(path, axis=0)/dt
        assert abs(velocity).max() < .26
        assert abs(velocity[[0, -1]]).max() < .0001
        assert abs(np.diff(velocity, axis=0)/dt).max() < .18


@pytest.mark.parametrize("index,phase,u", [
    (0, "INDEX_BANK", 1.), (1, "INDEX_BANK", -.1), (2, "INDEX_BANK", np.nan),
    (1, "INDEX_BANK", 1.1), (-1, "INFEED_RETRACT", 1.), (3, "SUPPLY_DOCK", 0.),
    (2, "WRONG", .5),
])
def test_invalid_motion(index, phase, u):
    with pytest.raises(ValueError):
        supply.fork_centers(SEAT, index, phase, u)


def test_fork_feedback_checks_spent_and_waiting_slots():
    targets = supply.fork_centers(SEAT, 1, "INFEED_EXTEND", .75)
    for i in range(3):
        for error in (.002, np.nan):
            bad = targets.copy()
            bad[i, 0] += error
            with pytest.raises(ValueError, match="deviated"):
                supply.check_forks(bad, SEAT, 1, "INFEED_EXTEND", .75)


def test_check_waiting_requires_measured_bilateral_support_after_initial_settle():
    fork = supply.fork_centers(SEAT, 1, "INDEX_BANK", .6)[2]
    args = dict(center_m=fork, axis=[0., 1., 0.], infeed_n=[.86]*4, measured_fork_m=fork, step=40)
    supply.check_waiting(**args)
    supply.check_waiting(**dict(args, step=1, center_m=fork+[0., 0., .0005], infeed_n=[0.]*4))
    for change in (dict(step=0), dict(center_m=fork+[0., .0031, 0.]), dict(axis=[0., -1., 0.]),
                   dict(axis=[0., .8, 0.]), dict(measured_fork_m=[np.nan]*3), dict(infeed_n=[.8]*3),
                   dict(step=13, infeed_n=[0.]*4), dict(infeed_n=[.8, .8, 0., 0.]),
                   dict(infeed_n=[0., 0., .8, .8]), dict(infeed_n=[1., -.1, .8, .8])):
        with pytest.raises(ValueError):
            supply.check_waiting(**dict(args, **change))


@pytest.mark.parametrize("meters", [1., .01])
def test_distinct_free_tubes_physical_saddles_and_display_only_updates(meters):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World/Carrier").AddTranslateOp()
    fixtures = [build_experiment(stage, np.zeros(3), .25, with_cradle=False,
                                 block_path=f"/World/TUBE_0{i+1}") for i in range(3)]
    poses = []
    material = UsdShade.Material.Get(stage, "/World/TestMaterial")
    with pytest.raises(ValueError, match="distinct"):
        supply.build_infeed(stage, material, SEAT, [fixtures[0]]*3, poses.append)
    bank = supply.build_infeed(stage, material, SEAT, fixtures, poses.append)
    json.dumps(bank, allow_nan=False)
    assert len(poses) == 1
    assert poses[0][:3, 3] == pytest.approx(bank[0]["dock_m"])
    assert len({p for f in bank for p in f["support_paths"]}) == 12
    starts = supply.fork_centers(SEAT, 0, "INFEED_SETTLE", 0.)
    commands = []

    class View:
        def set_kinematic_targets(self, targets, indices):
            assert indices.tolist() == [0] and targets.shape == (1, 7)
            assert targets[0, 3:].tolist() == [0., 0., 0., 1.]
            commands.append(targets[0, :3]*meters)

    supply.command_infeed([View() for _ in range(3)], SEAT, 1, "INDEX_BANK", .5, meters)
    supply.check_forks(commands, SEAT, 1, "INDEX_BANK", .5)
    supply.show_infeed(stage, commands)

    def xyz(path):
        return np.array(stage.GetPrimAtPath(path).GetAttribute("xformOp:translate").Get())*meters

    for i, (fixture, info, pos) in enumerate(zip(fixtures, bank, starts)):
        assert UsdPhysics.RigidBodyAPI.Get(stage, info["body_path"]).GetKinematicEnabledAttr().Get()
        assert not UsdPhysics.RigidBodyAPI.Get(stage, fixture["block_path"]).GetKinematicEnabledAttr().Get()
        assert xyz(info["body_path"]) == pytest.approx(pos)
        assert xyz(fixture["block_path"]) == pytest.approx(pos+[0., 0., fixture["initial_clearance_m"]])
        for path in info["support_paths"]:
            rail = stage.GetPrimAtPath(path)
            assert rail.HasAPI(UsdPhysics.CollisionAPI)
            assert rail.GetRelationship("material:binding:physics").GetTargets() == [material.GetPath()]
        suffix = str(i) if i else ""
        assert xyz("/World/InfeedDisplay"+suffix) == pytest.approx(commands[i])
        assert xyz("/World/Feeder/Lift"+suffix)[1] == pytest.approx(commands[i][1])
        assert xyz(f"/World/Feeder/Slide{i}")[1] == pytest.approx(commands[i][1])
